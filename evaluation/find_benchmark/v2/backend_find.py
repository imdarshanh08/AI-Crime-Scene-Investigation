"""find_v2 backend (a): the CURRENT FIND detector on coco128 + degraded copies -> T1 rankings and T2 detections.

FIND's exact per-frame call is reproduced on each still image: ``load_model(fresh=True)`` (yolov8n.pt),
``model.track(img, persist=False, device=<gpu_coordinator choice>, verbose=False, tracker="bytetrack.yaml")``
(FIND uses persist=True across a video; a still image is a one-frame video, so the tracker is reset per
image), then FIND's post-filter: detector confidence >= min_confidence (0.25, the UI default), box coordinates
truncated to int and clipped to the frame, and same-class boxes with IoU > 0.80 de-duplicated (highest
confidence kept). Queries are parsed by FIND's own ``classify_query_mapping`` / ``describe_query``
(allow_proxy=False, as in the UI). Image score for a query = max confidence of the mapped class(es); images
with no kept detection of a mapped class are NOT returned (FIND returns nothing for them).

A DIAGNOSTIC ranking (not FIND's behaviour) is also written: a second, independent YOLOv8n instance with
``predict(conf=0.001)`` gives a full score for every image, separating "detector cannot see it" from
"FIND's 0.25 threshold dropped it".

Isolation: every TRACE_AI_* path points at a temporary folder before any project module is imported; the
configured master DB must not be the project's case DB; nothing is registered (no FIND search is run, no
row is written; registration-table counts are recorded before/after).

Usage:  .venv/Scripts/python.exe -m evaluation.find_benchmark.v2.backend_find [--min-conf 0.25]
"""

from __future__ import annotations

import argparse
import os
import shutil
import sys
import tempfile
import time
from pathlib import Path
from typing import Any, Dict, List

from evaluation.find_benchmark.v2 import BENCHMARK_STATUS
from evaluation.find_benchmark.v2 import common as C

RESULTS_NAME = "results_find_yolov8n.json"
DEDUP_IOU = 0.80
RAW_CONF = 0.001


def _bbox_iou(a, b) -> float:
    ix = max(0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    if inter <= 0:
        return 0.0
    ua = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / ua if ua > 0 else 0.0


def find_postfilter(boxes, names: Dict[int, str], w: int, h: int, min_conf: float) -> List[List[Any]]:
    """FIND's per-frame filter (finder_engine.search_object_in_video), applied to every class."""
    cands = []
    for i in range(len(boxes)):
        conf = float(boxes.conf[i].item())
        if conf < min_conf:
            continue
        cls = names.get(int(boxes.cls[i].item()), "unknown").lower()
        x1, y1, x2, y2 = [int(v) for v in boxes.xyxy[i].tolist()]
        x1, y1, x2, y2 = max(0, x1), max(0, y1), min(w, x2), min(h, y2)
        cands.append((conf, cls, [x1, y1, x2, y2]))
    cands.sort(key=lambda c: -c[0])
    kept: List[List[Any]] = []
    for conf, cls, bb in cands:
        if any(k[0] == cls and _bbox_iou(k[2:], bb) > DEDUP_IOU for k in kept):
            continue
        kept.append([cls, round(conf, 4), *bb])
    return kept


def run(min_conf: float = 0.25, data_dir: Path = C.DATA_DIR) -> Dict[str, Any]:
    from evaluation.find_benchmark.evaluate import _assert_not_project_db, _table_counts  # v1, read-only

    cfg_db = _assert_not_project_db()      # refuse BEFORE loading the detector or FIND if the case DB is configured

    import cv2
    import numpy as np
    import torch

    from services import gpu_coordinator
    from services.detection.yolo_detector import _weights_path, get_optimal_device, load_model
    from services.find import finder_engine as FE
    from storage import db_manager

    counts_before = _table_counts()
    manifest = C.load_manifest(data_dir)
    queries = C.read_json(data_dir / "queries.json")["queries"]
    problems = C.verify_files([e for e in manifest["coco128"]["files"]] + [manifest["queries"],
                                                                          manifest["ground_truth"]])
    if problems:
        raise SystemExit("manifest checksum problems: " + "; ".join(problems[:5]))

    # Query parsing exactly as FIND does it (preview == search mapping).
    parse: Dict[str, Any] = {}
    for q in queries:
        t0 = time.perf_counter()
        d = FE.describe_query(q["text"], allow_proxy=False)
        classes, kind, note = FE.classify_query_mapping(q["text"], allow_proxy=False)
        dt = time.perf_counter() - t0
        parse[q["query_id"]] = {"text": q["text"], "classes": sorted(classes), "kind": kind, "note": note,
                                "suggestion": d.get("suggestion"), "normalised": d.get("normalised"),
                                "modifiers": d.get("modifiers"), "seconds": round(dt, 6),
                                "mapping_matches_intended": sorted(classes) == sorted(q["intended_classes"])}

    results: Dict[str, Any] = {"backend": "find_yolov8n", "tasks": ["T1", "T2"], "status": BENCHMARK_STATUS,
                               "created_at": C.now_iso()}
    cuda = torch.cuda.is_available()
    with gpu_coordinator.gpu_job("FIND benchmark v2 (coco128)") as slot:
        device, device_desc = get_optimal_device()
        model = load_model(fresh=True)                     # exactly FIND's model load
        raw_model = load_model(fresh=True)                 # independent instance for the diagnostic ranking
        names = {int(k): str(v) for k, v in model.names.items()}
        if [names[i] for i in range(80)] != C.COCO80:
            raise RuntimeError("model class order differs from COCO80")
        if cuda:
            torch.cuda.reset_peak_memory_stats()
        first = cv2.imread(str(C.abspath(C.image_entries(manifest, "original")[0]["path"])))
        for _ in range(3):                                 # warm-up, excluded from timing
            model.track(first, persist=False, device=device, verbose=False, tracker="bytetrack.yaml")
            raw_model.predict(first, conf=RAW_CONF, device=device, verbose=False)
        detections: Dict[str, Dict[str, Any]] = {}
        raw_scores: Dict[str, Dict[str, Dict[str, float]]] = {}
        times: Dict[str, List[float]] = {}
        raw_times: Dict[str, List[float]] = {}
        decode_times: Dict[str, List[float]] = {}
        for cond in C.CONDITIONS:
            detections[cond], raw_scores[cond] = {}, {}
            times[cond], raw_times[cond], decode_times[cond] = [], [], []
            for e in C.image_entries(manifest, cond):
                t0 = time.perf_counter()
                img = cv2.imread(str(C.abspath(e["path"])))
                decode_times[cond].append(time.perf_counter() - t0)
                h, w = img.shape[:2]
                t0 = time.perf_counter()
                res = model.track(img, persist=False, device=device, verbose=False, tracker="bytetrack.yaml")
                if cuda:
                    torch.cuda.synchronize()
                times[cond].append(time.perf_counter() - t0)
                boxes = res[0].boxes if res and res[0].boxes is not None else []
                detections[cond][e["image_id"]] = find_postfilter(boxes, names, w, h, min_conf) if len(boxes) else []
                t0 = time.perf_counter()
                rres = raw_model.predict(img, conf=RAW_CONF, device=device, verbose=False)
                if cuda:
                    torch.cuda.synchronize()
                raw_times[cond].append(time.perf_counter() - t0)
                best: Dict[str, float] = {}
                rb = rres[0].boxes
                for i in range(len(rb)):
                    cls = names[int(rb.cls[i].item())]
                    best[cls] = max(best.get(cls, 0.0), round(float(rb.conf[i].item()), 5))
                raw_scores[cond][e["image_id"]] = best
        peak_alloc = round(torch.cuda.max_memory_allocated() / 2 ** 20, 1) if cuda else None
        peak_res = round(torch.cuda.max_memory_reserved() / 2 ** 20, 1) if cuda else None
        slot_info = {"gpu_slot": bool(slot.get("slot")), "device": device_desc, "device_arg": str(device)}

    # Rankings from the cached detections (score = max conf of a mapped class).
    rankings: Dict[str, Dict[str, List[List[Any]]]] = {}
    diag: Dict[str, Dict[str, List[List[Any]]]] = {}
    rank_times = []
    for cond in C.CONDITIONS:
        rankings[cond], diag[cond] = {}, {}
        for q in queries:
            classes = set(parse[q["query_id"]]["classes"])
            t0 = time.perf_counter()
            scored = []
            for iid, dets in detections[cond].items():
                s = max((d[1] for d in dets if d[0] in classes), default=None)
                if s is not None:
                    scored.append([iid, s])
            scored.sort(key=lambda x: (-x[1], x[0]))
            rank_times.append(time.perf_counter() - t0)
            rankings[cond][q["query_id"]] = scored
            dscored = [[iid, max((v for c, v in best.items() if c in classes), default=0.0)]
                       for iid, best in raw_scores[cond].items()] if classes else []
            dscored.sort(key=lambda x: (-x[1], x[0]))
            diag[cond][q["query_id"]] = dscored

    n_img = {c: len(v) for c, v in times.items()}
    det_ms = {c: round(1000 * float(np.mean(v)), 2) for c, v in times.items()}
    results.update({
        "settings": {
            "model": Path(_weights_path()).name, "model_sha256": C.sha256_file(_weights_path()),
            "call": "model.track(img, persist=False, device=<gpu_coordinator>, verbose=False, tracker='bytetrack.yaml')",
            "min_confidence": min_conf, "dedup_same_class_iou_gt": DEDUP_IOU, "allow_proxy": False, "imgsz": 640,
            "image_score": "max detector confidence of the FIND-mapped class(es); images without one are not returned",
            "diagnostic_ranking": f"separate YOLOv8n instance, predict(conf={RAW_CONF}); NOT FIND's behaviour",
            "equivalence_note": "On 12 coco128 images track(persist=False) returned exactly the detections of "
                                "predict(conf=0.25) (checked during development, 2026-12-01)."},
        "environment": C.environment({"ultralytics": __import__("ultralytics").__version__}),
        "device": slot_info,
        "vram": {"peak_allocated_mb": peak_alloc, "peak_reserved_mb": peak_res,
                 "note": "torch.cuda.max_memory_* over both YOLO instances for all 5 conditions"},
        "resources_after": C.resource_snapshot(),
        "latency": {
            "images_per_condition": n_img,
            "find_detect_ms_per_image_by_condition": det_ms,
            "find_detect_ms_per_image_mean": round(1000 * float(np.mean([t for v in times.values() for t in v])), 2),
            "diagnostic_predict_ms_per_image_mean": round(1000 * float(np.mean([t for v in raw_times.values()
                                                                                 for t in v])), 2),
            "decode_ms_per_image_mean": round(1000 * float(np.mean([t for v in decode_times.values() for t in v])), 2),
            "query_parse_ms_mean": round(1000 * float(np.mean([p["seconds"] for p in parse.values()])), 3),
            "rank_from_cached_detections_ms_mean": round(1000 * float(np.mean(rank_times)), 3),
            "note": "FIND keeps no index: every search re-runs the detector over the footage, so FIND's real "
                    "per-query cost on a gallery of N images is about parse + N x detect. The cached-detection "
                    "ranking time is what an index of detections would cost per query."},
        "query_parse": parse, "rankings": rankings, "rankings_diagnostic_rawconf": diag, "detections": detections,
        "isolation": {"configured_master_db": str(cfg_db), "registration_counts_before": counts_before,
                      "registration_counts_after": _table_counts(), "temp_root": os.environ.get("TRACE_AI_OUTPUT_DIR"),
                      "note": "No FIND search was run and nothing was registered; the temporary folder is deleted."},
        "manifest_fingerprint": manifest["content_fingerprint_sha256"],
    })
    if results["isolation"]["registration_counts_after"] != counts_before:
        raise RuntimeError("registration tables changed during the benchmark")
    _ = db_manager  # imported only after isolation, to prove the configured DB is the throwaway one
    return results


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="find_v2 backend: current FIND YOLOv8n detector (T1 + T2).")
    ap.add_argument("--min-conf", type=float, default=0.25)
    args = ap.parse_args(argv)
    from evaluation.find_benchmark.evaluate import isolate_environment   # v1 helper, read-only

    tmp_root = Path(tempfile.mkdtemp(prefix="trace_find_v2_env_"))
    try:
        isolate_environment(tmp_root)
        os.environ.setdefault("CRIME_AI_LOG_LEVEL", "WARNING")
        from storage import db_manager

        db_manager.init_database()        # throwaway DB, so before/after counts are real numbers
        res = run(min_conf=args.min_conf)
        path = C.write_json_atomic(C.DATA_DIR / RESULTS_NAME, res)
        lat = res["latency"]
        print(f"{BENCHMARK_STATUS}: wrote {path}")
        print(f"device {res['device']['device']}; peak VRAM allocated {res['vram']['peak_allocated_mb']} MB; "
              f"detect {lat['find_detect_ms_per_image_mean']} ms/image")
        wrong = [p["text"] for p in res["query_parse"].values() if not p["mapping_matches_intended"]]
        print(f"FIND query mapping differs from the intended class for {len(wrong)} queries: {wrong}")
    finally:
        shutil.rmtree(tmp_root, ignore_errors=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
