"""Before/after test of TRACE-AI's real CCTV-analysis pipeline on MOT16 footage (PUBLIC REAL-WORLD).

Runs services.detection.yolo_detector.run_cctv_detection_tracking — the function the UI background job calls — in an
isolated temporary data environment (tests.helpers isolation; the live databases are never touched), with the detector
chosen by TRACE_AI_DETECTOR_WEIGHTS / TRACE_AI_DETECTOR_IMGSZ. Scores the stored observations against MOT16 ground
truth: keyframe localisation precision (person boxes matching a GT pedestrian or distractor at IoU >= 0.5), identity
coverage (GT pedestrians with at least one matched observation) and track fragmentation.

  python -m evaluation.realworld.pipeline_cctv --seq MOT16-09 --weights yolov8n.pt --imgsz 640
"""
from __future__ import annotations

import argparse
import hashlib
import io
import json
import os
import shutil
import sys
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "outputs" / "benchmarks" / "realworld" / "pipeline"


class _Upload(io.BytesIO):
    def __init__(self, name, data):
        super().__init__(data)
        self.name = name
        self.file_id = hashlib.sha256(data[:4096] + name.encode()).hexdigest()[:12]


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--seq", default="MOT16-09")
    ap.add_argument("--weights", default="")
    ap.add_argument("--imgsz", default="")
    a = ap.parse_args(argv)
    if a.weights:
        os.environ["TRACE_AI_DETECTOR_WEIGHTS"] = a.weights
    if a.imgsz:
        os.environ["TRACE_AI_DETECTOR_IMGSZ"] = a.imgsz
    sys.path.insert(0, str(ROOT))
    from tests.helpers import _apply_isolated_paths       # isolated temp DBs/uploads/outputs (no live data)
    tmp = Path(tempfile.mkdtemp(prefix="trace_rw_pipe_"))
    _apply_isolated_paths(tmp, copy_real_dbs=False)
    from storage import db_manager
    db_manager.init_database()
    from evaluation.realworld.mot_track import _iou, load_gt, seq_info
    from services.detection import yolo_detector as Y
    from services.media.intake import register_upload

    video = ROOT / "datasets" / "realworld" / "mot16" / "videos" / f"{a.seq}.mp4"
    case = db_manager.create_investigation(title=f"RW pipeline {a.seq}", investigation_id="INV-RW-PIPE")["investigation_id"]
    res = register_upload(_Upload(video.name, video.read_bytes()), "CCTV", investigation_id=case)
    src = res.source
    device = Y.get_optimal_device()
    t0 = time.perf_counter()
    detections, annotated, _ = Y.run_cctv_detection_tracking(
        src["file_path"], src["source_id"], src["source_name"], camera_id="CAM-01", conf_threshold=0.35,
        frame_interval_sec=1.0, target_classes=["person", "backpack", "handbag", "car", "motorcycle", "bicycle"])
    elapsed = time.perf_counter() - t0
    info = seq_info(a.seq)
    gt, dis = load_gt(a.seq)
    gt_ids = {i for v in gt.values() for i, _ in v}
    hit = tot = 0
    covered = set()
    for d in detections:
        if d.get("Object") != "person":
            continue
        bb = d.get("Bounding Box")
        b = json.loads(bb) if isinstance(bb, str) and bb.startswith("[") else (
            [float(x) for x in bb.split(",")] if isinstance(bb, str) else list(bb))
        f = int(round(float(d["Timestamp (seconds)"]) * info["fps"])) + 1
        cands = [(_iou(b, g), gid) for gid, g in gt.get(f, [])]
        best_gt = max(cands, default=(0, None))
        best_dis = max([_iou(b, x) for x in dis.get(f, [])] + [0])
        tot += 1
        if max(best_gt[0], best_dis) >= 0.5:
            hit += 1
        if best_gt[0] >= 0.5:
            covered.add(best_gt[1])
    out = {"seq": a.seq, "detector": Y.detector_name(), "imgsz": Y.inference_imgsz(device[0]), "device": device[1],
           "video_seconds": info["frames"] / info["fps"], "pipeline_seconds": elapsed,
           "realtime_factor": elapsed / (info["frames"] / info["fps"]), "observations": len(detections),
           "person_observations": tot, "keyframe_localisation_precision": hit / tot if tot else None,
           "gt_identities": len(gt_ids), "identities_covered": len(covered),
           "identity_coverage": len(covered) / len(gt_ids) if gt_ids else None,
           "person_track_ids": len({d.get("Track ID") for d in detections if d.get("Object") == "person"}),
           "annotated_video": bool(annotated and Path(annotated).is_file())}
    OUT.mkdir(parents=True, exist_ok=True)
    stamp = time.strftime("%Y%m%d_%H%M%S")
    (OUT / f"pipeline_{a.seq}_{out['detector']}_{out['imgsz']}_{stamp}.json").write_text(json.dumps(out, indent=1))
    print(json.dumps(out))
    shutil.rmtree(tmp, ignore_errors=True)


if __name__ == "__main__":
    main()
