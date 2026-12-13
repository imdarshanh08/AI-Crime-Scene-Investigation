"""Priority 5 — FIND Acceptance & Real-World GT Audit.

Measures actual `search_object_in_video` performance inside isolated temporary DB/dirs
against MOT16 ground truth (`MOT16-13` vehicles, `MOT16-09` pedestrian baseline,
`MOT16-10` low-light night, `MOT16-04` elevated distant wide-shot) + CLAHE low-light
ablation + HSV reference-image separation + latency & GPU/RAM usage.
"""

from __future__ import annotations

import json
import os
import shutil
import sys
import tempfile
import time
from collections import defaultdict
from datetime import datetime
from fractions import Fraction
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import av
import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent.parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

TB = Fraction(1, 90000)


def _load_mot16_gt(seq_name: str, classes: Tuple[int, ...], max_frame_1b: Optional[int] = None) -> Dict[int, List[Dict[str, Any]]]:
    gt_path = ROOT / "datasets" / "realworld" / "mot16" / "train" / seq_name / "gt" / "gt.txt"
    by_frame: Dict[int, List[Dict[str, Any]]] = defaultdict(list)
    allow_flag0 = any(c != 1 for c in classes)  # MOT16 marks non-pedestrian vehicle boxes with flag=0
    for line in gt_path.read_text(encoding="utf-8").splitlines():
        parts = line.strip().split(",")
        if len(parts) < 9:
            continue
        frame_1b = int(parts[0])
        if max_frame_1b is not None and frame_1b > max_frame_1b:
            continue
        cls = int(parts[7])
        if cls not in classes:
            continue
        flag = int(parts[6])
        if flag == 0 and not allow_flag0:
            continue
        x, y, w, h = float(parts[2]), float(parts[3]), float(parts[4]), float(parts[5])
        vis = float(parts[8])
        by_frame[frame_1b].append({
            "tid": int(parts[1]),
            "cls": cls,
            "box": [x, y, x + w, y + h],
            "area": w * h,
            "h": h,
            "vis": vis,
        })
    return by_frame


def _iou(a: List[float], b: List[float]) -> float:
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    if inter <= 0.0:
        return 0.0
    ua = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / max(ua, 1e-6)


def _eval_appearances_vs_gt(appearances: List[Dict[str, Any]], gt_by_frame: Dict[int, List[Dict[str, Any]]], stride: int, total_frames: int) -> Dict[str, Any]:
    pred_by_frame: Dict[int, List[Dict[str, Any]]] = defaultdict(list)
    for a in appearances:
        pred_by_frame[int(a["frame_idx"]) + 1].append(a)  # MOT16 is 1-based

    sampled_1b = list(range(1, total_frames + 1, stride))
    tp, fp, fn = 0, 0, 0
    small_gt, small_tp, occ_gt, occ_tp = 0, 0, 0, 0
    matched_tids = set()
    all_gt_tids = set()

    for f1b in sampled_1b:
        gts = gt_by_frame.get(f1b, [])
        preds = sorted(pred_by_frame.get(f1b, []), key=lambda x: -float(x.get("confidence", 0.0)))
        for g in gts:
            all_gt_tids.add(g["tid"])
            if g["area"] < 1024 or g["h"] < 48:
                small_gt += 1
            if g["vis"] < 0.5:
                occ_gt += 1
        used_g = set()
        for p in preds:
            raw_b = p.get("bbox") if p.get("bbox") is not None else json.loads(p["bbox_json"])
            pbox = [float(v) for v in raw_b]
            best_i, best_j = 0.0, -1
            for j, g in enumerate(gts):
                if j in used_g:
                    continue
                v = _iou(pbox, g["box"])
                if v > best_i:
                    best_i, best_j = v, j
            if best_i >= 0.5 and best_j >= 0:
                tp += 1
                used_g.add(best_j)
                g = gts[best_j]
                matched_tids.add(g["tid"])
                if g["area"] < 1024 or g["h"] < 48:
                    small_tp += 1
                if g["vis"] < 0.5:
                    occ_tp += 1
            else:
                fp += 1
        fn += len(gts) - len(used_g)

    prec = tp / (tp + fp) if (tp + fp) else 0.0
    rec = tp / (tp + fn) if (tp + fn) else 0.0
    f1 = (2 * prec * rec / (prec + rec)) if (prec + rec) else 0.0
    return {
        "sampled_frames": len(sampled_1b),
        "total_frames": total_frames,
        "predictions": tp + fp,
        "tp": tp, "fp": fp, "fn": fn,
        "precision": round(prec, 4),
        "recall": round(rec, 4),
        "f1": round(f1, 4),
        "gt_track_coverage": f"{len(matched_tids)}/{len(all_gt_tids)}",
        "gt_track_recall": round(len(matched_tids) / max(len(all_gt_tids), 1), 4),
        "small_recall": round(small_tp / max(small_gt, 1), 4) if small_gt else None,
        "small_counts": f"{small_tp}/{small_gt}",
        "occluded_recall": round(occ_tp / max(occ_gt, 1), 4) if occ_gt else None,
        "occluded_counts": f"{occ_tp}/{occ_gt}",
    }


def _encode_seq_mp4(seq_name: str, out_mp4: Path, max_frames: int = 300, clahe: bool = False) -> Tuple[int, float]:
    files = sorted((ROOT / "datasets" / "realworld" / "mot16" / "train" / seq_name / "img1").glob("*.jpg"))[:max_frames]
    fps = 30.0
    first = cv2.imread(str(files[0]))
    h, w = first.shape[:2]
    size = (w - w % 2, h - h % 2)
    c = av.open(str(out_mp4), mode="w")
    st = c.add_stream("libx264", rate=Fraction(30, 1))
    st.width, st.height = size
    st.pix_fmt = "yuv420p"
    st.time_base = TB
    st.options = {"crf": "20", "preset": "veryfast"}
    cl = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)) if clahe else None
    for i, f in enumerate(files):
        arr = cv2.imread(str(f))
        if (arr.shape[1], arr.shape[0]) != size:
            arr = cv2.resize(arr, size)
        if cl is not None:
            lab = cv2.cvtColor(arr, cv2.COLOR_BGR2LAB)
            lab[:, :, 0] = cl.apply(lab[:, :, 0])
            arr = cv2.cvtColor(lab, cv2.COLOR_LAB2BGR)
        fr = av.VideoFrame.from_ndarray(arr, format="bgr24")
        fr.pts = int(round((i / fps) / TB))
        fr.time_base = TB
        for pkt in st.encode(fr):
            c.mux(pkt)
    for pkt in st.encode(None):
        c.mux(pkt)
    c.close()
    return len(files), fps


def run_audit() -> Dict[str, Any]:
    tmp = Path(tempfile.mkdtemp(prefix="trace_ai_p5_find_"))
    try:
        from tests.helpers import _apply_isolated_paths, _restore_isolated_paths
        saved_env = _apply_isolated_paths(tmp, copy_real_dbs=False)

        import torch
        from storage import db_manager
        from services.find.finder_engine import (
            describe_query, search_object_in_video, build_find_evidence_graph,
            compute_image_similarity,
        )
        from services.find.track_continuity import link_track_fragments
        from services.find.find_import import import_find_search

        db_manager.init_database()
        sess_id = db_manager.create_find_session("HOME", "Audit Session")["session_id"]

        out: Dict[str, Any] = {"timestamp": datetime.now().isoformat(timespec="seconds"), "runs": {}}

        def _measure_search(label: str, vid_path: Path, query: str, seq_name: str, gt_classes: Tuple[int, ...], stride: int, max_f: Optional[int] = None, ref_img: Optional[Path] = None, cam: str = "CAM-TEST") -> Dict[str, Any]:
            cap = cv2.VideoCapture(str(vid_path))
            tot_f = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
            cap.release()
            use_f = min(tot_f, max_f) if max_f else tot_f
            if torch.cuda.is_available():
                torch.cuda.reset_peak_memory_stats()
            t0 = time.perf_counter()
            res = search_object_in_video(
                video_path=str(vid_path),
                source_video_id=f"SRC-{label}",
                camera_id=cam,
                search_query=query,
                environment="HOME",
                session_id=sess_id,
                sample_every_n_frames=stride,
                min_confidence=0.25,
                reference_image_path=str(ref_img) if ref_img else None,
                enforce_integrity=False,
                track_continuous=(stride == 1),
                max_frames=use_f,
            )
            dt = round(time.perf_counter() - t0, 2)
            vram_mb = round(torch.cuda.max_memory_allocated() / (1024 ** 2), 1) if torch.cuda.is_available() else 0.0
            gt_by_f = _load_mot16_gt(seq_name, gt_classes, max_frame_1b=use_f)
            metrics = _eval_appearances_vs_gt(res["appearances"], gt_by_f, stride=stride, total_frames=use_f)
            cont = link_track_fragments(res["appearances"])
            G = build_find_evidence_graph(res["search_id"])
            return {
                "search_id": res["search_id"],
                "status": res["analysis_status"],
                "stride": stride,
                "frames_analyzed": res["frames_analyzed"],
                "latency_s": dt,
                "proc_fps": round(res["frames_analyzed"] / max(dt, 0.01), 2),
                "peak_vram_mb": vram_mb,
                "total_sightings": res["total_appearances"],
                "continuity_chains": len(cont["chains"]),
                "graph_nodes": G.number_of_nodes(),
                "graph_edges": G.number_of_edges(),
                "gt_metrics": metrics,
                "appearances": res["appearances"],
            }

        # 1. MOT16-13 car (step=5 vs step=1 on first 300 frames, plus full step=5)
        m13_mp4 = ROOT / "datasets" / "realworld" / "mot16" / "videos" / "MOT16-13.mp4"
        r_car_s5 = _measure_search("M13_CAR_S5", m13_mp4, "car", "MOT16-13", (3,), stride=5, cam="CAM-M13")
        # Extract a genuine car crop from M13_CAR_S5 (e.g., dominant track with >=5 sightings) for ref-image separation check
        by_tid = defaultdict(list)
        for a in r_car_s5["appearances"]:
            if a.get("crop_path") and Path(a["crop_path"]).is_file():
                by_tid[a["tracking_id"]].append(a)
        best_tid = max(by_tid, key=lambda k: len(by_tid[k]))
        ref_crop = Path(by_tid[best_tid][0]["crop_path"])
        r_car_ref = _measure_search("M13_CAR_REF", m13_mp4, "car", "MOT16-13", (3,), stride=10, ref_img=ref_crop, cam="CAM-M13")
        same_sims = [a["similarity_score"] for a in r_car_ref["appearances"] if a["tracking_id"] == best_tid and a["similarity_score"] is not None]
        other_sims = [a["similarity_score"] for a in r_car_ref["appearances"] if a["tracking_id"] != best_tid and a["similarity_score"] is not None]

        # Test FIND -> INVESTIGATE import
        inv = db_manager.create_investigation("FIND Audit Import Case", "Priority 5")
        imp = import_find_search(r_car_s5["search_id"], inv["investigation_id"])

        # Step=1 vs Step=5 comparison on first 300 frames of MOT16-13
        r_car_s1_300 = _measure_search("M13_CAR_S1_300", m13_mp4, "car", "MOT16-13", (3,), stride=1, max_f=300, cam="CAM-M13")

        # 2. MOT16-09 person baseline
        m09_mp4 = ROOT / "datasets" / "realworld" / "mot16" / "videos" / "MOT16-09.mp4"
        r_m09_p = _measure_search("M09_PER_S5", m09_mp4, "person", "MOT16-09", (1, 7), stride=5, cam="CAM-M09")

        # 3. MOT16-10 low-light night raw vs CLAHE
        m10_raw = tmp / "MOT16-10_raw.mp4"
        m10_clahe = tmp / "MOT16-10_clahe.mp4"
        _encode_seq_mp4("MOT16-10", m10_raw, max_frames=300, clahe=False)
        _encode_seq_mp4("MOT16-10", m10_clahe, max_frames=300, clahe=True)
        r_m10_raw = _measure_search("M10_LOWLIGHT_RAW", m10_raw, "person", "MOT16-10", (1, 7), stride=5, cam="CAM-M10")
        r_m10_clh = _measure_search("M10_LOWLIGHT_CLAHE", m10_clahe, "person", "MOT16-10", (1, 7), stride=5, cam="CAM-M10")

        # 4. MOT16-04 elevated distant wide shot
        m04_raw = tmp / "MOT16-04_raw.mp4"
        _encode_seq_mp4("MOT16-04", m04_raw, max_frames=300, clahe=False)
        r_m04_p = _measure_search("M04_DISTANT_S5", m04_raw, "person", "MOT16-04", (1, 7), stride=5, cam="CAM-M04")

        # Strip heavyweight appearances list before saving JSON
        for k, val in [
            ("mot13_car_step5_full", r_car_s5),
            ("mot13_car_step1_300f", r_car_s1_300),
            ("mot13_car_ref_step10", r_car_ref),
            ("mot09_person_step5_full", r_m09_p),
            ("mot10_lowlight_raw_300f", r_m10_raw),
            ("mot10_lowlight_clahe_300f", r_m10_clh),
            ("mot04_distant_wide_300f", r_m04_p),
        ]:
            val.pop("appearances", None)
            out["runs"][k] = val

        out["reference_image_separation"] = {
            "target_track": best_tid,
            "same_track_count": len(same_sims),
            "same_track_mean_hsv_sim": round(float(np.mean(same_sims)), 4) if same_sims else None,
            "other_tracks_count": len(other_sims),
            "other_tracks_mean_hsv_sim": round(float(np.mean(other_sims)), 4) if other_sims else None,
        }
        out["find_import_result"] = {
            "source_id": imp.get("source_id"),
            "observations_imported": imp.get("observations_imported"),
            "already_imported": imp.get("already_imported"),
        }
        out["query_matrix"] = {
            q: describe_query(q)
            for q in ("car", "person", "backpack", "handbag", "suitcase", "sedan", "keys", "lost wallet")
        }

        save_p = ROOT / "outputs" / "benchmarks" / "realworld" / "p5_find_acceptance_audit.json"
        save_p.parent.mkdir(parents=True, exist_ok=True)
        save_p.write_text(json.dumps(out, indent=2, default=str), encoding="utf-8")
        print("SAVED:", save_p)
        for k, v in out["runs"].items():
            gm = v["gt_metrics"]
            print(f"{k:28s} P={gm['precision']:.3f} R={gm['recall']:.3f} F1={gm['f1']:.3f} "
                  f"trk={gm['gt_track_coverage']} small={gm['small_counts']} occ={gm['occluded_counts']} "
                  f"dt={v['latency_s']}s vram={v['peak_vram_mb']}MB")
        print("REF_SIM:", out["reference_image_separation"])
        return out
    finally:
        try:
            _restore_isolated_paths(saved_env)
        except Exception:
            pass
        shutil.rmtree(tmp, ignore_errors=True)


if __name__ == "__main__":
    run_audit()
