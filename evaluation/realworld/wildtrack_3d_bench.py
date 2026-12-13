"""Real-world Wildtrack (ETH Zurich CVLab, CC BY-NC-SA 4.0) Multi-Camera Calibrated 3D Ground-Plane Benchmark.

Uses real synchronized frames from C1 (CVLab1, view 0), C2 (CVLab2, view 1), and C4 (CVLab4, view 3),
official OpenCV camera calibration XMLs (`intr_*.xml`, `extr_*.xml`), and official 3D world position GT
(`annotations_positions/*.json`) to benchmark:
  1. TRACE-AI `services.reconstruction.calibration.compute_homography()` reprojection accuracy.
  2. Single-camera vs 3-camera fused foot-point 3D ground-plane localisation (`yolov8n@640` vs `yolo11s@1280`):
     MODP-style world MAE (m), RMSE (m), Precision/Recall/F1 within 0.5m and 1.0m, and uncertainty coverage.

Never alters datasets or production databases.

Usage:
  python -m evaluation.realworld.wildtrack_3d_bench
"""
from __future__ import annotations

import json
import os
import sys
import time
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Dict, List, Tuple

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
os.environ.setdefault("YOLO_CONFIG_DIR", str(ROOT / ".ultralytics"))
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

WT = ROOT / "datasets" / "realworld" / "wildtrack" / "extracted"
MODELS = ROOT / "datasets" / "realworld" / "models"
OUT = ROOT / "outputs" / "benchmarks" / "realworld" / "wildtrack_3d"

# Wildtrack view mapping: image folder -> (viewNum, calibration suffix)
CAMS = {
    "C1": (0, "CVLab1"),
    "C2": (1, "CVLab2"),
    "C4": (3, "CVLab4"),
}


def pos_id_to_meters(pid: int) -> Tuple[float, float]:
    # Wildtrack grid: 480 x 1440 at 0.025m spacing, origin (-3.0m, -9.0m)
    gx_m = -3.0 + 0.025 * (pid % 480)
    gy_m = -9.0 + 0.025 * (pid // 480)
    return gx_m, gy_m


def load_cam_homography(cam_name: str, cal_suffix: str, compute_homography):
    intr = ET.parse(WT / "calibrations" / "intrinsic_zero" / f"intr_{cal_suffix}.xml")
    extr = ET.parse(WT / "calibrations" / "extrinsic" / f"extr_{cal_suffix}.xml")
    K = np.array([float(x) for x in intr.find("camera_matrix/data").text.split()], dtype=np.float64).reshape(3, 3)
    rv = np.array([float(x) for x in extr.find("rvec").text.split()], dtype=np.float64)
    tv = np.array([float(x) for x in extr.find("tvec").text.split()], dtype=np.float64)

    # Sample 9 floor calibration points inside visible central plaza region (converted to cm for cv2.projectPoints)
    floor_pts_m = [
        [0.0, 0.0], [3.0, 0.0], [6.0, 0.0],
        [0.0, 6.0], [3.0, 6.0], [6.0, 6.0],
        [0.0, 12.0], [3.0, 12.0], [6.0, 12.0],
    ]
    pts_3d_cm = np.array([[[x * 100.0, y * 100.0, 0.0]] for x, y in floor_pts_m], dtype=np.float64)
    img_proj, _ = cv2.projectPoints(pts_3d_cm, rv, tv, K, np.zeros(5))
    img_pts = [[float(p[0][0]), float(p[0][1])] for p in img_proj]
    hom = compute_homography(img_pts, floor_pts_m)
    return hom["H"], hom["rms_m"]


def match_3d(gt_pts: List[Tuple[float, float]], pred_pts: List[Tuple[float, float]], radius_m: float):
    if not gt_pts or not pred_pts:
        return [], len(pred_pts), len(gt_pts)
    cands = sorted(
        ((float(np.hypot(gx - px, gy - py)), gi, pi)
         for gi, (gx, gy) in enumerate(gt_pts)
         for pi, (px, py) in enumerate(pred_pts)),
        key=lambda x: x[0],
    )
    used_g, used_p, errs = set(), set(), []
    for d, gi, pi in cands:
        if d > radius_m:
            break
        if gi in used_g or pi in used_p:
            continue
        used_g.add(gi)
        used_p.add(pi)
        errs.append(d)
    fp = len(pred_pts) - len(used_p)
    fn = len(gt_pts) - len(used_g)
    return errs, fp, fn


def fuse_multicam(pts_with_unc: List[Tuple[float, float, float]], cluster_r: float = 0.75) -> List[Tuple[float, float]]:
    # Greedy weighted cluster fusion across cameras (inverse-uncertainty squared weights)
    used = [False] * len(pts_with_unc)
    fused = []
    for i, (xi, yi, ui) in enumerate(pts_with_unc):
        if used[i]:
            continue
        group = [(xi, yi, ui)]
        used[i] = True
        for j in range(i + 1, len(pts_with_unc)):
            if used[j]:
                continue
            xj, yj, uj = pts_with_unc[j]
            if np.hypot(xi - xj, yi - yj) <= cluster_r:
                used[j] = True
                group.append((xj, yj, uj))
        ws = [1.0 / max(u * u, 0.01) for _, _, u in group]
        wsum = sum(ws)
        fx = sum(w * x for (x, _, _), w in zip(group, ws)) / wsum
        fy = sum(w * y for (_, y, _), w in zip(group, ws)) / wsum
        fused.append((fx, fy))
    return fused


def eval_model(model_name: str, imgsz: int, frames: List[Path]) -> Dict:
    import torch
    from ultralytics import YOLO
    from services.reconstruction.calibration import compute_homography, project, uncertainty_m

    wp = MODELS / model_name
    if not wp.is_file():
        wp = ROOT / model_name
    model = YOLO(str(wp))

    cam_H = {}
    for cname, (_, suffix) in CAMS.items():
        H, rms = load_cam_homography(cname, suffix, compute_homography)
        cam_H[cname] = {"H": H, "rms": rms}

    per_cam = {c: {"errs_1m": [], "tp_05": 0, "tp_10": 0, "fp_10": 0, "fn_10": 0, "fp_05": 0, "fn_05": 0, "in_unc": 0, "total_match": 0} for c in CAMS}
    fused_stats = {"errs_1m": [], "tp_05": 0, "fp_05": 0, "fn_05": 0, "tp_10": 0, "fp_10": 0, "fn_10": 0}

    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()
    t0 = time.perf_counter()

    for ann_p in frames:
        fid = ann_p.name.replace(".json", "")
        ann = json.loads(ann_p.read_text(encoding="utf-8"))
        # GT pedestrian 3D ground points in plaza ROI visible across C1/C2/C4
        gt_all = [pos_id_to_meters(int(o["positionID"])) for o in ann]

        all_pts_unc = []
        for cname, (vnum, _) in CAMS.items():
            img_p = WT / "Image_subsets" / cname / f"{fid}.png"
            if not img_p.is_file():
                continue
            im = cv2.imread(str(img_p))
            if im is None:
                continue
            res = model.predict(im, imgsz=imgsz, conf=0.35, classes=[0], verbose=False)[0]
            H = cam_H[cname]["H"]
            rms = cam_H[cname]["rms"]
            cam_preds = []
            cam_uncs = []
            for b in res.boxes.xyxy.cpu().numpy():
                cx = 0.5 * (float(b[0]) + float(b[2]))
                y2 = float(b[3])
                wx, wy = project(H, cx, y2)
                # Keep projections inside plaza bounds (-4..10m x -10..28m)
                if -5.0 <= wx <= 12.0 and -12.0 <= wy <= 30.0:
                    unc = uncertainty_m(H, cx, y2, rms)
                    cam_preds.append((wx, wy))
                    cam_uncs.append(unc)
                    all_pts_unc.append((wx, wy, unc))

            # Filter GT to objects visible in this camera view for single-camera scoring
            gt_cam = [
                pos_id_to_meters(int(o["positionID"]))
                for o in ann
                if any(v["viewNum"] == vnum and v["xmin"] >= 0 for v in o["views"])
            ]
            e1, fp1, fn1 = match_3d(gt_cam, cam_preds, 1.0)
            e05, fp05, fn05 = match_3d(gt_cam, cam_preds, 0.5)
            st = per_cam[cname]
            st["errs_1m"].extend(e1)
            st["tp_10"] += len(e1); st["fp_10"] += fp1; st["fn_10"] += fn1
            st["tp_05"] += len(e05); st["fp_05"] += fp05; st["fn_05"] += fn05
            # Check uncertainty calibration coverage at 1.0m match
            cands = sorted(
                ((float(np.hypot(gx - px, gy - py)), gi, pi)
                 for gi, (gx, gy) in enumerate(gt_cam)
                 for pi, (px, py) in enumerate(cam_preds)),
                key=lambda x: x[0],
            )
            ug, up = set(), set()
            for d, gi, pi in cands:
                if d > 1.0:
                    break
                if gi in ug or pi in up:
                    continue
                ug.add(gi); up.add(pi)
                st["total_match"] += 1
                if d <= cam_uncs[pi]:
                    st["in_unc"] += 1

        fused_pts = fuse_multicam(all_pts_unc, cluster_r=0.75)
        e1, fp1, fn1 = match_3d(gt_all, fused_pts, 1.0)
        e05, fp05, fn05 = match_3d(gt_all, fused_pts, 0.5)
        fused_stats["errs_1m"].extend(e1)
        fused_stats["tp_10"] += len(e1); fused_stats["fp_10"] += fp1; fused_stats["fn_10"] += fn1
        fused_stats["tp_05"] += len(e05); fused_stats["fp_05"] += fp05; fused_stats["fn_05"] += fn05

    elapsed = time.perf_counter() - t0

    def summarize(s, extra=None):
        tp1, fp1, fn1 = s["tp_10"], s["fp_10"], s["fn_10"]
        tp05, fp05, fn05 = s["tp_05"], s["fp_05"], s["fn_05"]
        p1 = tp1 / max(tp1 + fp1, 1); r1 = tp1 / max(tp1 + fn1, 1)
        f1_1 = 2 * p1 * r1 / max(p1 + r1, 1e-9)
        p05 = tp05 / max(tp05 + fp05, 1); r05 = tp05 / max(tp05 + fn05, 1)
        f1_05 = 2 * p05 * r05 / max(p05 + r05, 1e-9)
        errs = s["errs_1m"]
        out = {
            "P@1.0m": round(p1, 4), "R@1.0m": round(r1, 4), "F1@1.0m": round(f1_1, 4),
            "P@0.5m": round(p05, 4), "R@0.5m": round(r05, 4), "F1@0.5m": round(f1_05, 4),
            "MAE_m": round(float(np.mean(errs)), 4) if errs else None,
            "RMSE_m": round(float(np.sqrt(np.mean(np.square(errs)))), 4) if errs else None,
            "TP@1m": tp1, "FP@1m": fp1, "FN@1m": fn1,
        }
        if extra:
            out.update(extra)
        return out

    return {
        "model": model_name,
        "imgsz": imgsz,
        "frames": len(frames),
        "elapsed_s": round(elapsed, 2),
        "peak_vram_mb": round(torch.cuda.max_memory_allocated() / 1e6, 1) if torch.cuda.is_available() else None,
        "homography_rms_m": {c: round(cam_H[c]["rms"], 5) for c in CAMS},
        "per_camera": {
            c: summarize(per_cam[c], {"uncertainty_covered_pct": round(100.0 * per_cam[c]["in_unc"] / max(per_cam[c]["total_match"], 1), 1)})
            for c in CAMS
        },
        "multicam_fused_C1_C2_C4": summarize(fused_stats),
    }


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    frames = sorted((WT / "annotations_positions").glob("*.json"))[:30]
    assert frames, f"No Wildtrack annotations found in {WT / 'annotations_positions'}"
    runs = []
    for m, sz in [("yolov8n.pt", 640), ("yolo11s.pt", 1280)]:
        r = eval_model(m, sz, frames)
        runs.append(r)
        fu = r["multicam_fused_C1_C2_C4"]
        print(
            f"WILDTRACK 3D | {m:10s}@{sz:4d} | C1+C2+C4 Fused: F1@1.0m={fu['F1@1.0m']:.3f} "
            f"(P={fu['P@1.0m']:.3f}, R={fu['R@1.0m']:.3f}) MAE={fu['MAE_m']:.3f}m RMSE={fu['RMSE_m']:.3f}m "
            f"| F1@0.5m={fu['F1@0.5m']:.3f} ({r['elapsed_s']}s)",
            flush=True,
        )
    stamp = time.strftime("%Y%m%d_%H%M%S")
    p = OUT / f"wildtrack_3d_{stamp}.json"
    p.write_text(json.dumps(runs, indent=1), encoding="utf-8")
    print("saved", p)


if __name__ == "__main__":
    main()
