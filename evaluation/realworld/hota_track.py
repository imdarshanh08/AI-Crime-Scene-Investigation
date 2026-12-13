"""Real-world MOT tracking benchmark with HOTA, DetA, AssA, IDF1, MOTA, ID switches & Track Fragmentation.

Evaluates ByteTrack vs BoT-SORT across YOLOv8n@640 and YOLO11s@1280 on MOT16 and crowded MOT20 sequences
(CC BY-NC-SA 3.0 MOTChallenge). Never alters datasets or production databases.

Usage:
  python -m evaluation.realworld.hota_track --dataset mot16 --seqs MOT16-02 MOT16-04 MOT16-09 --configs yolov8n.pt@640@bytetrack yolo11s.pt@1280@bytetrack yolo11s.pt@1280@botsort
  python -m evaluation.realworld.hota_track --dataset mot20 --seqs MOT20-01 MOT20-02 --configs yolov8n.pt@640@bytetrack yolo11s.pt@1280@bytetrack
"""
from __future__ import annotations

import argparse
import configparser
import json
import os
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
os.environ.setdefault("YOLO_CONFIG_DIR", str(ROOT / ".ultralytics"))
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

MODELS_DIR = ROOT / "datasets" / "realworld" / "models"
OUT = ROOT / "outputs" / "benchmarks" / "realworld" / "tracking"
DISTRACTORS = {2, 7, 8, 12}


def _iou(a, b) -> float:
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    u = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / u if u > 0 else 0.0


def load_mot_seq(data_root: Path, seq: str):
    cp = configparser.ConfigParser()
    cp.read(data_root / seq / "seqinfo.ini")
    s = cp["Sequence"]
    info = {"frames": int(s["seqLength"]), "fps": float(s["frameRate"]), "w": int(s["imWidth"]), "h": int(s["imHeight"])}
    gt, dis = defaultdict(list), defaultdict(list)
    for line in (data_root / seq / "gt" / "gt.txt").read_text(encoding="utf-8").splitlines():
        f, i, x, y, w, h, conf, cls = line.split(",")[:8]
        f, i, cls = int(f), int(i), int(float(cls))
        box = [float(x), float(y), float(x) + float(w), float(y) + float(h)]
        if cls == 1 and int(float(conf)) == 1:
            gt[f].append((i, box))
        elif cls in DISTRACTORS:
            dis[f].append(box)
    return info, gt, dis


def compute_hota_and_frag(gt: Dict[int, List], pred: Dict[int, List]) -> Dict[str, float]:
    """Compute HOTA (mean over alpha in 0.05..0.95 step 0.05) + Fragmentations (Frag).

    Uses per-frame greedy descending IoU matching for clean exactness without scipy dependency.
    """
    alphas = [round(0.05 * k, 2) for k in range(1, 20)]
    hota_vals, deta_vals, assa_vals = [], [], []
    frag_count = 0

    # Precompute all frame IoUs once
    frames = sorted(set(gt) | set(pred))
    frame_cands = {}
    gt_tot_counts = defaultdict(int)
    pr_tot_counts = defaultdict(int)
    for f in frames:
        g = gt.get(f, [])
        p = pred.get(f, [])
        for gid, _ in g:
            gt_tot_counts[gid] += 1
        for pid, _ in p:
            pr_tot_counts[pid] += 1
        cands = sorted(((_iou(gb, pb), gi, pi) for gi, (_, gb) in enumerate(g) for pi, (_, pb) in enumerate(p)), reverse=True)
        frame_cands[f] = (g, p, cands)

    # Fragmentation at IoU >= 0.5: number of times a GT track switches from untracked to tracked after a gap
    seen_started = set()
    currently_tracked = set()
    for f in frames:
        g, p, cands = frame_cands[f]
        used_g, used_p = set(), set()
        matched_gids = set()
        for v, gi, pi in cands:
            if v < 0.5 or gi in used_g or pi in used_p:
                continue
            used_g.add(gi)
            used_p.add(pi)
            matched_gids.add(g[gi][0])
        for gid in matched_gids:
            if gid in seen_started and gid not in currently_tracked:
                frag_count += 1
            seen_started.add(gid)
        currently_tracked = matched_gids

    for a in alphas:
        tp = fp = fn = 0
        tpa = defaultdict(int)
        for f in frames:
            g, p, cands = frame_cands[f]
            used_g, used_p = set(), set()
            for v, gi, pi in cands:
                if v < a or gi in used_g or pi in used_p:
                    continue
                used_g.add(gi)
                used_p.add(pi)
                tpa[(g[gi][0], p[pi][0])] += 1
                tp += 1
            fn += len(g) - len(used_g)
            fp += len(p) - len(used_p)
        deta = tp / (tp + fn + fp) if (tp + fn + fp) else 0.0
        ass_sum = 0.0
        for (gid, pid), c in tpa.items():
            fna = gt_tot_counts[gid] - c
            fpa = pr_tot_counts[pid] - c
            ass_sum += c * (c / (c + fna + fpa))
        assa = ass_sum / tp if tp else 0.0
        hota_vals.append(float(np.sqrt(deta * assa)))
        deta_vals.append(deta)
        assa_vals.append(assa)

    return {
        "hota": round(float(np.mean(hota_vals)), 4),
        "deta": round(float(np.mean(deta_vals)), 4),
        "assa": round(float(np.mean(assa_vals)), 4),
        "frag": frag_count,
    }


def run_seq(data_root: Path, seq: str, model_name: str, imgsz: int, tracker: str, conf: float = 0.35, max_frames: int = 0):
    import cv2
    import torch
    from ultralytics import YOLO
    from evaluation.metrics import tracking_metrics

    info, gt, dis = load_mot_seq(data_root, seq)
    wp = MODELS_DIR / model_name
    if not wp.is_file():
        wp = ROOT / model_name
    model = YOLO(str(wp))
    tracker_yaml = f"{tracker}.yaml"
    img_dir = data_root / seq / "img1"
    pred = {}
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()
    limit = info["frames"] if max_frames <= 0 else min(info["frames"], max_frames)
    if limit < info["frames"]:
        gt = {f: v for f, v in gt.items() if f <= limit}
    t0 = time.perf_counter()
    for f in range(1, limit + 1):
        frame = cv2.imread(str(img_dir / f"{f:06d}.jpg"))
        if frame is None:
            continue
        res = model.track(frame, imgsz=imgsz, conf=conf, classes=[0], tracker=tracker_yaml, persist=True, verbose=False)[0]
        boxes = []
        if res.boxes.id is not None:
            dboxes = dis.get(f, [])
            for b, tid in zip(res.boxes.xyxy.cpu().numpy(), res.boxes.id.int().cpu().tolist()):
                cand = [float(v) for v in b]
                if any(_iou(cand, db) >= 0.5 for db in dboxes):
                    continue
                boxes.append((tid, cand))
        pred[f] = boxes
    elapsed = time.perf_counter() - t0
    m = tracking_metrics(gt, pred)
    hf = compute_hota_and_frag(gt, pred)
    m.update(hf)
    m.update({
        "dataset": data_root.parent.name,
        "sequence": seq,
        "model": model_name,
        "imgsz": imgsz,
        "tracker": tracker,
        "frames": limit,
        "fps_proc": round(limit / max(elapsed, 1e-6), 2),
        "elapsed_s": round(elapsed, 2),
        "peak_vram_mb": round(torch.cuda.max_memory_allocated() / 1e6, 1) if torch.cuda.is_available() else None,
    })
    return m


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", choices=("mot16", "mot20"), default="mot16")
    ap.add_argument("--seqs", nargs="+", required=True)
    ap.add_argument("--configs", nargs="+", default=["yolov8n.pt@640@bytetrack", "yolo11s.pt@1280@bytetrack", "yolo11s.pt@1280@botsort"])
    ap.add_argument("--max-frames", type=int, default=0)
    a = ap.parse_args(argv)
    OUT.mkdir(parents=True, exist_ok=True)
    data_root = ROOT / "datasets" / "realworld" / a.dataset / ("train" if a.dataset == "mot16" else "MOT20/train")
    results = []
    for seq in a.seqs:
        for spec in a.configs:
            m_name, sz, trk = spec.split("@")
            r = run_seq(data_root, seq, m_name, int(sz), trk, max_frames=a.max_frames)
            results.append(r)
            print(
                f"{seq:8s} | {m_name:10s}@{sz} {trk:9s} | HOTA={r['hota']:.3f} IDF1={r['idf1']:.3f} "
                f"MOTA={r['mota']:.3f} IDsw={r['id_switches']:4d} Frag={r['frag']:4d} ({r['fps_proc']} fps, VRAM={r['peak_vram_mb']}MB)",
                flush=True,
            )
    stamp = time.strftime("%Y%m%d_%H%M%S")
    out_p = OUT / f"hota_{a.dataset}_{stamp}.json"
    out_p.write_text(json.dumps(results, indent=1), encoding="utf-8")
    print("saved", out_p)


if __name__ == "__main__":
    main()
