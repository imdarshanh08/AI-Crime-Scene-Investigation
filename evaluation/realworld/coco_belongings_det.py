"""Real-world multi-class & belongings detection benchmark on COCO 2017 val (5,000 images; CC BY 4.0 annotations).

Evaluates TRACE-AI's 10 core FIND/CCTV classes (person, car, backpack, handbag, suitcase, cell phone, bicycle,
motorcycle, bus, truck), reporting P/R/F1 at conf=0.25 and 0.35, mAP@0.50, mAP@0.50:0.95, small-object (<32^2)
metrics, representative TP/FP/FN samples, load time, ms/img, peak VRAM, and process RAM.

Usage:
  python -m evaluation.realworld.coco_belongings_det --configs yolov8n.pt@640 yolo11s.pt@640 yolo11s.pt@1280 rtdetr-l.pt@640
"""
from __future__ import annotations

import argparse
import json
import os
import time
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
os.environ.setdefault("YOLO_CONFIG_DIR", str(ROOT / ".ultralytics"))
DATA = ROOT / "datasets" / "realworld" / "coco2017"
MODELS_DIR = ROOT / "datasets" / "realworld" / "models"
OUT = ROOT / "outputs" / "benchmarks" / "realworld" / "coco"

TARGET_CLASSES = [
    "person", "car", "backpack", "handbag", "suitcase",
    "cell phone", "bicycle", "motorcycle", "bus", "truck",
]
BELONGING_CLASSES = ("backpack", "handbag", "suitcase", "cell phone")
IOU_THRESHOLDS = [round(0.50 + 0.05 * i, 2) for i in range(10)]


def iou(a: Tuple[float, float, float, float], b: Tuple[float, float, float, float]) -> float:
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    u = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / u if u > 0 else 0.0


def size_bucket(area: float) -> str:
    return "small" if area < 32 * 32 else ("medium" if area < 96 * 96 else "large")


def load_coco_val():
    ann = json.loads((DATA / "annotations" / "instances_val2017.json").read_text(encoding="utf-8"))
    cat_map = {c["id"]: c["name"] for c in ann["categories"] if c["name"] in TARGET_CLASSES}
    images = {im["id"]: im for im in ann["images"]}
    gt_by_img: Dict[int, List[Tuple[str, Tuple[float, float, float, float], float]]] = defaultdict(list)
    crowd_by_img: Dict[int, List[Tuple[str, Tuple[float, float, float, float]]]] = defaultdict(list)
    for a in ann["annotations"]:
        cname = cat_map.get(a["category_id"])
        if not cname:
            continue
        x, y, w, h = [float(v) for v in a["bbox"]]
        box = (x, y, x + w, y + h)
        if a.get("iscrowd", 0):
            crowd_by_img[a["image_id"]].append((cname, box))
        else:
            gt_by_img[a["image_id"]].append((cname, box, float(a.get("area", w * h))))
    return sorted(images.values(), key=lambda x: x["id"]), gt_by_img, crowd_by_img


def _ap101(tp_flags: List[bool], n_gt: int) -> float | None:
    if n_gt == 0:
        return None
    if not tp_flags:
        return 0.0
    tp = np.cumsum(tp_flags)
    fp = np.cumsum([not x for x in tp_flags])
    prec = tp / np.maximum(tp + fp, 1)
    recl = tp / n_gt
    return float(sum(max(prec[recl >= t], default=0.0) for t in np.linspace(0, 1, 101)) / 101.0)


def evaluate(model_name: str, imgsz: int, images, gt_by_img, crowd_by_img, limit: int):
    import cv2
    import psutil
    import torch
    from ultralytics import RTDETR, YOLO

    proc = psutil.Process()
    t_load0 = time.perf_counter()
    weight_path = MODELS_DIR / model_name
    if not weight_path.is_file():
        weight_path = ROOT / model_name
    model = (RTDETR if model_name.startswith("rtdetr") else YOLO)(str(weight_path))
    names = model.names
    # Warm up one dummy image so model load vs inference timing stays separated
    dummy = np.zeros((imgsz, imgsz, 3), dtype=np.uint8)
    model.predict(dummy, imgsz=imgsz, conf=0.25, verbose=False)
    load_s = time.perf_counter() - t_load0

    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()

    # For each iou threshold and class: list of (conf, is_tp)
    records = {t: {c: [] for c in TARGET_CLASSES} for t in IOU_THRESHOLDS}
    n_gt = {c: 0 for c in TARGET_CLASSES}
    size_gt = {s: 0 for s in ("small", "medium", "large")}
    size_hit = {thr: {s: 0 for s in size_gt} for thr in (0.25, 0.35)}
    belong_size_gt = {s: 0 for s in size_gt}
    belong_size_hit = {s: 0 for s in size_gt}
    examples = {"tp": [], "fp": [], "fn": []}

    t_inf = 0.0
    n_img = 0
    val_dir = DATA / "val2017"
    for im in images[:limit]:
        img_id = im["id"]
        img = cv2.imread(str(val_dir / im["file_name"]))
        if img is None:
            continue
        t0 = time.perf_counter()
        res = model.predict(img, imgsz=imgsz, conf=0.05, verbose=False)[0]
        t_inf += time.perf_counter() - t0
        n_img += 1

        gts = gt_by_img.get(img_id, [])
        crowds = crowd_by_img.get(img_id, [])
        for c, _, area in gts:
            n_gt[c] += 1
            bkt = size_bucket(area)
            size_gt[bkt] += 1
            if c in BELONGING_CLASSES:
                belong_size_gt[bkt] += 1

        dets = []
        for b in res.boxes:
            cname = names[int(b.cls[0])]
            if cname in TARGET_CLASSES:
                x1, y1, x2, y2 = [float(v) for v in b.xyxy[0]]
                dets.append((cname, float(b.conf[0]), (x1, y1, x2, y2)))
        dets.sort(key=lambda d: -d[1])

        for thr_iou in IOU_THRESHOLDS:
            used = set()
            for cname, conf, box in dets:
                best_iou, bi = 0.0, -1
                for idx, (gc, gbox, _) in enumerate(gts):
                    if gc == cname and idx not in used:
                        v = iou(box, gbox)
                        if v > best_iou:
                            best_iou, bi = v, idx
                if best_iou >= thr_iou:
                    used.add(bi)
                    records[thr_iou][cname].append((conf, True))
                    if thr_iou == 0.50:
                        for cthr in (0.25, 0.35):
                            if conf >= cthr:
                                bkt = size_bucket(gts[bi][2])
                                size_hit[cthr][bkt] += 1
                                if cthr == 0.35 and cname in BELONGING_CLASSES:
                                    belong_size_hit[bkt] += 1
                        if conf >= 0.35 and cname in BELONGING_CLASSES and len(examples["tp"]) < 8:
                            examples["tp"].append({"image": im["file_name"], "class": cname, "conf": round(conf, 3), "iou": round(best_iou, 3)})
                else:
                    # Ignore prediction overlapping iscrowd GT of same class
                    if any(cc == cname and iou(box, cbox) >= thr_iou for cc, cbox in crowds):
                        continue
                    records[thr_iou][cname].append((conf, False))
                    if thr_iou == 0.50 and conf >= 0.35 and cname in BELONGING_CLASSES and len(examples["fp"]) < 8:
                        examples["fp"].append({"image": im["file_name"], "class": cname, "conf": round(conf, 3), "box": [round(v, 1) for v in box]})
            if thr_iou == 0.50:
                matched_at_35 = set()
                used35 = set()
                for cname, conf, box in dets:
                    if conf < 0.35:
                        continue
                    best_iou, bi = 0.0, -1
                    for idx, (gc, gbox, _) in enumerate(gts):
                        if gc == cname and idx not in used35:
                            v = iou(box, gbox)
                            if v > best_iou:
                                best_iou, bi = v, idx
                    if best_iou >= 0.50:
                        used35.add(bi)
                        matched_at_35.add(bi)
                for idx, (gc, gbox, area) in enumerate(gts):
                    if idx not in matched_at_35 and gc in BELONGING_CLASSES and len(examples["fn"]) < 8:
                        examples["fn"].append({"image": im["file_name"], "class": gc, "area": round(area, 1), "box": [round(v, 1) for v in gbox]})

    per_class = {}
    tot = {cthr: [0, 0] for cthr in (0.25, 0.35)}
    for c in TARGET_CLASSES:
        aps_by_iou = []
        for thr_iou in IOU_THRESHOLDS:
            rec = sorted(records[thr_iou][c], key=lambda r: -r[0])
            ap = _ap101([r[1] for r in rec], n_gt[c])
            if ap is not None:
                aps_by_iou.append(ap)
        rec50 = sorted(records[0.50][c], key=lambda r: -r[0])
        row = {
            "gt": n_gt[c],
            "AP50": _ap101([r[1] for r in rec50], n_gt[c]),
            "AP50_95": float(np.mean(aps_by_iou)) if aps_by_iou else None,
        }
        for cthr in (0.25, 0.35):
            tp = sum(1 for r in rec50 if r[0] >= cthr and r[1])
            fp = sum(1 for r in rec50 if r[0] >= cthr and not r[1])
            fn = n_gt[c] - tp
            p = tp / (tp + fp) if (tp + fp) else None
            r_ = tp / n_gt[c] if n_gt[c] else None
            row[f"P@{cthr}"] = p
            row[f"R@{cthr}"] = r_
            row[f"F1@{cthr}"] = (2 * p * r_ / (p + r_)) if p and r_ else (0.0 if p == 0 or r_ == 0 else None)
            row[f"TP@{cthr}"] = tp
            row[f"FP@{cthr}"] = fp
            row[f"FN@{cthr}"] = fn
            tot[cthr][0] += tp
            tot[cthr][1] += fp
        per_class[c] = row

    gts_sum = sum(n_gt.values())
    out = {
        "model": model_name,
        "imgsz": imgsz,
        "images": n_img,
        "mAP50": float(np.mean([v["AP50"] for v in per_class.values() if v["AP50"] is not None])),
        "mAP50_95": float(np.mean([v["AP50_95"] for v in per_class.values() if v["AP50_95"] is not None])),
        "belongings_mAP50": float(np.mean([per_class[c]["AP50"] for c in BELONGING_CLASSES if per_class[c]["AP50"] is not None])),
        "belongings_mAP50_95": float(np.mean([per_class[c]["AP50_95"] for c in BELONGING_CLASSES if per_class[c]["AP50_95"] is not None])),
        "per_class": per_class,
        "size_gt": size_gt,
        "belongings_size_gt": belong_size_gt,
        "belongings_recall_by_size@0.35": {s: (belong_size_hit[s] / belong_size_gt[s] if belong_size_gt[s] else None) for s in size_gt},
        "load_s": round(load_s, 3),
        "ms_per_image": round(1000.0 * t_inf / max(n_img, 1), 2),
        "peak_vram_mb": round(torch.cuda.max_memory_allocated() / 1e6, 1) if torch.cuda.is_available() else None,
        "rss_mb": round(proc.memory_info().rss / 1e6, 1),
        "device": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
        "examples": examples,
    }
    for cthr in (0.25, 0.35):
        tp, fp = tot[cthr]
        p = tp / (tp + fp) if (tp + fp) else 0.0
        r = tp / gts_sum if gts_sum else 0.0
        out[f"overall@{cthr}"] = {"P": p, "R": r, "F1": (2 * p * r / (p + r) if p + r else 0.0), "TP": tp, "FP": fp, "FN": gts_sum - tp}
    btp = sum(per_class[c]["TP@0.35"] for c in BELONGING_CLASSES)
    bfp = sum(per_class[c]["FP@0.35"] for c in BELONGING_CLASSES)
    bgt = sum(n_gt[c] for c in BELONGING_CLASSES)
    bp = btp / (btp + bfp) if (btp + bfp) else 0.0
    br = btp / bgt if bgt else 0.0
    out["belongings_overall@0.35"] = {"P": bp, "R": br, "F1": (2 * bp * br / (bp + br) if bp + br else 0.0), "TP": btp, "FP": bfp, "FN": bgt - btp}
    return out


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--configs", nargs="+", default=["yolov8n.pt@640", "yolo11s.pt@640", "yolo11s.pt@1280", "rtdetr-l.pt@640"])
    ap.add_argument("--limit", type=int, default=5000)
    args = ap.parse_args(argv)
    OUT.mkdir(parents=True, exist_ok=True)
    images, gt_by_img, crowd_by_img = load_coco_val()
    results = []
    for spec in args.configs:
        m, sz = spec.split("@", 1)
        r = evaluate(m, int(sz), images, gt_by_img, crowd_by_img, args.limit)
        results.append(r)
        o = r["overall@0.35"]
        b = r["belongings_overall@0.35"]
        print(
            f"{m:14s} @{sz:<4s} | mAP50={r['mAP50']:.3f} mAP50-95={r['mAP50_95']:.3f} "
            f"| All P={o['P']:.3f} R={o['R']:.3f} | Belong mAP50={r['belongings_mAP50']:.3f} "
            f"P={b['P']:.3f} R={b['R']:.3f} | {r['ms_per_image']:.1f}ms VRAM={r['peak_vram_mb']}MB",
            flush=True,
        )
    stamp = time.strftime("%Y%m%d_%H%M%S")
    out_file = OUT / f"coco_val2017_det_{stamp}.json"
    out_file.write_text(json.dumps(results, indent=1), encoding="utf-8")
    print("saved", out_file)


if __name__ == "__main__":
    main()
