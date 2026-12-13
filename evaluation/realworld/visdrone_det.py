"""Real-world detection benchmark on VisDrone2019-DET-val (548 real images; small, crowded, occluded objects).

Dataset: VisDrone2019-DET-val (AISKYEYE, Tianjin University; academic research use) fetched from the Ultralytics asset
mirror into datasets/realworld/visdrone/. COCO-pretrained detectors are scored only on classes that map to COCO:
pedestrian+people -> person, bicycle, car+van -> car, truck, bus, motor -> motorcycle (tricycles and 'others' are not
COCO classes and are excluded). VisDrone 'ignored region' boxes (category 0) neutralise predictions whose centre falls
inside them. Matching: per class, greedy by confidence, IoU >= 0.5.

  python -m evaluation.realworld.visdrone_det --models yolov8n.pt yolov8s.pt --imgsz 640 1280 [--tile] [--limit N]
"""
from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "datasets" / "realworld" / "visdrone" / "VisDrone2019-DET-val"
MODELS_DIR = ROOT / "datasets" / "realworld" / "models"
OUT = ROOT / "outputs" / "benchmarks" / "realworld" / "visdrone"
VIS2COCO = {1: "person", 2: "person", 3: "bicycle", 4: "car", 5: "car", 6: "truck", 9: "bus", 10: "motorcycle"}
CLASSES = ["person", "bicycle", "car", "motorcycle", "bus", "truck"]


def load_gt(ann: Path):
    boxes, ignore = [], []
    for line in ann.read_text().strip().splitlines():
        v = [int(x) for x in line.split(",")[:8]]
        x, y, w, h, score, cat = v[0], v[1], v[2], v[3], v[4], v[5]
        if cat == 0 or score == 0:
            ignore.append((x, y, x + w, y + h))
        elif cat in VIS2COCO:
            boxes.append((VIS2COCO[cat], (x, y, x + w, y + h), w * h))
    return boxes, ignore


def iou(a, b):
    ix = max(0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    u = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / u if u > 0 else 0.0


def size_bucket(area):
    return "small" if area < 32 * 32 else ("medium" if area < 96 * 96 else "large")


def nms(dets, thr=0.6):
    """Class-wise NMS for merged tile predictions: dets = [(cls, conf, box)]."""
    out = []
    for c in set(d[0] for d in dets):
        cd = sorted([d for d in dets if d[0] == c], key=lambda d: -d[1])
        keep = []
        for d in cd:
            if all(iou(d[2], k[2]) < thr for k in keep):
                keep.append(d)
        out += keep
    return out


def predict(model, img, imgsz, tile, names):
    def run(im, ox=0, oy=0):
        r = model.predict(im, imgsz=imgsz, conf=0.05, verbose=False)[0]
        res = []
        for b in r.boxes:
            n = names[int(b.cls[0])]
            if n in CLASSES:
                x1, y1, x2, y2 = [float(v) for v in b.xyxy[0]]
                res.append((n, float(b.conf[0]), (x1 + ox, y1 + oy, x2 + ox, y2 + oy)))
        return res
    dets = run(img)
    if tile:
        h, w = img.shape[:2]
        th, tw = h // 2 + 64, w // 2 + 64
        for oy in (0, h - th):
            for ox in (0, w - tw):
                dets += run(img[oy:oy + th, ox:ox + tw], ox, oy)
        dets = nms(dets)
    return dets


def evaluate(model_name, imgsz, tile, images, limit):
    import cv2
    import torch
    from ultralytics import YOLO, RTDETR

    os.chdir(MODELS_DIR)                                    # weights are downloaded here, never into the project root
    model = (RTDETR if model_name.startswith("rtdetr") else YOLO)(model_name)
    names = model.names
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()
    records = {c: [] for c in CLASSES}        # (conf, is_tp)
    n_gt = {c: 0 for c in CLASSES}
    size_gt = {s: 0 for s in ("small", "medium", "large")}
    size_hit = {thr: {s: 0 for s in size_gt} for thr in (0.25, 0.35)}
    t_total, n_img = 0.0, 0
    for img_path in images[:limit]:
        gt, ignore = load_gt(DATA / "annotations" / (img_path.stem + ".txt"))
        img = cv2.imread(str(img_path))
        t0 = time.perf_counter()
        dets = predict(model, img, imgsz, tile, names)
        t_total += time.perf_counter() - t0
        n_img += 1
        for c in CLASSES:
            n_gt[c] += sum(1 for g in gt if g[0] == c)
        for g in gt:
            size_gt[size_bucket(g[2])] += 1
        used = set()
        for cls, conf, box in sorted(dets, key=lambda d: -d[1]):
            best, bi = 0.0, -1
            for i, (gc, gbox, _) in enumerate(gt):
                if gc == cls and i not in used:
                    v = iou(box, gbox)
                    if v > best:
                        best, bi = v, i
            if best >= 0.5:
                used.add(bi)
                records[cls].append((conf, True))
                for thr in (0.25, 0.35):
                    if conf >= thr:
                        size_hit[thr][size_bucket(gt[bi][2])] += 1
            else:
                cx, cy = (box[0] + box[2]) / 2, (box[1] + box[3]) / 2
                if any(r[0] <= cx <= r[2] and r[1] <= cy <= r[3] for r in ignore):
                    continue
                records[cls].append((conf, False))
    per_class, out = {}, {"model": model_name, "imgsz": imgsz, "tile": tile, "images": n_img}
    tot = {thr: [0, 0] for thr in (0.25, 0.35)}
    for c in CLASSES:
        rec = sorted(records[c], key=lambda r: -r[0])
        tp = np.cumsum([r[1] for r in rec]) if rec else np.array([])
        fp = np.cumsum([not r[1] for r in rec]) if rec else np.array([])
        ap = None
        if n_gt[c] and len(rec):
            prec = tp / np.maximum(tp + fp, 1)
            recl = tp / n_gt[c]
            ap = float(sum(max(prec[recl >= t], default=0) for t in np.linspace(0, 1, 101)) / 101)
        row = {"gt": n_gt[c], "AP50": ap}
        for thr in (0.25, 0.35):
            t = sum(1 for r in rec if r[0] >= thr and r[1])
            f = sum(1 for r in rec if r[0] >= thr and not r[1])
            p = t / (t + f) if t + f else None
            r_ = t / n_gt[c] if n_gt[c] else None
            row[f"P@{thr}"], row[f"R@{thr}"], row[f"FP@{thr}"] = p, r_, f
            row[f"F1@{thr}"] = (2 * p * r_ / (p + r_)) if p and r_ else None
            tot[thr][0] += t
            tot[thr][1] += f
        per_class[c] = row
    out["per_class"] = per_class
    gts = sum(n_gt.values())
    for thr in (0.25, 0.35):
        t, f = tot[thr]
        p, r = (t / (t + f) if t + f else 0), t / gts
        out[f"overall@{thr}"] = {"P": p, "R": r, "F1": 2 * p * r / (p + r) if p + r else 0, "TP": t, "FP": f, "FN": gts - t}
        out[f"recall_by_size@{thr}"] = {s: (size_hit[thr][s] / size_gt[s] if size_gt[s] else None) for s in size_gt}
    aps = [v["AP50"] for v in per_class.values() if v["AP50"] is not None]
    out["mAP50"] = float(np.mean(aps)) if aps else None
    out["size_gt"] = size_gt
    out["ms_per_image"] = 1000 * t_total / max(n_img, 1)
    out["peak_vram_mb"] = (torch.cuda.max_memory_allocated() / 1e6) if torch.cuda.is_available() else None
    out["device"] = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu"
    return out


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="+", default=["yolov8n.pt"])
    ap.add_argument("--imgsz", nargs="+", type=int, default=[640])
    ap.add_argument("--tile", action="store_true", help="also evaluate 2x2 tiling + full image")
    ap.add_argument("--limit", type=int, default=10_000)
    a = ap.parse_args(argv)
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    OUT.mkdir(parents=True, exist_ok=True)
    src = ROOT / "yolov8n.pt"
    if src.is_file() and not (MODELS_DIR / "yolov8n.pt").is_file():
        import shutil
        shutil.copy2(src, MODELS_DIR / "yolov8n.pt")          # the project's own baseline weights
    images = sorted((DATA / "images").glob("*.jpg"))
    results = []
    for m in a.models:
        for sz in a.imgsz:
            for tile in ([False, True] if a.tile else [False]):
                r = evaluate(m, sz, tile, images, a.limit)
                results.append(r)
                o = r["overall@0.35"]
                print(f"{m:14s} imgsz={sz:<5d} tile={tile!s:5s} mAP50={r['mAP50']:.3f} P@.35={o['P']:.3f} "
                      f"R@.35={o['R']:.3f} small-R@.35={r['recall_by_size@0.35']['small']:.3f} "
                      f"{r['ms_per_image']:.0f} ms/img VRAM {r['peak_vram_mb']:.0f} MB", flush=True)
    stamp = time.strftime("%Y%m%d_%H%M%S")
    (OUT / f"visdrone_det_{stamp}.json").write_text(json.dumps(results, indent=1), encoding="utf-8")
    print("saved", OUT / f"visdrone_det_{stamp}.json")


if __name__ == "__main__":
    main()
