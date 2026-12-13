"""Real-world pedestrian tracking benchmark on MOT16 train (= MOT17 train sequences, MOTChallenge, CC BY-NC-SA 3.0).

Ground truth: class 1 (pedestrian) with conf flag 1. Predictions matching a distractor box (person on vehicle, static
person, distractor, reflection; classes 2, 7, 8, 12) at IoU >= 0.5 are removed before scoring, as in MOTChallenge.
Metrics come from evaluation.metrics.tracking_metrics (greedy IoU 0.5 matching; MOTA, IDF1, ID switches, P/R).

  python -m evaluation.realworld.mot_track --seqs MOT16-02 MOT16-09 --models yolov8n.pt --trackers bytetrack botsort
  python -m evaluation.realworld.mot_track --export-mp4 MOT16-09      # real footage for UI upload tests
"""
from __future__ import annotations

import argparse
import configparser
import json
import os
import time
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "datasets" / "realworld" / "mot16" / "train"
MODELS_DIR = ROOT / "datasets" / "realworld" / "models"
OUT = ROOT / "outputs" / "benchmarks" / "realworld" / "mot16"
DISTRACTORS = {2, 7, 8, 12}


def seq_info(seq: str):
    cp = configparser.ConfigParser()
    cp.read(DATA / seq / "seqinfo.ini")
    s = cp["Sequence"]
    return {"frames": int(s["seqLength"]), "fps": float(s["frameRate"]), "w": int(s["imWidth"]), "h": int(s["imHeight"])}


def load_gt(seq: str):
    gt, dis = defaultdict(list), defaultdict(list)
    for line in (DATA / seq / "gt" / "gt.txt").read_text().splitlines():
        f, i, x, y, w, h, conf, cls = line.split(",")[:8]
        f, i, cls = int(f), int(i), int(float(cls))
        box = [float(x), float(y), float(x) + float(w), float(y) + float(h)]
        if cls == 1 and int(float(conf)) == 1:
            gt[f].append((i, box))
        elif cls in DISTRACTORS:
            dis[f].append(box)
    return gt, dis


def _iou(a, b):
    ix = max(0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    u = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / u if u > 0 else 0.0


def run(seq, model_name, tracker, imgsz, conf):
    import cv2
    import torch
    from ultralytics import YOLO
    from evaluation.metrics import tracking_metrics

    cwd = os.getcwd()
    os.chdir(MODELS_DIR)
    model = YOLO(model_name)
    os.chdir(cwd)
    info = seq_info(seq)
    gt, dis = load_gt(seq)
    pred = defaultdict(list)
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()
    t0 = time.perf_counter()
    for f in range(1, info["frames"] + 1):
        img = cv2.imread(str(DATA / seq / "img1" / f"{f:06d}.jpg"))
        r = model.track(img, persist=True, tracker=f"{tracker}.yaml", classes=[0], conf=conf, imgsz=imgsz, verbose=False)[0]
        if r.boxes is None or r.boxes.id is None:
            continue
        for b, tid in zip(r.boxes.xyxy.tolist(), r.boxes.id.int().tolist()):
            if any(_iou(b, d) >= 0.5 for d in dis.get(f, [])):
                continue
            pred[f].append((tid, b))
    elapsed = time.perf_counter() - t0
    m = tracking_metrics(gt, pred)
    m.update({"seq": seq, "model": model_name, "tracker": tracker, "imgsz": imgsz, "conf": conf,
              "frames": info["frames"], "fps_processed": info["frames"] / elapsed,
              "pred_ids": len({i for v in pred.values() for i, _ in v}),
              "gt_ids": len({i for v in gt.values() for i, _ in v}),
              "peak_vram_mb": torch.cuda.max_memory_allocated() / 1e6 if torch.cuda.is_available() else None})
    return m


def export_mp4(seq: str) -> Path:
    """Encode a MOT image sequence as H.264 MP4 at its native frame rate (for UI upload tests)."""
    import av
    import cv2
    info = seq_info(seq)
    out = ROOT / "datasets" / "realworld" / "mot16" / "videos" / f"{seq}.mp4"
    out.parent.mkdir(parents=True, exist_ok=True)
    with av.open(str(out), "w") as c:
        s = c.add_stream("libx264" if "libx264" in av.codecs_available else "h264", rate=int(round(info["fps"])))
        s.width, s.height, s.pix_fmt = info["w"], info["h"], "yuv420p"
        s.options = {"crf": "20", "preset": "veryfast"}
        for f in range(1, info["frames"] + 1):
            img = cv2.cvtColor(cv2.imread(str(DATA / seq / "img1" / f"{f:06d}.jpg")), cv2.COLOR_BGR2RGB)
            for p in s.encode(av.VideoFrame.from_ndarray(img, format="rgb24")):
                c.mux(p)
        for p in s.encode():
            c.mux(p)
    return out


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--seqs", nargs="+", default=["MOT16-02", "MOT16-04", "MOT16-09"])
    ap.add_argument("--models", nargs="+", default=["yolov8n.pt"])
    ap.add_argument("--trackers", nargs="+", default=["bytetrack", "botsort", "ocsort"])
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--conf", type=float, default=0.25)
    ap.add_argument("--export-mp4", nargs="*")
    a = ap.parse_args(argv)
    if a.export_mp4 is not None:
        for s in a.export_mp4:
            print("exported", export_mp4(s))
        return
    OUT.mkdir(parents=True, exist_ok=True)
    rows = []
    for m in a.models:
        for t in a.trackers:
            for s in a.seqs:
                r = run(s, m, t, a.imgsz, a.conf)
                rows.append(r)
                print(f"{s} {m:12s} {t:10s} imgsz={a.imgsz} MOTA={r['mota']:.3f} IDF1={r['idf1']:.3f} "
                      f"IDsw={r['id_switches']} P={r['precision']:.3f} R={r['recall']:.3f} "
                      f"{r['fps_processed']:.1f} fps", flush=True)
    stamp = time.strftime("%Y%m%d_%H%M%S")
    (OUT / f"mot16_{stamp}.json").write_text(json.dumps(rows, indent=1), encoding="utf-8")
    print("saved", OUT / f"mot16_{stamp}.json")


if __name__ == "__main__":
    main()
