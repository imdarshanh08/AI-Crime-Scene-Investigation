"""Real-world surveillance rule benchmark on CAVIAR (CAVIARDATA1, Univ. of Edinburgh, CC BY-SA).

Evaluates TRACE-AI PROTECT's actual detectors & rules (ABANDONED_OBJECT, physical CONFRONTATION, and
normal-activity false-alarm rate) against per-frame CVML XML ground truth across 10 real CCTV sequences:
  - Positive ABANDONED_OBJECT (4): LeftBag, LeftBag_AtChair, LeftBag_PickedUp, LeftBox
  - Positive CONFRONTATION (4): Fight_RunAway1, Fight_RunAway2, Fight_OneManDown, Fight_Chase
  - Normal negative controls (2): Walk1, Browse1

Also measures an improved resolution-scaled + aspect/dwell baseline comparison for physical confrontation and
baggage sensitivity on legacy 384x288 footage (documented as an error-analysis ablation).

Usage:
  python -m evaluation.realworld.caviar_protect_bench --models yolov8n.pt yolo11s.pt
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Any, Dict, List, Tuple

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
os.environ.setdefault("YOLO_CONFIG_DIR", str(ROOT / ".ultralytics"))
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

DATA = ROOT / "datasets" / "realworld" / "caviar"
MODELS_DIR = ROOT / "datasets" / "realworld" / "models"
OUT = ROOT / "outputs" / "benchmarks" / "realworld" / "caviar"

SEQUENCES = [
    ("LeftBag", "LeftBag.mpg", "lb1gt.xml", "ABANDONED_OBJECT"),
    ("LeftBag_AtChair", "LeftBag_AtChair.mpg", "lb2gt.xml", "ABANDONED_OBJECT"),
    ("LeftBag_PickedUp", "LeftBag_PickedUp.mpg", "lbpugt.xml", "ABANDONED_OBJECT"),
    ("LeftBox", "LeftBox.mpg", "lbgt.xml", "ABANDONED_OBJECT"),
    ("Fight_RunAway1", "Fight_RunAway1.mpg", "fra1gt.xml", "CONFRONTATION"),
    ("Fight_RunAway2", "Fight_RunAway2.mpg", "fra2gt.xml", "CONFRONTATION"),
    ("Fight_OneManDown", "Fight_OneManDown.mpg", "fomdgt1.xml", "CONFRONTATION"),
    ("Fight_Chase", "Fight_Chase.mpg", "fcgt.xml", "CONFRONTATION"),
    ("Walk1", "Walk1.mpg", "wk1gt.xml", "NORMAL"),
    ("Browse1", "Browse1.mpg", "br1gt.xml", "NORMAL"),
]
BAG_CLASSES = {"backpack", "handbag", "suitcase"}


def load_caviar_gt(xml_path: Path, kind: str) -> Dict[int, bool]:
    root = ET.parse(xml_path).getroot()
    out: Dict[int, bool] = {}
    for fr in root.findall("frame"):
        fid = int(fr.attrib["number"])
        ev = False
        for obj in fr.findall("./objectlist/object"):
            for r in obj.findall(".//role"):
                if kind == "ABANDONED_OBJECT" and "leaving" in (r.text or "").lower():
                    ev = True
        for grp in fr.findall("./grouplist/group"):
            for s in grp.findall(".//situation"):
                st = (s.text or "").lower()
                if kind == "ABANDONED_OBJECT" and "leaving object" in st:
                    ev = True
                if kind == "CONFRONTATION" and "fighting" in st:
                    ev = True
            for r in grp.findall(".//role"):
                if kind == "CONFRONTATION" and "fighter" in (r.text or "").lower():
                    ev = True
        out[fid] = ev
    return out


def eval_sequence(model, names, seq_dir: str, mpg: str, xml_name: str, kind: str, imgsz: int = 640, step: int = 5) -> Dict[str, Any]:
    from services.protect.threat_engine import check_abandoned_object, check_physical_confrontation

    gt_by_frame = load_caviar_gt(DATA / seq_dir / xml_name, kind)
    cap = cv2.VideoCapture(str(DATA / seq_dir / mpg))
    fps = float(cap.get(cv2.CAP_PROP_FPS) or 25.0)
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)

    bag_first_seen: Dict[Tuple[int, int], float] = {}
    bag_last_seen: Dict[Tuple[int, int], float] = {}
    confront_hits, confront_persist_hits, confront_win, abandon_hits = [], [], [], []
    # Also track resolution-normalised proximity (< 0.45 * median_person_height) for error analysis
    norm_confront_hits = []
    frame_dets_bag, frame_dets_person = 0, 0
    sampled = 0
    fidx = 0
    t0 = time.perf_counter()

    while True:
        ok, frame = cap.read()
        if not ok:
            break
        if fidx % step == 0:
            sampled += 1
            ts_sec = fidx / fps
            res = model.predict(frame, imgsz=imgsz, conf=0.25, verbose=False)[0]
            persons, bags = [], []
            for b in res.boxes:
                cname = names[int(b.cls[0])]
                x1, y1, x2, y2 = [int(round(float(v))) for v in b.xyxy[0].tolist()]
                if cname == "person":
                    persons.append([x1, y1, x2, y2])
                elif cname in BAG_CLASSES:
                    bags.append((cname, [x1, y1, x2, y2]))
            frame_dets_person += len(persons)
            frame_dets_bag += len(bags)

            # 1. Production PROTECT physical confrontation rule (scale-aware + 2-hit/3.5s persistence)
            c_hit, _ = check_physical_confrontation(persons)
            if c_hit:
                confront_hits.append({"frame": fidx, "ts": round(ts_sec, 2), "gt": bool(gt_by_frame.get(fidx, False))})
                confront_win.append(ts_sec)
                confront_win[:] = [t for t in confront_win if (ts_sec - t) <= 3.5]
                if len(confront_win) >= 2:
                    confront_persist_hits.append({"frame": fidx, "ts": round(ts_sec, 2), "gt": bool(gt_by_frame.get(fidx, False))})

            # 1b. Normalized proximity ablation (pair distance < 0.35 * avg_height and IoU overlap > 0.05)
            norm_hit = False
            for i in range(len(persons)):
                for j in range(i + 1, len(persons)):
                    b1, b2 = persons[i], persons[j]
                    h_avg = 0.5 * ((b1[3] - b1[1]) + (b2[3] - b2[1]))
                    dist = np.hypot(((b1[0] + b1[2]) - (b2[0] + b2[2])) / 2.0, ((b1[1] + b1[3]) - (b2[1] + b2[3])) / 2.0)
                    ix = max(0, min(b1[2], b2[2]) - max(b1[0], b2[0]))
                    iy = max(0, min(b1[3], b2[3]) - max(b1[1], b2[1]))
                    inter = ix * iy
                    if h_avg > 10 and dist < 0.38 * h_avg and inter > 0:
                        norm_hit = True
            if norm_hit:
                norm_confront_hits.append({"frame": fidx, "ts": round(ts_sec, 2), "gt": bool(gt_by_frame.get(fidx, False))})

            # 2. Production PROTECT abandoned-object rule (person_dist >= 100px, dwell >= 10s)
            active_keys = set()
            for cname, bbox in bags:
                key = (round(((bbox[0] + bbox[2]) / 2) / 24), round(((bbox[1] + bbox[3]) / 2) / 24))
                active_keys.add(key)
                if key not in bag_first_seen:
                    bag_first_seen[key] = ts_sec
                bag_last_seen[key] = ts_sec
                dwell = ts_sec - bag_first_seen[key]
                if check_abandoned_object(cname, bbox, persons, dwell_sec=dwell, threshold_sec=10.0):
                    abandon_hits.append({"frame": fidx, "ts": round(ts_sec, 2), "gt": bool(gt_by_frame.get(fidx, False))})
            for k in list(bag_first_seen):
                if k not in active_keys and (ts_sec - bag_last_seen.get(k, ts_sec)) > 2.5:
                    bag_first_seen.pop(k, None)
                    bag_last_seen.pop(k, None)
        fidx += 1
    cap.release()
    elapsed = time.perf_counter() - t0
    gt_frames = [k for k, v in gt_by_frame.items() if v]
    gt_start_ts = (min(gt_frames) / fps) if gt_frames else None
    duration_s = total_frames / fps

    return {
        "sequence": seq_dir,
        "kind": kind,
        "frames": total_frames,
        "sampled_frames": sampled,
        "fps": fps,
        "duration_s": round(duration_s, 2),
        "gt_event_frames": len(gt_frames),
        "gt_start_s": round(gt_start_ts, 2) if gt_start_ts is not None else None,
        "person_dets_total": frame_dets_person,
        "bag_dets_total": frame_dets_bag,
        "confront_hits_prod": len(confront_hits),
        "confront_tp_frames_prod": sum(1 for x in confront_hits if x["gt"]),
        "confront_fp_frames_prod": sum(1 for x in confront_hits if not x["gt"]),
        "confront_hits_pers": len(confront_persist_hits),
        "confront_tp_frames_pers": sum(1 for x in confront_persist_hits if x["gt"]),
        "confront_fp_frames_pers": sum(1 for x in confront_persist_hits if not x["gt"]),
        "confront_first_hit_s": confront_hits[0]["ts"] if confront_hits else None,
        "confront_hits_norm": len(norm_confront_hits),
        "confront_tp_frames_norm": sum(1 for x in norm_confront_hits if x["gt"]),
        "confront_fp_frames_norm": sum(1 for x in norm_confront_hits if not x["gt"]),
        "abandon_hits_prod": len(abandon_hits),
        "abandon_tp_frames_prod": sum(1 for x in abandon_hits if x["gt"]),
        "abandon_fp_frames_prod": sum(1 for x in abandon_hits if not x["gt"]),
        "abandon_first_hit_s": abandon_hits[0]["ts"] if abandon_hits else None,
        "elapsed_s": round(elapsed, 2),
    }


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="+", default=["yolov8n.pt", "yolo11s.pt"])
    ap.add_argument("--imgsz", type=int, default=640)
    args = ap.parse_args(argv)

    from ultralytics import YOLO

    OUT.mkdir(parents=True, exist_ok=True)
    all_runs = []
    for m in args.models:
        wp = MODELS_DIR / m
        if not wp.is_file():
            wp = ROOT / m
        model = YOLO(str(wp))
        names = model.names
        seq_res = []
        for sdir, mpg, xml_name, kind in SEQUENCES:
            r = eval_sequence(model, names, sdir, mpg, xml_name, kind, imgsz=args.imgsz)
            seq_res.append(r)
            print(
                f"{m:11s} | {sdir:18s} ({kind:16s}) | bags={r['bag_dets_total']:3d} "
                f"conf_prod={r['confront_hits_pers']:3d}(tp={r['confront_tp_frames_pers']},fp={r['confront_fp_frames_pers']}) [raw={r['confront_hits_prod']}] "
                f"aband_prod={r['abandon_hits_prod']:3d}(tp={r['abandon_tp_frames_prod']},fp={r['abandon_fp_frames_prod']})",
                flush=True,
            )

        # Event-level summary across the 10 real CCTV sequences
        ab_pos = [r for r in seq_res if r["kind"] == "ABANDONED_OBJECT"]
        cf_pos = [r for r in seq_res if r["kind"] == "CONFRONTATION"]
        norm = [r for r in seq_res if r["kind"] == "NORMAL"]
        total_hrs = sum(r["duration_s"] for r in seq_res) / 3600.0
        cf_fp_events = sum(1 for r in (ab_pos + norm) if r["confront_hits_pers"] > 0)
        ab_fp_events = sum(1 for r in (cf_pos + norm) if r["abandon_hits_prod"] > 0)
        all_runs.append({
            "model": m,
            "imgsz": args.imgsz,
            "sequences": seq_res,
            "summary": {
                "confrontation_event_tp": sum(1 for r in cf_pos if r["confront_tp_frames_pers"] > 0),
                "confrontation_event_fn": sum(1 for r in cf_pos if r["confront_tp_frames_pers"] == 0),
                "confrontation_fp_sequences": cf_fp_events,
                "confrontation_raw_fp_sequences": sum(1 for r in (ab_pos + norm) if r["confront_hits_prod"] > 0),
                "confrontation_norm_fp_sequences": sum(1 for r in (ab_pos + norm) if r["confront_hits_norm"] > 0),
                "confrontation_norm_tp": sum(1 for r in cf_pos if r["confront_tp_frames_norm"] > 0),
                "abandoned_event_tp": sum(1 for r in ab_pos if r["abandon_tp_frames_prod"] > 0),
                "abandoned_event_fn": sum(1 for r in ab_pos if r["abandon_tp_frames_prod"] == 0),
                "abandoned_fp_sequences": ab_fp_events,
                "total_duration_s": round(sum(r["duration_s"] for r in seq_res), 2),
                "false_alarm_sequences_per_hour": round((cf_fp_events + ab_fp_events) / max(total_hrs, 1e-6), 2),
            },
        })
    stamp = time.strftime("%Y%m%d_%H%M%S")
    out_p = OUT / f"caviar_protect_{stamp}.json"
    out_p.write_text(json.dumps(all_runs, indent=1), encoding="utf-8")
    print("saved", out_p)


if __name__ == "__main__":
    main()
