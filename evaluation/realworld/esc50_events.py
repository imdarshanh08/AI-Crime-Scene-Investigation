"""Acoustic-event benchmark on all 2 000 ESC-50 clips (PUBLIC REAL-WORLD, Freesound recordings, CC BY-NC 3.0).

Scores TRACE-AI's PANNs CNN14 event groups exactly as the application does (max group probability over 2 s windows,
1 s hop; candidate threshold audio_tests.EVENT_THRESHOLD = 0.30). Positives per group:
  glass_breaking <- glass_breaking (40);  alarm <- siren + clock_alarm (80);
  explosion <- fireworks (40, a loose proxy: fireworks are bursts, not explosions).
Gunshot-like, scream and impact have no clean ESC-50 counterpart and are NOT measured. Negatives: every other clip.

  python -m evaluation.realworld.esc50_events
"""
from __future__ import annotations

import csv
import json
import time
from collections import Counter
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
ESC = ROOT / "datasets" / "realworld" / "esc50_full" / "ESC-50-master"
OUT = ROOT / "outputs" / "benchmarks" / "realworld" / "acoustic"
POSITIVES = {"glass_breaking": {"glass_breaking"}, "alarm": {"siren", "clock_alarm"}, "explosion": {"fireworks"}}


def main():
    import sys
    sys.path.insert(0, str(ROOT))
    from evaluation import metrics as M
    from evaluation.bench_audio_events import _load
    from services.forensics import panns
    from services.forensics.audio_tests import EVENT_THRESHOLD

    meta = list(csv.DictReader((ESC / "meta" / "esc50.csv").open()))
    audio_dir = ESC / "audio"
    scores = {g: [] for g in POSITIVES}
    cats = []
    t0 = time.perf_counter()
    for row in meta:
        wav = _load(audio_dir / row["filename"])
        gs = panns.group_scores(panns.classify_windows(wav))
        for g in POSITIVES:
            scores[g].append(float(np.max(gs[g])) if len(gs[g]) else 0.0)
        cats.append(row["category"])
    elapsed = time.perf_counter() - t0
    out = {"clips": len(meta), "threshold": EVENT_THRESHOLD, "seconds": elapsed, "groups": {}}
    for g, pos in POSITIVES.items():
        labels = [c in pos for c in cats]
        s = scores[g]
        tp = sum(1 for x, y in zip(s, labels) if y and x >= EVENT_THRESHOLD)
        fp = sum(1 for x, y in zip(s, labels) if not y and x >= EVENT_THRESHOLD)
        fn = sum(1 for x, y in zip(s, labels) if y and x < EVENT_THRESHOLD)
        neg = sum(1 for y in labels if not y)
        fp_classes = Counter(c for c, x, y in zip(cats, s, labels) if not y and x >= EVENT_THRESHOLD).most_common(5)
        out["groups"][g] = {**M.prf(tp, fp, fn), "positives": sum(labels), "negatives": neg,
                            "false_alarm_rate": fp / neg, "AP": M.average_precision(s, labels), "top_fp_classes": fp_classes}
        r = out["groups"][g]
        print(f"{g:15s} pos={r['positives']:3d} P={r['precision'] or 0:.3f} R={r['recall'] or 0:.3f} F1={r['f1'] or 0:.3f} "
              f"AP={r['AP'] or 0:.3f} FAR={r['false_alarm_rate']:.4f} top FP {fp_classes[:3]}", flush=True)
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / f"esc50_events_{time.strftime('%Y%m%d_%H%M%S')}.json").write_text(json.dumps(out, indent=1))
    print(f"{len(meta)} clips in {elapsed:.0f} s")


if __name__ == "__main__":
    main()
