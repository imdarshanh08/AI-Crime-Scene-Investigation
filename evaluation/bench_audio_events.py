"""Sound-event benchmark: PANNs CNN14 'glass breaking' detection on ESC-50.

ESC-50 (Piczak 2015, CC BY-NC 3.0): 2,000 labelled 5-second environmental clips in
50 classes. Positives: all 40 'glass_breaking' clips. Negatives: 5 clips from each
of the 49 other classes (245), including impulsive sounds (door knock, clapping,
footsteps, can opening) that a naive loudness detector would confuse with glass.

Each clip's score is the maximum 'glass_breaking' group probability over its
windows, exactly as the application computes it. Reports AP, best F1 and
precision/recall at the application's threshold.

Gunshots are not in ESC-50, so the gunshot-like detector is not measured here.

Usage:  python -m evaluation.bench_audio_events
"""

from __future__ import annotations

import csv
import io
import urllib.request
from collections import defaultdict
from pathlib import Path

import av
import numpy as np

from core.config import ROOT, get_logger
from evaluation import metrics as M
from evaluation.results import save_result
from services.forensics import panns
from services.forensics.audio_tests import EVENT_THRESHOLD

log = get_logger("bench.audio_events")
ESC = ROOT / "datasets" / "esc50"
META_URL = "https://raw.githubusercontent.com/karolpiczak/ESC-50/master/meta/esc50.csv"
AUDIO_URL = "https://github.com/karolpiczak/ESC-50/raw/master/audio/{}"
NEG_PER_CLASS = 5


def _fetch_subset():
    ESC.mkdir(parents=True, exist_ok=True)
    meta_path = ESC / "esc50.csv"
    if not meta_path.is_file():
        urllib.request.urlretrieve(META_URL, meta_path)
    rows = list(csv.DictReader(io.StringIO(meta_path.read_text(encoding="utf-8"))))
    by_class = defaultdict(list)
    for r in rows:
        by_class[r["category"]].append(r)
    chosen = list(by_class["glass_breaking"])
    for cat, items in sorted(by_class.items()):
        if cat != "glass_breaking":
            chosen += sorted(items, key=lambda r: r["filename"])[:NEG_PER_CLASS]
    for r in chosen:
        p = ESC / r["filename"]
        if not p.is_file():
            urllib.request.urlretrieve(AUDIO_URL.format(r["filename"]), p)
    return chosen


def _load(path: Path) -> np.ndarray:
    c = av.open(str(path))
    res = av.AudioResampler(format="flt", layout="mono", rate=panns.SAMPLE_RATE)
    chunks = [o.to_ndarray().reshape(-1) for f in c.decode(c.streams.audio[0]) for o in res.resample(f)]
    chunks += [o.to_ndarray().reshape(-1) for o in res.resample(None)]
    c.close()
    return np.concatenate(chunks).astype(np.float32)


def run() -> dict:
    rows = _fetch_subset()
    scores, labels, cats = [], [], []
    for r in rows:
        wav = _load(ESC / r["filename"])
        g = panns.group_scores(panns.classify_windows(wav))
        scores.append(float(g["glass_breaking"].max()))
        labels.append(r["category"] == "glass_breaking")
        cats.append(r["category"])
    scores, labels = np.array(scores), np.array(labels)
    sweep = M.threshold_sweep(scores, labels, [round(x, 2) for x in np.arange(0.05, 0.96, 0.05)])
    at_app = next(s for s in sweep if abs(s["threshold"] - EVENT_THRESHOLD) < 1e-6)
    best = max(sweep, key=lambda s: s["f1"] or 0)
    false_pos = defaultdict(int)
    for s, y, c in zip(scores, labels, cats):
        if not y and s >= EVENT_THRESHOLD:
            false_pos[c] += 1
    metrics = {"positives": int(labels.sum()), "negatives": int((~labels).sum()),
               "average_precision": M.average_precision(scores, labels),
               "at_app_threshold": at_app, "best_f1": best, "false_positive_classes": dict(false_pos),
               "sweep": sweep}
    path = save_result("audio_events", metrics,
                       dataset={"name": "ESC-50 subset", "positives": "glass_breaking (40)",
                                "negatives": f"{NEG_PER_CLASS} per other class", "licence": "CC BY-NC 3.0"},
                       method="PANNs CNN14 (AudioSet), 2 s windows / 1 s hop, clip score = max glass-breaking group "
                              "probability (Glass, Shatter, Breaking)",
                       notes="Gunshot-like detection is not measured (no gunshot class in ESC-50).")
    metrics["path"] = str(path)
    return metrics


if __name__ == "__main__":
    m = run()
    a = m["at_app_threshold"]
    print("AP", round(m["average_precision"], 3), f"at {EVENT_THRESHOLD}: P={a['precision']} R={a['recall']} F1={a['f1']}",
          "best F1", round(m["best_f1"]["f1"], 3), "@", m["best_f1"]["threshold"], "FP classes", m["false_positive_classes"])
