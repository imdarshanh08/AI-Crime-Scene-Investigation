"""Cross-camera appearance matching benchmark on Market-1501.

Market-1501: 1,501 identities captured by 6 cameras; the test split has 3,368
query and 19,732 gallery images with ground-truth identity labels. Protocol:
standard single-query evaluation (same-identity same-camera gallery images are
excluded). Reported for each method:

* CMC rank-1/5/10 and mAP (retrieval quality)
* verification metrics on cross-camera image pairs: precision, recall, F1 and false-match
  rate at a range of similarity thresholds. The thresholds chosen here are the ones the
  application uses to decide "proposed" vs "needs review" (see track_association.py).

Methods: colour histogram (the previous approach), MobileNetV3 and ResNet-50 ImageNet
embeddings, and OSNet-x1.0 trained on MSMT17. None has seen Market-1501 (no leakage).

Usage:  python -m evaluation.bench_reid [--limit-gallery N]
"""

from __future__ import annotations

import argparse
import re
import time
from pathlib import Path

import cv2
import numpy as np

from core.config import ROOT, get_logger
from evaluation import metrics as M
from evaluation.results import save_result
from services.correlation import reid

log = get_logger("bench.reid")
MARKET = ROOT / "datasets" / "Market-1501-v15.09.15"
NAME_RE = re.compile(r"^(-?\d+)_c(\d)s\d_\d+_\d+\.jpg$")
THRESHOLDS = [round(x, 2) for x in np.arange(0.30, 0.96, 0.05)]


def _load_split(folder: Path, limit: int = 0):
    paths, ids, cams = [], [], []
    for p in sorted(folder.glob("*.jpg")):
        m = NAME_RE.match(p.name)
        if not m:
            continue
        paths.append(p)
        ids.append(int(m.group(1)))
        cams.append(int(m.group(2)))
    if limit:
        paths, ids, cams = paths[:limit], ids[:limit], cams[:limit]
    return paths, np.array(ids), np.array(cams)


def _read(paths):
    return [cv2.imread(str(p)) for p in paths]


def _verification(sim: np.ndarray, q_ids, g_ids, q_cams, g_cams, max_neg: int = 200_000, seed: int = 0):
    """Cross-camera image pairs: every true pair, plus a fixed random sample of different-identity pairs."""
    valid_g = g_ids > 0
    same = (q_ids[:, None] == g_ids[None, :]) & (q_cams[:, None] != g_cams[None, :]) & valid_g[None, :]
    diff = (q_ids[:, None] != g_ids[None, :]) & (q_cams[:, None] != g_cams[None, :]) & valid_g[None, :]
    pos = sim[same]
    neg_idx = np.flatnonzero(diff)
    rng = np.random.default_rng(seed)
    if len(neg_idx) > max_neg:
        neg_idx = rng.choice(neg_idx, size=max_neg, replace=False)
    neg = sim.ravel()[neg_idx]
    scores = np.concatenate([pos, neg])
    labels = np.concatenate([np.ones(len(pos), bool), np.zeros(len(neg), bool)])
    sweep = M.threshold_sweep(scores, labels, THRESHOLDS)
    best = max(sweep, key=lambda r: r["f1"] or 0)
    high_precision = next((r for r in sweep if (r["precision"] or 0) >= 0.9 and r["tp"] > 0), None)
    return {
        "positive_pairs": int(len(pos)), "negative_pairs": int(len(neg)),
        "average_precision": M.average_precision(scores, labels),
        "best_f1": best, "precision_at_least_0.9": high_precision, "sweep": sweep,
    }


def run(limit_gallery: int = 0) -> dict:
    if not MARKET.exists():
        raise SystemExit(f"Market-1501 not found at {MARKET}. See evaluation/README.md for download steps.")
    q_paths, q_ids, q_cams = _load_split(MARKET / "query")
    g_paths, g_ids, g_cams = _load_split(MARKET / "bounding_box_test", limit_gallery)
    q_img, g_img = _read(q_paths), _read(g_paths)
    log.info("loaded %d queries, %d gallery images", len(q_img), len(g_img))

    methods = {}
    # Baseline: colour histogram
    t0 = time.perf_counter()
    sim = reid.bhattacharyya_similarity(reid.hs_histograms(q_img), reid.hs_histograms(g_img))
    methods["colour_histogram"] = {"ranking": M.reid_ranking(1 - sim, q_ids, g_ids, q_cams, g_cams),
                                   "verification": _verification(sim, q_ids, g_ids, q_cams, g_cams),
                                   "seconds": round(time.perf_counter() - t0, 1)}
    for backbone in ("mobilenet_v3_large", "resnet50", "osnet"):
        t0 = time.perf_counter()
        q = reid.embed_crops(q_img, backbone)
        g = reid.embed_crops(g_img, backbone)
        sim = q @ g.T
        methods[backbone] = {"ranking": M.reid_ranking(1 - sim, q_ids, g_ids, q_cams, g_cams),
                             "verification": _verification(sim, q_ids, g_ids, q_cams, g_cams),
                             "seconds": round(time.perf_counter() - t0, 1),
                             "images_per_second": round((len(q_img) + len(g_img)) / (time.perf_counter() - t0), 1)}
        log.info("%s: %s", backbone, methods[backbone]["ranking"])

    summary = {name: {**m["ranking"], "pair_AP": m["verification"]["average_precision"],
                      "best_f1": m["verification"]["best_f1"]["f1"],
                      "best_f1_threshold": m["verification"]["best_f1"]["threshold"]}
               for name, m in methods.items()}
    path = save_result(
        "reid", {"summary": summary, "methods": methods},
        dataset={"name": "Market-1501 (test split)", "queries": len(q_img), "gallery": len(g_img),
                 "identities": int(len(set(q_ids))), "cameras": 6,
                 "source": "huggingface.co/datasets/aveocr (mirror of the official v15.09.15 release)",
                 "licence": "academic research use"},
        method="Single-query protocol, cosine similarity on L2-normalised embeddings (flip-averaged), "
               "Bhattacharyya similarity for histograms; no model has been trained on Market-1501.",
        notes="Measures appearance matching only. Real CCTV adds timing constraints, which the application uses "
              "on top of appearance; domain shift from Market-1501 to your cameras is not measured here.",
    )
    return {"path": str(path), "summary": summary}


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit-gallery", type=int, default=0)
    out = run(ap.parse_args().limit_gallery)
    for name, s in out["summary"].items():
        print(name, {k: (round(v, 4) if isinstance(v, float) else v) for k, v in s.items()})
