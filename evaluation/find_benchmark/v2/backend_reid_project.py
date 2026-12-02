"""find_v2 T3 backends in the project venv: FIND's reference-photo similarity and OSNet, on Market-1501.

* ``find_histogram``: the function FIND uses to compare a reference photo with a detected crop,
  ``services.find.finder_engine.compute_image_similarity`` (HSV H-S histogram 30x32, MINMAX-normalised,
  cv2.HISTCMP_CORREL, clipped to [0, 1]). Calling it for all 3362 x 19714 pairs is ~66 M Python calls, so an
  algebraically identical vectorised form is used (centre each normalised histogram, L2-normalise, dot
  product, clip to [0, 1]) and checked against the real function on 2000 seeded random pairs before scoring
  (max absolute difference recorded; the run aborts if it exceeds 1e-4).
* ``osnet``: ``services.correlation.reid.embed_crops(crops, "osnet")`` (OSNet-x1.0, MSMT17 weights,
  flip-averaged, L2-normalised); cosine similarity. Device chosen by gpu_coordinator.choose_device().

Protocol: standard Market-1501 single query (see metrics.score_reid_entry). Full test split by default.

Usage:  .venv/Scripts/python.exe -m evaluation.find_benchmark.v2.backend_reid_project [--subset-queries N]
"""

from __future__ import annotations

import argparse
import os
import shutil
import sys
import tempfile
import time
from pathlib import Path
from typing import Any, Dict, List

import numpy as np

from evaluation.find_benchmark.v2 import BENCHMARK_STATUS
from evaluation.find_benchmark.v2 import common as C
from evaluation.find_benchmark.v2 import metrics as M

RESULTS_NAME = "results_reid_project.json"


def market_split(manifest: Dict[str, Any], subset_queries: int = 0, seed: int = C.SEED):
    files = manifest["market1501"]["files"]
    q = [f for f in files if f["split"] == "query"]
    g = [f for f in files if f["split"] == "bounding_box_test"]
    if subset_queries and subset_queries < len(q):
        rng = np.random.default_rng(seed)
        keep = sorted(rng.choice(len(q), size=subset_queries, replace=False).tolist())
        q = [q[i] for i in keep]
    return q, g


def hist_features(imgs: List[np.ndarray]) -> np.ndarray:
    """Vectorised form of FIND's compute_image_similarity: centred, L2-normalised MINMAX H-S histograms."""
    import cv2

    out = np.zeros((len(imgs), 30 * 32), dtype=np.float64)
    for i, im in enumerate(imgs):
        hsv = cv2.cvtColor(im, cv2.COLOR_BGR2HSV)
        h = cv2.calcHist([hsv], [0, 1], None, [30, 32], [0, 180, 0, 256])
        cv2.normalize(h, h, 0, 1, cv2.NORM_MINMAX)
        v = h.ravel().astype(np.float64)
        v = v - v.mean()
        n = np.linalg.norm(v)
        out[i] = v / n if n > 0 else v
    return out


def run(subset_queries: int = 0, data_dir: Path = C.DATA_DIR, verify_all: bool = False) -> Dict[str, Any]:
    from evaluation.find_benchmark.evaluate import _assert_not_project_db, _table_counts  # v1, read-only

    cfg_db = _assert_not_project_db()      # refuse BEFORE loading any model if the case DB is configured

    import cv2
    import torch

    from services import gpu_coordinator
    from services.correlation import reid
    from services.find.finder_engine import compute_image_similarity

    counts_before = _table_counts()
    manifest = C.load_manifest(data_dir)
    q_files, g_files = market_split(manifest, subset_queries)
    rng = np.random.default_rng(C.SEED)
    to_check = q_files + g_files if verify_all else [ (q_files + g_files)[i] for i in
                                                      rng.choice(len(q_files) + len(g_files), 500, replace=False)]
    problems = C.verify_files(to_check)
    if problems:
        raise SystemExit("Market-1501 checksum problems: " + "; ".join(problems[:5]))

    t0 = time.perf_counter()
    q_img = [cv2.imread(str(C.abspath(f["path"]))) for f in q_files]
    g_img = [cv2.imread(str(C.abspath(f["path"]))) for f in g_files]
    decode_s = time.perf_counter() - t0
    g_ids = np.array([f["person_id"] for f in g_files])
    n_all = len(q_img) + len(g_img)
    out: Dict[str, Any] = {"backends": {}}

    # --- FIND histogram -------------------------------------------------------------------------
    t0 = time.perf_counter()
    qh, gh = hist_features(q_img), hist_features(g_img)
    index_s = time.perf_counter() - t0
    pr = np.random.default_rng(C.SEED + 1)
    diffs = []
    for _ in range(2000):
        i, j = int(pr.integers(len(q_img))), int(pr.integers(len(g_img)))
        ref = compute_image_similarity(q_img[i], g_img[j])
        vec = float(np.clip(qh[i] @ gh[j], 0.0, 1.0))
        diffs.append(abs(ref - vec))
    max_diff = float(max(diffs))
    if max_diff > 1e-4:
        raise RuntimeError(f"vectorised histogram similarity differs from FIND's function by {max_diff}")
    entries, q_times = [], []
    for i in range(len(q_files)):
        t1 = time.perf_counter()
        s = np.clip(gh @ qh[i], 0.0, 1.0)
        e = M.reid_ranked_entry(s, g_ids, q_files[i]["person_id"])
        q_times.append(time.perf_counter() - t1)
        entries.append(e)
    out["backends"]["find_histogram"] = {
        "function": "services.find.finder_engine.compute_image_similarity (vectorised, verified)",
        "equivalence_check": {"pairs": 2000, "max_abs_diff": max_diff},
        "device": "CPU (OpenCV)", "vram": {"peak_allocated_mb": 0.0},
        "latency": {"index_ms_per_image": round(1000 * index_s / n_all, 3),
                    "query_ms_mean": round(1000 * float(np.mean(q_times)), 3),
                    "note": "query time = one similarity row over the gallery + ranking (vectorised; FIND's per-crop "
                            "Python call would be slower)"},
        "score_note": "scores are clipped at 0 like FIND's function, so many gallery items tie at 0 at the bottom; "
                      "ties are broken by gallery index",
        "queries": entries}
    del qh, gh

    # --- OSNet ------------------------------------------------------------------------------------
    cuda = torch.cuda.is_available()
    with gpu_coordinator.gpu_job("FIND benchmark v2 (OSNet Market-1501)") as slot:
        if cuda:
            torch.cuda.reset_peak_memory_stats()
        reid.embed_crops(q_img[:8], "osnet")                  # load + warm-up, excluded from timing
        net, dev = reid._load("osnet")
        if cuda:
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        qe = reid.embed_crops(q_img, "osnet")
        ge = reid.embed_crops(g_img, "osnet")
        if cuda:
            torch.cuda.synchronize()
        index_s = time.perf_counter() - t0
        peak = round(torch.cuda.max_memory_allocated() / 2 ** 20, 1) if cuda else None
        peak_r = round(torch.cuda.max_memory_reserved() / 2 ** 20, 1) if cuda else None
        dtype = str(next(net.parameters()).dtype)
        slot_dev = {"gpu_slot": bool(slot.get("slot")), "device": str(dev), "coordinator": slot.get("device"),
                    "dtype": dtype}
    entries, q_times = [], []
    for i in range(len(q_files)):
        t1 = time.perf_counter()
        s = ge @ qe[i]
        entries.append(M.reid_ranked_entry(s, g_ids, q_files[i]["person_id"]))
        q_times.append(time.perf_counter() - t1)
    out["backends"]["osnet"] = {
        "function": "services.correlation.reid.embed_crops(crops, 'osnet'); cosine similarity",
        "weights": "models/osnet_x1_0_msmt17.pth (trained on MSMT17, NOT Market-1501: cross-domain)",
        "device": slot_dev, "vram": {"peak_allocated_mb": peak, "peak_reserved_mb": peak_r},
        "latency": {"index_ms_per_image": round(1000 * index_s / n_all, 3),
                    "query_ms_mean": round(1000 * float(np.mean(q_times)), 3),
                    "note": "index time = batched embedding (batch 64, flip-averaged) per image; query time = "
                            "similarity row + ranking against the pre-computed gallery embeddings"},
        "queries": entries}

    out.update({
        "backend_group": "reid_project", "tasks": ["T3"], "status": BENCHMARK_STATUS, "created_at": C.now_iso(),
        "environment": C.environment(), "resources_after": C.resource_snapshot(),
        "protocol": manifest["market1501"]["protocol"],
        "query_files": [Path(f["path"]).name for f in q_files], "query_ids": [f["person_id"] for f in q_files],
        "query_cams": [f["camera"] for f in q_files],
        "gallery_files": [Path(f["path"]).name for f in g_files], "gallery_ids": g_ids.tolist(),
        "gallery_cams": [f["camera"] for f in g_files],
        "subset_queries": subset_queries or None, "decode_seconds": round(decode_s, 2),
        "checksums_verified": "all" if verify_all else "500-file seeded sample",
        "isolation": {"configured_master_db": str(cfg_db), "registration_counts_before": counts_before,
                      "registration_counts_after": _table_counts()},
        "manifest_fingerprint": manifest["content_fingerprint_sha256"],
    })
    if out["isolation"]["registration_counts_after"] != counts_before:
        raise RuntimeError("registration tables changed during the benchmark")
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="find_v2 T3 (Market-1501): FIND histogram similarity + OSNet.")
    ap.add_argument("--subset-queries", type=int, default=0, help="fixed-seed query subset (0 = all)")
    ap.add_argument("--verify-all", action="store_true", help="re-hash every Market-1501 file first")
    args = ap.parse_args(argv)
    from evaluation.find_benchmark.evaluate import isolate_environment   # v1 helper, read-only

    tmp_root = Path(tempfile.mkdtemp(prefix="trace_find_v2_reid_"))
    try:
        isolate_environment(tmp_root)
        os.environ.setdefault("CRIME_AI_LOG_LEVEL", "WARNING")
        from storage import db_manager

        db_manager.init_database()
        res = run(subset_queries=args.subset_queries, verify_all=args.verify_all)
        path = C.write_json_atomic(C.DATA_DIR / RESULTS_NAME, res)
        print(f"{BENCHMARK_STATUS}: wrote {path}")
        for name, b in res["backends"].items():
            print(name, b["device"], b["vram"], b["latency"])
    finally:
        shutil.rmtree(tmp_root, ignore_errors=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
