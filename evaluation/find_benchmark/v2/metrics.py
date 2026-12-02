"""Pure metric functions for find_v2 (numpy only; no scipy/sklearn; no project imports).

Retrieval (T1), one query:
* ``ranked`` is the backend's ordered result list (best first). A backend may return fewer items than
  the gallery (FIND returns only images where the mapped class was detected); gallery items that are
  not returned are NOT retrieved.
* ``ignore`` items are removed from the ranking before scoring (used for per-bucket views: other
  positives are neither credited nor penalised).
* P@K = relevant items in the top K / K (K is the denominator even when fewer than K were returned).
* R@K = relevant items in the top K / all relevant items in the gallery (minus ignored).
* AP = sum over retrieved relevant items of precision at their rank / all relevant items, so a relevant
  item that was never returned contributes 0.
* RR = 1 / rank of the first relevant item (0 if none was returned).
* FP@K = non-relevant items among the returned top K (a backend that returns fewer items can have fewer).

Detection (T2): greedy one-to-one matching per image and class, highest IoU first, IoU >= threshold.

Re-ID (T3), Market-1501 protocol: for each query, gallery images of the same identity from the same
camera, and junk images (id -1), are removed; positives are the same identity from other cameras.

Bootstrap: percentile 95% interval over the sampling unit given (queries, pairs, objects), fixed seed.
"""

from __future__ import annotations

from typing import Any, Callable, Dict, Hashable, Iterable, List, Optional, Sequence, Tuple

import numpy as np

KS = (1, 5, 10)
N_BOOT = 1000
BOOT_SEED = 20261201
INSUFFICIENT_N = 10


# ------------------------------------------------------------------------------------------------
# Retrieval
# ------------------------------------------------------------------------------------------------

def retrieval_metrics(ranked: Sequence[Hashable], relevant: Iterable[Hashable],
                      ignore: Iterable[Hashable] = (), ks: Sequence[int] = KS) -> Dict[str, Any]:
    ign = set(ignore)
    rel = set(relevant) - ign
    order = [r for r in ranked if r not in ign]
    hits = np.array([1 if r in rel else 0 for r in order], dtype=np.int64)
    n_rel = len(rel)
    out: Dict[str, Any] = {"n_relevant": n_rel, "n_returned": len(order)}
    for k in ks:
        top = hits[:k]
        out[f"P@{k}"] = float(top.sum()) / k
        out[f"R@{k}"] = (float(top.sum()) / n_rel) if n_rel else None
        out[f"FP@{k}"] = int(len(top) - top.sum())
    if n_rel and hits.any():
        cum = np.cumsum(hits)
        ranks = np.flatnonzero(hits) + 1
        out["AP"] = float(np.sum(cum[hits == 1] / ranks) / n_rel)
        out["RR"] = float(1.0 / ranks[0])
        out["first_relevant_rank"] = int(ranks[0])
    else:
        out["AP"] = 0.0 if n_rel else None
        out["RR"] = 0.0 if n_rel else None
        out["first_relevant_rank"] = None
    if not n_rel:                       # nothing to find (negative control): only FP@K is meaningful
        for k in ks:
            out[f"P@{k}"] = None
    return out


def average_precision(ranked: Sequence[Hashable], relevant: Iterable[Hashable],
                      ignore: Iterable[Hashable] = ()) -> Optional[float]:
    return retrieval_metrics(ranked, relevant, ignore)["AP"]


def rank_of(ranked: Sequence[Hashable], item: Hashable, ignore: Iterable[Hashable] = ()) -> Optional[int]:
    """1-based rank of ``item`` after removing ``ignore`` items; None if not returned."""
    ign = set(ignore)
    r = 0
    for x in ranked:
        if x in ign:
            continue
        r += 1
        if x == item:
            return r
    return None


# ------------------------------------------------------------------------------------------------
# Detection
# ------------------------------------------------------------------------------------------------

def iou(a: Sequence[float], b: Sequence[float]) -> float:
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    if inter <= 0:
        return 0.0
    ua = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return float(inter / ua) if ua > 0 else 0.0


def match_detections(gt_boxes: Sequence[Sequence[float]], pred_boxes: Sequence[Sequence[float]],
                     iou_threshold: float = 0.5) -> Tuple[List[bool], List[bool]]:
    """Greedy one-to-one match (same class assumed), highest IoU first. Returns (gt_matched, pred_matched)."""
    pairs = []
    for gi, g in enumerate(gt_boxes):
        for pi, p in enumerate(pred_boxes):
            v = iou(g, p)
            if v >= iou_threshold:
                pairs.append((v, gi, pi))
    pairs.sort(key=lambda x: (-x[0], x[1], x[2]))
    gm, pm = [False] * len(gt_boxes), [False] * len(pred_boxes)
    for _, gi, pi in pairs:
        if gm[gi] or pm[pi]:
            continue
        gm[gi] = pm[pi] = True
    return gm, pm


# ------------------------------------------------------------------------------------------------
# Re-ID (Market-1501 protocol)
# ------------------------------------------------------------------------------------------------

def adjusted_positive_ranks(raw_positive_ranks: Sequence[int], raw_excluded_ranks: Sequence[int]) -> List[int]:
    """Positions (1-based) of positives once excluded items are removed from the full gallery ordering."""
    excl = np.sort(np.asarray(list(raw_excluded_ranks), dtype=np.int64))
    out = []
    for r in sorted(int(x) for x in raw_positive_ranks):
        out.append(int(r - np.searchsorted(excl, r, side="left")))
    return out


def reid_query_metrics(adjusted_ranks: Sequence[int], ks: Sequence[int] = (1, 5, 10)) -> Optional[Dict[str, Any]]:
    """CMC hits, AP and RR for one query from its positives' adjusted ranks; None if it has no positive."""
    r = np.sort(np.asarray(list(adjusted_ranks), dtype=np.float64))
    if r.size == 0:
        return None
    out: Dict[str, Any] = {f"rank{k}": int(r[0] <= k) for k in ks}
    out["AP"] = float(np.mean(np.arange(1, r.size + 1) / r))
    out["RR"] = float(1.0 / r[0])
    out["n_positives"] = int(r.size)
    return out


def full_ranking_positions(scores: np.ndarray) -> np.ndarray:
    """1-based position of every gallery item in a descending-score ranking (ties: lower index first)."""
    order = np.argsort(-scores, kind="stable")
    pos = np.empty(scores.shape[0], dtype=np.int64)
    pos[order] = np.arange(1, scores.shape[0] + 1)
    return pos


# ------------------------------------------------------------------------------------------------
# Statistics
# ------------------------------------------------------------------------------------------------

def bootstrap_ci(values: Sequence[float], stat: Callable[[np.ndarray], float] = np.mean,
                 n_boot: int = N_BOOT, seed: int = BOOT_SEED, alpha: float = 0.05) -> Optional[List[float]]:
    """Percentile bootstrap CI of ``stat`` over the sampling units in ``values``; None if fewer than 2."""
    v = np.asarray([x for x in values if x is not None], dtype=np.float64)
    if v.size < 2:
        return None
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, v.size, size=(n_boot, v.size))
    if stat is np.mean:
        boots = v[idx].mean(axis=1)
    else:
        boots = np.array([stat(v[i]) for i in idx])
    lo, hi = np.quantile(boots, [alpha / 2, 1 - alpha / 2])
    return [round(float(lo), 4), round(float(hi), 4)]


def cell(values: Sequence[Optional[float]], unit: str, n_boot: int = N_BOOT, seed: int = BOOT_SEED) -> Dict[str, Any]:
    """Mean with n, bootstrap 95% CI and an 'insufficient' flag (n < 10)."""
    v = [float(x) for x in values if x is not None]
    n = len(v)
    return {"value": round(float(np.mean(v)), 4) if n else None, "n": n, "unit": unit,
            "ci95": bootstrap_ci(v, n_boot=n_boot, seed=seed), "insufficient": n < INSUFFICIENT_N}


def ratio_cell(successes: Sequence[int], unit: str, n_boot: int = N_BOOT, seed: int = BOOT_SEED) -> Dict[str, Any]:
    """A proportion (mean of 0/1 outcomes) with n and bootstrap CI."""
    return cell([int(bool(s)) for s in successes], unit, n_boot=n_boot, seed=seed)


def ap_bootstrap_ci(ranked: Sequence[Hashable], relevant: Iterable[Hashable], gallery: Sequence[Hashable],
                    n_boot: int = 300, seed: int = BOOT_SEED) -> Optional[List[float]]:
    """CI for a SINGLE query's AP by resampling gallery images (positives and negatives) with replacement.

    A resampled image that appears m times appears m times in the ranking (copies kept together at its
    rank). Used for per-class cells, where only one query exists.
    """
    rel = set(relevant)
    gal = list(gallery)
    if len(gal) < 2 or not rel:
        return None
    pos_in_rank = {g: i for i, g in enumerate(ranked)}
    rng = np.random.default_rng(seed)
    aps = []
    for _ in range(n_boot):
        draw = rng.integers(0, len(gal), size=len(gal))
        counts: Dict[Hashable, int] = {}
        for d in draw:
            counts[gal[d]] = counts.get(gal[d], 0) + 1
        n_rel = sum(c for g, c in counts.items() if g in rel)
        if n_rel == 0:
            continue
        returned = sorted((g for g in counts if g in pos_in_rank), key=lambda g: pos_in_rank[g])
        hits_so_far, rank, s = 0, 0, 0.0
        for g in returned:
            for _c in range(counts[g]):
                rank += 1
                if g in rel:
                    hits_so_far += 1
                    s += hits_so_far / rank
        aps.append(s / n_rel)
    if len(aps) < 2:
        return None
    lo, hi = np.quantile(np.asarray(aps), [0.025, 0.975])
    return [round(float(lo), 4), round(float(hi), 4)]


def reid_ranked_entry(scores: np.ndarray, g_ids: np.ndarray, q_id: int, top_n: int = 10) -> Dict[str, Any]:
    """Common T3 ranked-result record for one query (written by every backend, scored by score.py).

    Stores the 1-based position in the FULL gallery ordering (descending score, ties by gallery index) of
    every gallery item that shares the query's id (the scorer splits these into positives and same-camera
    exclusions using the gallery cameras) and of every junk item (id -1), plus the top-N gallery indices.
    That is enough to compute Rank-k, AP and RR under the standard protocol without storing full rankings.
    """
    pos = full_ranking_positions(scores)
    same = np.flatnonzero(g_ids == q_id)
    junk = np.flatnonzero(g_ids == -1)
    order = np.argsort(-scores, kind="stable")[:top_n]
    return {"same_id_gallery_idx": same.tolist(), "same_id_positions": pos[same].tolist(),
            "junk_positions": pos[junk].tolist(), "top": order.tolist()}


def score_reid_entry(entry: Dict[str, Any], q_cam: int, g_cams: np.ndarray, ks: Sequence[int] = (1, 5, 10)):
    """Apply the Market-1501 protocol to a ``reid_ranked_entry`` record -> ``reid_query_metrics`` or None."""
    idx = np.asarray(entry["same_id_gallery_idx"], dtype=np.int64)
    posn = np.asarray(entry["same_id_positions"], dtype=np.int64)
    same_cam = g_cams[idx] == q_cam if idx.size else np.zeros(0, bool)
    positives = posn[~same_cam]
    excluded = np.concatenate([posn[same_cam], np.asarray(entry["junk_positions"], dtype=np.int64)])
    return reid_query_metrics(adjusted_positive_ranks(positives, excluded), ks)
