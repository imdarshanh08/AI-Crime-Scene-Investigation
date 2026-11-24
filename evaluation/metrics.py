"""Evaluation metrics. Pure functions with no I/O, each verified by tests/test_metrics.py.

Conventions
- Counts are integers; ratios are floats in [0, 1] or None when undefined (e.g. no
  positives). None is reported as "n/a", never silently as 0 or 1.
"""

from __future__ import annotations

from itertools import combinations
from typing import Dict, Hashable, Iterable, List, Optional, Sequence, Set, Tuple

import numpy as np


# ---------------------------------------------------------------------------
# Basic classification metrics
# ---------------------------------------------------------------------------
def prf(tp: int, fp: int, fn: int) -> Dict[str, Optional[float]]:
    precision = tp / (tp + fp) if tp + fp else None
    recall = tp / (tp + fn) if tp + fn else None
    f1 = (2 * precision * recall / (precision + recall)) if precision and recall else (0.0 if precision == 0 or recall == 0 else None)
    return {"tp": tp, "fp": fp, "fn": fn, "precision": precision, "recall": recall, "f1": f1}


def set_prf(predicted: Iterable[Hashable], truth: Iterable[Hashable]) -> Dict[str, Optional[float]]:
    p, t = set(predicted), set(truth)
    return prf(len(p & t), len(p - t), len(t - p))


# ---------------------------------------------------------------------------
# Cross-camera association (pairwise, over tracks)
# ---------------------------------------------------------------------------
def _norm_pair(a, b) -> Tuple:
    return (a, b) if str(a) <= str(b) else (b, a)


def true_association_pairs(track_identity: Dict[Hashable, Hashable], track_camera: Dict[Hashable, Hashable]) -> Set[Tuple]:
    """Pairs of tracks on *different* cameras that a human labelled as the same real object.

    Tracks labelled None (false positive / unknown) never form a true pair.
    """
    by_identity: Dict[Hashable, List] = {}
    for trk, ident in track_identity.items():
        if ident is not None:
            by_identity.setdefault(ident, []).append(trk)
    pairs = set()
    for tracks in by_identity.values():
        for a, b in combinations(tracks, 2):
            if track_camera.get(a) != track_camera.get(b):
                pairs.add(_norm_pair(a, b))
    return pairs


def association_metrics(predicted_pairs: Iterable[Tuple], track_identity: Dict[Hashable, Hashable],
                        track_camera: Dict[Hashable, Hashable]) -> Dict[str, Optional[float]]:
    """Precision/recall of proposed cross-camera links, plus correct / false / missed rates.

    Only tracks that a human has labelled are scored; links touching unlabelled tracks
    are reported separately as 'unscored' rather than counted as errors.
    """
    labelled = set(track_identity)
    truth = true_association_pairs(track_identity, track_camera)
    pred, unscored = set(), 0
    for a, b in predicted_pairs:
        if a in labelled and b in labelled:
            pred.add(_norm_pair(a, b))
        else:
            unscored += 1
    out = set_prf(pred, truth)
    out.update({
        "correct_association_rate": out["precision"],
        "false_association_rate": (out["fp"] / len(pred)) if pred else None,
        "missed_association_rate": (out["fn"] / len(truth)) if truth else None,
        "true_pairs": len(truth), "predicted_pairs": len(pred), "unscored_predictions": unscored,
    })
    return out


def threshold_sweep(scores: Sequence[float], labels: Sequence[bool], thresholds: Sequence[float]) -> List[Dict]:
    """Precision/recall/F1 at each threshold for binary same/different decisions."""
    s = np.asarray(scores, dtype=float)
    y = np.asarray(labels, dtype=bool)
    rows = []
    for t in thresholds:
        pred = s >= t
        tp = int(np.sum(pred & y))
        fp = int(np.sum(pred & ~y))
        fn = int(np.sum(~pred & y))
        r = prf(tp, fp, fn)
        r["threshold"] = float(t)
        r["false_match_rate"] = fp / int(np.sum(~y)) if np.any(~y) else None
        rows.append(r)
    return rows


def average_precision(scores: Sequence[float], labels: Sequence[bool]) -> Optional[float]:
    """Area under the precision-recall curve (non-interpolated, sklearn-equivalent)."""
    s = np.asarray(scores, dtype=float)
    y = np.asarray(labels, dtype=bool)
    if not y.any():
        return None
    order = np.argsort(-s, kind="mergesort")
    y = y[order]
    tp = np.cumsum(y)
    precision = tp / np.arange(1, len(y) + 1)
    return float(np.sum(precision[y]) / y.sum())


# ---------------------------------------------------------------------------
# Re-identification ranking (query vs gallery)
# ---------------------------------------------------------------------------
def reid_ranking(dist: np.ndarray, q_ids: np.ndarray, g_ids: np.ndarray, q_cams: np.ndarray,
                 g_cams: np.ndarray, ranks: Sequence[int] = (1, 5, 10)) -> Dict[str, Optional[float]]:
    """Standard Market-1501 protocol: CMC rank-k and mAP.

    For each query, gallery images of the same identity from the same camera are
    removed (they would make the task trivial), as are distractors labelled -1/0.
    """
    num_q = dist.shape[0]
    cmc_hits = {k: 0 for k in ranks}
    aps, valid = [], 0
    for i in range(num_q):
        keep = ~((g_ids == q_ids[i]) & (g_cams == q_cams[i])) & (g_ids > 0)
        if not keep.any():
            continue
        order = np.argsort(dist[i][keep], kind="mergesort")
        matches = (g_ids[keep][order] == q_ids[i])
        if not matches.any():
            continue
        valid += 1
        first = int(np.argmax(matches))
        for k in ranks:
            cmc_hits[k] += int(first < k)
        hits = np.cumsum(matches)
        prec = hits / np.arange(1, len(matches) + 1)
        aps.append(float(np.sum(prec[matches]) / matches.sum()))
    out: Dict[str, Optional[float]] = {f"rank{k}": (cmc_hits[k] / valid if valid else None) for k in ranks}
    out["mAP"] = float(np.mean(aps)) if aps else None
    out["valid_queries"] = valid
    return out


# ---------------------------------------------------------------------------
# Tracking (track-level human labels)
# ---------------------------------------------------------------------------
def track_labelling_metrics(track_identity: Dict[Hashable, Hashable], track_camera: Dict[Hashable, Hashable],
                            gt_appearances: Iterable[Tuple[Hashable, Hashable]] = ()) -> Dict[str, Optional[float]]:
    """Metrics available when a human assigns each system track a ground-truth identity.

    - false_track_rate: tracks labelled as not a real target (identity None)
    - fragmentation: extra tracks per (identity, camera) beyond the first, i.e. how often
      ByteTrack split one continuous appearance into several IDs (an ID-switch proxy)
    - detection recall: share of annotated (identity, camera) appearances covered by >= 1 track
    Per-frame metrics such as IDF1/MOTA need per-frame boxes; see tracking_metrics().
    """
    total = len(track_identity)
    false_tracks = sum(1 for v in track_identity.values() if v is None)
    groups: Dict[Tuple, int] = {}
    for trk, ident in track_identity.items():
        if ident is not None:
            key = (ident, track_camera.get(trk))
            groups[key] = groups.get(key, 0) + 1
    fragments = sum(n - 1 for n in groups.values())
    gt = set(gt_appearances) | set(groups)
    covered = len(set(groups) & gt)
    return {
        "tracks": total, "false_tracks": false_tracks,
        "false_track_rate": false_tracks / total if total else None,
        "appearances": len(gt), "covered_appearances": covered,
        "appearance_recall": covered / len(gt) if gt else None,
        "fragmentations": fragments,
        "fragmentation_per_appearance": fragments / len(groups) if groups else None,
    }


def _iou(a, b) -> float:
    x1, y1 = max(a[0], b[0]), max(a[1], b[1])
    x2, y2 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / union if union > 0 else 0.0


def tracking_metrics(gt: Dict[int, List[Tuple[Hashable, Sequence[float]]]],
                     pred: Dict[int, List[Tuple[Hashable, Sequence[float]]]], iou_thr: float = 0.5) -> Dict:
    """Frame-level MOT metrics from per-frame boxes: {frame: [(id, [x1,y1,x2,y2]), ...]}.

    Greedy IoU matching per frame (adequate for sparse CCTV scenes). Reports MOTA
    components, ID switches and IDF1 (identity F1 via the best one-to-one ID mapping).
    """
    tp = fp = fn = switches = 0
    last_match: Dict[Hashable, Hashable] = {}
    pair_counts: Dict[Tuple, int] = {}
    gt_count: Dict[Hashable, int] = {}
    pr_count: Dict[Hashable, int] = {}
    for frame in sorted(set(gt) | set(pred)):
        g, p = list(gt.get(frame, [])), list(pred.get(frame, []))
        for gid, _ in g:
            gt_count[gid] = gt_count.get(gid, 0) + 1
        for pid, _ in p:
            pr_count[pid] = pr_count.get(pid, 0) + 1
        cand = sorted(((_iou(gb, pb), gi, pi) for gi, (_, gb) in enumerate(g) for pi, (_, pb) in enumerate(p)),
                      reverse=True)
        used_g, used_p = set(), set()
        for iou, gi, pi in cand:
            if iou < iou_thr or gi in used_g or pi in used_p:
                continue
            used_g.add(gi)
            used_p.add(pi)
            gid, pid = g[gi][0], p[pi][0]
            tp += 1
            if gid in last_match and last_match[gid] != pid:
                switches += 1
            last_match[gid] = pid
            pair_counts[(gid, pid)] = pair_counts.get((gid, pid), 0) + 1
        fn += len(g) - len(used_g)
        fp += len(p) - len(used_p)
    # IDF1: greedy one-to-one assignment of GT ids to predicted ids by co-occurrence.
    idtp, taken_g, taken_p = 0, set(), set()
    for (gid, pid), n in sorted(pair_counts.items(), key=lambda kv: -kv[1]):
        if gid not in taken_g and pid not in taken_p:
            taken_g.add(gid)
            taken_p.add(pid)
            idtp += n
    total_gt, total_pr = sum(gt_count.values()), sum(pr_count.values())
    idf1 = 2 * idtp / (total_gt + total_pr) if total_gt + total_pr else None
    mota = 1 - (fn + fp + switches) / total_gt if total_gt else None
    out = prf(tp, fp, fn)
    out.update({"id_switches": switches, "idf1": idf1, "mota": mota, "gt_boxes": total_gt})
    return out


# ---------------------------------------------------------------------------
# Event ordering and retrieval
# ---------------------------------------------------------------------------
def kendall_tau(predicted_order: Sequence[Hashable], true_order: Sequence[Hashable]) -> Optional[float]:
    """Rank agreement in [-1, 1] over items present in both orders (1 = identical order)."""
    common = [x for x in true_order if x in set(predicted_order)]
    if len(common) < 2:
        return None
    pos = {x: i for i, x in enumerate(predicted_order)}
    concordant = discordant = 0
    for a, b in combinations(common, 2):  # a precedes b in the true order
        if pos[a] < pos[b]:
            concordant += 1
        else:
            discordant += 1
    return (concordant - discordant) / (concordant + discordant)


def pairwise_order_accuracy(predicted_order: Sequence[Hashable], true_order: Sequence[Hashable]) -> Optional[float]:
    tau = kendall_tau(predicted_order, true_order)
    return None if tau is None else (tau + 1) / 2


def timestamp_deviation(predicted: Dict[Hashable, float], truth: Dict[Hashable, float]) -> Dict[str, Optional[float]]:
    diffs = [abs(predicted[k] - truth[k]) for k in truth if k in predicted and predicted[k] is not None]
    if not diffs:
        return {"matched": 0, "mean_abs_s": None, "median_abs_s": None, "max_abs_s": None}
    arr = np.asarray(diffs)
    return {"matched": len(diffs), "mean_abs_s": float(arr.mean()), "median_abs_s": float(np.median(arr)),
            "max_abs_s": float(arr.max())}


def fmt(value, pct: bool = True) -> str:
    if value is None:
        return "n/a"
    return f"{value:.1%}" if pct else f"{value:.3f}"
