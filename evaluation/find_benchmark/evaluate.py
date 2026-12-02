"""Score FIND results against the SYNTHETIC find_v1 ground truth, and optionally run FIND on it.

Metrics (defined before any run):
* Detection, per class and overall: TP / FP / FN, precision, recall, F1 at IoU >= 0.5 on the
  frames FIND actually evaluated (sampling stride). A prediction matches a ground-truth object
  of the same class when IoU with either its in-frame box or its visible-part box is >= 0.5;
  greedy one-to-one matching per frame, highest IoU first. Present-but-not-visible objects
  (visible_fraction < 0.30) are ignore regions: matching them is neither a TP nor an FP.
* Timing, per class: first-seen and last-seen error in seconds (prediction minus ground truth),
  against the true first/last visible frame and against the first/last visible frame that the
  sampling could have seen (separates sampling loss from detector/tracker loss).
* Recall by condition: lighting, occlusion bucket, size bucket, motion, source type
  (photo patch vs drawn shape), pooled over clips.
* Tracking bookkeeping (not HOTA/IDF1): distinct track IDs / track segments on each object's TPs, pooled
  as "extra IDs" (distinct IDs minus one, summed over objects): a fragmentation proxy only. A tracker can
  also DROP detections (Ultralytics returns only boxes the tracker keeps), so detection recall is reported
  per tracker; a tracker cannot recover a detection the detector missed.

``--run`` executes the CURRENT ``search_object_in_video`` on every clip/query with the UI
defaults, under a throwaway temporary database and output folder that are set up BEFORE any
project module is imported, then writes ``results_<timestamp>.json`` next to the manifest.
Nothing is registered: no upload, no FIND footage row, no case link.

Status of every number: "BENCHMARKED on synthetic data - not real-world validated".

Usage:
  python -m evaluation.find_benchmark.evaluate --run [--data DIR] [--stride 5] [--min-conf 0.25]
         [--trackers bytetrack,botsort,ocsort]
  python -m evaluation.find_benchmark.evaluate --predictions preds.json --clip C01 [--stride 5]
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
import tempfile
import time
from datetime import datetime
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, List, Optional, Sequence

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_DATA = ROOT / "outputs" / "benchmarks" / "find_v1"
IOU_THRESHOLD = 0.5
LOOSE_IOU_THRESHOLD = 0.3
STATUS = "BENCHMARKED on synthetic data — not real-world validated"
EVALUATOR_VERSION = "1.1.0"
CONDITION_KEYS = ("lighting", "occlusion", "size", "motion", "source_type")
_ENV_KEYS = ("TRACE_AI_UPLOAD_DIR", "TRACE_AI_OUTPUT_DIR", "TRACE_AI_DATABASE_DIR", "TRACE_AI_MASTER_DB",
             "TRACE_AI_EVENTS_DB", "TRACE_AI_CROSS_CAMERA_DB", "TRACE_AI_CROSS_MODAL_DB")


# ---------------------------------------------------------------------------------------------
# Pure metrics (no project imports)
# ---------------------------------------------------------------------------------------------

def iou(a: Optional[Sequence[float]], b: Optional[Sequence[float]]) -> float:
    if not a or not b:
        return 0.0
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    if inter <= 0:
        return 0.0
    ua = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return float(inter / ua) if ua > 0 else 0.0


def _ratio(num: int, den: int) -> Optional[float]:
    return round(num / den, 4) if den else None


def _prf(tp: int, fp: int, fn: int) -> Dict[str, Any]:
    p, r = _ratio(tp, tp + fp), _ratio(tp, tp + fn)
    f1 = round(2 * p * r / (p + r), 4) if p is not None and r is not None and (p + r) > 0 else None
    return {"tp": tp, "fp": fp, "fn": fn, "precision": p, "recall": r, "f1": f1}


def normalise_prediction(p: Dict[str, Any], fps: float) -> Dict[str, Any]:
    """Accept FIND appearance dicts (``bbox_json``/``object_class``) or plain dicts (``bbox``/``class``)."""
    bbox = p.get("bbox")
    if bbox is None and p.get("bbox_json"):
        bbox = json.loads(p["bbox_json"]) if isinstance(p["bbox_json"], str) else p["bbox_json"]
    cls = str(p.get("object_class") or p.get("class") or "").lower()
    ts = p.get("timestamp_sec", p.get("timestamp_s"))
    fi = p.get("frame_idx")
    if fi is None and ts is not None:
        fi = int(round(float(ts) * fps))
    if ts is None and fi is not None:
        ts = round(int(fi) / fps, 2)
    return {"frame_idx": int(fi), "timestamp_sec": float(ts), "bbox": [float(v) for v in bbox], "class": cls,
            "confidence": p.get("confidence"), "tracking_id": p.get("tracking_id", "Untracked"),
            "track_segment_id": p.get("track_segment_id", "Untracked")}


def evaluated_frame_set(n_frames: int, sample_stride: Optional[int] = None,
                        evaluated_frames: Optional[Iterable[int]] = None) -> set:
    if evaluated_frames is not None:
        return {int(f) for f in evaluated_frames}
    stride = max(1, int(sample_stride or 1))
    return {f for f in range(n_frames) if f % stride == 0}


def _empty_buckets() -> Dict[str, Dict[str, Dict[str, int]]]:
    return {k: {} for k in CONDITION_KEYS}


def _bump(buckets, key, value, field):
    b = buckets[key].setdefault(str(value), {"tp": 0, "fn": 0})
    b[field] += 1


def _finish_buckets(buckets) -> Dict[str, Dict[str, Dict[str, Any]]]:
    return {k: {v: {**c, "recall": _ratio(c["tp"], c["tp"] + c["fn"])} for v, c in sorted(vals.items())}
            for k, vals in buckets.items()}


def evaluate_clip(gt: Dict[str, Any], predictions: Sequence[Dict[str, Any]], sample_stride: Optional[int] = None,
                  evaluated_frames: Optional[Iterable[int]] = None, query_classes: Optional[Iterable[str]] = None,
                  iou_threshold: float = IOU_THRESHOLD) -> Dict[str, Any]:
    """Score one FIND-style result list against one clip's ground truth (see module docstring)."""
    fps = float(gt["fps"])
    n_frames = int(gt["frames"])
    preds = [normalise_prediction(p, fps) for p in predictions]
    gt_objects = {o["object_id"]: o for o in gt.get("objects", [])}
    if query_classes is None:
        classes = sorted({o["class"] for o in gt_objects.values()} | {p["class"] for p in preds})
    else:
        classes = sorted({str(c).lower() for c in query_classes})
    evaluated = evaluated_frame_set(n_frames, sample_stride, evaluated_frames)
    evaluated |= {p["frame_idx"] for p in preds}
    preds = [p for p in preds if p["class"] in classes]
    by_frame: Dict[int, List[Dict[str, Any]]] = {}
    for p in preds:
        by_frame.setdefault(p["frame_idx"], []).append(p)
    frames = {f["frame_idx"]: f for f in gt.get("frames_detail", [])}
    lighting = gt.get("conditions", {}).get("lighting", "unknown")

    counts = {c: {"tp": 0, "fp": 0, "fn": 0, "ignored": 0} for c in classes}
    buckets = _empty_buckets()
    obj_tracks: Dict[str, Dict[str, Any]] = {oid: {"tp_frames": 0, "track_ids": set(), "segments": set()}
                                             for oid, o in gt_objects.items() if o["class"] in classes}
    tp_times: Dict[str, List[float]] = {c: [] for c in classes}

    for fi in sorted(evaluated):
        if fi < 0 or fi >= n_frames:
            for p in by_frame.get(fi, []):
                counts[p["class"]]["fp"] += 1
            continue
        g_entries = [e for e in frames.get(fi, {}).get("objects", []) if e["class"] in classes]
        f_preds = by_frame.get(fi, [])
        pairs = []
        for gi, g in enumerate(g_entries):
            for pi, p in enumerate(f_preds):
                if p["class"] != g["class"]:
                    continue
                v = max(iou(p["bbox"], g["bbox"]), iou(p["bbox"], g.get("visible_bbox")))
                if v >= iou_threshold:
                    pairs.append((v, gi, pi))
        pairs.sort(key=lambda x: -x[0])
        g_used, p_used = {}, {}
        for v, gi, pi in pairs:
            if gi in g_used or pi in p_used:
                continue
            g_used[gi], p_used[pi] = pi, gi
        for pi, p in enumerate(f_preds):
            if pi not in p_used:
                counts[p["class"]]["fp"] += 1
            elif not g_entries[p_used[pi]]["visible"]:
                counts[p["class"]]["ignored"] += 1
        for gi, g in enumerate(g_entries):
            if not g["visible"]:
                continue
            obj = gt_objects.get(g["object_id"], {})
            hit = gi in g_used
            field = "tp" if hit else "fn"
            counts[g["class"]][field] += 1
            _bump(buckets, "lighting", lighting, field)
            _bump(buckets, "occlusion", g["occlusion_bucket"], field)
            _bump(buckets, "size", g["size_bucket"], field)
            _bump(buckets, "motion", obj.get("motion", "unknown"), field)
            _bump(buckets, "source_type", obj.get("source_type", "unknown"), field)
            if hit:
                p = f_preds[g_used[gi]]
                tr = obj_tracks.setdefault(g["object_id"], {"tp_frames": 0, "track_ids": set(), "segments": set()})
                tr["tp_frames"] += 1
                if p["tracking_id"] and p["tracking_id"] != "Untracked":
                    tr["track_ids"].add(p["tracking_id"])
                if p["track_segment_id"] and p["track_segment_id"] != "Untracked":
                    tr["segments"].add(p["track_segment_id"])
                tp_times[g["class"]].append(round(fi / fps, 4))

    per_class = {c: {**_prf(v["tp"], v["fp"], v["fn"]), "ignored": v["ignored"]} for c, v in counts.items()}
    overall = _prf(sum(v["tp"] for v in counts.values()), sum(v["fp"] for v in counts.values()),
                   sum(v["fn"] for v in counts.values()))

    timing: Dict[str, Any] = {}
    for c in classes:
        vis = sorted({f["frame_idx"] for f in frames.values() for e in f["objects"] if e["class"] == c and e["visible"]})
        vis_eval = [f for f in vis if f in evaluated]
        ptimes = sorted(p["timestamp_sec"] for p in preds if p["class"] == c)
        gt_first = round(vis[0] / fps, 4) if vis else None
        gt_last = round(vis[-1] / fps, 4) if vis else None
        ev_first = round(vis_eval[0] / fps, 4) if vis_eval else None
        ev_last = round(vis_eval[-1] / fps, 4) if vis_eval else None
        pf, pl = (ptimes[0], ptimes[-1]) if ptimes else (None, None)
        tps = sorted(tp_times[c])

        def _err(a, b):
            return round(a - b, 4) if a is not None and b is not None else None

        timing[c] = {
            "gt_first_seen_s": gt_first, "gt_last_seen_s": gt_last,
            "gt_first_seen_sampled_s": ev_first, "gt_last_seen_sampled_s": ev_last,
            "pred_first_seen_s": pf, "pred_last_seen_s": pl,
            "first_seen_error_s": _err(pf, gt_first), "last_seen_error_s": _err(pl, gt_last),
            "first_seen_error_vs_sampled_s": _err(pf, ev_first), "last_seen_error_vs_sampled_s": _err(pl, ev_last),
            "first_true_positive_s": tps[0] if tps else None, "last_true_positive_s": tps[-1] if tps else None,
            "missed_entirely": bool(vis) and not tps,
            "false_sighting_in_empty_clip": (not vis) and bool(ptimes),
        }

    tracking = {}
    for oid, tr in obj_tracks.items():
        o = gt_objects.get(oid, {})
        tracking[oid] = {"class": o.get("class"), "tp_frames": tr["tp_frames"],
                         "distinct_track_ids": len(tr["track_ids"]), "distinct_track_segments": len(tr["segments"]),
                         "gt_visibility_intervals": len(o.get("visibility_intervals_s", []))}

    return {
        "clip_id": gt.get("clip_id"), "status": STATUS, "iou_threshold": iou_threshold,
        "classes_evaluated": classes, "frames_evaluated": len([f for f in evaluated if 0 <= f < n_frames]),
        "frames_total": n_frames, "sample_stride": sample_stride, "predictions": len(preds),
        "per_class": per_class, "overall": overall, "timing": timing,
        "condition_recall": _finish_buckets(buckets), "condition_counts_raw": buckets, "tracking": tracking,
    }


def aggregate(evals: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
    """Pool per-clip evaluations (sum counts, recompute ratios, summarise timing errors)."""
    per_class: Dict[str, Dict[str, int]] = {}
    buckets = _empty_buckets()
    timing_rows: Dict[str, List[Dict[str, Any]]] = {}
    track_rows: List[Dict[str, Any]] = []
    for ev in evals:
        track_rows.extend(t for t in ev.get("tracking", {}).values() if t.get("tp_frames"))
        for c, v in ev["per_class"].items():
            agg = per_class.setdefault(c, {"tp": 0, "fp": 0, "fn": 0, "ignored": 0})
            for k in agg:
                agg[k] += int(v.get(k) or 0)
        for key, vals in ev.get("condition_counts_raw", {}).items():
            for val, cnt in vals.items():
                b = buckets.setdefault(key, {}).setdefault(val, {"tp": 0, "fn": 0})
                b["tp"] += cnt["tp"]
                b["fn"] += cnt["fn"]
        for c, t in ev["timing"].items():
            timing_rows.setdefault(c, []).append(t)

    def _mae(rows, key):
        vals = [abs(r[key]) for r in rows if r.get(key) is not None]
        return (round(sum(vals) / len(vals), 4) if vals else None), len(vals)

    timing = {}
    for c, rows in timing_rows.items():
        out = {"searches": len(rows), "missed_entirely": sum(1 for r in rows if r["missed_entirely"]),
               "false_sightings_in_empty_clip": sum(1 for r in rows if r["false_sighting_in_empty_clip"])}
        for key in ("first_seen_error_s", "last_seen_error_s", "first_seen_error_vs_sampled_s",
                    "last_seen_error_vs_sampled_s"):
            out[f"mean_abs_{key}"], out[f"n_{key}"] = _mae(rows, key)
        timing[c] = out
    tot = {k: sum(v[k] for v in per_class.values()) for k in ("tp", "fp", "fn")}
    ids = [t["distinct_track_ids"] for t in track_rows]
    tracking = {
        "objects_with_true_positives": len(track_rows),
        "extra_track_ids": sum(max(0, n - 1) for n in ids),
        "mean_distinct_track_ids_per_object": round(sum(ids) / len(ids), 3) if ids else None,
        "extra_track_segments": sum(max(0, t["distinct_track_segments"] - 1) for t in track_rows),
        "note": ("Fragmentation proxy on matched sightings only (one object seen under several anonymous IDs). "
                 "Not HOTA/IDF1; re-entries (C10) legitimately need a new ID. In sampled mode (stride > 1, "
                 "not continuous) FIND deliberately opens a new segment at every sample because the unsampled "
                 "gap is unobserved, so extra_track_segments is not a fragmentation measure there."),
    }
    return {"status": STATUS, "per_class": {c: {**_prf(v["tp"], v["fp"], v["fn"]), "ignored": v["ignored"]}
                                            for c, v in sorted(per_class.items())},
            "overall": _prf(tot["tp"], tot["fp"], tot["fn"]), "condition_recall": _finish_buckets(buckets),
            "timing": timing, "tracking": tracking}


# ---------------------------------------------------------------------------------------------
# Running the current FIND search (isolated)
# ---------------------------------------------------------------------------------------------

def load_manifest(data_dir: Path | str) -> Dict[str, Any]:
    return json.loads((Path(data_dir) / "manifest.json").read_text(encoding="utf-8"))


def load_gt(data_dir: Path | str, clip: Dict[str, Any]) -> Dict[str, Any]:
    return json.loads((Path(data_dir) / clip["gt_file"]).read_text(encoding="utf-8"))


def isolate_environment(tmp_root: Path) -> Dict[str, str]:
    """Point every TRACE_AI_* path at ``tmp_root``. Must run before core.config is imported."""
    if "core.config" in sys.modules or "storage.db_manager" in sys.modules:
        raise RuntimeError("isolate_environment() must run before core.config / storage.db_manager are imported.")
    paths = {
        "TRACE_AI_UPLOAD_DIR": tmp_root / "uploads", "TRACE_AI_OUTPUT_DIR": tmp_root / "outputs",
        "TRACE_AI_DATABASE_DIR": tmp_root / "database",
        "TRACE_AI_MASTER_DB": tmp_root / "database" / "investigation_master.db",
        "TRACE_AI_EVENTS_DB": tmp_root / "outputs" / "event_reconstruction.db",
        "TRACE_AI_CROSS_CAMERA_DB": tmp_root / "outputs" / "cross_camera_links.db",
        "TRACE_AI_CROSS_MODAL_DB": tmp_root / "outputs" / "evidence_graph_relationships.db",
    }
    for key in ("TRACE_AI_UPLOAD_DIR", "TRACE_AI_OUTPUT_DIR", "TRACE_AI_DATABASE_DIR"):
        paths[key].mkdir(parents=True, exist_ok=True)
    for k, v in paths.items():
        os.environ[k] = str(v)
    return {k: str(v) for k, v in paths.items()}


def _assert_not_project_db() -> Path:
    from storage import db_manager

    real = (ROOT / "database").resolve()
    cfg = Path(db_manager.MASTER_DB_PATH).resolve()
    if cfg.parent == real or real in cfg.parents:
        raise RuntimeError(f"Refusing to run the FIND benchmark: the configured master DB {cfg} is the project's "
                           f"case database. Run via the CLI (--run) or inside an isolated test database.")
    return cfg


def _table_counts(db_path: Optional[Path] = None) -> Dict[str, int]:
    from storage import db_manager

    out = {}
    ctx = db_manager.scoped_master_db(db_path) if db_path is not None else None
    if ctx is not None:
        ctx.__enter__()
    try:
        with db_manager.get_db_connection() as conn:
            for t in ("evidence_sources", "find_footage", "find_searches", "find_appearances"):
                try:
                    out[t] = int(conn.execute(f"SELECT COUNT(*) FROM {t}").fetchone()[0])
                except Exception:
                    out[t] = -1
    finally:
        if ctx is not None:
            ctx.__exit__(None, None, None)
    return out


def _resource_snapshot() -> Dict[str, Any]:
    snap: Dict[str, Any] = {}
    try:
        import psutil

        mi = psutil.Process().memory_info()
        snap["rss_mb"] = round(mi.rss / 2 ** 20, 1)
        if hasattr(mi, "peak_wset"):
            snap["peak_working_set_mb"] = round(mi.peak_wset / 2 ** 20, 1)
    except Exception:
        pass
    return snap


def run_benchmark(data_dir: Path | str = DEFAULT_DATA, stride: int = 5, min_confidence: float = 0.25,
                  motion_gating: bool = False, track_continuous: bool = False,
                  clip_ids: Optional[Sequence[str]] = None, work_dir: Optional[Path | str] = None,
                  search_fn: Optional[Callable[..., Dict[str, Any]]] = None,
                  tracker: str = "bytetrack") -> Dict[str, Any]:
    """Run FIND on every clip/query and score it. Never registers footage or touches the case DB.

    Searches run inside ``db_manager.scoped_master_db`` bound to a fresh throwaway database in
    ``work_dir`` (so even the caller's isolated DB receives no rows), with crops and job output in
    ``work_dir``. The configured master DB must not be the project's case database.
    """
    import hashlib

    from core import config as _cfg  # noqa: F401  (must already point away from the case DB)
    from storage import db_manager
    from services import gpu_coordinator
    from services.find import finder_engine as FE

    _assert_not_project_db()
    data = Path(data_dir)
    manifest = load_manifest(data)
    own_work = work_dir is None
    work = Path(work_dir) if work_dir else Path(tempfile.mkdtemp(prefix="trace_find_bench_work_"))
    for d in (work, work / "outputs", work / "crops"):
        d.mkdir(parents=True, exist_ok=True)
    scratch_db = work / "find_benchmark_throwaway.db"
    import sqlite3

    sqlite3.connect(str(scratch_db)).close()
    with db_manager.scoped_master_db(scratch_db):
        db_manager.init_database()
    caller_before = _table_counts()
    scratch_before = _table_counts(scratch_db)
    search = search_fn or FE.search_object_in_video

    try:
        import torch
        cuda = torch.cuda.is_available()
    except Exception:  # pragma: no cover
        torch, cuda = None, False

    runs: List[Dict[str, Any]] = []
    evals: List[Dict[str, Any]] = []
    loose_evals: List[Dict[str, Any]] = []
    t_all = time.perf_counter()
    for clip in manifest["clips"]:
        if clip_ids and clip["clip_id"] not in set(clip_ids):
            continue
        path = data / clip["file"]
        h = hashlib.sha256(path.read_bytes()).hexdigest()
        if h != clip["sha256"]:
            raise ValueError(f"Benchmark clip {path} sha256 {h[:12]} does not match the manifest "
                             f"{clip['sha256'][:12]}; regenerate the dataset.")
        gt = load_gt(data, clip)
        for q in clip["queries"]:
            if cuda:
                torch.cuda.reset_peak_memory_stats()
            t0 = time.perf_counter()
            with db_manager.scoped_master_db(scratch_db):
                with gpu_coordinator.gpu_job("FIND benchmark (synthetic)") as slot:
                    res = search(
                        video_path=str(path), source_video_id=f"BENCH-{clip['clip_id']}", camera_id="CAM-BENCH",
                        search_query=q["query"], environment="HOME", sample_every_n_frames=stride,
                        min_confidence=min_confidence, footage_id=f"BENCH-{clip['clip_id']}",
                        enforce_integrity=False, expected_filename=path.name, track_continuous=track_continuous,
                        motion_gating=motion_gating, tracker=tracker, _captured_output_dir=work / "outputs",
                        _captured_crops_dir=work / "crops",
                    )
            elapsed = time.perf_counter() - t0
            apps = res.get("appearances") or []
            # Score only the classes the query SHOULD map to: if FIND substituted a class for an
            # unsupported query, its hits must not be credited as true positives.
            ev = evaluate_clip(gt, apps, sample_stride=None if track_continuous else stride,
                               query_classes=q["expected_classes"])
            ev["unexpected_class_appearances"] = sum(
                1 for a in apps if str(a.get("object_class", "")).lower() not in set(q["expected_classes"]))
            mapping_ok = (res.get("mapping_kind") == q["expected_mapping"]
                          and sorted(res.get("target_classes") or []) == sorted(q["expected_classes"]))
            ev["query"] = q["query"]
            evals.append(ev)
            loose = evaluate_clip(gt, apps, sample_stride=None if track_continuous else stride,
                                  query_classes=q["expected_classes"], iou_threshold=LOOSE_IOU_THRESHOLD)
            loose_evals.append(loose)
            runs.append({
                "clip_id": clip["clip_id"], "query": q["query"], "expected_mapping": q["expected_mapping"],
                "expected_classes": q["expected_classes"], "mapping_kind": res.get("mapping_kind"),
                "target_classes": res.get("target_classes"), "mapping_correct": mapping_ok,
                "analysis_status": res.get("analysis_status"), "frames_analyzed": res.get("frames_analyzed"),
                "frames_total": res.get("frames_total"), "total_appearances": res.get("total_appearances"),
                "first_seen_sec": res.get("first_seen_sec"), "last_seen_sec": res.get("last_seen_sec"),
                "overall_candidate_type": res.get("overall_candidate_type"), "device": res.get("device_used"),
                "unexpected_class_appearances": ev["unexpected_class_appearances"],
                "gpu_slot": bool(slot.get("slot")), "seconds": round(elapsed, 3),
                "peak_vram_allocated_mb": round(torch.cuda.max_memory_allocated() / 2 ** 20, 1) if cuda else None,
                "peak_vram_reserved_mb": round(torch.cuda.max_memory_reserved() / 2 ** 20, 1) if cuda else None,
                "resources_after": _resource_snapshot(),
                "predictions": [{k: a.get(k) for k in ("frame_idx", "timestamp_sec", "object_class", "confidence",
                                                       "bbox_json", "tracking_id", "track_segment_id",
                                                       "candidate_type")} for a in apps],
                "evaluation": ev,
            })
    total_s = time.perf_counter() - t_all

    try:
        mapping_checks = []
        for qc in manifest.get("query_checks", []):
            cls, kind, _ = FE.classify_query_mapping(qc["query"], allow_proxy=False)
            mapping_checks.append({**qc, "got_classes": cls, "got_mapping": kind,
                                   "correct": kind == qc["expected_mapping"] and sorted(cls) == sorted(qc["expected_classes"])})
    except Exception as exc:  # pragma: no cover
        mapping_checks = [{"error": f"{type(exc).__name__}: {exc}"}]

    caller_after = _table_counts()
    scratch_after = _table_counts(scratch_db)
    if caller_after["evidence_sources"] != caller_before["evidence_sources"] or \
            caller_after["find_footage"] != caller_before["find_footage"]:
        raise RuntimeError(f"FIND benchmark changed registration tables: {caller_before} -> {caller_after}")

    result = {
        "status": STATUS, "evaluator_version": EVALUATOR_VERSION,
        "dataset": {"version": manifest.get("dataset_version"), "seed": manifest.get("seed"),
                    "generator_version": manifest.get("generator_version"),
                    "content_fingerprint_sha256": manifest.get("content_fingerprint_sha256"),
                    "status": manifest.get("status")},
        "settings": {"function": "services.find.finder_engine.search_object_in_video" if search_fn is None
                     else getattr(search_fn, "__name__", "custom"),
                     "sample_every_n_frames": stride, "min_confidence": min_confidence, "tracker": tracker,
                     "track_continuous": track_continuous, "motion_gating": motion_gating, "allow_proxy": False,
                     "enforce_integrity": False, "iou_threshold": IOU_THRESHOLD,
                     "note": "UI defaults: stride 5, min_confidence 0.25, track_continuous False, no proxy. "
                             "Footage integrity check is skipped because benchmark clips are never registered; "
                             "each clip's sha256 is verified against the manifest instead."},
        "environment": _environment(),
        "isolation": {"caller_db_counts_before": caller_before, "caller_db_counts_after": caller_after,
                      "throwaway_db_counts_before": scratch_before, "throwaway_db_counts_after": scratch_after,
                      "registration_tables_unchanged": True,
                      "note": "All search writes went to a throwaway database that is deleted after the run."},
        "total_seconds": round(total_s, 2), "query_mapping_checks": mapping_checks,
        "aggregate": aggregate([e for e in evals if e["classes_evaluated"]]),
        "aggregate_loose_iou_0_3": {
            **aggregate([e for e in loose_evals if e["classes_evaluated"]]),
            "note": "Secondary view at IoU >= 0.3: separates 'found but loosely boxed' from 'missed'. "
                    "The primary metric is IoU >= 0.5."},
        "runs": runs,
    }
    if motion_gating:
        result["settings"]["note"] += (" Motion gating skips unchanged sampled frames, so recall is computed over "
                                       "all sampled frames (skipped frames count as misses).")
    if own_work:
        shutil.rmtree(work, ignore_errors=True)
    return result


def _environment() -> Dict[str, Any]:
    import hashlib
    import platform

    env: Dict[str, Any] = {"python": platform.python_version(), "platform": platform.platform()}
    try:
        import cv2
        import numpy as np

        env.update(opencv=cv2.__version__, numpy=np.__version__)
    except Exception:
        pass
    try:
        import torch

        env["torch"] = torch.__version__
        env["cuda"] = torch.cuda.is_available()
        if torch.cuda.is_available():
            env["gpu"] = torch.cuda.get_device_name(0)
    except Exception:
        pass
    try:
        import ultralytics

        env["ultralytics"] = ultralytics.__version__
    except Exception:
        pass
    try:
        from services.detection.yolo_detector import _weights_path

        wp = Path(_weights_path())
        env["model"] = wp.name
        env["model_sha256"] = hashlib.sha256(wp.read_bytes()).hexdigest()
    except Exception:
        pass
    return env


def write_results(result: Dict[str, Any], data_dir: Path | str) -> Path:
    from evaluation.find_benchmark.generate import check_output_dir

    out = check_output_dir(data_dir)
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    path = out / f"results_{stamp}.json"
    n = 1
    while path.exists():
        path = out / f"results_{stamp}_{n}.json"
        n += 1
    tmp = path.with_suffix(".partial.json")
    tmp.write_text(json.dumps(result, indent=1, default=str), encoding="utf-8")
    os.replace(tmp, path)
    return path


def _print_summary(result: Dict[str, Any]) -> None:
    agg = result["aggregate"]
    print(result["status"])
    st = result["settings"]
    print(f"settings: tracker={st.get('tracker')} stride={st['sample_every_n_frames']} min_conf={st['min_confidence']}")
    print(f"  tracking: {agg.get('tracking')}")
    print(f"total {result['total_seconds']} s; overall {agg['overall']}")
    for c, v in agg["per_class"].items():
        print(f"  {c:<10} P={v['precision']} R={v['recall']} tp={v['tp']} fp={v['fp']} fn={v['fn']}")
    for key, vals in agg["condition_recall"].items():
        print(f"  recall by {key}: " + ", ".join(f"{k}={v['recall']} ({v['tp']}/{v['tp'] + v['fn']})"
                                                for k, v in vals.items()))
    loose = result.get("aggregate_loose_iou_0_3", {}).get("per_class", {})
    for c, v in loose.items():
        print(f"  [IoU>=0.3] {c:<10} P={v['precision']} R={v['recall']} tp={v['tp']} fp={v['fp']} fn={v['fn']}")
    for c, t in agg["timing"].items():
        print(f"  timing {c}: {t}")
    bad = [m for m in result["query_mapping_checks"] if not m.get("correct")]
    print(f"  query mapping checks: {len(result['query_mapping_checks']) - len(bad)}/"
          f"{len(result['query_mapping_checks'])} correct" + (f"; wrong: {bad}" if bad else ""))
    for r in result["runs"]:
        print(f"  {r['clip_id']} '{r['query']}': {r['mapping_kind']} {r['analysis_status']} "
              f"n={r['total_appearances']} first={r['first_seen_sec']} last={r['last_seen_sec']} "
              f"R={r['evaluation']['overall']['recall']} P={r['evaluation']['overall']['precision']} "
              f"{r['seconds']}s VRAM={r['peak_vram_reserved_mb']}MB")


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="Score / run FIND on the SYNTHETIC find_v1 benchmark.")
    ap.add_argument("--data", default=str(DEFAULT_DATA))
    ap.add_argument("--run", action="store_true", help="run the current FIND search on every clip (isolated)")
    ap.add_argument("--stride", type=int, default=5)
    ap.add_argument("--min-conf", type=float, default=0.25)
    ap.add_argument("--motion-gating", action="store_true")
    ap.add_argument("--track-continuous", action="store_true")
    ap.add_argument("--trackers", default="bytetrack",
                    help="comma-separated trackers from yolo_detector.TRACKERS; one result file per tracker")
    ap.add_argument("--clips", default="")
    ap.add_argument("--predictions", help="JSON list of FIND appearances to score against --clip")
    ap.add_argument("--clip")
    args = ap.parse_args(argv)
    clip_ids = [c.strip() for c in args.clips.split(",") if c.strip()] or None

    if args.run:
        tmp_root = Path(tempfile.mkdtemp(prefix="trace_find_bench_env_"))
        try:
            isolate_environment(tmp_root)
            os.environ.setdefault("CRIME_AI_LOG_LEVEL", "WARNING")
            if str(ROOT) not in sys.path:
                sys.path.insert(0, str(ROOT))
            from storage import db_manager

            db_manager.init_database()     # the throwaway caller DB gets real tables, so before/after counts mean something
            summary = []
            for tracker in [t.strip() for t in args.trackers.split(",") if t.strip()]:
                result = run_benchmark(args.data, stride=args.stride, min_confidence=args.min_conf,
                                       motion_gating=args.motion_gating, track_continuous=args.track_continuous,
                                       clip_ids=clip_ids, work_dir=tmp_root / f"work_{tracker}", tracker=tracker)
                result["isolation"]["process_environment"] = {
                    "temp_root": str(tmp_root), "deleted_after_run": True,
                    "master_db": os.environ["TRACE_AI_MASTER_DB"]}
                path = write_results(result, args.data)
                _print_summary(result)
                print(f"results: {path}")
                agg = result["aggregate"]
                summary.append({"tracker": tracker, "results_file": path.name, "overall": agg["overall"],
                                "tracking": agg["tracking"], "total_seconds": result["total_seconds"]})
            if len(summary) > 1:
                print("tracker comparison (same clips, same detector, same settings):")
                for row in summary:
                    o = row["overall"]
                    print(f"  {row['tracker']:<10} P={o['precision']} R={o['recall']} tp={o['tp']} fp={o['fp']} "
                          f"fn={o['fn']} extra_ids={row['tracking']['extra_track_ids']} {row['total_seconds']}s")
        finally:
            shutil.rmtree(tmp_root, ignore_errors=True)
        return 0

    if args.predictions and args.clip:
        manifest = load_manifest(args.data)
        clip = next(c for c in manifest["clips"] if c["clip_id"] == args.clip)
        preds = json.loads(Path(args.predictions).read_text(encoding="utf-8"))
        print(json.dumps(evaluate_clip(load_gt(args.data, clip), preds, sample_stride=args.stride), indent=1))
        return 0
    ap.print_help()
    return 2


if __name__ == "__main__":
    sys.exit(main())
