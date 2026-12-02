"""Track-level cross-camera association with explainable, calibrated decisions.

Pipeline
1. Track embeddings: up to MAX_CROPS crops per ByteTrack track (highest confidence,
   spread over the track), preferring unannotated keyframes; OSNet embedding per crop,
   averaged and L2-normalised. Cached in `track_embeddings`.
2. Candidate pairs: tracks of the *same class* on *different cameras*.
3. Evidence per pair: appearance cosine similarity (primary), colour-histogram
   similarity (reported for context), and timing on a comparable clock checked against
   the camera-pair transit window (`camera_transitions`, default 0..CROSS_CAMERA_MAX_GAP_S).
4. Decision band (thresholds measured on Market-1501, see outputs/evaluation/reid):
     similarity >= STRONG (0.70, precision 0.92 on Market-1501)  -> Strong candidate
     REVIEW (0.60) <= similarity < STRONG                         -> Needs review
   Downgrades: non-person classes (OSNet not validated) and unknown timing are never
   "Strong"; timing outside the transit window becomes "Timing conflict".
   Class or time window alone never creates a link.
5. Investigator review (Approved / Rejected / Flagged) is preserved across re-runs.

Baselines for evaluation (`baseline_pairs`): the earlier time+class rule and a colour-
histogram rule, so improvements can be measured on labelled data.
"""

from __future__ import annotations

import hashlib
from datetime import datetime
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from core.config import CROSS_CAMERA_MAX_GAP_S, get_logger
from core.timebase import Timebase
from services.correlation import reid
from services.evidence_graph import appearance
from storage import db_manager

log = get_logger("association")

STRONG_THRESHOLD = 0.70
REVIEW_THRESHOLD = 0.60
COLOUR_BASELINE_THRESHOLD = 0.55   # best-F1 threshold for histograms on Market-1501
MAX_CROPS = 8
VALIDATED_CLASSES = {"person"}      # OSNet is a person re-ID model


def _now() -> str:
    return datetime.now().astimezone().strftime("%Y-%m-%d %H:%M:%S %Z")


def _assoc_id(a: Tuple[str, str], b: Tuple[str, str]) -> str:
    key = "|".join(sorted([f"{a[0]}:{a[1]}", f"{b[0]}:{b[1]}"]))
    return "ASSOC-" + hashlib.sha256(key.encode()).hexdigest()[:12].upper()


def _is_tracked(t: str) -> bool:
    return bool(t) and t not in ("Untracked", "Not applicable", "nan", "None")


def full_crop(evidence_path: str, bbox_str: str) -> Tuple[Optional[np.ndarray], bool]:
    """Whole bounding-box crop for re-ID. Returns (crop, came_from_raw_frame)."""
    import cv2
    from pathlib import Path

    if not evidence_path:
        return None, False
    raw = appearance._raw_frame_path(evidence_path)
    img = cv2.imread(raw)
    if img is None:
        return None, False
    box = appearance.parse_bbox(bbox_str)
    if box is None:
        return None, False
    h, w = img.shape[:2]
    x1, y1, x2, y2 = max(0, box[0]), max(0, box[1]), min(w, box[2]), min(h, box[3])
    if x2 - x1 < 8 or y2 - y1 < 16:
        return None, False
    return img[y1:y2, x1:x2].copy(), raw != evidence_path and Path(raw).is_file()


# ---------------------------------------------------------------------------
# Tracks and embeddings
# ---------------------------------------------------------------------------
def tracks_table(observations: Optional[pd.DataFrame] = None) -> pd.DataFrame:
    """One row per (source, track): camera, class, time span, member rows."""
    obs = observations if observations is not None else db_manager.get_all_observations_df(modality="CCTV")
    if obs.empty:
        return pd.DataFrame()
    obs = obs[(obs["Modality"] == "CCTV") & obs["Track ID"].map(_is_tracked)]
    rows = []
    for (sid, tid), g in obs.groupby(["Source ID", "Track ID"]):
        t = pd.to_numeric(g["Timestamp (seconds)"], errors="coerce")
        rows.append({
            "source_id": sid, "track_id": tid, "camera_id": g["Camera ID"].iloc[0],
            "object_class": g["Object"].mode().iloc[0], "t_start": float(t.min()), "t_end": float(t.max()),
            "n_obs": len(g), "best_obs": g.loc[pd.to_numeric(g["Confidence"], errors="coerce").idxmax(), "Observation ID"],
        })
    return pd.DataFrame(rows)


def _select_rows(g: pd.DataFrame, k: int) -> pd.DataFrame:
    g = g.assign(_c=pd.to_numeric(g["Confidence"], errors="coerce")).sort_values("Timestamp (seconds)")
    if len(g) <= k:
        return g
    # Spread across the track: split into k time bins, take the most confident in each.
    bins = np.array_split(np.arange(len(g)), k)
    return pd.concat([g.iloc[b].nlargest(1, "_c") for b in bins if len(b)])


def compute_track_embeddings(backbone: str = reid.DEFAULT_BACKBONE, recompute: bool = False,
                             progress=None, investigation_id: Optional[str] = None) -> Dict[str, int]:
    obs = db_manager.get_all_observations_df(modality="CCTV", investigation_id=investigation_id)
    scope = None
    if investigation_id:
        scope = {s["source_id"] for s in db_manager.get_sources_for_case(investigation_id, exclude_test=False)}
    if obs.empty:
        return {"tracks": 0, "embedded": 0, "skipped": 0}
    obs = obs[obs["Track ID"].map(_is_tracked)]
    live = set(zip(obs["Source ID"], obs["Track ID"]))
    with db_manager.get_db_connection() as conn:
        # Drop embeddings of tracks that no longer exist (re-runs, merged duplicates, deletions).
        for r in conn.execute("SELECT source_id, track_id FROM track_embeddings").fetchall():
            if (r["source_id"], r["track_id"]) not in live and (scope is None or r["source_id"] in scope):
                conn.execute("DELETE FROM track_embeddings WHERE source_id = ? AND track_id = ?",
                             (r["source_id"], r["track_id"]))
        done = {(r["source_id"], r["track_id"]) for r in conn.execute(
            "SELECT source_id, track_id FROM track_embeddings WHERE backbone = ?", (backbone,)).fetchall()}
    groups = list(obs.groupby(["Source ID", "Track ID"]))
    embedded = skipped = 0
    for i, ((sid, tid), g) in enumerate(groups, 1):
        if progress:
            progress(i / max(len(groups), 1), f"Embedding track {i}/{len(groups)}")
        if (sid, tid) in done and not recompute:
            continue
        crops, raw_count = [], 0
        for _, r in _select_rows(g, MAX_CROPS).iterrows():
            crop, is_raw = full_crop(r.get("Evidence Path") or "", r.get("Bounding Box") or "")
            if crop is not None:
                crops.append(crop)
                raw_count += int(is_raw)
        if not crops:
            skipped += 1
            continue
        vec = reid.mean_embedding(reid.embed_crops(crops, backbone))
        with db_manager.get_db_connection() as conn:
            conn.execute("""
                INSERT INTO track_embeddings (source_id, track_id, backbone, n_crops, raw_crops, vector, created_at)
                VALUES (?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(source_id, track_id, backbone) DO UPDATE SET
                    n_crops = excluded.n_crops, raw_crops = excluded.raw_crops,
                    vector = excluded.vector, created_at = excluded.created_at
            """, (sid, tid, backbone, len(crops), raw_count, vec.astype(np.float32).tobytes(), _now()))
        embedded += 1
    return {"tracks": len(groups), "embedded": embedded, "skipped": skipped}


def load_embeddings(backbone: str = reid.DEFAULT_BACKBONE) -> Dict[Tuple[str, str], Dict[str, Any]]:
    with db_manager.get_db_connection() as conn:
        rows = conn.execute("SELECT * FROM track_embeddings WHERE backbone = ?", (backbone,)).fetchall()
    return {(r["source_id"], r["track_id"]): {"vector": np.frombuffer(r["vector"], dtype=np.float32),
                                              "n_crops": r["n_crops"], "raw_crops": r["raw_crops"]} for r in rows}


# ---------------------------------------------------------------------------
# Transit constraints
# ---------------------------------------------------------------------------
def get_transitions(investigation_id: Optional[str] = None) -> pd.DataFrame:
    """Investigation-scoped camera transit windows (fails closed without investigation_id)."""
    cols = ["camera_a", "camera_b", "min_seconds", "max_seconds", "overlapping_views", "notes", "updated_at"]
    cid = str(investigation_id or "").strip()
    if not cid:
        return pd.DataFrame(columns=cols)
    with db_manager.get_db_connection() as conn:
        has_tbl = conn.execute(
            "SELECT 1 FROM sqlite_master WHERE type='table' AND name='case_camera_transitions'"
        ).fetchone()
        if not has_tbl:
            return pd.DataFrame(columns=cols)
        return pd.read_sql_query(
            "SELECT camera_a, camera_b, min_seconds, max_seconds, overlapping_views, notes, updated_at "
            "FROM case_camera_transitions WHERE investigation_id = ? ORDER BY camera_a, camera_b",
            conn,
            params=(cid,),
        )


def save_transition(
    camera_a: str,
    camera_b: str,
    min_s: float,
    max_s: float,
    overlapping: bool,
    notes: str = "",
    *,
    investigation_id: Optional[str] = None,
) -> None:
    cid = str(investigation_id or "").strip()
    if not cid:
        raise ValueError("Investigation ID is required to save camera transit windows.")
    if camera_a == camera_b:
        raise ValueError("Choose two different cameras.")
    if max_s < min_s:
        raise ValueError("Maximum transit time must be >= minimum.")
    db_manager.assert_camera_in_case(camera_a, cid)
    db_manager.assert_camera_in_case(camera_b, cid)
    a, b = sorted([camera_a, camera_b])
    now = _now()
    with db_manager.get_db_connection() as conn:
        has_tbl = conn.execute(
            "SELECT 1 FROM sqlite_master WHERE type='table' AND name='case_camera_transitions'"
        ).fetchone()
        if not has_tbl:
            raise RuntimeError("Migration 20 (case_camera_transitions) is not applied; cannot write transitions.")
        conn.execute("""
            INSERT INTO case_camera_transitions (
                investigation_id, camera_a, camera_b, min_seconds, max_seconds, overlapping_views, notes, updated_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT(investigation_id, camera_a, camera_b) DO UPDATE SET
                min_seconds = excluded.min_seconds,
                max_seconds = excluded.max_seconds,
                overlapping_views = excluded.overlapping_views,
                notes = excluded.notes,
                updated_at = excluded.updated_at
        """, (cid, a, b, float(min_s), float(max_s), int(overlapping), notes, now))
    db_manager.log_investigator_action("Camera transit window set", "CameraPair", f"{cid}:{a}<->{b}",
                                       f"{min_s}-{max_s}s, overlapping views={overlapping}")


def _window(transitions: Dict[Tuple[str, str], Dict], cam_a: str, cam_b: str) -> Dict:
    return transitions.get(tuple(sorted([cam_a, cam_b])),
                           {"min_seconds": 0.0, "max_seconds": CROSS_CAMERA_MAX_GAP_S, "overlapping_views": 0,
                            "configured": False})


# ---------------------------------------------------------------------------
# Scoring
# ---------------------------------------------------------------------------
def _timing(tb: Timebase, a: Dict, b: Dict, window: Dict) -> Dict[str, Any]:
    cmp = tb.compare_intervals(a["source_id"], a["t_start"], a["t_end"], b["source_id"], b["t_start"], b["t_end"])
    if cmp is None:
        return {"order": "unknown", "gap": None, "basis": "", "ok": None,
                "text": "timing not comparable (a recording lacks a verified start time)"}
    order, secs, basis = cmp
    if order == "overlaps":
        ok = bool(window["overlapping_views"]) if window.get("configured", True) else None
        text = (f"seen simultaneously for {secs:.1f}s ({basis}); "
                + ("these cameras are marked as overlapping views" if ok else
                   "unconfigured camera-pair overlap (unverified)" if not window.get("configured", True) else
                   "only possible if the fields of view overlap (not configured)"))
        return {"order": order, "gap": -secs, "basis": basis, "ok": ok, "configured": bool(window.get("configured", True)), "text": text}
    if not window.get("configured", True):
        first, second = ("A", "B") if order == "a_before_b" else ("B", "A")
        text = (f"{second} appears {secs:.1f}s after {first} leaves ({basis}); "
                "no configured camera-pair transit window (unverified)")
        return {"order": order, "gap": secs, "basis": basis, "ok": None, "configured": False, "text": text}
    ok = window["min_seconds"] <= secs <= window["max_seconds"]
    first, second = ("A", "B") if order == "a_before_b" else ("B", "A")
    text = (f"{second} appears {secs:.1f}s after {first} leaves ({basis}); configured transit window "
            f"{window['min_seconds']:.0f}-{window['max_seconds']:.0f}s "
            + ("satisfied" if ok else "violated"))
    return {"order": order, "gap": secs, "basis": basis, "ok": ok, "configured": True, "text": text}


def _band(sim: float, cls: str, timing: Dict) -> Optional[str]:
    if sim < REVIEW_THRESHOLD:
        return None
    if timing["ok"] is False:
        return "Timing conflict"
    if sim >= STRONG_THRESHOLD and cls in VALIDATED_CLASSES and timing["ok"] is True:
        return "Strong candidate"
    return "Needs review"


def score_pairs(tracks: pd.DataFrame, embeddings: Dict, tb: Timebase, transitions: Dict) -> List[Dict[str, Any]]:
    """All same-class, cross-camera track pairs with their evidence (no thresholding)."""
    out = []
    recs = tracks.to_dict("records")
    for i, a in enumerate(recs):
        for b in recs[i + 1:]:
            if a["camera_id"] == b["camera_id"] or a["object_class"] != b["object_class"]:
                continue
            ea, eb = embeddings.get((a["source_id"], a["track_id"])), embeddings.get((b["source_id"], b["track_id"]))
            sim = float(ea["vector"] @ eb["vector"]) if ea is not None and eb is not None else None
            timing = _timing(tb, a, b, _window(transitions, a["camera_id"], b["camera_id"]))
            out.append({"a": a, "b": b, "appearance": sim, "timing": timing})
    return out


def _colour_similarity(a: Dict, b: Dict, obs_by_id: Dict[str, Dict]) -> Optional[float]:
    ra, rb = obs_by_id.get(a["best_obs"]), obs_by_id.get(b["best_obs"])
    if not ra or not rb:
        return None
    ca, _ = full_crop(ra.get("Evidence Path") or "", ra.get("Bounding Box") or "")
    cb, _ = full_crop(rb.get("Evidence Path") or "", rb.get("Bounding Box") or "")
    if ca is None or cb is None:
        return None
    return float(reid.bhattacharyya_similarity(reid.hs_histograms([ca]), reid.hs_histograms([cb]))[0, 0])


def generate_associations(backbone: str = reid.DEFAULT_BACKBONE, progress=None, *,
                          investigation_id: str) -> Dict[str, int]:
    """Embed tracks, score candidate pairs within one investigation and upsert proposals.

    Keeps human decisions, and never creates or removes a proposal outside the investigation.
    """
    if not investigation_id or not db_manager.get_investigation(investigation_id):
        raise ValueError("Select an investigation before looking for associations.")
    stats = compute_track_embeddings(backbone, progress=progress, investigation_id=investigation_id)
    sources = db_manager.get_sources_for_case(investigation_id, exclude_test=False)
    case_sources = {s["source_id"] for s in sources}
    tb = Timebase.from_sources(sources)
    obs = db_manager.get_all_observations_df(modality="CCTV", investigation_id=investigation_id)
    tracks = tracks_table(obs)
    if tracks.empty:
        return {**stats, "pairs": 0, "proposals": 0}
    transitions = {(r["camera_a"], r["camera_b"]): {**r, "configured": True}
                   for r in get_transitions(investigation_id=investigation_id).to_dict("records")}
    obs_by_id = {r["Observation ID"]: r for r in obs.to_dict("records")}
    scored = score_pairs(tracks, load_embeddings(backbone), tb, transitions)
    proposals = 0
    now = _now()
    keep_ids = set()
    with db_manager.get_db_connection() as conn:
        for p in scored:
            if p["appearance"] is None:
                continue
            a, b, t = p["a"], p["b"], p["timing"]
            band = _band(p["appearance"], a["object_class"], t)
            if band is None:
                continue
            colour = _colour_similarity(a, b, obs_by_id)
            validated = a["object_class"] in VALIDATED_CLASSES
            parts = [f"Appearance similarity {p['appearance']:.2f} ({backbone} re-ID embedding; on Market-1501, "
                     f"pairs >= {STRONG_THRESHOLD:.2f} had 92% precision)."]
            if not validated:
                parts.append(f"The re-ID model is NOT validated for class '{a['object_class']}', so this needs review.")
            if colour is not None:
                parts.append(f"Colour-histogram similarity {colour:.2f}.")
            parts.append(f"Timing: {t['text']}.")
            parts.append(f"Same class '{a['object_class']}' on {a['camera_id']} and {b['camera_id']}.")
            reasoning = " ".join(parts)
            aid = _assoc_id((a["source_id"], a["track_id"]), (b["source_id"], b["track_id"]))
            keep_ids.add(aid)
            conn.execute("""
                INSERT INTO track_associations (association_id, source_a, track_a, camera_a, source_b, track_b, camera_b,
                    object_class, appearance_similarity, colour_similarity, backbone, time_order, time_gap_seconds,
                    time_basis, transit_ok, band, reasoning, created_at, updated_at)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(association_id) DO UPDATE SET appearance_similarity = excluded.appearance_similarity,
                    colour_similarity = excluded.colour_similarity, backbone = excluded.backbone,
                    time_order = excluded.time_order, time_gap_seconds = excluded.time_gap_seconds,
                    time_basis = excluded.time_basis, transit_ok = excluded.transit_ok, band = excluded.band,
                    reasoning = excluded.reasoning, camera_a = excluded.camera_a, camera_b = excluded.camera_b,
                    updated_at = excluded.updated_at
            """, (aid, a["source_id"], a["track_id"], a["camera_id"], b["source_id"], b["track_id"], b["camera_id"],
                  a["object_class"], p["appearance"], colour, backbone, t["order"], t["gap"], t["basis"],
                  None if t["ok"] is None else int(t["ok"]), band, reasoning, now, now))
            proposals += 1
        # Pending proposals that no longer qualify are withdrawn; reviewed ones are kept as records.
        existing = [r["association_id"] for r in conn.execute(
            "SELECT association_id, source_a, source_b FROM track_associations WHERE review_status = 'Pending'"
        ).fetchall() if r["source_a"] in case_sources and r["source_b"] in case_sources]
        stale = [x for x in existing if x not in keep_ids]
        if stale:
            conn.execute(f"DELETE FROM track_associations WHERE association_id IN ({','.join('?' * len(stale))})", stale)
    db_manager.log_investigator_action("Generated cross-camera associations", "TrackAssociation", investigation_id,
                                       f"{proposals} proposal(s) from {len(scored)} candidate pair(s), backbone {backbone}")
    return {**stats, "pairs": len(scored), "proposals": proposals}


def get_associations() -> pd.DataFrame:
    with db_manager.get_db_connection() as conn:
        return pd.read_sql_query("SELECT * FROM track_associations ORDER BY appearance_similarity DESC", conn)


def review_association(association_id: str, status: str, notes: str = "",
                       investigation_id: Optional[str] = None) -> None:
    if status not in db_manager.REVIEW_STATUSES:
        raise ValueError(f"Invalid status {status}")
    with db_manager.get_db_connection() as conn:
        row = conn.execute("SELECT review_status, source_a, source_b FROM track_associations WHERE association_id = ?",
                           (association_id,)).fetchone()
        if row is None:
            raise ValueError("Association not found")
    ends = (row["source_a"], row["source_b"])
    if status == "Approved" and db_manager.records_span_cases(*ends):
        raise ValueError("A link between two different investigations cannot be approved.")
    if investigation_id is not None:
        owners = db_manager.get_record_cases(ends)
        if any(owners.get(str(end)) != {investigation_id} for end in ends):
            raise ValueError("That association does not belong to the selected investigation.")
    with db_manager.get_db_connection() as conn:
        conn.execute("UPDATE track_associations SET review_status = ?, reviewer_notes = ?, reviewed_at = ? "
                     "WHERE association_id = ?", (status, notes, _now(), association_id))
    db_manager.log_investigator_action(f"Association review: {row['review_status']} -> {status}",
                                       "TrackAssociation", association_id, notes)


# ---------------------------------------------------------------------------
# Baselines (for evaluation only)
# ---------------------------------------------------------------------------
def method_pairs(scored: List[Dict], method: str, obs_by_id: Optional[Dict] = None) -> List[Tuple[str, str]]:
    """Predicted same-object pairs (track keys 'source:track') under a given decision rule."""
    out = []
    for p in scored:
        a, b, t = p["a"], p["b"], p["timing"]
        if method == "time_class":         # the earlier rule: same class + timing within window
            if t.get("configured", True):
                hit = t["ok"] is True
            else:
                hit = (
                    t["order"] not in ("unknown", "overlaps")
                    and t["gap"] is not None
                    and 0.0 <= t["gap"] <= CROSS_CAMERA_MAX_GAP_S
                )
        elif method == "colour":
            c = _colour_similarity(a, b, obs_by_id or {})
            hit = c is not None and c >= COLOUR_BASELINE_THRESHOLD and t["ok"] is not False
        elif method == "reid_any":         # anything the app would surface (strong + review)
            hit = p["appearance"] is not None and _band(p["appearance"], a["object_class"], t) in ("Strong candidate", "Needs review")
        elif method == "reid_strong":
            hit = p["appearance"] is not None and _band(p["appearance"], a["object_class"], t) == "Strong candidate"
        else:
            raise ValueError(method)
        if hit:
            out.append((f"{a['source_id']}:{a['track_id']}", f"{b['source_id']}:{b['track_id']}"))
    return out


def similar_tracks(source_id: str, track_id: str, top_k: int = 8, backbone: str = reid.DEFAULT_BACKBONE) -> pd.DataFrame:
    """Most similar-looking tracks of the same class on *other* cameras (visual query by example)."""
    emb = load_embeddings(backbone)
    query = emb.get((source_id, track_id))
    tracks = tracks_table()
    if query is None or tracks.empty:
        return pd.DataFrame()
    me = tracks[(tracks["source_id"] == source_id) & (tracks["track_id"] == track_id)]
    if me.empty:
        return pd.DataFrame()
    me = me.iloc[0]
    rows = []
    for r in tracks.to_dict("records"):
        if r["camera_id"] == me["camera_id"] or r["object_class"] != me["object_class"]:
            continue
        e = emb.get((r["source_id"], r["track_id"]))
        if e is None:
            continue
        sim = float(query["vector"] @ e["vector"])
        rows.append({**r, "similarity": sim,
                     "band": "Strong" if sim >= STRONG_THRESHOLD else "Review" if sim >= REVIEW_THRESHOLD else "Weak"})
    return pd.DataFrame(rows).sort_values("similarity", ascending=False).head(top_k) if rows else pd.DataFrame()
