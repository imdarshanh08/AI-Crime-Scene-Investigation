"""Module 3: Camera Blind-Spot & Evidence Gap Analyzer Engine.

Audits surveillance coverage, temporal recording continuity, and unmonitored blind spots:
- Frame & timestamp continuity scanning across all registered cameras
- Detection of camera outages, blackouts, and dropped recording intervals
- Unmonitored transit gap calculation between camera transitions
- Generation of forensic investigation gap reports
- Strictly grounded in recorded timebases without inventing uncalibrated FoVs
"""

from __future__ import annotations

import logging
from dataclasses import asdict, dataclass
from datetime import datetime, timedelta
from typing import Any, Dict, List, Optional

from storage.db_manager import (
    assert_investigation_exists,
    get_sources_for_case,
    log_investigator_action,
    save_coverage_gaps,
)

logger = logging.getLogger(__name__)


@dataclass
class CoverageGap:
    gap_id: str
    camera_id: str
    source_id: str
    start_sec: float
    end_sec: float
    gap_type: str  # RECORDING_OUTAGE, UNMONITORED_TRANSIT, BLACKOUT_FRAME_CLUSTER, MISSING_COVERAGE
    severity: str  # LOW, MEDIUM, HIGH, CRITICAL
    explanation: str
    investigation_id: str = "INV-2026-HQ-0941"


def _latest_exam(source: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    try:
        from storage import forensic_store

        ex = forensic_store.latest_for_hash(source.get("sha256_hash") or "")
        return ex if ex and ex.get("status") == "COMPLETED" else None
    except Exception:
        return None


def audit_source_continuity(sources: List[Dict[str, Any]]) -> List[CoverageGap]:
    """Recording interruptions measured from real data only.

    * Inside a recording: missing time (timestamp gaps) and blank/obstructed view, as
      measured by the Digital Forensics Core examination of that file.
    * Between recordings of the same camera: the real gap between one file's end and the
      next file's verified start time. Without verified start times the gap is unknown
      and is reported as not assessable, never estimated.
    """
    gaps: List[CoverageGap] = []
    cam_sources: Dict[str, List[Dict[str, Any]]] = {}
    for s in sources:
        if s.get("modality", "CCTV") != "CCTV":
            continue
        cam_sources.setdefault(s.get("camera_id") or "UNASSIGNED", []).append(s)

    for cam_id, s_list in cam_sources.items():
        for s in s_list:
            ex = _latest_exam(s)
            if not ex:
                continue
            from storage import forensic_store

            findings = forensic_store.get_findings(ex["exam_id"])
            for f in findings.itertuples():
                if f.kind in ("PRESENTATION_GAP", "VIEW_OBSTRUCTED_OR_BLANK"):
                    gaps.append(CoverageGap(
                        gap_id=f"GAP-{s['source_id'][:6]}-{f.finding_id[-4:]}", camera_id=cam_id,
                        source_id=s["source_id"], start_sec=round(float(f.t_start or 0), 2),
                        end_sec=round(float(f.t_end or f.t_start or 0), 2),
                        gap_type="RECORDING_OUTAGE" if f.kind == "PRESENTATION_GAP" else "BLACKOUT_FRAME_CLUSTER",
                        severity="HIGH" if f.strength == "strong" else "MEDIUM",
                        explanation=f"{f.explanation} (forensic examination {ex['exam_id']})"))

        anchored = []
        for s in s_list:
            try:
                start_dt = datetime.fromisoformat((s.get("recorded_start") or "").strip())
            except ValueError:
                continue
            anchored.append((start_dt, s))
        anchored.sort(key=lambda x: x[0])
        for (a_start, a), (b_start, b) in zip(anchored, anchored[1:]):
            a_end = a_start + timedelta(seconds=float(a.get("duration_seconds") or 0))
            gap_s = (b_start - a_end).total_seconds()
            if gap_s > 1.0:
                gaps.append(CoverageGap(
                    gap_id=f"GAP-{cam_id}-{a['source_id'][:6]}-{b['source_id'][:6]}", camera_id=cam_id,
                    source_id=b["source_id"], start_sec=0.0, end_sec=round(gap_s, 2), gap_type="MISSING_COVERAGE",
                    severity="HIGH" if gap_s >= 60 else "MEDIUM",
                    explanation=(f"No recording from {cam_id} between {a_end:%Y-%m-%d %H:%M:%S} (end of "
                                 f"{a['source_name']}) and {b_start:%H:%M:%S} (start of {b['source_name']}): "
                                 f"{gap_s:.0f} s without footage. Footage that does not exist is not reconstructed.")))
        unanchored = len(s_list) - len(anchored)
        if len(s_list) > 1 and unanchored:
            gaps.append(CoverageGap(
                gap_id=f"GAP-{cam_id}-UNKNOWN", camera_id=cam_id, source_id="", start_sec=0.0, end_sec=0.0,
                gap_type="NOT_ASSESSABLE", severity="LOW",
                explanation=(f"{unanchored} of {len(s_list)} recordings from {cam_id} have no verified start time, so "
                             "gaps between them cannot be measured. Enter start times in Settings.")))
    return gaps


def coverage_timeline(sources: List[Dict[str, Any]]) -> Dict[str, Any]:
    """Wall-clock coverage across cameras (anchored recordings only): windows, overlaps and uncovered periods."""
    windows = []
    for s in sources:
        if s.get("modality", "CCTV") != "CCTV":
            continue
        try:
            start = datetime.fromisoformat((s.get("recorded_start") or "").strip())
        except ValueError:
            continue
        end = start + timedelta(seconds=float(s.get("duration_seconds") or 0))
        windows.append({"camera_id": s.get("camera_id"), "source_name": s.get("source_name"), "start": start, "end": end})
    if not windows:
        return {"windows": [], "uncovered": [], "overlaps": [], "assessable": False}
    windows.sort(key=lambda w: w["start"])
    uncovered, overlaps = [], []
    cur_end = windows[0]["end"]
    for w in windows[1:]:
        if w["start"] > cur_end:
            uncovered.append({"start": cur_end, "end": w["start"], "seconds": (w["start"] - cur_end).total_seconds()})
        elif w["start"] < cur_end:
            overlaps.append({"start": w["start"], "end": min(cur_end, w["end"]),
                             "seconds": (min(cur_end, w["end"]) - w["start"]).total_seconds()})
        cur_end = max(cur_end, w["end"])
    return {"windows": windows, "uncovered": uncovered, "overlaps": overlaps, "assessable": True}


def audit_cross_camera_transit_gaps(
    investigation_id: Optional[str] = None,
    allowed_sources: Optional[set] = None,
) -> List[CoverageGap]:
    """Blind spots between cameras, from cross-camera associations within one investigation.

    Fails closed if no investigation/source scope is provided.
    """
    gaps: List[CoverageGap] = []
    if allowed_sources is None:
        cid = str(investigation_id or "").strip()
        if not cid:
            return gaps
        allowed_sources = {str(s["source_id"]) for s in get_sources_for_case(cid, exclude_test=False)}
    if not allowed_sources:
        return gaps
    try:
        from services.correlation.track_association import get_associations

        assoc = get_associations()
    except Exception:
        return gaps
    if assoc.empty:
        return gaps
    if "source_a" not in assoc.columns or "source_b" not in assoc.columns:
        return gaps
    assoc = assoc[
        assoc["source_a"].astype(str).isin(allowed_sources)
        & assoc["source_b"].astype(str).isin(allowed_sources)
    ]
    if assoc.empty:
        return gaps
    # Only links an investigator approved, or strong candidates, count as established hand-offs;
    # unreviewed candidates are not evidence of a transit. One record per camera pair.
    usable = assoc[(assoc["review_status"] != "Rejected")
                   & ((assoc["review_status"] == "Approved") | (assoc["band"] == "Strong candidate"))
                   & assoc["time_order"].isin(["a_before_b", "b_before_a"])]
    pairs: Dict[tuple, List] = {}
    for r in usable.itertuples():
        first, second = (r.camera_a, r.camera_b) if r.time_order == "a_before_b" else (r.camera_b, r.camera_a)
        pairs.setdefault((first, second), []).append(r)
    for (first, second), rows in sorted(pairs.items()):
        gaps_s = sorted(float(r.time_gap_seconds or 0) for r in rows)
        shortest = gaps_s[0]
        if shortest <= 2.0:
            continue
        approved = sum(1 for r in rows if r.review_status == "Approved")
        gaps.append(CoverageGap(
            gap_id=f"GAP-TRANSIT-{first}-{second}", camera_id=f"{first} -> {second}", source_id=rows[0].source_b,
            start_sec=0.0, end_sec=round(shortest, 2), gap_type="UNMONITORED_TRANSIT",
            severity="MEDIUM" if shortest < 15 else "HIGH",
            explanation=(f"{len(rows)} cross-camera hand-off(s) from {first} to {second} ({approved} investigator-approved, "
                         f"the rest strong re-ID candidates) take {shortest:.0f}-{gaps_s[-1]:.0f} s. For at least "
                         f"{shortest:.0f} s between these cameras nothing is recorded.")))
    return gaps


def run_coverage_gap_audit(investigation_id: Optional[str] = None) -> Dict[str, Any]:
    """Execute complete surveillance continuity and blind-spot gap audit for one investigation."""
    cid = str(investigation_id or "").strip()
    assert_investigation_exists(cid)
    sources = get_sources_for_case(cid, exclude_test=False)
    allowed_sids = {str(s["source_id"]) for s in sources}

    # 1. Audit single-source recording continuity
    continuity_gaps = audit_source_continuity(sources)

    # 2. Audit inter-camera transit blind spots within this case only
    transit_gaps = audit_cross_camera_transit_gaps(investigation_id=cid, allowed_sources=allowed_sids)

    all_gaps = continuity_gaps + transit_gaps

    # Save to SQLite
    gap_dicts = [asdict(g) for g in all_gaps]
    for g in gap_dicts:
        g["investigation_id"] = cid
    save_coverage_gaps(gap_dicts, replace_investigation=cid)

    log_investigator_action(
        action="CAMERA_COVERAGE_AUDIT",
        entity_type="CoverageAnalyzer",
        entity_id=cid,
        details=f"Audited {len(sources)} sources: {len(all_gaps)} coverage gaps/blind spots flagged",
    )

    # Camera summary stats
    cam_stats: Dict[str, Dict[str, Any]] = {}
    for s in sources:
        c_id = s.get("camera_id", "CAM-01") or "CAM-01"
        dur = float(s.get("duration_seconds", 0.0) or 0.0)
        entry = cam_stats.setdefault(c_id, {"camera_id": c_id, "total_duration": 0.0, "sources": 0, "gaps": 0})
        entry["total_duration"] += dur
        entry["sources"] += 1

    for g in all_gaps:
        c_id = g.camera_id
        if c_id in cam_stats:
            cam_stats[c_id]["gaps"] += 1

    return {
        "investigation_id": cid,
        "total_sources": len(sources),
        "included_sources": [str(s["source_id"]) for s in sources],
        "total_gaps": len(all_gaps),
        "gaps": gap_dicts,
        "camera_stats": list(cam_stats.values()),
    }

