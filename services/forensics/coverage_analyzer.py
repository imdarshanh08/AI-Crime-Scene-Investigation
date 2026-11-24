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
from typing import Any, Dict, List, Optional

import pandas as pd

from storage.db_manager import (
    get_all_observations_df,
    get_all_sources,
    get_authenticity_reports,
    get_coverage_gaps,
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


def audit_source_continuity(sources: List[Dict[str, Any]]) -> List[CoverageGap]:
    """Inspect registered video sources per camera to identify recording interruptions."""
    gaps: List[CoverageGap] = []

    # Group sources by camera_id
    cam_sources: Dict[str, List[Dict[str, Any]]] = {}
    for s in sources:
        cam_id = s.get("camera_id", "CAM-01") or "CAM-01"
        cam_sources.setdefault(cam_id, []).append(s)

    for cam_id, s_list in cam_sources.items():
        # Check authenticity reports for internal dropped frame clusters
        for s in s_list:
            s_id = s["source_id"]
            auth_reports = get_authenticity_reports(source_id=s_id)
            if auth_reports:
                rep = auth_reports[0]
                pts_gaps = rep.get("pts_discontinuities", 0)
                if pts_gaps > 0:
                    dur = float(s.get("duration_seconds", 0.0) or 0.0)
                    gaps.append(
                        CoverageGap(
                            gap_id=f"GAP-{cam_id}-{s_id[:6]}-PTS",
                            camera_id=cam_id,
                            source_id=s_id,
                            start_sec=0.0,
                            end_sec=dur,
                            gap_type="STREAM_DISCONTINUITY",
                            severity="MEDIUM" if pts_gaps < 5 else "HIGH",
                            explanation=f"Camera {cam_id} video exhibits {pts_gaps} internal PTS packet discontinuities or missing frame intervals.",
                        )
                    )

        # Check temporal coverage gaps between sequential recordings on same camera
        # If recordings have known start times or durations
        if len(s_list) > 1:
            # Sort by recorded_start if available
            sorted_s = sorted(s_list, key=lambda x: str(x.get("recorded_start", "") or x.get("upload_time", "")))
            for idx in range(len(sorted_s) - 1):
                cur = sorted_s[idx]
                nxt = sorted_s[idx + 1]
                cur_dur = float(cur.get("duration_seconds", 0.0) or 0.0)
                # Flag potential recording restart interval
                gaps.append(
                    CoverageGap(
                        gap_id=f"GAP-{cam_id}-INTER-{idx+1}",
                        camera_id=cam_id,
                        source_id=nxt["source_id"],
                        start_sec=cur_dur,
                        end_sec=cur_dur + 5.0,
                        gap_type="RECORDING_FILE_INTERRUPTION",
                        severity="LOW",
                        explanation=f"Inter-file boundary between sequential recordings on {cam_id}. Unrecorded switchover gap.",
                    )
                )

    return gaps


def audit_cross_camera_transit_gaps() -> List[CoverageGap]:
    """Identify blind spots where tracked subjects disappear between camera FoVs."""
    gaps: List[CoverageGap] = []
    obs_df = get_all_observations_df()

    if obs_df.empty or "track_id" not in obs_df.columns:
        return gaps

    # Filter to tracked entities
    tracked = obs_df[obs_df["track_id"] != "Untracked"].copy()
    if tracked.empty:
        return gaps

    # Group tracks by entity track_id
    grouped = tracked.groupby("track_id")
    gap_idx = 1

    for track_id, group in grouped:
        cams = group["camera_id"].unique()
        if len(cams) > 1:
            # Multi-camera track: inspect handover intervals
            sorted_group = group.sort_values("timestamp_seconds")
            last_cam = None
            last_exit_time = 0.0
            last_source = ""

            for _, row in sorted_group.iterrows():
                cur_cam = row["camera_id"]
                cur_time = float(row["timestamp_seconds"])
                cur_source = str(row["source_id"])

                if last_cam is not None and cur_cam != last_cam:
                    transit_dur = cur_time - last_exit_time
                    if transit_dur > 2.0:
                        # Significant blind spot transit
                        severity = "MEDIUM" if transit_dur < 15.0 else "HIGH"
                        gaps.append(
                            CoverageGap(
                                gap_id=f"GAP-TRANSIT-{gap_idx:03d}",
                                camera_id=f"{last_cam} -> {cur_cam}",
                                source_id=cur_source,
                                start_sec=round(last_exit_time, 2),
                                end_sec=round(cur_time, 2),
                                gap_type="UNMONITORED_TRANSIT",
                                severity=severity,
                                explanation=(
                                    f"Subject [Track {track_id}] transitioned from {last_cam} to {cur_cam} with an "
                                    f"unmonitored blind-spot interval of {transit_dur:.2f} seconds."
                                ),
                            )
                        )
                        gap_idx += 1

                last_cam = cur_cam
                last_exit_time = cur_time
                last_source = cur_source

    return gaps


def run_coverage_gap_audit(investigation_id: str = "INV-2026-HQ-0941") -> Dict[str, Any]:
    """Execute complete surveillance continuity and blind-spot gap audit."""
    sources = get_all_sources()

    # 1. Audit single-source recording continuity
    continuity_gaps = audit_source_continuity(sources)

    # 2. Audit inter-camera transit blind spots
    transit_gaps = audit_cross_camera_transit_gaps()

    all_gaps = continuity_gaps + transit_gaps

    # Save to SQLite
    gap_dicts = [asdict(g) for g in all_gaps]
    save_coverage_gaps(gap_dicts)

    log_investigator_action(
        action="CAMERA_COVERAGE_AUDIT",
        entity_type="CoverageAnalyzer",
        entity_id=investigation_id,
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
        "investigation_id": investigation_id,
        "total_sources": len(sources),
        "total_gaps": len(all_gaps),
        "gaps": gap_dicts,
        "camera_stats": list(cam_stats.values()),
    }

