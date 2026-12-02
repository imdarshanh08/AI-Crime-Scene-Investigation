"""Hybrid Incident Correlator & Conflict Detector.

Combines:
- Input A: CCTV Footage (OBSERVED / INFERRED)
- Input B: Text Narrative (HYPOTHETICAL)
- Input C: Voice Narrative (HYPOTHETICAL)

Into a single chronological timeline while preserving each event's source reference
and explicitly flagging cross-source conflicts without silently overwriting any source.
"""

from __future__ import annotations

import math
import uuid
from typing import Any, Dict, List, Tuple

from services.reconstruction.event_schema import (
    EPISTEMIC_HYPOTHETICAL,
    EPISTEMIC_INFERRED,
    EPISTEMIC_OBSERVED,
    SOURCE_CCTV,
    SOURCE_TEXT,
    SOURCE_VOICE,
)
from storage import db_manager


def _dist(a: Dict[str, Any], b: Dict[str, Any]) -> float:
    return math.hypot(
        float(a.get("dest_x", a.get("pos_x", 0.0))) - float(b.get("dest_x", b.get("pos_x", 0.0))),
        float(a.get("dest_z", a.get("pos_z", 0.0))) - float(b.get("dest_z", b.get("pos_z", 0.0))),
    )


def merge_and_detect_conflicts(
    cctv_events: List[Dict[str, Any]] | None = None,
    text_events: List[Dict[str, Any]] | None = None,
    voice_events: List[Dict[str, Any]] | None = None,
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    """Merge multi-source events chronologically and detect explicit cross-source conflicts."""
    combined: List[Dict[str, Any]] = []
    for lst in (cctv_events or [], text_events or [], voice_events or []):
        for item in lst:
            combined.append(dict(item))

    combined.sort(key=lambda e: (float(e.get("timestamp_sec", 0.0)), str(e.get("event_id", ""))))

    conflicts: List[Dict[str, Any]] = []
    opposite_actions = {("enters", "exits"), ("exits", "enters"), ("picks_up", "drops"), ("drops", "picks_up")}

    for i in range(len(combined)):
        for j in range(i + 1, len(combined)):
            a, b = combined[i], combined[j]
            if a.get("source_type") == b.get("source_type"):
                continue
            dt = abs(float(a.get("timestamp_sec", 0.0)) - float(b.get("timestamp_sec", 0.0)))
            if dt > 5.0:
                continue

            act_a = str(a.get("action", "")).lower()
            act_b = str(b.get("action", "")).lower()
            spatial_gap = _dist(a, b)

            reason = ""
            if (act_a, act_b) in opposite_actions:
                reason = f"Action conflict within {dt:.1f}s: {a.get('source_type')} says '{act_a}' vs {b.get('source_type')} says '{act_b}'."
            elif spatial_gap > 5.5 and a.get("location") != "Unspecified area" and b.get("location") != "Unspecified area":
                reason = (
                    f"Spatial discrepancy ({spatial_gap:.1f}m) within {dt:.1f}s: "
                    f"{a.get('source_type')} at '{a.get('location')}' vs {b.get('source_type')} at '{b.get('location')}'."
                )

            if reason:
                cg_id = f"CONFLICT-{uuid.uuid4().hex[:6].upper()}"
                a["conflict_group"] = cg_id
                b["conflict_group"] = cg_id
                conflicts.append({
                    "conflict_id": cg_id,
                    "event_a_id": a["event_id"],
                    "event_b_id": b["event_id"],
                    "source_a": a.get("source_type"),
                    "source_b": b.get("source_type"),
                    "timestamp_sec": round((float(a.get("timestamp_sec", 0.0)) + float(b.get("timestamp_sec", 0.0))) / 2.0, 2),
                    "description": reason,
                })

    return combined, conflicts


def save_reconstruction_session(
    title: str,
    mode: str,
    scene_type: str,
    scene_config: Dict[str, Any],
    events: List[Dict[str, Any]],
    conflicts: List[Dict[str, Any]],
    narrative_text: str = "",
    voice_transcript_orig: str = "",
    voice_transcript_en: str = "",
    voice_language: str = "",
    recon_id: str | None = None,
    investigation_id: str = "",
) -> str:
    """Persist a Hybrid 3D Reconstruction session and all its events into SQLite."""
    payload = {
        "recon_id": recon_id,
        "investigation_id": investigation_id,
        "title": title,
        "mode": mode,
        "scene_type": scene_type,
        "scene_config": scene_config,
        "is_approximate_geometry": bool(scene_config.get("is_approximate_geometry", True)),
        "narrative_text": narrative_text,
        "voice_transcript_orig": voice_transcript_orig,
        "voice_transcript_en": voice_transcript_en,
        "voice_language": voice_language,
        "conflicts": conflicts,
    }
    return db_manager.save_hybrid_reconstruction(payload, events)
