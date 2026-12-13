"""Hybrid Incident Correlator & Conflict Detector.

Combines:
- Input A: CCTV Footage (ESTIMATED projected positions; the pixels are OBSERVED; links INFERRED)
- Input B: Text Narrative (HYPOTHETICAL)
- Input C: Voice Narrative (HYPOTHETICAL)

Into a single chronological timeline while preserving each event's source reference
and explicitly flagging cross-source conflicts (typed: TIME_BASIS_UNSYNCHRONISED,
SCENE_SETTING, ENTITY_CLASS, PROXIMITY_NOT_INTERACTION, ACTION_CONFLICT,
SPATIAL_DISCREPANCY) without silently overwriting any source.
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


CONFLICT_TYPES = ("TIME_BASIS_UNSYNCHRONISED", "SCENE_SETTING", "ENTITY_CLASS", "PROXIMITY_NOT_INTERACTION",
                  "ACTION_CONFLICT", "SPATIAL_DISCREPANCY")
_VEHICLE_WORDS = {"car", "truck", "bus", "motorcycle", "bicycle", "vehicle", "train", "boat"}


def _conflict(ctype: str, severity: str, description: str, a: Dict[str, Any] | None = None,
              b: Dict[str, Any] | None = None, t: float | None = None, **extra: Any) -> Dict[str, Any]:
    if t is None:
        ts = [float(x.get("timestamp_sec", 0.0)) for x in (a, b) if x]
        t = round(sum(ts) / len(ts), 2) if ts else 0.0
    return {"conflict_id": f"CONFLICT-{uuid.uuid4().hex[:6].upper()}", "conflict_type": ctype, "severity": severity,
            "event_a_id": (a or {}).get("event_id", ""), "event_b_id": (b or {}).get("event_id", ""),
            "source_a": (a or {}).get("source_type", ""), "source_b": (b or {}).get("source_type", ""),
            "timestamp_sec": t, "description": description, **extra}


def _mark(ev: Dict[str, Any], cid: str) -> None:
    cur = str(ev.get("conflict_group") or "")
    ev["conflict_group"] = cid if not cur else (cur if cid in cur.split(",") else f"{cur},{cid}")


def _is_vehicle(ev: Dict[str, Any]) -> bool:
    if str(ev.get("entity_type") or "").lower() == "vehicle":
        return True
    return str(ev.get("object_class") or "").lower() in _VEHICLE_WORDS


def _cls(ev: Dict[str, Any]) -> str:
    from services.reconstruction.scene_spec import legacy_object_class

    return legacy_object_class(ev)


def merge_and_detect_conflicts(
    cctv_events: List[Dict[str, Any]] | None = None,
    text_events: List[Dict[str, Any]] | None = None,
    voice_events: List[Dict[str, Any]] | None = None,
    scene_config: Dict[str, Any] | None = None,
    time_aligned: bool = False,
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    """Merge multi-source events chronologically and detect explicit cross-source conflicts.

    Nothing is overwritten or dropped: each conflict is listed (with conflict_type and severity)
    and the events involved carry its id in conflict_group.

    TIME_BASIS_UNSYNCHRONISED  narrative times (clause order / stated clock) and recording times
        are separate clocks; unless the investigator declares them aligned (time_aligned=True),
        timing comparisons between them are not made and every narrative event is flagged.
    SCENE_SETTING  vehicles (or outdoor classes) in an indoor preset (basis absent); and, regardless of
        the preset, a narrative that places events indoors while the CCTV classes suggest an outdoor
        scene, or the reverse (basis "narrative_vs_cctv").
    ENTITY_CLASS   one entity with different classes across sources; a narrated vehicle actor
        while the selected CCTV shows no vehicle.
    PROXIMITY_NOT_INTERACTION  (warning) a vehicle and a person drawn close together at the
        same time: converging positions are not a collision and never become an event.
    ACTION_CONFLICT / SPATIAL_DISCREPANCY  (only with aligned clocks) opposite actions or
        far-apart positions within 5 s.
    """
    import re

    from services.reconstruction.scene_builder import (OUTDOOR_EVIDENCE_CLASSES, SETTING_INDOOR, SETTING_OUTDOOR,
                                                       narrative_setting_cues, preset_setting, suggest_setting)
    from services.reconstruction.spec_validation import proximity_warnings

    combined: List[Dict[str, Any]] = []
    for lst in (cctv_events or [], text_events or [], voice_events or []):
        for item in lst:
            combined.append(dict(item))

    combined.sort(key=lambda e: (float(e.get("timestamp_sec", 0.0)), str(e.get("event_id", ""))))
    conflicts: List[Dict[str, Any]] = []
    cctv = [e for e in combined if e.get("source_type") == SOURCE_CCTV]
    narr = [e for e in combined if e.get("source_type") in (SOURCE_TEXT, SOURCE_VOICE)]

    # ---- time basis ----
    if cctv and narr and not time_aligned:
        c = _conflict("TIME_BASIS_UNSYNCHRONISED", "conflict",
                      "Narrative times (clause order or stated clock) and CCTV recording times are separate clocks "
                      "that have not been aligned; narrative events are placed on the recording timeline only "
                      "illustratively and no timing comparison between the sources is made.",
                      t=0.0, affected=len(narr))
        conflicts.append(c)
        for e in narr:
            _mark(e, c["conflict_id"])

    # ---- scene setting ----
    if scene_config is not None:
        setting = scene_config.get("setting") or preset_setting(str(scene_config.get("scene_type") or "Room"))["setting"]
        if setting == SETTING_INDOOR:
            veh = [e for e in combined if _is_vehicle(e)]
            outdoor_cls = sorted({_cls(e) for e in cctv if _cls(e) in OUTDOOR_EVIDENCE_CLASSES})
            if veh or outdoor_cls:
                kinds = sorted({_cls(e) for e in veh} | set(outdoor_cls))
                c = _conflict("SCENE_SETTING", "conflict",
                              f"The selected preset '{scene_config.get('scene_type')}' is indoor, but the events include "
                              f"{', '.join(kinds)} (vehicles / outdoor classes). Choose an outdoor preset or 'No layout'; "
                              "a vehicle will not be drawn inside an indoor layout without a recorded override.",
                              t=0.0, classes=kinds, affected=len(veh))
                conflicts.append(c)
                for e in veh:
                    _mark(e, c["conflict_id"])

    # ---- narrative setting vs CCTV-derived setting (independent of the chosen preset) ----
    if cctv and narr:
        cues = narrative_setting_cues(str(e.get("source_ref") or "") for e in narr)
        cctv_setting = suggest_setting([_cls(e) for e in cctv])
        clash = ((cctv_setting["setting"] == SETTING_OUTDOOR and cues["indoor"]) or
                 (cctv_setting["setting"] == SETTING_INDOOR and cues["setting"] == SETTING_OUTDOOR))
        if clash:
            words = cues["indoor"] if cctv_setting["setting"] == SETTING_OUTDOOR else cues["outdoor"]
            hit = [e for e in narr if any(re.search(rf"\b{re.escape(w)}\b", str(e.get("source_ref") or "").lower())
                                          for w in words)]
            c = _conflict("SCENE_SETTING", "conflict",
                          f"The narrative places events {'indoors' if cctv_setting['setting'] == SETTING_OUTDOOR else 'outdoors'} "
                          f"({', '.join(words)}), but the selected CCTV suggests an {cctv_setting['setting']} scene "
                          f"({cctv_setting['basis']}; INFERRED from detected classes). The narrative may describe another "
                          "place or time; the sources are kept separate and neither is overridden.",
                          t=0.0, basis="narrative_vs_cctv", narrative_setting=cues, cctv_setting=cctv_setting["setting"],
                          affected=len(hit))
            conflicts.append(c)
            for e in hit:
                _mark(e, c["conflict_id"])

    # ---- entity class ----
    by_ent: Dict[str, set] = {}
    for e in combined:
        by_ent.setdefault(str(e.get("entity_id") or ""), set()).add(str(e.get("entity_type") or "person"))
    for eid, kinds in by_ent.items():
        if len(kinds) > 1:
            evs = [e for e in combined if str(e.get("entity_id") or "") == eid]
            c = _conflict("ENTITY_CLASS", "conflict", f"Entity {eid} has different classes across events: "
                          f"{', '.join(sorted(kinds))}.", evs[0], evs[-1])
            conflicts.append(c)
            for e in evs:
                _mark(e, c["conflict_id"])
    if cctv:
        cctv_has_vehicle = any(_is_vehicle(e) for e in cctv)
        narr_vehicle_actors = [e for e in narr if _is_vehicle(e)]
        if narr_vehicle_actors and not cctv_has_vehicle:
            c = _conflict("ENTITY_CLASS", "conflict", "The narrative describes a moving vehicle, but the selected CCTV "
                          "shows no vehicle detection. The narrated vehicle stays HYPOTHETICAL.", narr_vehicle_actors[0])
            conflicts.append(c)
            for e in narr_vehicle_actors:
                _mark(e, c["conflict_id"])

    # ---- pairwise timing checks: only on an aligned clock ----
    if time_aligned or not (cctv and narr):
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
                c = None
                if (act_a, act_b) in opposite_actions:
                    c = _conflict("ACTION_CONFLICT", "conflict",
                                  f"Action conflict within {dt:.1f}s: {a.get('source_type')} says '{act_a}' vs "
                                  f"{b.get('source_type')} says '{act_b}'.", a, b)
                elif spatial_gap > 5.5 and a.get("location") != "Unspecified area" and b.get("location") != "Unspecified area":
                    c = _conflict("SPATIAL_DISCREPANCY", "conflict",
                                  f"Spatial discrepancy ({spatial_gap:.1f}m) within {dt:.1f}s: "
                                  f"{a.get('source_type')} at '{a.get('location')}' vs {b.get('source_type')} at "
                                  f"'{b.get('location')}'.", a, b)
                if c:
                    _mark(a, c["conflict_id"])
                    _mark(b, c["conflict_id"])
                    conflicts.append(c)

    # ---- proximity (warning only; never an event, never animated) ----
    try:
        from services.reconstruction.scene_spec import spec_from_events

        sp = spec_from_events(combined, scene_type=str((scene_config or {}).get("scene_type") or "Room"),
                              calibration=(scene_config or {}).get("cctv_calibration"))
        for w in proximity_warnings(sp["entities"]):
            conflicts.append(_conflict("PROXIMITY_NOT_INTERACTION", "warning", w["message"], t=w["t"],
                                       entities=w["entities"]))
    except Exception:          # a warning must never stop the merge
        pass

    return combined, conflicts


def session_cctv_source_ids(events: List[Dict[str, Any]], scene_config: Dict[str, Any] | None = None) -> List[str]:
    """CCTV recordings a saved session's events came from (stored list, else resolved from observation IDs)."""
    stored = list((scene_config or {}).get("cctv_source_ids") or [])
    if stored:
        return stored
    ev_ids = {str(e.get("evidence_id") or "") for e in events if e.get("source_type") == SOURCE_CCTV}
    ev_ids.discard("")
    if not ev_ids:
        return []
    obs = db_manager.get_all_observations_df(modality="CCTV")
    if obs.empty:
        return []
    hit = obs[obs["Observation ID"].astype(str).isin(ev_ids)]
    return sorted(set(hit["Source ID"].astype(str)))


def recalibrated_session(events: List[Dict[str, Any]], scene_config: Dict[str, Any], time_aligned: bool = False,
                         source_ids: List[str] | None = None) -> Dict[str, Any]:
    """Explicit, investigator-chosen re-extraction of a saved session's CCTV events with calibration.

    Returns the content of a NEW session; the saved session is never modified. Narrative events are
    copied with new IDs (review history stays with the original). CCTV events are re-extracted from
    the stored observations through the calibration-aware path; cameras without a usable calibration
    keep the schematic projection (labelled). Returns {"events", "conflicts", "calibration",
    "source_ids", "calibrated_sources"}.
    """
    from services.reconstruction.cctv_spatial_extractor import extract_cctv_3d_events_calibrated

    sids = source_ids if source_ids is not None else session_cctv_source_ids(events, scene_config)
    res = extract_cctv_3d_events_calibrated(sids, scene_config) if sids else {"events": [], "calibration": {}}
    narr: Dict[str, List[Dict[str, Any]]] = {SOURCE_TEXT: [], SOURCE_VOICE: []}
    for e in events:
        if e.get("source_type") in narr:
            c = {k: v for k, v in e.items() if k not in ("recon_id", "created_at")}
            old = c.get("event_id", "")
            c["event_id"] = f"EV-NAR-{uuid.uuid4().hex[:8].upper()}"
            c["conflict_group"] = ""
            c["review_status"] = "Pending"
            c["reviewer_notes"] = ""
            c["uncertainty_reason"] = (str(c.get("uncertainty_reason") or "") +
                                       f" [copied from {old}; its review history stays with the original session]").strip()
            narr[e["source_type"]].append(c)
    cfg = dict(scene_config or {})
    cfg["cctv_calibration"] = res["calibration"]
    cfg["cctv_source_ids"] = list(sids)
    merged, conflicts = merge_and_detect_conflicts(res["events"], narr[SOURCE_TEXT], narr[SOURCE_VOICE],
                                                   scene_config=cfg, time_aligned=time_aligned)
    return {"events": merged, "conflicts": conflicts, "calibration": res["calibration"], "source_ids": list(sids),
            "calibrated_sources": sorted(s for s, d in res["calibration"].items() if d.get("status") == "calibrated")}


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
