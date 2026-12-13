"""Dwell-Time Monitoring Zone evaluator for TRACE-AI PROTECT.

Evaluates tracked objects against normalized [0.0, 1.0] (or legacy pixel) dwell polygons
using bottom-center footpoints, short-gap track continuity bridging, per-(zone, track)
dwell timers, visit-level deduplication, and re-entry cooldowns.

All geometry remains uncalibrated 2D image-plane geometry (see ``IMAGE_PLANE_CAVEAT``).
"""
from __future__ import annotations

import json
import logging
from dataclasses import dataclass
from typing import Any, Dict, FrozenSet, List, Optional, Sequence, Set, Tuple

from services.protect.boundary_geometry import (
    IMAGE_PLANE_CAVEAT,
    TrackContinuityBridge,
    anchor_point_for_detection,
    is_normalized_coords,
    point_in_polygon,
    resolve_geometry_to_pixels,
    validate_boundary_geometry,
)

logger = logging.getLogger(__name__)

DEFAULT_DWELL_TARGET_CLASSES: Tuple[str, ...] = (
    "person",
    "car",
    "motorcycle",
    "bicycle",
    "truck",
    "backpack",
)


def is_valid_tracked_id(logical_track_id: Any) -> bool:
    """Return True when ``logical_track_id`` represents a tracked or bridged object."""
    lid = str(logical_track_id or "").strip()
    if not lid:
        return False
    if lid.startswith("UNTRK-") or lid.lower().startswith("untracked"):
        return False
    return True


def _parse_params_dict(raw: Any) -> Dict[str, Any]:
    if isinstance(raw, dict):
        return raw
    if isinstance(raw, str) and raw.strip():
        try:
            parsed = json.loads(raw)
            if isinstance(parsed, dict):
                return parsed
        except ValueError:
            pass
    return {}


def _parse_target_classes(raw: Any) -> FrozenSet[str]:
    if raw is None:
        return frozenset(DEFAULT_DWELL_TARGET_CLASSES)
    if isinstance(raw, str):
        items = [part.strip().lower() for part in raw.split(",") if part.strip()]
        return frozenset(items)
    if isinstance(raw, (list, tuple, set, frozenset)):
        return frozenset(str(c).strip().lower() for c in raw if str(c).strip())
    return frozenset(DEFAULT_DWELL_TARGET_CLASSES)


@dataclass(frozen=True)
class ParsedDwellZone:
    """Validated, normalized dwell-zone specification."""

    zone_key: str
    boundary_id: str
    rule_id: str
    zone_name: str
    geometry: List[List[float]]
    coord_space: str
    dwell_threshold_sec: float
    cooldown_sec: float
    target_classes: FrozenSet[str]
    priority: str


def parse_dwell_zone(
    zone: Dict[str, Any],
    *,
    fallback_index: int = 0,
    default_cooldown_sec: float = 0.0,
) -> Optional[ParsedDwellZone]:
    """Validate and normalize a dwell-zone dict; return None if disabled or another boundary type."""
    if not isinstance(zone, dict):
        raise ValueError("Dwell zone specification must be a dictionary.")
    if not bool(zone.get("is_enabled", 1)):
        return None

    btype = str(zone.get("boundary_type") or zone.get("rule_type") or "DWELL_ZONE").strip().upper()
    if btype not in ("DWELL_ZONE", "DWELL_TIME", "LOITERING"):
        return None

    params = _parse_params_dict(zone.get("parameters_json"))
    coords = (
        zone.get("geometry")
        or zone.get("geometry_json")
        or zone.get("zone_coords")
        or zone.get("polygon")
        or params.get("geometry")
        or params.get("zone_coords")
        or []
    )
    if isinstance(coords, str):
        try:
            coords = json.loads(coords)
        except ValueError as exc:
            raise ValueError("Dwell zone geometry JSON is malformed.") from exc

    raw_thresh = None
    for key in ("dwell_threshold_sec", "threshold_sec", "dwell_sec"):
        if zone.get(key) is not None:
            raw_thresh = zone.get(key)
            break
        if params.get(key) is not None:
            raw_thresh = params.get(key)
            break
    try:
        threshold_sec = float(raw_thresh if raw_thresh is not None else 0.0)
    except (TypeError, ValueError) as exc:
        raise ValueError("dwell_threshold_sec must be numeric.") from exc

    dir_mode = str(zone.get("direction_mode") or params.get("direction_mode") or "DWELL").strip().upper()
    coord_space = str(zone.get("coord_space") or params.get("coord_space") or "").strip().lower()

    if coord_space == "normalized":
        require_norm = True
    elif coord_space in ("pixel", "pixels", "px"):
        require_norm = False
    elif is_normalized_coords(coords):
        require_norm = True
    elif isinstance(coords, (list, tuple)) and any(
        isinstance(pt, (list, tuple)) and len(pt) == 2 and (float(pt[0]) > 1.0 or float(pt[1]) > 1.0)
        for pt in coords
        if isinstance(pt, (list, tuple))
        and len(pt) == 2
        and isinstance(pt[0], (int, float))
        and isinstance(pt[1], (int, float))
    ):
        require_norm = False
    else:
        require_norm = True

    validated_coords = validate_boundary_geometry(
        "DWELL_ZONE",
        coords,
        direction_mode=dir_mode,
        dwell_threshold_sec=threshold_sec,
        require_normalized=require_norm,
    )

    raw_tc = zone.get("target_classes") if "target_classes" in zone else params.get("target_classes")
    target_classes = _parse_target_classes(raw_tc)

    raw_cd = zone.get("cooldown_sec") if zone.get("cooldown_sec") is not None else params.get("cooldown_sec")
    try:
        cooldown_sec = max(0.0, float(raw_cd if raw_cd is not None else default_cooldown_sec))
    except (TypeError, ValueError) as exc:
        raise ValueError("cooldown_sec must be numeric.") from exc

    boundary_id = str(zone.get("boundary_id") or "")
    rule_id = str(zone.get("rule_id") or "")
    zone_key = str(
        zone.get("zone_key")
        or boundary_id
        or rule_id
        or zone.get("id")
        or zone.get("name")
        or f"dwell_{fallback_index}"
    )
    zone_name = str(zone.get("zone_name") or zone.get("name") or boundary_id or rule_id or zone_key)
    priority = str(zone.get("priority") or "MEDIUM").strip().upper() or "MEDIUM"

    return ParsedDwellZone(
        zone_key=zone_key,
        boundary_id=boundary_id,
        rule_id=rule_id,
        zone_name=zone_name,
        geometry=validated_coords,
        coord_space=coord_space,
        dwell_threshold_sec=threshold_sec,
        cooldown_sec=cooldown_sec,
        target_classes=target_classes,
        priority=priority,
    )


@dataclass
class _DwellVisitState:
    zone_key: str
    logical_track_id: str
    entry_ts: Optional[float] = None
    last_inside_ts: Optional[float] = None
    alert_fired_for_visit: bool = False
    last_alert_ts: Optional[float] = None
    breach_count: int = 0
    cooldown_sec: float = 0.0

    def reset_visit(self) -> None:
        self.entry_ts = None
        self.last_inside_ts = None
        self.alert_fired_for_visit = False


class DwellZoneEvaluator:
    """Stateful evaluator for Dwell-Time Monitoring Zones on a single camera stream."""

    def __init__(
        self,
        missing_grace_sec: float = 1.5,
        bridge: Optional[TrackContinuityBridge] = None,
        default_cooldown_sec: float = 0.0,
        float_tolerance_sec: float = 1e-6,
    ) -> None:
        self.missing_grace_sec = max(0.0, float(missing_grace_sec))
        self.default_cooldown_sec = max(0.0, float(default_cooldown_sec))
        self.float_tolerance_sec = max(0.0, float(float_tolerance_sec))
        self.bridge = bridge if bridge is not None else TrackContinuityBridge(max_gap_sec=self.missing_grace_sec)
        self._states: Dict[Tuple[str, str], _DwellVisitState] = {}
        self._warned_bad_zones: Set[str] = set()

    def reset(self, zone_key: Optional[str] = None) -> None:
        """Clear active dwell states for ``zone_key`` or all zones."""
        if zone_key is None:
            self._states.clear()
            return
        to_drop = [key for key in self._states if key[0] == zone_key]
        for key in to_drop:
            self._states.pop(key, None)

    def get_active_dwells(self, ts_sec: Optional[float] = None) -> List[Dict[str, Any]]:
        """Return currently active inside-zone dwell timers for inspection or UI overlay."""
        active: List[Dict[str, Any]] = []
        for (zone_key, lid), st in self._states.items():
            if st.entry_ts is None:
                continue
            ref_ts = float(ts_sec) if ts_sec is not None else (st.last_inside_ts if st.last_inside_ts is not None else st.entry_ts)
            active.append(
                {
                    "zone_key": zone_key,
                    "logical_track_id": lid,
                    "entry_ts": st.entry_ts,
                    "last_inside_ts": st.last_inside_ts,
                    "dwell_sec": round(max(0.0, ref_ts - st.entry_ts), 4),
                    "alert_fired_for_visit": st.alert_fired_for_visit,
                    "breach_count": st.breach_count,
                }
            )
        return active

    def _resolve_frame_detections(
        self,
        dets: Sequence[Dict[str, Any]],
        ts_sec: float,
        frame_w: int,
        frame_h: int,
    ) -> Dict[str, Dict[str, Any]]:
        det_list = [dict(d) for d in (dets or []) if isinstance(d, dict) and d.get("box") is not None]
        if det_list and all(d.get("logical_track_id") for d in det_list):
            resolved = []
            w = max(1.0, float(frame_w or 1))
            h = max(1.0, float(frame_h or 1))
            for d in det_list:
                if "anchor_px" not in d:
                    ax, ay = anchor_point_for_detection(d["box"], str(d.get("cls") or "person"))
                    d["anchor_px"] = (ax, ay)
                    d["anchor_norm"] = (ax / w, ay / h)
                d.setdefault("continuity_bridged", False)
                resolved.append(d)
        else:
            resolved = self.bridge.update_frame(det_list, ts_sec, frame_w, frame_h)

        observed: Dict[str, Dict[str, Any]] = {}
        for item in resolved:
            lid = str(item.get("logical_track_id") or "").strip()
            if not is_valid_tracked_id(lid):
                continue
            if lid not in observed:
                observed[lid] = item
        return observed

    def _cleanup_absent_and_stale(
        self,
        ts_sec: float,
        active_zone_keys: Set[str],
        seen_keys_this_frame: Set[Tuple[str, str]],
    ) -> None:
        to_prune: List[Tuple[str, str]] = []
        for key, st in self._states.items():
            zone_key, _lid = key
            if zone_key not in active_zone_keys:
                st.reset_visit()
                if st.breach_count == 0 and st.last_alert_ts is None:
                    to_prune.append(key)
                continue

            if key in seen_keys_this_frame:
                continue

            if st.entry_ts is not None and st.last_inside_ts is not None:
                absent_sec = ts_sec - st.last_inside_ts
                if absent_sec > (self.missing_grace_sec + self.float_tolerance_sec):
                    st.reset_visit()

            if st.entry_ts is None and st.breach_count == 0 and st.last_alert_ts is None:
                to_prune.append(key)

        for key in to_prune:
            self._states.pop(key, None)

    def evaluate(
        self,
        dets: List[Dict[str, Any]],
        dwell_zones: List[Dict[str, Any]],
        ts_sec: float,
        frame_w: int,
        frame_h: int,
    ) -> List[Dict[str, Any]]:
        """Evaluate one sampled frame against ``dwell_zones`` and return candidate dwell alerts."""
        if int(frame_w or 0) <= 0 or int(frame_h or 0) <= 0:
            raise ValueError(f"frame_w and frame_h must be positive; got ({frame_w}, {frame_h}).")
        ts = float(ts_sec)
        observed = self._resolve_frame_detections(dets, ts, frame_w, frame_h)

        parsed_zones: List[ParsedDwellZone] = []
        for idx, raw_zone in enumerate(dwell_zones or []):
            hint_key = str(
                (raw_zone or {}).get("zone_key")
                or (raw_zone or {}).get("boundary_id")
                or (raw_zone or {}).get("rule_id")
                or f"idx_{idx}"
            ) if isinstance(raw_zone, dict) else f"idx_{idx}"
            try:
                parsed = parse_dwell_zone(
                    raw_zone,
                    fallback_index=idx,
                    default_cooldown_sec=self.default_cooldown_sec,
                )
            except ValueError as exc:
                if hint_key not in self._warned_bad_zones:
                    self._warned_bad_zones.add(hint_key)
                    logger.warning("Skipping invalid dwell zone %s: %s", hint_key, exc)
                continue
            if parsed is not None:
                parsed_zones.append(parsed)

        events: List[Dict[str, Any]] = []
        active_zone_keys: Set[str] = {z.zone_key for z in parsed_zones}
        seen_keys_this_frame: Set[Tuple[str, str]] = set()

        for zone in parsed_zones:
            poly_px = resolve_geometry_to_pixels(
                zone.geometry,
                frame_w,
                frame_h,
                coord_space=zone.coord_space or None,
            )
            if len(poly_px) < 3:
                continue

            for lid, det in observed.items():
                key = (zone.zone_key, lid)
                seen_keys_this_frame.add(key)

                cls_name = str(det.get("cls") or "").strip().lower()
                anchor_px = det.get("anchor_px")
                if anchor_px is None:
                    anchor_px = anchor_point_for_detection(det["box"], cls_name or "person")
                    det["anchor_px"] = anchor_px

                is_eligible_class = cls_name in zone.target_classes
                is_inside = is_eligible_class and point_in_polygon(
                    (float(anchor_px[0]), float(anchor_px[1])),
                    poly_px,
                )

                state = self._states.get(key)
                if not is_inside:
                    if state is not None and state.entry_ts is not None:
                        state.reset_visit()
                    continue

                if state is None:
                    state = _DwellVisitState(
                        zone_key=zone.zone_key,
                        logical_track_id=lid,
                        cooldown_sec=zone.cooldown_sec,
                    )
                    self._states[key] = state
                else:
                    state.cooldown_sec = zone.cooldown_sec

                if state.entry_ts is None:
                    state.entry_ts = ts
                    state.alert_fired_for_visit = False
                state.last_inside_ts = ts

                dwell_sec = max(0.0, ts - state.entry_ts)
                threshold_met = (dwell_sec + self.float_tolerance_sec) >= zone.dwell_threshold_sec
                if not threshold_met or state.alert_fired_for_visit:
                    continue

                cooldown_ok = (
                    state.last_alert_ts is None
                    or (ts - state.last_alert_ts + self.float_tolerance_sec) >= zone.cooldown_sec
                )
                if not cooldown_ok:
                    continue

                state.alert_fired_for_visit = True
                state.last_alert_ts = ts
                state.breach_count += 1

                events.append(
                    {
                        "zone_key": zone.zone_key,
                        "boundary_id": zone.boundary_id,
                        "rule_id": zone.rule_id,
                        "zone_name": zone.zone_name,
                        "det": det,
                        "logical_track_id": lid,
                        "dwell_sec": round(dwell_sec, 4),
                        "threshold_sec": zone.dwell_threshold_sec,
                        "entry_ts": state.entry_ts,
                        "ts_sec": ts,
                        "breach_count": state.breach_count,
                        "priority": zone.priority,
                        "caveat": IMAGE_PLANE_CAVEAT,
                    }
                )

        self._cleanup_absent_and_stale(ts, active_zone_keys, seen_keys_this_frame)
        return events


__all__ = [
    "DEFAULT_DWELL_TARGET_CLASSES",
    "DwellZoneEvaluator",
    "ParsedDwellZone",
    "is_valid_tracked_id",
    "parse_dwell_zone",
]
