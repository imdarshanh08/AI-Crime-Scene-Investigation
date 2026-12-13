"""Stateful Polygon Monitoring Zone evaluator for TRACE-AI PROTECT.

Reuses the shared normalized 2D image-plane geometry and track continuity primitives
from ``services/protect/boundary_geometry.py`` to evaluate ``ENTER``, ``EXIT``, and
``BOTH`` transitions across multiple polygon zones and tracked subjects on one camera.
"""
from __future__ import annotations

import json
import logging
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

from services.protect.boundary_geometry import (
    IMAGE_PLANE_CAVEAT,
    POLYGON_DIRECTIONS,
    TrackContinuityBridge,
    anchor_point_for_detection,
    is_normalized_coords,
    point_in_polygon,
    resolve_geometry_to_pixels,
    validate_boundary_geometry,
)

logger = logging.getLogger(__name__)

VALID_TRIGGER_MODES: Tuple[str, ...] = POLYGON_DIRECTIONS  # ("ENTER", "EXIT", "BOTH")


def _parse_json_if_str(value: Any) -> Any:
    if isinstance(value, str):
        raw = value.strip()
        if not raw:
            return None
        try:
            return json.loads(raw)
        except Exception:
            return None
    return value


def _normalize_direction_mode(raw_mode: Any) -> str:
    mode = str(raw_mode or "BOTH").strip().upper()
    if mode not in VALID_TRIGGER_MODES:
        raise ValueError(
            f"Unsupported polygon direction_mode/trigger_on '{raw_mode}'. "
            f"Expected one of {VALID_TRIGGER_MODES}."
        )
    return mode


def _is_tracked_logical_id(logical_track_id: Any) -> bool:
    """Return True only when ``logical_track_id`` originates from a tracked ID (not UNTRK-*)."""
    lid = str(logical_track_id or "").strip()
    if not lid or lid == "Untracked" or lid.startswith("UNTRK-"):
        return False
    return True


def _extract_target_classes(zone: Dict[str, Any], params: Dict[str, Any]) -> Optional[Set[str]]:
    raw = zone.get("target_classes")
    if raw is None:
        raw = _parse_json_if_str(zone.get("target_classes_json"))
    if raw is None:
        raw = params.get("target_classes")
    if not raw:
        return None
    classes = {str(c).strip().lower() for c in raw if str(c).strip()}
    if not classes or "*" in classes or "all" in classes:
        return None
    return classes


def _normalize_detection(det: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    box = det.get("box")
    if box is None:
        box = det.get("bbox")
    if box is None:
        box = det.get("xyxy")
    if not isinstance(box, (list, tuple)) or len(box) < 4:
        return None

    cls_val = det.get("cls")
    if cls_val is None:
        cls_val = det.get("class")
    if cls_val is None:
        cls_val = det.get("label")
    cls_name = str(cls_val or "unknown").strip().lower() or "unknown"

    track_val = det.get("track")
    if track_val is None or str(track_val).strip() == "":
        track_val = det.get("track_id")
    if track_val is None or str(track_val).strip() == "":
        track_val = det.get("id")
    if track_val is None or str(track_val).strip() == "":
        lid = det.get("logical_track_id")
        if lid is not None and not str(lid).strip().startswith("UNTRK-"):
            track_val = lid
    track_str = str(track_val).strip() if track_val is not None and str(track_val).strip() != "" else "Untracked"

    norm_det = dict(det)
    norm_det["box"] = [float(v) for v in box[:4]]
    norm_det["cls"] = cls_name
    norm_det["track"] = track_str
    return norm_det


@dataclass
class _ZoneSubjectState:
    inside: bool = False
    entered_ts: Optional[float] = None
    last_inside_ts: Optional[float] = None
    last_seen_ts: Optional[float] = None
    enter_triggered: bool = False
    exit_triggered: bool = False
    last_alert_ts: Dict[str, float] = field(default_factory=dict)
    breach_counts: Dict[str, int] = field(default_factory=dict)
    entry_attempts: int = 0

    def clear_presence(self) -> None:
        self.inside = False
        self.entered_ts = None
        self.last_inside_ts = None
        self.enter_triggered = False
        self.exit_triggered = False


@dataclass
class _PreparedZone:
    zone_key: str
    boundary_id: str
    rule_id: str
    zone_name: str
    poly_px: List[List[float]]
    direction_mode: str
    target_classes: Optional[Set[str]]
    dwell_sec: float
    cooldown_sec: float
    priority: str


class PolygonZoneEvaluator:
    """Stateful per-camera evaluator for polygon monitoring zones.

    Tracks per-``(zone_key, logical_track_id)`` occupancy, dwell duration,
    temporary tracking-loss grace periods, and per-transition cooldowns.
    """

    def __init__(
        self,
        *,
        missing_grace_sec: float = 1.5,
        default_cooldown_sec: float = 5.0,
        continuity_bridge: Optional[TrackContinuityBridge] = None,
        strict_validation: bool = False,
    ) -> None:
        self.missing_grace_sec = max(0.0, float(missing_grace_sec))
        self.default_cooldown_sec = max(0.0, float(default_cooldown_sec))
        self.strict_validation = bool(strict_validation)
        self._bridge = continuity_bridge or TrackContinuityBridge(
            max_gap_sec=max(0.0, float(missing_grace_sec))
        )
        # (zone_key, logical_track_id) -> _ZoneSubjectState
        self._states: Dict[Tuple[str, str], _ZoneSubjectState] = {}

    def reset(self) -> None:
        """Clear all per-zone occupancy, cooldown, and track continuity state."""
        self._states.clear()
        self._bridge = TrackContinuityBridge(max_gap_sec=self.missing_grace_sec)

    def _prepare_zone(
        self,
        zone: Dict[str, Any],
        idx: int,
        frame_w: int,
        frame_h: int,
    ) -> Optional[_PreparedZone]:
        if not bool(zone.get("is_enabled", True)):
            return None

        params = _parse_json_if_str(zone.get("parameters_json"))
        if not isinstance(params, dict):
            params = {}

        boundary_id = str(zone.get("boundary_id") or "").strip()
        rule_id = str(zone.get("rule_id") or "").strip()
        zone_key = boundary_id or rule_id or str(zone.get("zone_key") or zone.get("name") or f"zone_{idx}").strip()
        zone_name = str(zone.get("name") or zone_key).strip() or zone_key

        raw_coords = zone.get("geometry")
        if raw_coords is None:
            raw_coords = _parse_json_if_str(zone.get("geometry_json"))
        if raw_coords is None:
            raw_coords = zone.get("zone_coords")
        if raw_coords is None:
            raw_coords = params.get("zone_coords")
        if isinstance(raw_coords, str):
            raw_coords = _parse_json_if_str(raw_coords)

        raw_dir = (
            zone.get("direction_mode")
            or zone.get("trigger_on")
            or params.get("direction_mode")
            or params.get("trigger_on")
            or "BOTH"
        )
        coord_space = zone.get("coord_space")
        if coord_space is None:
            coord_space = params.get("coord_space")
        space_norm = str(coord_space or "").strip().lower()

        try:
            dir_mode = _normalize_direction_mode(raw_dir)
            if space_norm == "normalized":
                require_norm = True
            elif space_norm in ("pixel", "pixels", "px"):
                require_norm = False
            else:
                require_norm = is_normalized_coords(raw_coords) if isinstance(raw_coords, (list, tuple)) else True

            validated_pts = validate_boundary_geometry(
                "POLYGON_ZONE",
                raw_coords,
                direction_mode=dir_mode,
                require_normalized=require_norm,
            )
        except ValueError as exc:
            if self.strict_validation:
                raise
            logger.warning("Skipping invalid polygon zone '%s': %s", zone_key, exc)
            return None

        poly_px = resolve_geometry_to_pixels(validated_pts, frame_w, frame_h, coord_space=coord_space)
        if len(poly_px) < 3:
            return None

        raw_dwell = zone.get("dwell_sec")
        if raw_dwell is None:
            raw_dwell = zone.get("dwell_threshold_sec")
        if raw_dwell is None:
            raw_dwell = params.get("dwell_sec", 0.0)
        dwell_req = max(0.0, float(raw_dwell or 0.0))

        raw_cd = zone.get("cooldown_sec")
        if raw_cd is None:
            raw_cd = params.get("cooldown_sec")
        cooldown_sec = max(0.0, float(raw_cd if raw_cd is not None else self.default_cooldown_sec))

        priority = str(zone.get("priority") or "MEDIUM").strip().upper() or "MEDIUM"
        target_classes = _extract_target_classes(zone, params)

        return _PreparedZone(
            zone_key=zone_key,
            boundary_id=boundary_id,
            rule_id=rule_id,
            zone_name=zone_name,
            poly_px=poly_px,
            direction_mode=dir_mode,
            target_classes=target_classes,
            dwell_sec=dwell_req,
            cooldown_sec=cooldown_sec,
            priority=priority,
        )

    @staticmethod
    def _cooldown_allows(
        state: _ZoneSubjectState,
        transition: str,
        ts: float,
        cooldown_sec: float,
    ) -> bool:
        last_ts = state.last_alert_ts.get(transition)
        if last_ts is None:
            return True
        return (ts - last_ts + 1e-9) >= cooldown_sec

    def _build_event(
        self,
        zone: _PreparedZone,
        transition: str,
        det: Dict[str, Any],
        logical_track_id: str,
        anchor_px: Tuple[float, float],
        anchor_norm: Tuple[float, float],
        dwell_elapsed: float,
        breach_count: int,
        entry_count: int,
        ts: float,
    ) -> Dict[str, Any]:
        return {
            "zone_key": zone.zone_key,
            "boundary_id": zone.boundary_id,
            "rule_id": zone.rule_id,
            "zone_name": zone.zone_name,
            "transition": transition,
            "direction_mode": zone.direction_mode,
            "det": det,
            "logical_track_id": logical_track_id,
            "anchor_px": (round(float(anchor_px[0]), 3), round(float(anchor_px[1]), 3)),
            "anchor_norm": (round(float(anchor_norm[0]), 6), round(float(anchor_norm[1]), 6)),
            "dwell_sec": round(max(0.0, float(dwell_elapsed)), 4),
            "breach_count": int(breach_count),
            "entry_count": int(entry_count),
            "ts_sec": float(ts),
            "priority": zone.priority,
            "caveat": IMAGE_PLANE_CAVEAT,
        }

    def _expire_missing_states(self, ts: float, seen_keys: Set[Tuple[str, str]]) -> None:
        """Expire presence state after ``missing_grace_sec`` without fabricating EXIT events."""
        for key, st in self._states.items():
            if key in seen_keys or st.last_seen_ts is None:
                continue
            if (ts - st.last_seen_ts) > self.missing_grace_sec:
                st.clear_presence()

    def evaluate(
        self,
        dets: Sequence[Dict[str, Any]],
        zones: Sequence[Dict[str, Any]],
        ts_sec: float,
        frame_w: int,
        frame_h: int,
    ) -> List[Dict[str, Any]]:
        """Evaluate one sampled frame's detections against all configured polygon zones."""
        if int(frame_w or 0) <= 0 or int(frame_h or 0) <= 0:
            raise ValueError(f"frame_w and frame_h must be positive; got ({frame_w}, {frame_h}).")

        ts = float(ts_sec)
        w = int(frame_w)
        h = int(frame_h)

        norm_dets: List[Dict[str, Any]] = []
        for raw_det in dets or []:
            if isinstance(raw_det, dict):
                nd = _normalize_detection(raw_det)
                if nd is not None:
                    norm_dets.append(nd)

        resolved_dets = self._bridge.update_frame(norm_dets, ts, w, h)

        prepared_zones: List[_PreparedZone] = []
        for idx, z in enumerate(zones or []):
            if isinstance(z, dict):
                pz = self._prepare_zone(z, idx, w, h)
                if pz is not None:
                    prepared_zones.append(pz)

        if not prepared_zones:
            self._expire_missing_states(ts, set())
            return []

        events: List[Dict[str, Any]] = []
        seen_keys: Set[Tuple[str, str]] = set()

        for det in resolved_dets:
            cls_name = str(det.get("cls") or "unknown").lower()
            lid = str(det.get("logical_track_id") or "")
            is_tracked = _is_tracked_logical_id(lid)

            anchor_px = det.get("anchor_px")
            if not isinstance(anchor_px, (list, tuple)) or len(anchor_px) != 2:
                anchor_px = anchor_point_for_detection(det["box"], cls_name)
            else:
                anchor_px = (float(anchor_px[0]), float(anchor_px[1]))

            anchor_norm = det.get("anchor_norm")
            if not isinstance(anchor_norm, (list, tuple)) or len(anchor_norm) != 2:
                anchor_norm = (anchor_px[0] / max(1.0, float(w)), anchor_px[1] / max(1.0, float(h)))
            else:
                anchor_norm = (float(anchor_norm[0]), float(anchor_norm[1]))

            for zone in prepared_zones:
                if zone.target_classes is not None and cls_name not in zone.target_classes:
                    continue

                key = (zone.zone_key, lid)
                seen_keys.add(key)
                state = self._states.get(key)
                if state is None:
                    state = _ZoneSubjectState()
                    self._states[key] = state
                state.last_seen_ts = ts

                in_poly = point_in_polygon(anchor_px, zone.poly_px)

                if in_poly:
                    if not state.inside:
                        state.inside = True
                        state.entered_ts = ts
                        state.last_inside_ts = ts
                        state.enter_triggered = False
                        state.exit_triggered = False
                        state.entry_attempts += 1
                    else:
                        if state.entered_ts is None:
                            state.entered_ts = ts
                        state.last_inside_ts = ts

                    if zone.direction_mode in ("ENTER", "BOTH") and not state.enter_triggered:
                        dwell_elapsed = max(0.0, ts - float(state.entered_ts))
                        dwell_ok = (dwell_elapsed + 1e-9) >= zone.dwell_sec
                        track_ok = is_tracked if zone.dwell_sec > 0.0 else True
                        if dwell_ok and track_ok:
                            if self._cooldown_allows(state, "ENTER", ts, zone.cooldown_sec):
                                cnt = state.breach_counts.get("ENTER", 0) + 1
                                state.breach_counts["ENTER"] = cnt
                                state.last_alert_ts["ENTER"] = ts
                                events.append(
                                    self._build_event(
                                        zone=zone,
                                        transition="ENTER",
                                        det=det,
                                        logical_track_id=lid,
                                        anchor_px=anchor_px,
                                        anchor_norm=anchor_norm,
                                        dwell_elapsed=dwell_elapsed,
                                        breach_count=cnt,
                                        entry_count=state.entry_attempts,
                                        ts=ts,
                                    )
                                )
                            # Mark visit handled whether emitted or suppressed by cooldown so
                            # stationary subjects do not fire a delayed ENTER mid-stay.
                            state.enter_triggered = True
                else:
                    if state.inside:
                        dwell_before_exit = 0.0
                        if state.entered_ts is not None:
                            ref_ts = state.last_inside_ts if state.last_inside_ts is not None else state.entered_ts
                            dwell_before_exit = max(0.0, float(ref_ts) - float(state.entered_ts))
                        dwell_ok = (dwell_before_exit + 1e-9) >= zone.dwell_sec

                        if zone.direction_mode in ("EXIT", "BOTH") and not state.exit_triggered:
                            if is_tracked and dwell_ok:
                                if self._cooldown_allows(state, "EXIT", ts, zone.cooldown_sec):
                                    cnt = state.breach_counts.get("EXIT", 0) + 1
                                    state.breach_counts["EXIT"] = cnt
                                    state.last_alert_ts["EXIT"] = ts
                                    events.append(
                                        self._build_event(
                                            zone=zone,
                                            transition="EXIT",
                                            det=det,
                                            logical_track_id=lid,
                                            anchor_px=anchor_px,
                                            anchor_norm=anchor_norm,
                                            dwell_elapsed=dwell_before_exit,
                                            breach_count=cnt,
                                            entry_count=state.entry_attempts,
                                            ts=ts,
                                        )
                                    )
                                state.exit_triggered = True

                        state.inside = False
                        state.entered_ts = None
                        state.last_inside_ts = None
                        state.enter_triggered = False

        self._expire_missing_states(ts, seen_keys)
        return events


__all__ = [
    "PolygonZoneEvaluator",
    "VALID_TRIGGER_MODES",
]
