"""Virtual Tripwire crossing evaluation for TRACE-AI PROTECT.

Evaluates 2-endpoint virtual tripwires (normalized [0.0, 1.0] or pixel coordinates)
across tracked / continuity-bridged detections. Reuses all 2D image-plane geometry
primitives and ``TrackContinuityBridge`` from ``services.protect.boundary_geometry``.

All coordinates remain uncalibrated 2D image-plane positions (``IMAGE_PLANE_CAVEAT``);
crossing events are candidate observations for operator review, never metric trajectories.
"""
from __future__ import annotations

import json
import math
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Sequence, Tuple

from services.protect.boundary_geometry import (
    IMAGE_PLANE_CAVEAT,
    TRIPWIRE_DIRECTIONS,
    TrackContinuityBridge,
    anchor_point_for_detection,
    is_normalized_coords,
    resolve_geometry_to_pixels,
    segments_intersect,
    signed_side,
    validate_boundary_geometry,
)

_UNTRACKED_LITERALS = frozenset({"", "none", "null", "untracked"})
_VALID_TRIPWIRE_TYPES = frozenset({"", "VIRTUAL_TRIPWIRE", "LINE_CROSS"})


@dataclass
class _WireTrackState:
    prev_anchor_px: Optional[Tuple[float, float]] = None
    prev_anchor_norm: Optional[Tuple[float, float]] = None
    last_frame_size: Optional[Tuple[int, int]] = None
    last_valid_side: int = 0
    last_alert_ts: Optional[float] = None
    last_seen_ts: float = 0.0
    crossing_count: int = 0


def _extract_wire_coords(tripwire: Dict[str, Any]) -> Any:
    coords = (
        tripwire.get("geometry")
        if tripwire.get("geometry") is not None
        else tripwire.get("geometry_json")
    )
    if coords is None:
        coords = tripwire.get("line_coords")
    if coords is None:
        coords = tripwire.get("coords")
    if coords is None:
        coords = tripwire.get("points")
    if isinstance(coords, str):
        try:
            coords = json.loads(coords)
        except Exception as exc:
            raise ValueError("Invalid JSON in tripwire geometry.") from exc
    return coords


def _extract_params(tripwire: Dict[str, Any]) -> Dict[str, Any]:
    raw = tripwire.get("parameters")
    if isinstance(raw, dict):
        return raw
    raw_json = tripwire.get("parameters_json")
    if isinstance(raw_json, dict):
        return raw_json
    if isinstance(raw_json, str) and raw_json.strip():
        try:
            parsed = json.loads(raw_json)
            if isinstance(parsed, dict):
                return parsed
        except Exception:
            return {}
    return {}


def validate_tripwire(
    tripwire: Dict[str, Any],
    *,
    require_normalized: Optional[bool] = None,
) -> Dict[str, Any]:
    """Validate a virtual tripwire rule/boundary dictionary and return normalized metadata.

    Raises ``ValueError`` if the boundary type, 2-endpoint geometry, coordinate space,
    or ``direction_mode`` is invalid.
    """
    if not isinstance(tripwire, dict):
        raise ValueError("Tripwire definition must be a dictionary.")

    btype = str(tripwire.get("boundary_type") or tripwire.get("rule_type") or "VIRTUAL_TRIPWIRE").strip().upper()
    if btype not in ("VIRTUAL_TRIPWIRE", "LINE_CROSS"):
        raise ValueError(f"Unsupported tripwire boundary_type '{btype}'.")

    params = _extract_params(tripwire)
    coords = _extract_wire_coords(tripwire)
    if coords is None:
        coords = params.get("line_coords") or params.get("geometry")

    dir_mode = str(
        tripwire.get("direction_mode")
        or tripwire.get("direction")
        or params.get("direction_mode")
        or params.get("direction")
        or "BOTH"
    ).strip().upper()

    coord_space = str(tripwire.get("coord_space") or params.get("coord_space") or "").strip().lower()
    if require_normalized is not None:
        req_norm = bool(require_normalized)
    elif coord_space == "normalized":
        req_norm = True
    elif coord_space in ("pixel", "pixels"):
        req_norm = False
    else:
        # When coord_space is omitted, validate as normalized unless coordinates exceed 1.0
        # (valid pixel coordinates are non-negative and > 1.0).
        has_gt_one = False
        has_neg = False
        if isinstance(coords, (list, tuple)):
            for pt in coords:
                if isinstance(pt, (list, tuple)) and len(pt) == 2:
                    try:
                        x, y = float(pt[0]), float(pt[1])
                        if x < 0.0 or y < 0.0:
                            has_neg = True
                        if x > 1.0 or y > 1.0:
                            has_gt_one = True
                    except (TypeError, ValueError):
                        pass
        req_norm = has_neg or (not has_gt_one)

    pts = validate_boundary_geometry(
        "VIRTUAL_TRIPWIRE",
        coords,
        direction_mode=dir_mode,
        require_normalized=req_norm,
    )
    if not req_norm:
        for x, y in pts:
            if x < 0.0 or y < 0.0:
                raise ValueError(f"Pixel tripwire coordinate ({x}, {y}) must be non-negative.")

    boundary_id = str(tripwire.get("boundary_id") or "")
    rule_id = str(tripwire.get("rule_id") or "")
    explicit_key = str(tripwire.get("wire_key") or "")
    if explicit_key:
        wire_key = explicit_key
    elif boundary_id:
        wire_key = boundary_id
    elif rule_id:
        wire_key = rule_id
    else:
        wire_key = f"tripwire:{pts[0][0]:.5f},{pts[0][1]:.5f}->{pts[1][0]:.5f},{pts[1][1]:.5f}"

    wire_name = str(tripwire.get("wire_name") or tripwire.get("name") or wire_key)
    priority = str(tripwire.get("priority") or tripwire.get("severity") or params.get("priority") or "MEDIUM").strip().upper()
    resolved_space = coord_space or ("normalized" if req_norm or is_normalized_coords(pts) else "pixel")

    raw_classes = tripwire.get("target_classes") if tripwire.get("target_classes") is not None else params.get("target_classes")
    target_classes = tuple(str(c).strip().lower() for c in raw_classes) if isinstance(raw_classes, (list, tuple)) and raw_classes else ()

    raw_min_conf = tripwire.get("min_confidence") if tripwire.get("min_confidence") is not None else params.get("min_confidence")
    min_confidence = float(raw_min_conf) if raw_min_conf is not None else None

    raw_cooldown = tripwire.get("cooldown_sec") if tripwire.get("cooldown_sec") is not None else params.get("cooldown_sec")
    cooldown_sec = float(raw_cooldown) if raw_cooldown is not None else None

    return {
        "wire_key": wire_key,
        "boundary_id": boundary_id,
        "rule_id": rule_id,
        "wire_name": wire_name,
        "geometry": pts,
        "coord_space": resolved_space,
        "direction_mode": dir_mode,
        "priority": priority,
        "target_classes": target_classes,
        "min_confidence": min_confidence,
        "cooldown_sec": cooldown_sec,
    }


class TripwireEvaluator:
    """Stateful multi-wire, multi-subject virtual tripwire crossing evaluator."""

    def __init__(
        self,
        *,
        cooldown_sec: float = 5.0,
        deadband_norm: float = 0.004,
        deadband_px: Optional[float] = None,
        bridge: Optional[TrackContinuityBridge] = None,
        strict: bool = False,
        state_ttl_sec: float = 120.0,
    ) -> None:
        if cooldown_sec < 0.0:
            raise ValueError("cooldown_sec must be >= 0.0.")
        if deadband_norm < 0.0:
            raise ValueError("deadband_norm must be >= 0.0.")
        if deadband_px is not None and deadband_px < 0.0:
            raise ValueError("deadband_px must be >= 0.0.")
        self.cooldown_sec = float(cooldown_sec)
        self.deadband_norm = float(deadband_norm)
        self.deadband_px = float(deadband_px) if deadband_px is not None else None
        self._owns_bridge = bridge is None
        self.bridge = bridge if bridge is not None else TrackContinuityBridge()
        self.strict = bool(strict)
        self.state_ttl_sec = float(state_ttl_sec)
        self._states: Dict[Tuple[str, str], _WireTrackState] = {}

    @staticmethod
    def validate_tripwire(
        tripwire: Dict[str, Any],
        *,
        require_normalized: Optional[bool] = None,
    ) -> Dict[str, Any]:
        """Validate a virtual tripwire definition via ``boundary_geometry.validate_boundary_geometry``."""
        return validate_tripwire(tripwire, require_normalized=require_normalized)

    def reset(self) -> None:
        """Clear all accumulated per-wire track crossing states."""
        self._states.clear()
        if self._owns_bridge:
            self.bridge = TrackContinuityBridge(
                max_gap_sec=self.bridge.max_gap_sec,
                max_anchor_dist_norm=self.bridge.max_anchor_dist_norm,
                min_iou=self.bridge.min_iou,
            )

    def _resolve_detections(
        self,
        dets: List[Dict[str, Any]],
        ts_sec: float,
        frame_w: int,
        frame_h: int,
    ) -> List[Dict[str, Any]]:
        if not dets:
            if self._owns_bridge:
                self.bridge.update_frame([], ts_sec, frame_w, frame_h)
            return []

        valid_dets: List[Dict[str, Any]] = [
            d for d in dets
            if isinstance(d, dict) and isinstance(d.get("box"), (list, tuple)) and len(d["box"]) >= 4
        ]
        if not valid_dets:
            return []

        if all("logical_track_id" in d for d in valid_dets):
            w = max(1.0, float(frame_w))
            h = max(1.0, float(frame_h))
            out: List[Dict[str, Any]] = []
            for d in valid_dets:
                item = dict(d)
                if "anchor_px" not in item or not isinstance(item["anchor_px"], (list, tuple)):
                    ax, ay = anchor_point_for_detection(item["box"], str(item.get("cls") or "person"))
                    item["anchor_px"] = (ax, ay)
                else:
                    ax, ay = float(item["anchor_px"][0]), float(item["anchor_px"][1])
                    item["anchor_px"] = (ax, ay)
                if "anchor_norm" not in item or not isinstance(item["anchor_norm"], (list, tuple)):
                    item["anchor_norm"] = (ax / w, ay / h)
                else:
                    item["anchor_norm"] = (float(item["anchor_norm"][0]), float(item["anchor_norm"][1]))
                out.append(item)
            return out

        return self.bridge.update_frame(valid_dets, ts_sec, frame_w, frame_h)

    def _outside_deadband(
        self,
        p1_px: Tuple[float, float],
        p2_px: Tuple[float, float],
        anchor_px: Tuple[float, float],
        anchor_norm: Tuple[float, float],
        frame_w: int,
        frame_h: int,
    ) -> Tuple[bool, float]:
        side_px = signed_side(p1_px, p2_px, anchor_px)
        if self.deadband_px is not None:
            seg_len_px = max(1e-6, math.hypot(p2_px[0] - p1_px[0], p2_px[1] - p1_px[1]))
            perp_px = abs(side_px) / seg_len_px
            return (perp_px > max(1e-6, self.deadband_px)), side_px

        w = max(1.0, float(frame_w))
        h = max(1.0, float(frame_h))
        p1_norm = (p1_px[0] / w, p1_px[1] / h)
        p2_norm = (p2_px[0] / w, p2_px[1] / h)
        side_norm = signed_side(p1_norm, p2_norm, anchor_norm)
        seg_len_norm = max(1e-6, math.hypot(p2_norm[0] - p1_norm[0], p2_norm[1] - p1_norm[1]))
        perp_norm = abs(side_norm) / seg_len_norm
        eps_norm = max(1e-6, self.deadband_norm)
        return (perp_norm > eps_norm), side_px

    def _prune_stale_states(self, ts_sec: float) -> None:
        if self.state_ttl_sec <= 0.0:
            return
        stale_keys = [
            key
            for key, st in self._states.items()
            if (ts_sec - st.last_seen_ts) > self.state_ttl_sec
        ]
        for key in stale_keys:
            self._states.pop(key, None)

    def evaluate(
        self,
        dets: List[Dict[str, Any]],
        tripwires: List[Dict[str, Any]],
        ts_sec: float,
        frame_w: int,
        frame_h: int,
    ) -> List[Dict[str, Any]]:
        """Evaluate all enabled virtual tripwires on one frame's detections.

        Returns a list of structured candidate crossing events (never verified claims;
        carries ``IMAGE_PLANE_CAVEAT``).
        """
        if frame_w <= 0 or frame_h <= 0:
            raise ValueError("frame_w and frame_h must be positive integers.")

        ts = float(ts_sec)
        resolved_dets = self._resolve_detections(dets, ts, frame_w, frame_h)
        if not tripwires:
            self._prune_stale_states(ts)
            return []

        prepared_wires: List[Tuple[Dict[str, Any], Tuple[float, float], Tuple[float, float]]] = []
        for tw in tripwires:
            if not isinstance(tw, dict):
                if self.strict:
                    raise ValueError("Tripwire entry must be a dict.")
                continue
            if not bool(tw.get("is_enabled", 1)):
                continue
            raw_btype = str(tw.get("boundary_type") or tw.get("rule_type") or "").strip().upper()
            if raw_btype and raw_btype not in _VALID_TRIPWIRE_TYPES:
                continue
            try:
                meta = validate_tripwire(tw)
            except ValueError:
                if self.strict:
                    raise
                continue

            px_pts = resolve_geometry_to_pixels(
                meta["geometry"],
                frame_w,
                frame_h,
                coord_space=meta["coord_space"],
            )
            if len(px_pts) != 2:
                continue
            p1_px = (float(px_pts[0][0]), float(px_pts[0][1]))
            p2_px = (float(px_pts[1][0]), float(px_pts[1][1]))
            if math.hypot(p2_px[0] - p1_px[0], p2_px[1] - p1_px[1]) < 1e-3:
                continue
            prepared_wires.append((meta, p1_px, p2_px))

        if not prepared_wires or not resolved_dets:
            self._prune_stale_states(ts)
            return []

        events: List[Dict[str, Any]] = []
        for det in resolved_dets:
            raw_lid = det.get("logical_track_id")
            lid = "" if raw_lid is None else str(raw_lid).strip()
            if lid.lower() in _UNTRACKED_LITERALS:
                continue

            is_untrk_prefix = lid.upper().startswith("UNTRK-")
            is_bridged = bool(det.get("continuity_bridged"))
            if is_untrk_prefix and not is_bridged:
                # Seed initial anchor for TrackContinuityBridge follow-up without firing
                # or allowing unbridged UNTRK-* crossings.
                pass

            cls_name = str(det.get("cls") or "unknown").strip().lower()
            conf_val = det.get("conf")
            anchor_px = (float(det["anchor_px"][0]), float(det["anchor_px"][1]))
            anchor_norm = (float(det["anchor_norm"][0]), float(det["anchor_norm"][1]))

            for meta, p1_px, p2_px in prepared_wires:
                if meta["target_classes"] and cls_name not in meta["target_classes"]:
                    continue
                if meta["min_confidence"] is not None and conf_val is not None:
                    if float(conf_val) < meta["min_confidence"]:
                        continue

                key = (meta["wire_key"], lid)
                state = self._states.get(key)
                if state is None:
                    state = _WireTrackState(last_seen_ts=ts)
                    self._states[key] = state
                else:
                    state.last_seen_ts = ts

                outside_db, side_px = self._outside_deadband(
                    p1_px, p2_px, anchor_px, anchor_norm, frame_w, frame_h
                )
                if not outside_db:
                    # Keep last_valid_side & prev_anchor untouched while jittering on the wire.
                    continue

                curr_side = 1 if side_px > 0.0 else -1

                if state.prev_anchor_px is None or state.last_valid_side == 0:
                    state.prev_anchor_px = anchor_px
                    state.prev_anchor_norm = anchor_norm
                    state.last_frame_size = (frame_w, frame_h)
                    state.last_valid_side = curr_side
                    continue

                if is_untrk_prefix and not is_bridged:
                    # Unbridged UNTRK-* detections cannot produce crossing alerts.
                    continue

                if curr_side == state.last_valid_side:
                    state.prev_anchor_px = anchor_px
                    state.prev_anchor_norm = anchor_norm
                    state.last_frame_size = (frame_w, frame_h)
                    continue

                if state.last_frame_size == (frame_w, frame_h):
                    prev_px = state.prev_anchor_px
                else:
                    assert state.prev_anchor_norm is not None
                    prev_px = (state.prev_anchor_norm[0] * frame_w, state.prev_anchor_norm[1] * frame_h)

                ix_pt = segments_intersect(prev_px, anchor_px, p1_px, p2_px)

                prev_side = state.last_valid_side
                state.last_valid_side = curr_side
                state.prev_anchor_px = anchor_px
                state.prev_anchor_norm = anchor_norm
                state.last_frame_size = (frame_w, frame_h)

                if ix_pt is None:
                    # Walked around the endpoint of the finite wire segment without crossing it.
                    continue

                observed_direction = "A_TO_B" if (prev_side > 0 and curr_side < 0) else "B_TO_A"
                configured_direction = meta["direction_mode"]
                if configured_direction not in ("BOTH", observed_direction):
                    continue

                wire_cooldown = self.cooldown_sec if meta["cooldown_sec"] is None else max(0.0, meta["cooldown_sec"])
                if state.last_alert_ts is not None and (ts - state.last_alert_ts) < wire_cooldown:
                    continue

                state.last_alert_ts = ts
                state.crossing_count += 1
                events.append(
                    {
                        "wire_key": meta["wire_key"],
                        "boundary_id": meta["boundary_id"],
                        "rule_id": meta["rule_id"],
                        "wire_name": meta["wire_name"],
                        "observed_direction": observed_direction,
                        "configured_direction": configured_direction,
                        "crossing_point_px": (round(float(ix_pt[0]), 2), round(float(ix_pt[1]), 2)),
                        "det": det,
                        "logical_track_id": lid,
                        "ts_sec": ts,
                        "crossing_count": state.crossing_count,
                        "priority": meta["priority"],
                        "caveat": IMAGE_PLANE_CAVEAT,
                    }
                )

        self._prune_stale_states(ts)
        return events
