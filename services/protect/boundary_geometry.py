"""Shared normalized 2D image-plane geometry, track continuity, and preview overlays for PROTECT visual boundaries.

All persistent coordinates stored by the Visual Boundary Editor use normalized [0.0, 1.0]
coordinates so polygons, virtual tripwires, and dwell zones stay aligned across preview
and stream resolutions. Coordinates remain uncalibrated 2D image-plane coordinates; no metric
physical distance or speed is claimed without explicit camera calibration.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np

BOUNDARY_TYPES: Tuple[str, ...] = ("POLYGON_ZONE", "VIRTUAL_TRIPWIRE", "DWELL_ZONE")
POLYGON_DIRECTIONS: Tuple[str, ...] = ("ENTER", "EXIT", "BOTH")
TRIPWIRE_DIRECTIONS: Tuple[str, ...] = ("A_TO_B", "B_TO_A", "BOTH")
DWELL_DIRECTIONS: Tuple[str, ...] = ("DWELL",)

DEFAULT_BOUNDARY_COLORS: Dict[str, str] = {
    "POLYGON_ZONE": "#38BDF8",
    "VIRTUAL_TRIPWIRE": "#F59E0B",
    "DWELL_ZONE": "#A855F7",
}

IMAGE_PLANE_CAVEAT = (
    "2D normalized [0.0, 1.0] image-plane geometry (uncalibrated; pixel/perspective positions "
    "do not represent metric physical distances)."
)


def _hex_to_bgr(color_hex: str, fallback: Tuple[int, int, int] = (248, 189, 56)) -> Tuple[int, int, int]:
    raw = str(color_hex or "").strip().lstrip("#")
    if len(raw) == 6:
        try:
            r = int(raw[0:2], 16)
            g = int(raw[2:4], 16)
            b = int(raw[4:6], 16)
            return (b, g, r)
        except ValueError:
            pass
    return fallback


def is_normalized_coords(coords: Sequence[Sequence[float]]) -> bool:
    """Return True when every vertex lies within [0.0, 1.0] and matches normalized space."""
    if not coords:
        return False
    vals: List[float] = []
    for pt in coords:
        if not isinstance(pt, (list, tuple)) or len(pt) != 2:
            return False
        try:
            x, y = float(pt[0]), float(pt[1])
        except (TypeError, ValueError):
            return False
        if not (math.isfinite(x) and math.isfinite(y)):
            return False
        if x < 0.0 or x > 1.0 or y < 0.0 or y > 1.0:
            return False
        vals.extend((x, y))
    # Any fractional value or bounded unit box is treated as normalized.
    return bool(vals) and max(vals) <= 1.0


def normalize_geometry(coords: Sequence[Sequence[float]], frame_w: int, frame_h: int) -> List[List[float]]:
    """Convert pixel or normalized coordinates into rounded [0.0, 1.0] coordinates."""
    w = max(1.0, float(frame_w or 1))
    h = max(1.0, float(frame_h or 1))
    out: List[List[float]] = []
    for pt in coords:
        x, y = float(pt[0]), float(pt[1])
        if x > 1.0 or y > 1.0 or x < 0.0 or y < 0.0:
            nx = min(1.0, max(0.0, x / w))
            ny = min(1.0, max(0.0, y / h))
        else:
            nx = min(1.0, max(0.0, x))
            ny = min(1.0, max(0.0, y))
        out.append([round(nx, 6), round(ny, 6)])
    return out


def resolve_geometry_to_pixels(
    coords: Sequence[Sequence[float]],
    frame_w: int,
    frame_h: int,
    coord_space: Optional[str] = None,
) -> List[List[float]]:
    """Project normalized [0..1] or legacy pixel coordinates onto a specific frame size."""
    w = max(1.0, float(frame_w or 1))
    h = max(1.0, float(frame_h or 1))
    pts_in = [[float(pt[0]), float(pt[1])] for pt in (coords or []) if isinstance(pt, (list, tuple)) and len(pt) == 2]
    if not pts_in:
        return []
    space = str(coord_space or "").strip().lower()
    use_norm = space == "normalized" or (space == "" and is_normalized_coords(pts_in))
    out: List[List[float]] = []
    for x, y in pts_in:
        if use_norm:
            px = min(w - 1.0, max(0.0, x * w)) if w > 1.0 else x * w
            py = min(h - 1.0, max(0.0, y * h)) if h > 1.0 else y * h
        else:
            px, py = x, y
        out.append([round(float(px), 3), round(float(py), 3)])
    return out


def validate_boundary_geometry(
    boundary_type: str,
    geometry: Any,
    *,
    direction_mode: str = "BOTH",
    dwell_threshold_sec: float = 0.0,
    require_normalized: bool = True,
) -> List[List[float]]:
    """Validate boundary type, vertices, coordinate range, direction, and dwell threshold."""
    btype = str(boundary_type or "").strip().upper()
    if btype not in BOUNDARY_TYPES:
        raise ValueError(f"Unsupported boundary_type '{boundary_type}'. Expected one of {BOUNDARY_TYPES}.")
    if not isinstance(geometry, (list, tuple)):
        raise ValueError("Boundary geometry must be a list of [x, y] points.")

    pts: List[List[float]] = []
    for pt in geometry:
        if not isinstance(pt, (list, tuple)) or len(pt) != 2:
            raise ValueError(f"Invalid coordinate pair {pt!r}; expected [x, y].")
        try:
            x, y = float(pt[0]), float(pt[1])
        except (TypeError, ValueError) as exc:
            raise ValueError(f"Non-numeric coordinate in {pt!r}.") from exc
        if not (math.isfinite(x) and math.isfinite(y)):
            raise ValueError("Coordinates must be finite numbers.")
        if require_normalized and (x < 0.0 or x > 1.0 or y < 0.0 or y > 1.0):
            raise ValueError(f"Normalized coordinate ({x}, {y}) must fall inside [0.0, 1.0].")
        pts.append([round(x, 6), round(y, 6)])

    dir_norm = str(direction_mode or "BOTH").strip().upper()
    if btype == "VIRTUAL_TRIPWIRE":
        if len(pts) != 2:
            raise ValueError("Virtual Tripwire geometry must have exactly 2 endpoints [[x1, y1], [x2, y2]].")
        if math.hypot(pts[1][0] - pts[0][0], pts[1][1] - pts[0][1]) < 1e-4:
            raise ValueError("Virtual Tripwire endpoints cannot be identical (zero-length line).")
        if dir_norm not in TRIPWIRE_DIRECTIONS:
            raise ValueError(f"Tripwire direction_mode '{direction_mode}' must be one of {TRIPWIRE_DIRECTIONS}.")
    elif btype == "POLYGON_ZONE":
        if len(pts) < 3:
            raise ValueError("Polygon Monitoring Zone requires at least 3 vertices.")
        if _polygon_area(pts) < 1e-6:
            raise ValueError("Polygon vertices are degenerate (collinear or zero area).")
        if dir_norm not in POLYGON_DIRECTIONS:
            raise ValueError(f"Polygon direction_mode '{direction_mode}' must be one of {POLYGON_DIRECTIONS}.")
    elif btype == "DWELL_ZONE":
        if len(pts) < 3:
            raise ValueError("Dwell-Time Monitoring Zone requires at least 3 vertices.")
        if _polygon_area(pts) < 1e-6:
            raise ValueError("Dwell zone polygon vertices are degenerate (collinear or zero area).")
        if float(dwell_threshold_sec or 0.0) <= 0.0:
            raise ValueError("Dwell-Time Monitoring Zone requires dwell_threshold_sec > 0.")
        if dir_norm not in ("DWELL", "BOTH", "ENTER"):
            raise ValueError(f"Invalid DWELL_ZONE direction_mode '{direction_mode}'.")
    return pts


def _polygon_area(pts: Sequence[Sequence[float]]) -> float:
    n = len(pts)
    if n < 3:
        return 0.0
    area2 = 0.0
    for i in range(n):
        x1, y1 = float(pts[i][0]), float(pts[i][1])
        x2, y2 = float(pts[(i + 1) % n][0]), float(pts[(i + 1) % n][1])
        area2 += (x1 * y2) - (x2 * y1)
    return abs(area2) * 0.5


def anchor_point_for_detection(bbox: Sequence[float], cls_name: str = "person") -> Tuple[float, float]:
    """Return primary reference point in the same coordinate space as bbox.

    People (and ground-contacting subjects/vehicles) use bottom-center / footpoint
    ``((x1 + x2) / 2, y2)``.
    """
    x1, y1, x2, y2 = [float(v) for v in bbox[:4]]
    return ((x1 + x2) * 0.5, y2)


def _point_on_segment(px: float, py: float, ax: float, ay: float, bx: float, by: float, eps: float = 1e-6) -> bool:
    cross = (bx - ax) * (py - ay) - (by - ay) * (px - ax)
    scale = max(1.0, math.hypot(bx - ax, by - ay))
    if abs(cross) > eps * scale:
        return False
    min_x, max_x = min(ax, bx) - eps, max(ax, bx) + eps
    min_y, max_y = min(ay, by) - eps, max(ay, by) + eps
    return (min_x <= px <= max_x) and (min_y <= py <= max_y)


def point_in_polygon(pt: Tuple[float, float], polygon: Sequence[Sequence[float]]) -> bool:
    """Return True if point is strictly inside or on the boundary edge of polygon."""
    if not polygon or len(polygon) < 3:
        return False
    px, py = float(pt[0]), float(pt[1])
    n = len(polygon)
    # Exact boundary edge check first (consistent across both normalized floats and pixel ints).
    for i in range(n):
        ax, ay = float(polygon[i][0]), float(polygon[i][1])
        bx, by = float(polygon[(i + 1) % n][0]), float(polygon[(i + 1) % n][1])
        if _point_on_segment(px, py, ax, ay, bx, by, eps=1e-5):
            return True

    # Precise float ray-casting (avoids OpenCV int32 truncation for normalized 0..1 coordinates).
    inside = False
    j = n - 1
    for i in range(n):
        xi, yi = float(polygon[i][0]), float(polygon[i][1])
        xj, yj = float(polygon[j][0]), float(polygon[j][1])
        if (yi > py) != (yj > py):
            denom = yj - yi
            if abs(denom) > 1e-12:
                x_intersect = (xj - xi) * (py - yi) / denom + xi
                if px < x_intersect:
                    inside = not inside
        j = i
    return inside


def signed_side(p1: Tuple[float, float], p2: Tuple[float, float], pt: Tuple[float, float]) -> float:
    """2D cross product ``(p2 - p1) x (pt - p1)`` indicating which half-plane ``pt`` sits on.

    Convention in screen coordinates (x right, y down):
      - Moving from ``signed_side > 0`` to ``signed_side < 0`` is ``A_TO_B`` (along the
        directed arrow drawn perpendicular left-to-right relative to A -> B, i.e., clockwise normal).
      - Moving from ``signed_side < 0`` to ``signed_side > 0`` is ``B_TO_A``.
    """
    return (float(p2[0]) - float(p1[0])) * (float(pt[1]) - float(p1[1])) - (
        float(p2[1]) - float(p1[1])
    ) * (float(pt[0]) - float(p1[0]))


def tripwire_normal_arrow(p1: Tuple[float, float], p2: Tuple[float, float], length: float = 28.0) -> Tuple[Tuple[int, int], Tuple[int, int]]:
    """Compute midpoint + normal arrow tip aligned with ``A_TO_B`` (signed_side + -> -)."""
    ax, ay = float(p1[0]), float(p1[1])
    bx, by = float(p2[0]), float(p2[1])
    dx, dy = bx - ax, by - ay
    seg_len = max(1e-6, math.hypot(dx, dy))
    # signed_side decreases along (dy, -dx) (negative gradient of cross((dx, dy), pt-A))
    nx, ny = dy / seg_len, -dx / seg_len
    mx, my = (ax + bx) * 0.5, (ay + by) * 0.5
    return (int(round(mx)), int(round(my))), (int(round(mx + nx * length)), int(round(my + ny * length)))


def segments_intersect(
    a1: Tuple[float, float],
    a2: Tuple[float, float],
    b1: Tuple[float, float],
    b2: Tuple[float, float],
    *,
    eps: float = 1e-6,
) -> Optional[Tuple[float, float]]:
    """Return intersection point of segments [a1, a2] and [b1, b2], or None."""
    x1, y1 = float(a1[0]), float(a1[1])
    x2, y2 = float(a2[0]), float(a2[1])
    x3, y3 = float(b1[0]), float(b1[1])
    x4, y4 = float(b2[0]), float(b2[1])

    rx, ry = x2 - x1, y2 - y1
    sx, sy = x4 - x3, y4 - y3
    denom = rx * sy - ry * sx
    if abs(denom) < 1e-10:
        return None
    qpx, qpy = x3 - x1, y3 - y1
    t = (qpx * sy - qpy * sx) / denom
    u = (qpx * ry - qpy * rx) / denom
    if -eps <= t <= 1.0 + eps and -eps <= u <= 1.0 + eps:
        t_clamped = min(1.0, max(0.0, t))
        return (x1 + t_clamped * rx, y1 + t_clamped * ry)
    return None


def _bbox_iou(box_a: Sequence[float], box_b: Sequence[float]) -> float:
    ax1, ay1, ax2, ay2 = [float(v) for v in box_a[:4]]
    bx1, by1, bx2, by2 = [float(v) for v in box_b[:4]]
    ix1, iy1 = max(ax1, bx1), max(ay1, by1)
    ix2, iy2 = min(ax2, bx2), min(ay2, by2)
    iw, ih = max(0.0, ix2 - ix1), max(0.0, iy2 - iy1)
    inter = iw * ih
    if inter <= 0.0:
        return 0.0
    area_a = max(0.0, (ax2 - ax1) * (ay2 - ay1))
    area_b = max(0.0, (bx2 - bx1) * (by2 - by1))
    denom = area_a + area_b - inter
    return inter / denom if denom > 1e-9 else 0.0


@dataclass
class _LogicalTrackState:
    logical_id: str
    cls_name: str
    last_box: List[float]
    last_anchor_norm: Tuple[float, float]
    last_ts: float
    velocity_norm: Tuple[float, float] = (0.0, 0.0)
    raw_track_ids: set = field(default_factory=set)


class TrackContinuityBridge:
    """In-memory, single-pass anonymous track continuity bridge across short tracker interruptions.

    Does NOT create person identity (D8 compliant) or cross-camera identity. Maintains only
    ephemeral bounding-box kinematic continuity over gaps <= ``max_gap_sec``.
    """

    def __init__(
        self,
        *,
        max_gap_sec: float = 1.5,
        max_anchor_dist_norm: float = 0.08,
        min_iou: float = 0.25,
    ) -> None:
        self.max_gap_sec = float(max_gap_sec)
        self.max_anchor_dist_norm = float(max_anchor_dist_norm)
        self.min_iou = float(min_iou)
        self._raw_to_logical: Dict[str, str] = {}
        self._logical: Dict[str, _LogicalTrackState] = {}
        self._bridge_seq = 0
        self._frame_seq = 0

    def update_frame(
        self,
        dets: List[Dict[str, Any]],
        ts_sec: float,
        frame_w: int,
        frame_h: int,
    ) -> List[Dict[str, Any]]:
        """Resolve anonymous logical track IDs and normalized anchors for one frame's detections."""
        self._frame_seq += 1
        w = max(1.0, float(frame_w or 1))
        h = max(1.0, float(frame_h or 1))
        ts = float(ts_sec)

        active_this_frame: set = set()
        pending_new: List[Tuple[int, Dict[str, Any], Tuple[float, float], str]] = []
        resolved: List[Optional[Dict[str, Any]]] = [None] * len(dets)

        for idx, d in enumerate(dets):
            raw_tid = str(d.get("track") or "Untracked")
            cls_name = str(d.get("cls") or "unknown").lower()
            box = [float(v) for v in d["box"][:4]]
            ax, ay = anchor_point_for_detection(box, cls_name)
            anorm = (ax / w, ay / h)

            item = dict(d)
            item["anchor_px"] = (ax, ay)
            item["anchor_norm"] = anorm
            item["continuity_bridged"] = False

            if raw_tid != "Untracked" and raw_tid in self._raw_to_logical:
                lid = self._raw_to_logical[raw_tid]
                st_rec = self._logical.get(lid)
                if st_rec is not None and lid not in active_this_frame:
                    dt = max(1e-3, ts - st_rec.last_ts)
                    vx = (anorm[0] - st_rec.last_anchor_norm[0]) / dt
                    vy = (anorm[1] - st_rec.last_anchor_norm[1]) / dt
                    st_rec.velocity_norm = (
                        0.5 * st_rec.velocity_norm[0] + 0.5 * vx,
                        0.5 * st_rec.velocity_norm[1] + 0.5 * vy,
                    )
                    st_rec.last_box = box
                    st_rec.last_anchor_norm = anorm
                    st_rec.last_ts = ts
                    item["logical_track_id"] = lid
                    active_this_frame.add(lid)
                    resolved[idx] = item
                    continue

            pending_new.append((idx, item, anorm, raw_tid))

        # Match newly appearing or ID-switched detections against recently lost tracks (1-to-1 greedy)
        candidates: List[Tuple[float, int, str]] = []
        for idx, item, anorm, _raw_tid in pending_new:
            cls_name = str(item.get("cls") or "unknown").lower()
            box = [float(v) for v in item["box"][:4]]
            for lid, st_rec in self._logical.items():
                if lid in active_this_frame:
                    continue
                if st_rec.cls_name != cls_name:
                    continue
                gap = ts - st_rec.last_ts
                if gap <= 0.0 or gap > self.max_gap_sec:
                    continue
                pred_x = st_rec.last_anchor_norm[0] + st_rec.velocity_norm[0] * min(gap, 0.5)
                pred_y = st_rec.last_anchor_norm[1] + st_rec.velocity_norm[1] * min(gap, 0.5)
                dist_pred = math.hypot(anorm[0] - pred_x, anorm[1] - pred_y)
                dist_last = math.hypot(anorm[0] - st_rec.last_anchor_norm[0], anorm[1] - st_rec.last_anchor_norm[1])
                dist = min(dist_pred, dist_last)
                iou = _bbox_iou(box, st_rec.last_box)
                if iou >= self.min_iou or dist <= self.max_anchor_dist_norm:
                    cost = dist - 0.15 * iou
                    candidates.append((cost, idx, lid))

        candidates.sort(key=lambda row: row[0])
        assigned_idx: set = set()
        assigned_lid: set = set()
        for _cost, idx, lid in candidates:
            if idx in assigned_idx or lid in assigned_lid:
                continue
            assigned_idx.add(idx)
            assigned_lid.add(lid)

        idx_to_lid = {idx: lid for _cost, idx, lid in candidates if idx in assigned_idx and lid in assigned_lid}
        # Ensure strict 1-to-1 lookup from greedy pass:
        greedy_map: Dict[int, str] = {}
        used_l: set = set()
        for _cost, idx, lid in candidates:
            if idx not in greedy_map and lid not in used_l:
                greedy_map[idx] = lid
                used_l.add(lid)
        idx_to_lid = greedy_map

        for idx, item, anorm, raw_tid in pending_new:
            cls_name = str(item.get("cls") or "unknown").lower()
            box = [float(v) for v in item["box"][:4]]
            matched_lid = idx_to_lid.get(idx)
            if matched_lid is not None:
                st_rec = self._logical[matched_lid]
                dt = max(1e-3, ts - st_rec.last_ts)
                vx = (anorm[0] - st_rec.last_anchor_norm[0]) / dt
                vy = (anorm[1] - st_rec.last_anchor_norm[1]) / dt
                st_rec.velocity_norm = (0.4 * st_rec.velocity_norm[0] + 0.6 * vx, 0.4 * st_rec.velocity_norm[1] + 0.6 * vy)
                st_rec.last_box = box
                st_rec.last_anchor_norm = anorm
                st_rec.last_ts = ts
                if raw_tid != "Untracked":
                    st_rec.raw_track_ids.add(raw_tid)
                    self._raw_to_logical[raw_tid] = matched_lid
                item["logical_track_id"] = matched_lid
                item["continuity_bridged"] = True
                active_this_frame.add(matched_lid)
            else:
                if raw_tid != "Untracked":
                    lid = raw_tid
                    self._raw_to_logical[raw_tid] = lid
                else:
                    self._bridge_seq += 1
                    lid = f"UNTRK-{self._frame_seq}-{self._bridge_seq}"
                self._logical[lid] = _LogicalTrackState(
                    logical_id=lid,
                    cls_name=cls_name,
                    last_box=box,
                    last_anchor_norm=anorm,
                    last_ts=ts,
                    raw_track_ids={raw_tid} if raw_tid != "Untracked" else set(),
                )
                item["logical_track_id"] = lid
                active_this_frame.add(lid)
            resolved[idx] = item

        # Prune stale lost tracks well past max_gap_sec
        stale = [lid for lid, st_rec in self._logical.items() if (ts - st_rec.last_ts) > max(self.max_gap_sec * 3.0, 5.0)]
        for lid in stale:
            st_rec = self._logical.pop(lid, None)
            if st_rec:
                for rt in st_rec.raw_track_ids:
                    if self._raw_to_logical.get(rt) == lid:
                        self._raw_to_logical.pop(rt, None)

        return [r for r in resolved if r is not None]


def draw_boundaries_on_frame(
    frame_bgr: np.ndarray,
    boundaries: Sequence[Dict[str, Any]],
    *,
    highlight_id: Optional[str] = None,
) -> np.ndarray:
    """Return a copy of frame_bgr overlaid with polygon zones, tripwires, and dwell zones."""
    out = frame_bgr.copy()
    h, w = out.shape[:2]
    for b in boundaries or []:
        btype = str(b.get("boundary_type") or b.get("rule_type") or "POLYGON_ZONE").upper()
        coords = b.get("geometry") or b.get("geometry_json") or b.get("zone_coords") or b.get("line_coords") or []
        if isinstance(coords, str):
            import json
            try:
                coords = json.loads(coords)
            except Exception:
                coords = []
        if not coords:
            continue
        px_pts = resolve_geometry_to_pixels(coords, w, h)
        if not px_pts:
            continue
        is_enabled = bool(b.get("is_enabled", 1))
        bid = str(b.get("boundary_id") or b.get("rule_id") or "")
        is_hi = bool(highlight_id and bid == highlight_id)
        default_hex = DEFAULT_BOUNDARY_COLORS.get(btype, "#38BDF8")
        color = _hex_to_bgr(str(b.get("color_hex") or default_hex))
        if not is_enabled:
            color = (148, 163, 184)
        thickness = 3 if is_hi else (2 if is_enabled else 1)
        name = str(b.get("name") or bid or btype)
        dir_mode = str(b.get("direction_mode") or b.get("direction") or "BOTH").upper()

        if btype in ("VIRTUAL_TRIPWIRE", "LINE_CROSS") and len(px_pts) >= 2:
            p1 = (int(round(px_pts[0][0])), int(round(px_pts[0][1])))
            p2 = (int(round(px_pts[1][0])), int(round(px_pts[1][1])))
            cv2.line(out, p1, p2, color, thickness, lineType=cv2.LINE_AA)
            cv2.circle(out, p1, 5, color, -1)
            cv2.circle(out, p2, 5, color, -1)
            cv2.putText(out, "A", (p1[0] + 6, max(16, p1[1] - 4)), cv2.FONT_HERSHEY_SIMPLEX, 0.45, color, 1)
            cv2.putText(out, "B", (p2[0] + 6, max(16, p2[1] - 4)), cv2.FONT_HERSHEY_SIMPLEX, 0.45, color, 1)
            mid, tip_ab = tripwire_normal_arrow(p1, p2, length=24.0)
            _, tip_ba = tripwire_normal_arrow(p2, p1, length=24.0)
            if dir_mode in ("A_TO_B", "BOTH"):
                cv2.arrowedLine(out, mid, tip_ab, color, 2, tipLength=0.35)
            if dir_mode in ("B_TO_A", "BOTH"):
                cv2.arrowedLine(out, mid, tip_ba, color, 2, tipLength=0.35)
            lbl = f"{name} [{dir_mode}]" + ("" if is_enabled else " (OFF)")
            cv2.putText(out, lbl[:40], (mid[0] + 6, max(18, mid[1] - 8)), cv2.FONT_HERSHEY_SIMPLEX, 0.48, color, 1)
        elif len(px_pts) >= 3:
            pts_arr = np.array([[int(round(x)), int(round(y))] for x, y in px_pts], np.int32).reshape((-1, 1, 2))
            if is_enabled:
                fill_overlay = out.copy()
                cv2.fillPoly(fill_overlay, [pts_arr], color)
                cv2.addWeighted(fill_overlay, 0.16 if not is_hi else 0.24, out, 0.84 if not is_hi else 0.76, 0, out)
            cv2.polylines(out, [pts_arr], True, color, thickness, lineType=cv2.LINE_AA)
            if btype == "DWELL_ZONE":
                dwell_s = float(b.get("dwell_threshold_sec") or b.get("dwell_sec") or 0.0)
                tag = f"{name} [DWELL>={dwell_s:.0f}s]"
            else:
                tag = f"{name} [{dir_mode}]"
            if not is_enabled:
                tag += " (OFF)"
            tx = int(round(px_pts[0][0])) + 6
            ty = max(18, int(round(px_pts[0][1])) + 18)
            cv2.putText(out, tag[:44], (tx, ty), cv2.FONT_HERSHEY_SIMPLEX, 0.48, color, 1)
    return out
