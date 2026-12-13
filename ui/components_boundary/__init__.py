"""Interactive 2D normalized visual boundary canvas component for TRACE-AI PROTECT.

Provides an offline, zero-external-dependency Streamlit bidirectional custom component
wrapping an HTML5 Canvas editor for drawing and adjusting:
  - POLYGON_ZONE (cyan #38bdf8, >=3 vertices)
  - VIRTUAL_TRIPWIRE (amber #f59e0b, 2 endpoints A/B + perpendicular normal arrow)
  - DWELL_ZONE (violet #a855f7, >=3 vertices + dwell threshold label)

All coordinates are normalized [0.0, 1.0] 2D image-plane coordinates.
"""
from __future__ import annotations

import base64
import json
import math
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np

from services.protect.boundary_geometry import (
    BOUNDARY_TYPES,
    DEFAULT_BOUNDARY_COLORS,
    DWELL_DIRECTIONS,
    POLYGON_DIRECTIONS,
    TRIPWIRE_DIRECTIONS,
    normalize_geometry,
)

FRONTEND_DIR: Path = Path(__file__).resolve().parent / "frontend"

_VALID_DIRECTIONS = set(POLYGON_DIRECTIONS) | set(TRIPWIRE_DIRECTIONS) | set(DWELL_DIRECTIONS)

try:
    import streamlit.components.v1 as _st_components

    if FRONTEND_DIR.is_dir():
        _component_func: Optional[Callable[..., Any]] = _st_components.declare_component(
            "protect_boundary_editor",
            path=str(FRONTEND_DIR),
        )
    else:
        _component_func = None
except Exception:
    _component_func = None


def _get_component_func() -> Optional[Callable[..., Any]]:
    """Return the declared Streamlit component callable, declaring lazily if needed."""
    global _component_func
    if _component_func is not None:
        return _component_func
    try:
        import streamlit.components.v1 as st_components

        if FRONTEND_DIR.is_dir():
            _component_func = st_components.declare_component(
                "protect_boundary_editor",
                path=str(FRONTEND_DIR),
            )
    except Exception:
        _component_func = None
    return _component_func


def sanitize_normalized_geometry(
    geometry: Any,
    *,
    boundary_type: Optional[str] = None,
) -> List[List[float]]:
    """Clamp and round a list of [x, y] pairs into normalized [0.0, 1.0] coordinates."""
    if isinstance(geometry, str):
        try:
            geometry = json.loads(geometry)
        except Exception:
            return []
    if not isinstance(geometry, (list, tuple)):
        return []

    pts: List[List[float]] = []
    for pt in geometry:
        if not isinstance(pt, (list, tuple)) or len(pt) != 2:
            continue
        try:
            x = float(pt[0])
            y = float(pt[1])
        except (TypeError, ValueError):
            continue
        if not (math.isfinite(x) and math.isfinite(y)):
            continue
        nx = min(1.0, max(0.0, x))
        ny = min(1.0, max(0.0, y))
        pts.append([round(nx, 6), round(ny, 6)])

    btype = str(boundary_type or "").strip().upper()
    if btype == "VIRTUAL_TRIPWIRE" and len(pts) > 2:
        pts = pts[:2]
    return pts


def frame_to_base64_jpeg(
    frame_bgr: np.ndarray,
    max_width: int = 960,
    quality: int = 85,
) -> Tuple[str, int, int]:
    """Encode an OpenCV BGR frame as a base64 JPEG string plus (width, height).

    Resizes proportionally if the frame width exceeds ``max_width``.
    """
    if frame_bgr is None or not isinstance(frame_bgr, np.ndarray) or frame_bgr.size == 0:
        raise ValueError("frame_bgr must be a non-empty numpy.ndarray.")

    img = frame_bgr
    if img.ndim == 2:
        img = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
    elif img.ndim == 3 and img.shape[2] == 4:
        img = cv2.cvtColor(img, cv2.COLOR_BGRA2BGR)
    elif img.ndim != 3 or img.shape[2] != 3:
        raise ValueError(f"Unsupported frame shape {img.shape}; expected HxWx3 BGR array.")

    if img.dtype != np.uint8:
        img = np.clip(img, 0, 255).astype(np.uint8)

    h, w = img.shape[:2]
    if max_width and max_width > 0 and w > int(max_width):
        new_w = int(max_width)
        new_h = max(1, int(round(h * (new_w / float(w)))))
        img = cv2.resize(img, (new_w, new_h), interpolation=cv2.INTER_AREA)
        h, w = img.shape[:2]

    q = max(30, min(98, int(quality)))
    ok, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, q])
    if not ok:
        raise RuntimeError("cv2.imencode('.jpg', ...) failed to encode frame.")

    b64 = base64.b64encode(buf.tobytes()).decode("ascii")
    return b64, int(w), int(h)


def make_fallback_preview_frame(
    width: int = 640,
    height: int = 360,
    title: str = "NO CAMERA FRAME YET",
    subtitle: str = "",
) -> np.ndarray:
    """Generate a dark calibrated grid BGR preview when no camera/video frame exists."""
    w = max(120, int(width or 640))
    h = max(90, int(height or 360))

    # Deep tactical obsidian canvas (#0b1220 -> BGR (32, 18, 11))
    canvas = np.full((h, w, 3), (32, 18, 11), dtype=np.uint8)

    # Subtle minor grid (10x10 normalized divisions) and major quarter lines
    minor_color = (52, 34, 22)
    major_color = (82, 54, 34)
    cyan_dim = (140, 108, 36)
    cyan_bright = (248, 189, 56)  # #38bdf8 in BGR

    for i in range(1, 10):
        x = int(round((i / 10.0) * w))
        y = int(round((i / 10.0) * h))
        col = major_color if i in (2, 5, 8) else minor_color
        cv2.line(canvas, (x, 0), (x, h), col, 1, lineType=cv2.LINE_AA)
        cv2.line(canvas, (0, y), (w, y), col, 1, lineType=cv2.LINE_AA)

    # Outer calibrated border + corner reticles
    cv2.rectangle(canvas, (2, 2), (w - 3, h - 3), cyan_dim, 1)
    arm = max(12, min(w, h) // 16)
    corners = [
        ((8, 8), (8 + arm, 8), (8, 8 + arm)),
        ((w - 9, 8), (w - 9 - arm, 8), (w - 9, 8 + arm)),
        ((8, h - 9), (8 + arm, h - 9), (8, h - 9 - arm)),
        ((w - 9, h - 9), (w - 9 - arm, h - 9), (w - 9, h - 9 - arm)),
    ]
    for c, h_end, v_end in corners:
        cv2.line(canvas, c, h_end, cyan_bright, 2, lineType=cv2.LINE_AA)
        cv2.line(canvas, c, v_end, cyan_bright, 2, lineType=cv2.LINE_AA)

    # Normalized scale markers
    cv2.putText(canvas, "(0.0, 0.0)", (14, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (160, 148, 128), 1, cv2.LINE_AA)
    cv2.putText(canvas, "(1.0, 1.0)", (max(12, w - 88), h - 14), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (160, 148, 128), 1, cv2.LINE_AA)

    # Center crosshair
    cx, cy = w // 2, h // 2
    cv2.line(canvas, (cx - 14, cy), (cx + 14, cy), cyan_dim, 1, cv2.LINE_AA)
    cv2.line(canvas, (cx, cy - 14), (cx, cy + 14), cyan_dim, 1, cv2.LINE_AA)

    # Title & subtitle centered
    title_text = str(title or "NO CAMERA FRAME YET")[:56]
    (tw, th), _ = cv2.getTextSize(title_text, cv2.FONT_HERSHEY_SIMPLEX, 0.65, 2)
    tx = max(12, (w - tw) // 2)
    ty = max(36, cy - 16 if subtitle else cy + th // 2)
    cv2.putText(canvas, title_text, (tx, ty), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (241, 245, 249), 2, cv2.LINE_AA)

    if subtitle:
        sub_text = str(subtitle)[:78]
        (sw, _), _ = cv2.getTextSize(sub_text, cv2.FONT_HERSHEY_SIMPLEX, 0.44, 1)
        sx = max(12, (w - sw) // 2)
        cv2.putText(canvas, sub_text, (sx, min(h - 24, ty + 28)), cv2.FONT_HERSHEY_SIMPLEX, 0.44, (184, 163, 148), 1, cv2.LINE_AA)

    return canvas


def _prepare_saved_boundaries(
    saved_boundaries: Sequence[Dict[str, Any]],
    frame_w: int,
    frame_h: int,
) -> List[Dict[str, Any]]:
    """Normalize and sanitize saved boundary payloads for JSON transport to the canvas."""
    prepared: List[Dict[str, Any]] = []
    for item in saved_boundaries or []:
        if not isinstance(item, dict):
            continue
        btype = str(item.get("boundary_type") or item.get("rule_type") or "POLYGON_ZONE").strip().upper()
        if btype == "LINE_CROSS":
            btype = "VIRTUAL_TRIPWIRE"
        if btype not in BOUNDARY_TYPES:
            btype = "POLYGON_ZONE"

        raw_coords = (
            item.get("geometry")
            or item.get("geometry_json")
            or item.get("zone_coords")
            or item.get("line_coords")
            or []
        )
        if isinstance(raw_coords, str):
            try:
                raw_coords = json.loads(raw_coords)
            except Exception:
                raw_coords = []
        if not isinstance(raw_coords, (list, tuple)) or not raw_coords:
            continue

        # Convert legacy pixel coordinates to normalized [0..1] if needed.
        try:
            norm_coords = normalize_geometry(raw_coords, frame_w, frame_h)
        except Exception:
            norm_coords = sanitize_normalized_geometry(raw_coords, boundary_type=btype)
        if not norm_coords:
            continue

        bid = str(item.get("boundary_id") or item.get("rule_id") or "")
        name = str(item.get("name") or bid or btype)
        dir_mode = str(item.get("direction_mode") or item.get("direction") or "BOTH").strip().upper()
        if dir_mode not in _VALID_DIRECTIONS:
            dir_mode = "DWELL" if btype == "DWELL_ZONE" else "BOTH"

        color_hex = str(item.get("color_hex") or DEFAULT_BOUNDARY_COLORS.get(btype, "#38BDF8"))
        try:
            dwell_sec = float(item.get("dwell_threshold_sec") or item.get("dwell_sec") or 0.0)
        except (TypeError, ValueError):
            dwell_sec = 0.0

        prepared.append(
            {
                "boundary_id": bid,
                "name": name,
                "boundary_type": btype,
                "direction_mode": dir_mode,
                "dwell_threshold_sec": dwell_sec,
                "is_enabled": bool(item.get("is_enabled", 1)),
                "color_hex": color_hex,
                "geometry": norm_coords,
            }
        )
    return prepared


def render_boundary_editor(
    *,
    camera_id: str,
    preview_bgr: Optional[np.ndarray],
    boundary_type: str,
    direction_mode: str,
    active_geometry: Sequence[Sequence[float]],
    saved_boundaries: Sequence[Dict[str, Any]],
    dwell_threshold_sec: float = 10.0,
    highlight_id: Optional[str] = None,
    key: str = "protect_boundary_canvas",
) -> Optional[Dict[str, Any]]:
    """Render the interactive visual boundary canvas and return sanitized edited geometry."""
    btype = str(boundary_type or "POLYGON_ZONE").strip().upper()
    if btype not in BOUNDARY_TYPES:
        btype = "POLYGON_ZONE"

    dir_norm = str(direction_mode or "BOTH").strip().upper()
    if dir_norm not in _VALID_DIRECTIONS:
        dir_norm = "DWELL" if btype == "DWELL_ZONE" else "BOTH"

    frame = preview_bgr
    if frame is None or not isinstance(frame, np.ndarray) or frame.size == 0:
        frame = make_fallback_preview_frame(
            title="NO CAMERA FRAME YET",
            subtitle=f"Camera: {camera_id or 'UNASSIGNED'} - Draw on calibrated [0.0, 1.0] grid",
        )

    image_b64, img_w, img_h = frame_to_base64_jpeg(frame, max_width=960)
    clean_active = sanitize_normalized_geometry(active_geometry, boundary_type=btype)
    clean_saved = _prepare_saved_boundaries(saved_boundaries, img_w, img_h)

    comp = _get_component_func()
    if comp is None:
        return None

    try:
        raw_result = comp(
            camera_id=str(camera_id or ""),
            image_b64=image_b64,
            image_width=img_w,
            image_height=img_h,
            boundary_type=btype,
            direction_mode=dir_norm,
            dwell_threshold_sec=float(dwell_threshold_sec or 10.0),
            active_geometry=clean_active,
            saved_boundaries=clean_saved,
            highlight_id=str(highlight_id) if highlight_id else None,
            default=None,
            key=key,
        )
    except Exception:
        return None

    if not isinstance(raw_result, dict):
        return None

    res_btype = str(raw_result.get("boundary_type") or btype).strip().upper()
    if res_btype not in BOUNDARY_TYPES:
        res_btype = btype

    res_dir = str(raw_result.get("direction_mode") or dir_norm).strip().upper()
    if res_dir not in _VALID_DIRECTIONS:
        res_dir = dir_norm

    pts = sanitize_normalized_geometry(
        raw_result.get("geometry") if "geometry" in raw_result else raw_result.get("points"),
        boundary_type=res_btype,
    )
    try:
        rev_int = int(raw_result.get("revision") or 0)
    except (TypeError, ValueError):
        rev_int = 0
    return {
        "geometry": pts,
        "boundary_type": res_btype,
        "direction_mode": res_dir,
        "camera_id": str(raw_result.get("camera_id") or camera_id or ""),
        "action": str(raw_result.get("action") or "edit"),
        "revision": rev_int,
    }


__all__ = [
    "FRONTEND_DIR",
    "frame_to_base64_jpeg",
    "make_fallback_preview_frame",
    "render_boundary_editor",
    "sanitize_normalized_geometry",
]
