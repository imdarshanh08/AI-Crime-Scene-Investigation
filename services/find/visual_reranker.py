"""In-Memory Visual Attribute, Spatial Geometry & Re-ID Reranker for FIND.

Provides:
- Center-weighted HSV + CIELAB color matching (reduces background bleed)
- Relative bounding-box size & heuristic shape/detail cues (thin, round, button, zip)
- Same-frame 2D spatial geometry scoring against COCO anchor detections
- Attribute-guided region proposal extractor for opt-in open-vocab search
- Pluggable OpenCLIP interface (cleanly False when uninstalled; zero downloads)
- Post-scan OSNet 512-d embedding similarity (strictly after YOLO release, via gpu_coordinator)
"""

from __future__ import annotations

import importlib.util
import logging
import math
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np

logger = logging.getLogger(__name__)

# Prototype CIELAB centroids in OpenCV 8-bit Lab space (L: 0..255, a: 0..255 [128=neutral], b: 0..255 [128=neutral]).
_LAB_PROTOTYPES: Dict[str, Tuple[float, float, float]] = {
    "black": (28.0, 128.0, 128.0),
    "white": (235.0, 128.0, 128.0),
    "grey": (132.0, 128.0, 128.0),
    "silver": (178.0, 128.0, 128.0),
    "red": (125.0, 195.0, 165.0),
    "blue": (105.0, 138.0, 72.0),
    "green": (135.0, 82.0, 162.0),
    "yellow": (215.0, 120.0, 196.0),
    "golden": (182.0, 134.0, 184.0),
    "orange": (165.0, 168.0, 188.0),
    "purple": (98.0, 168.0, 92.0),
    "pink": (175.0, 174.0, 126.0),
    "brown": (92.0, 144.0, 152.0),
}


def open_clip_available() -> bool:
    """Return True only if open_clip is already installed locally (never downloads)."""
    try:
        return importlib.util.find_spec("open_clip") is not None
    except Exception:
        return False


def score_with_open_clip(crop_bgr: np.ndarray, text_prompt: str) -> Optional[float]:
    """Optional OpenCLIP similarity hook; returns None cleanly when open_clip is not installed."""
    if not open_clip_available() or crop_bgr is None or crop_bgr.size == 0 or not text_prompt:
        return None
    return None


def _center_weight_map(h: int, w: int) -> np.ndarray:
    """2D Gaussian-like foreground weight map emphasizing the center of a bounding box."""
    ys = np.linspace(-1.0, 1.0, max(1, h), dtype=np.float32)
    xs = np.linspace(-1.0, 1.0, max(1, w), dtype=np.float32)
    yy, xx = np.meshgrid(ys, xs, indexing="ij")
    weights = np.exp(-1.5 * (xx * xx + yy * yy))
    total = float(weights.sum())
    return weights / (total if total > 0 else 1.0)


def _hsv_color_mask(hsv: np.ndarray, color: str) -> np.ndarray:
    """Return a boolean mask of pixels matching ``color`` in OpenCV HSV space."""
    h = hsv[:, :, 0]
    s = hsv[:, :, 1]
    v = hsv[:, :, 2]
    c = color.lower().strip()

    if c == "red":
        return ((h <= 11) | (h >= 165)) & (s >= 55) & (v >= 40)
    if c == "blue":
        return (h >= 94) & (h <= 136) & (s >= 45) & (v >= 35)
    if c == "green":
        return (h >= 36) & (h <= 88) & (s >= 40) & (v >= 35)
    if c == "yellow":
        return (h >= 19) & (h <= 36) & (s >= 55) & (v >= 70)
    if c == "golden":
        return (h >= 14) & (h <= 36) & (s >= 45) & (v >= 65)
    if c == "orange":
        return (h >= 9) & (h <= 22) & (s >= 70) & (v >= 60)
    if c == "purple":
        return (h >= 132) & (h <= 165) & (s >= 40) & (v >= 35)
    if c == "pink":
        return (h >= 145) & (h <= 176) & (s >= 22) & (s <= 190) & (v >= 105)
    if c == "black":
        return (v <= 68) | ((v <= 85) & (s <= 55))
    if c == "white":
        return (s <= 48) & (v >= 175)
    if c in ("grey", "gray", "silver"):
        return (s <= 55) & (v >= 60) & (v <= 215)
    if c == "brown":
        return (h >= 6) & (h <= 24) & (s >= 35) & (s <= 200) & (v >= 30) & (v <= 150)
    return np.zeros(h.shape, dtype=bool)


def score_color_match(crop_bgr: np.ndarray, colors: List[str]) -> Tuple[Optional[float], List[str]]:
    """Score how well a crop matches requested colors using center-weighted HSV + CIELAB."""
    if not colors or crop_bgr is None or crop_bgr.size == 0:
        return None, []
    ch, cw = crop_bgr.shape[:2]
    if ch < 2 or cw < 2:
        return 0.0, []

    # Resize large crops for fast deterministic pixel statistics.
    if max(ch, cw) > 128:
        scale = 128.0 / float(max(ch, cw))
        crop_small = cv2.resize(crop_bgr, (max(2, int(cw * scale)), max(2, int(ch * scale))), interpolation=cv2.INTER_AREA)
    else:
        crop_small = crop_bgr

    sh, sw = crop_small.shape[:2]
    weights = _center_weight_map(sh, sw)
    hsv = cv2.cvtColor(crop_small, cv2.COLOR_BGR2HSV)
    lab = cv2.cvtColor(crop_small, cv2.COLOR_BGR2LAB).astype(np.float32)

    # Compute center-weighted mean Lab vector.
    mean_l = float((lab[:, :, 0] * weights).sum())
    mean_a = float((lab[:, :, 1] * weights).sum())
    mean_b = float((lab[:, :, 2] * weights).sum())

    scores: List[float] = []
    tags: List[str] = []
    for color in colors:
        mask = _hsv_color_mask(hsv, color)
        fg_ratio = float(weights[mask].sum())
        # Boost slightly when color is present as a concentrated foreground object inside a messy box.
        hsv_score = min(1.0, fg_ratio / 0.35) if fg_ratio > 0.04 else fg_ratio * 2.5

        proto = _LAB_PROTOTYPES.get(color.lower())
        if proto is not None:
            if color.lower() in ("black", "white", "grey", "silver"):
                dist = math.sqrt((mean_l - proto[0]) ** 2 + 1.4 * ((mean_a - proto[1]) ** 2 + (mean_b - proto[2]) ** 2))
            else:
                # Emphasize chromatic a*, b* axes over raw brightness so shaded blue still matches blue.
                dist = math.sqrt(0.35 * (mean_l - proto[0]) ** 2 + (mean_a - proto[1]) ** 2 + (mean_b - proto[2]) ** 2)
            lab_score = math.exp(-dist / 55.0)
        else:
            lab_score = hsv_score

        combined = round(max(0.0, min(1.0, 0.70 * hsv_score + 0.30 * lab_score)), 3)
        scores.append(combined)
        if combined >= 0.45:
            tags.append(f"color:{color} ({combined:.2f})")

    return round(float(max(scores)), 3) if scores else None, tags


def score_size_match(bbox: List[int], frame_shape: Tuple[int, ...], sizes: List[str]) -> Tuple[Optional[float], List[str]]:
    """Score relative bbox area against size descriptors ('small', 'medium', 'large')."""
    if not sizes or len(bbox) != 4 or not frame_shape:
        return None, []
    fh, fw = int(frame_shape[0]), int(frame_shape[1])
    frame_area = max(1.0, float(fh * fw))
    bw = max(1.0, float(bbox[2] - bbox[0]))
    bh = max(1.0, float(bbox[3] - bbox[1]))
    ratio = (bw * bh) / frame_area

    scores: List[float] = []
    tags: List[str] = []
    for sz in sizes:
        s = sz.lower()
        if s in ("small", "tiny", "mini", "miniature", "little"):
            sc = 1.0 if ratio <= 0.05 else max(0.0, 1.0 - (ratio - 0.05) / 0.14)
        elif s in ("medium", "mid-sized"):
            if 0.03 <= ratio <= 0.22:
                sc = 1.0
            elif ratio < 0.03:
                sc = max(0.2, ratio / 0.03)
            else:
                sc = max(0.0, 1.0 - (ratio - 0.22) / 0.25)
        else:  # large, big, huge, oversized
            sc = 1.0 if ratio >= 0.12 else max(0.0, ratio / 0.12)
        sc = round(float(sc), 3)
        scores.append(sc)
        if sc >= 0.50:
            tags.append(f"size:{sz} ({sc:.2f})")

    return round(float(max(scores)), 3) if scores else None, tags


def score_shape_and_features(
    crop_bgr: np.ndarray,
    bbox: List[int],
    shapes: List[str],
    materials: List[str],
    features: List[str],
) -> Tuple[Optional[float], List[str]]:
    """Heuristic aspect-ratio, circularity, and local edge-detail cues for shape/material/feature terms."""
    if not (shapes or materials or features) or crop_bgr is None or crop_bgr.size == 0:
        return None, []
    ch, cw = crop_bgr.shape[:2]
    if ch < 4 or cw < 4:
        return 0.0, []

    bw = max(1.0, float(bbox[2] - bbox[0]))
    bh = max(1.0, float(bbox[3] - bbox[1]))
    aspect = max(bw / bh, bh / bw)

    gray = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2GRAY)
    edges = cv2.Canny(gray, 50, 150)
    edge_density = float(np.count_nonzero(edges)) / float(edges.size)

    scores: List[float] = []
    tags: List[str] = []

    for sh in shapes:
        s = sh.lower()
        if s in ("thin", "slim", "narrow"):
            # Elongated box or wireframe edge structure (e.g., spectacles frame)
            elong = min(1.0, max(0.0, (aspect - 1.2) / 1.5))
            wire = min(1.0, edge_density / 0.14) if edge_density >= 0.04 else 0.0
            sc = max(elong, 0.75 * wire)
        elif s in ("round", "circular", "oval"):
            sym = max(0.0, 1.0 - abs(1.0 - bw / bh) * 0.8)
            contours, _ = cv2.findContours(edges, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            circ = 0.0
            if contours:
                c = max(contours, key=cv2.contourArea)
                perim = cv2.arcLength(c, True)
                area = cv2.contourArea(c)
                if perim > 1.0:
                    circ = min(1.0, (4.0 * math.pi * area) / (perim * perim))
            sc = 0.55 * sym + 0.45 * circ
        elif s in ("tall", "long"):
            sc = min(1.0, max(0.0, (bh / bw - 1.1) / 1.2))
        elif s in ("wide", "flat", "rectangular", "square"):
            sc = min(1.0, 0.4 + 0.6 * min(1.0, bw / bh)) if s in ("wide", "flat") else 0.7
        else:
            sc = 0.5
        sc = round(float(sc), 3)
        scores.append(sc)
        if sc >= 0.45:
            tags.append(f"shape:{sh} ({sc:.2f})")

    # Feature cues (heuristic edge/contrast checks only)
    feat_blob = " ".join(features + materials).lower()
    if any(k in feat_blob for k in ("button", "buttons")):
        # Check center-region local contrast / small detail blob inside the crop
        cy1, cy2 = max(0, ch // 5), min(ch, (4 * ch) // 5)
        cx1, cx2 = max(0, cw // 5), min(cw, (4 * cw) // 5)
        inner = gray[cy1:cy2, cx1:cx2]
        if inner.size > 0:
            inner_std = float(np.std(inner))
            inner_edges = float(np.count_nonzero(edges[cy1:cy2, cx1:cx2])) / float(max(1, inner.size))
            btn_score = round(min(1.0, 0.5 * min(1.0, inner_std / 32.0) + 0.5 * min(1.0, inner_edges / 0.08)), 3)
            scores.append(btn_score)
            if btn_score >= 0.40:
                tags.append(f"detail_cue:button_contrast ({btn_score:.2f})")

    if any(k in feat_blob for k in ("zip", "zipper", "strap", "stripes", "striped")):
        # Directional gradient / linear seam contrast
        gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
        gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
        grad_energy = float(np.mean(np.abs(gx) + np.abs(gy)))
        lin_score = round(min(1.0, 0.5 * min(1.0, grad_energy / 28.0) + 0.5 * min(1.0, edge_density / 0.12)), 3)
        scores.append(lin_score)
        if lin_score >= 0.40:
            tags.append(f"detail_cue:linear_seam ({lin_score:.2f})")

    if any(k in feat_blob for k in ("frame", "metal", "metallic", "golden", "leather", "plastic", "wooden", "glass")):
        tex_score = round(min(1.0, 0.35 + 0.65 * min(1.0, edge_density / 0.12)), 3)
        scores.append(tex_score)
        if tex_score >= 0.45:
            tags.append(f"texture_cue:edge_structure ({tex_score:.2f})")

    if not scores:
        return None, []
    return round(float(sum(scores) / len(scores)), 3), tags


def _bbox_diag(b: List[int]) -> float:
    return max(1.0, math.hypot(float(b[2] - b[0]), float(b[3] - b[1])))


def _bbox_edge_distance(a: List[int], b: List[int]) -> float:
    dx = max(0, max(a[0] - b[2], b[0] - a[2]))
    dy = max(0, max(a[1] - b[3], b[1] - a[3]))
    return math.hypot(float(dx), float(dy))


def score_spatial_relation(
    target_bbox: List[int],
    relation: str,
    anchor_bbox: List[int],
    anchor_class: str,
) -> float:
    """Compute geometric compatibility [0, 1] between target bbox and an anchor bbox in 2D image coordinates."""
    tx1, ty1, tx2, ty2 = [float(v) for v in target_bbox]
    ax1, ay1, ax2, ay2 = [float(v) for v in anchor_bbox]
    tcx, tcy = (tx1 + tx2) / 2.0, (ty1 + ty2) / 2.0
    acx, acy = (ax1 + ax2) / 2.0, (ay1 + ay2) / 2.0
    aw = max(1.0, ax2 - ax1)
    ah = max(1.0, ay2 - ay1)
    a_diag = _bbox_diag(anchor_bbox)
    t_diag = _bbox_diag(target_bbox)
    scale = max(a_diag, t_diag)

    rel = relation.lower().strip()
    if rel in ("on", "on top of"):
        # In 2D CCTV views of tables/couches, an object ON the surface has X near/inside [ax1, ax2]
        # and its bottom (ty2) either just above ay1 or resting on the upper tabletop inside [ay1, ay1 + 0.85*ah].
        x_margin = 0.18 * aw
        in_x = (ax1 - x_margin) <= tcx <= (ax2 + x_margin)
        if not in_x:
            x_dist = min(abs(tcx - ax1), abs(tcx - ax2))
            x_score = max(0.0, 1.0 - x_dist / (0.6 * aw))
        else:
            x_score = 1.0

        top_band_min = ay1 - 0.30 * ah
        top_band_max = ay1 + 0.85 * ah
        if top_band_min <= ty2 <= top_band_max and ty1 < ay2:
            y_score = 1.0 if ty2 <= ay1 + 0.65 * ah else max(0.4, 1.0 - (ty2 - (ay1 + 0.65 * ah)) / (0.35 * ah))
        elif ty2 < top_band_min:
            y_score = max(0.0, 1.0 - (top_band_min - ty2) / (0.6 * ah))
        else:
            y_score = 0.0
        return round(0.45 * x_score + 0.55 * y_score, 3)

    if rel in ("above", "over"):
        x_align = max(0.0, 1.0 - max(0.0, max(ax1 - tcx, tcx - ax2)) / (0.75 * aw))
        if ty2 <= ay1 + 0.15 * ah:
            gap = max(0.0, ay1 - ty2)
            y_score = max(0.0, 1.0 - gap / (1.2 * ah))
        else:
            y_score = 0.0
        return round(0.45 * x_align + 0.55 * y_score, 3)

    if rel in ("under", "below", "underneath", "beneath"):
        x_align = max(0.0, 1.0 - max(0.0, max(ax1 - tcx, tcx - ax2)) / (0.75 * aw))
        if tcy >= acy:
            y_score = 1.0 if ty1 >= ay1 + 0.35 * ah else 0.6
        else:
            y_score = 0.0
        return round(0.45 * x_align + 0.55 * y_score, 3)

    if rel in ("inside", "in", "into", "within"):
        ix = max(0.0, min(tx2, ax2) - max(tx1, ax1))
        iy = max(0.0, min(ty2, ay2) - max(ty1, ay1))
        inter = ix * iy
        t_area = max(1.0, (tx2 - tx1) * (ty2 - ty1))
        return round(min(1.0, inter / t_area), 3)

    if rel in ("in front of", "behind"):
        x_align = max(0.0, 1.0 - max(0.0, max(ax1 - tcx, tcx - ax2)) / (0.8 * aw))
        if rel == "in front of":
            y_score = 1.0 if ty2 >= ay2 - 0.15 * ah else max(0.0, 1.0 - ((ay2 - 0.15 * ah) - ty2) / ah)
        else:
            y_score = 1.0 if ty2 <= acy else max(0.0, 1.0 - (ty2 - acy) / ah)
        return round(0.5 * x_align + 0.5 * y_score, 3)

    # near / beside / next to / close to / around / at
    edge_dist = _bbox_edge_distance(target_bbox, anchor_bbox)
    center_dist = math.hypot(tcx - acx, tcy - acy)
    if edge_dist <= 0.45 * scale:
        base = 1.0 - 0.25 * (edge_dist / max(1.0, 0.45 * scale))
    elif edge_dist <= 1.6 * scale:
        base = max(0.0, 0.75 * (1.0 - (edge_dist - 0.45 * scale) / (1.15 * scale)))
    else:
        base = 0.0
    # Slight boost if beside/next to shares vertical band
    if rel in ("beside", "next to") and max(0.0, min(ty2, ay2) - max(ty1, ay1)) > 0:
        base = min(1.0, base + 0.08)
    elif center_dist < 0.7 * scale:
        base = max(base, 0.65)
    return round(float(max(0.0, min(1.0, base))), 3)


def evaluate_spatial_relations(
    target_bbox: List[int],
    spatial_relations: List[Dict[str, Any]],
    anchor_dets: List[Dict[str, Any]],
) -> Tuple[Optional[float], str]:
    """Evaluate all parsed spatial relations against same-frame anchor detections."""
    active_rels = [r for r in (spatial_relations or []) if r.get("anchor_classes")]
    if not active_rels:
        return None, ""
    if not anchor_dets:
        wanted = ", ".join(sorted({c for r in active_rels for c in r["anchor_classes"]}))
        return 0.0, f"Requested anchor ({wanted}) not detected in this frame"

    rel_scores: List[float] = []
    notes: List[str] = []
    for rel in active_rels:
        wanted = set(rel.get("anchor_classes") or [])
        matching_anchors = [a for a in anchor_dets if str(a.get("class", "")).lower() in wanted]
        if not matching_anchors:
            rel_scores.append(0.0)
            notes.append(f"{rel['relation']} {', '.join(sorted(wanted))}: anchor absent (0.00)")
            continue
        best_sc = -1.0
        best_cls = ""
        for a in matching_anchors:
            sc = score_spatial_relation(target_bbox, rel["relation"], a["bbox"], str(a.get("class", "")))
            if sc > best_sc:
                best_sc = sc
                best_cls = str(a.get("class", ""))
        rel_scores.append(best_sc)
        notes.append(f"{rel['relation']} {best_cls} ({best_sc:.2f})")

    avg_sc = round(float(sum(rel_scores) / len(rel_scores)), 3) if rel_scores else None
    return avg_sc, "; ".join(notes)


def score_candidate(
    frame: np.ndarray,
    bbox: List[int],
    det_class: str,
    det_conf: float,
    parsed_query: Dict[str, Any],
    anchor_dets: List[Dict[str, Any]],
    *,
    sim_score: Optional[float] = None,
    is_region_proposal: bool = False,
) -> Dict[str, Any]:
    """Score a candidate detection or region proposal against NL attributes & spatial constraints."""
    h_f, w_f = frame.shape[:2]
    x1, y1, x2, y2 = [int(v) for v in bbox]
    x1, y1 = max(0, x1), max(0, y1)
    x2, y2 = min(w_f, x2), min(h_f, y2)
    crop = frame[y1:y2, x1:x2]

    colors = parsed_query.get("colors") or []
    sizes = parsed_query.get("sizes") or []
    shapes = parsed_query.get("shapes") or []
    materials = parsed_query.get("materials_textures") or []
    features = parsed_query.get("distinguishing_features") or []
    spatial_rels = parsed_query.get("spatial_relations") or []

    c_score, c_tags = score_color_match(crop, colors)
    sz_score, sz_tags = score_size_match([x1, y1, x2, y2], frame.shape, sizes)
    sh_score, sh_tags = score_shape_and_features(crop, [x1, y1, x2, y2], shapes, materials, features)
    sp_score, sp_evidence = evaluate_spatial_relation_safe([x1, y1, x2, y2], spatial_rels, anchor_dets)

    matching_attributes: List[str] = []
    matching_attributes.extend(c_tags)
    matching_attributes.extend(sz_tags)
    matching_attributes.extend(sh_tags)

    # Weighted attribute score
    attr_parts: List[Tuple[float, float]] = []
    if c_score is not None:
        attr_parts.append((c_score, 0.50))
    if sz_score is not None:
        attr_parts.append((sz_score, 0.25))
    if sh_score is not None:
        attr_parts.append((sh_score, 0.25))

    attribute_score: Optional[float] = None
    if attr_parts:
        w_sum = sum(w for _, w in attr_parts)
        attribute_score = round(sum(s * w for s, w in attr_parts) / w_sum, 3)

    # Check negated colors if any ("not red")
    neg_penalty = 0.0
    for neg in parsed_query.get("negations") or []:
        for tok in str(neg).lower().split():
            if tok in _LAB_PROTOTYPES:
                nc_score, _ = score_color_match(crop, [tok])
                if nc_score is not None and nc_score >= 0.65:
                    neg_penalty += 0.25

    # Composite relevance score for candidate ranking
    rel_parts: List[Tuple[float, float]] = []
    if not is_region_proposal:
        rel_parts.append((float(det_conf), 0.35 if (attribute_score is not None or sp_score is not None) else 0.70))
    else:
        # Region proposals rely heavily on measured visual attributes + spatial geometry
        rel_parts.append((float(det_conf), 0.15))

    if attribute_score is not None:
        rel_parts.append((attribute_score, 0.40))
    if sp_score is not None:
        rel_parts.append((sp_score, 0.35))
    if sim_score is not None:
        rel_parts.append((float(sim_score), 0.25))

    rw_sum = sum(w for _, w in rel_parts) or 1.0
    relevance_score = round(max(0.0, min(1.0, sum(s * w for s, w in rel_parts) / rw_sum - neg_penalty)), 3)

    # Human-readable detected description
    desc_bits: List[str] = []
    if c_tags:
        desc_bits.append(", ".join(t.split(" ")[0].replace("color:", "") for t in c_tags))
    if sz_tags:
        desc_bits.append(", ".join(t.split(" ")[0].replace("size:", "") for t in sz_tags))
    if sp_score is not None and sp_score >= 0.45 and sp_evidence:
        desc_bits.append(sp_evidence)
    if is_region_proposal:
        base_lbl = f"visual candidate ({parsed_query.get('target_object') or det_class})"
    else:
        base_lbl = det_class
    detected_description = f"{base_lbl} [{'; '.join(desc_bits)}]" if desc_bits else base_lbl

    extra_lims: List[str] = []
    if c_score is not None and c_score < 0.35:
        extra_lims.append(f"Low color match ({c_score:.2f}) for {', '.join(colors)}.")
    if sp_score is not None and sp_score < 0.35:
        extra_lims.append(f"Weak spatial anchor support ({sp_score:.2f}): {sp_evidence}.")
    if neg_penalty > 0:
        extra_lims.append("Candidate conflicts with a negated query attribute.")

    return {
        "detected_description": detected_description,
        "matching_attributes": matching_attributes,
        "spatial_evidence": sp_evidence or "No COCO spatial anchor requested",
        "attribute_score": attribute_score,
        "spatial_score": sp_score,
        "relevance_score": relevance_score,
        "color_score": c_score,
        "size_score": sz_score,
        "shape_feature_score": sh_score,
        "extra_limitations": extra_lims,
    }


def evaluate_spatial_relation_safe(
    target_bbox: List[int],
    spatial_relations: List[Dict[str, Any]],
    anchor_dets: List[Dict[str, Any]],
) -> Tuple[Optional[float], str]:
    try:
        return evaluate_spatial_relations(target_bbox, spatial_relations, anchor_dets)
    except Exception as exc:
        logger.debug("Spatial relation scoring failed: %s", exc)
        return None, ""


def _iou(a: List[int], b: List[int]) -> float:
    ix = max(0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    if inter <= 0:
        return 0.0
    ua = max(1, (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter)
    return inter / ua


def _anchor_search_rois(
    frame_shape: Tuple[int, ...],
    spatial_relations: List[Dict[str, Any]],
    anchor_dets: List[Dict[str, Any]],
) -> List[Tuple[int, int, int, int]]:
    """Compute expanded search ROIs constrained around detected spatial anchors."""
    fh, fw = int(frame_shape[0]), int(frame_shape[1])
    active_rels = [r for r in (spatial_relations or []) if r.get("anchor_classes")]
    if not active_rels:
        return [(0, 0, fw, fh)]
    rois: List[Tuple[int, int, int, int]] = []
    for rel in active_rels:
        wanted = set(rel.get("anchor_classes") or [])
        rel_name = str(rel.get("relation") or "").lower()
        for a in anchor_dets:
            if str(a.get("class", "")).lower() not in wanted:
                continue
            ax1, ay1, ax2, ay2 = [int(v) for v in a["bbox"]]
            aw, ah = max(10, ax2 - ax1), max(10, ay2 - ay1)
            if rel_name in ("on", "on top of", "above", "over"):
                rx1 = max(0, int(ax1 - 0.15 * aw))
                ry1 = max(0, int(ay1 - 0.65 * ah))
                rx2 = min(fw, int(ax2 + 0.15 * aw))
                ry2 = min(fh, int(ay1 + 0.90 * ah))
            elif rel_name in ("under", "below", "underneath", "beneath"):
                rx1 = max(0, int(ax1 - 0.15 * aw))
                ry1 = max(0, int(ay1 + 0.35 * ah))
                rx2 = min(fw, int(ax2 + 0.15 * aw))
                ry2 = min(fh, int(ay2 + 0.75 * ah))
            elif rel_name in ("inside", "in", "into", "within"):
                rx1, ry1, rx2, ry2 = max(0, ax1), max(0, ay1), min(fw, ax2), min(fh, ay2)
            else:  # near / beside / next to / in front of / behind
                pad_x = max(40, int(0.95 * aw))
                pad_y = max(40, int(0.85 * ah))
                rx1 = max(0, ax1 - pad_x)
                ry1 = max(0, ay1 - pad_y)
                rx2 = min(fw, ax2 + pad_x)
                ry2 = min(fh, ay2 + pad_y)
            if rx2 > rx1 + 12 and ry2 > ry1 + 12:
                rois.append((rx1, ry1, rx2, ry2))
    return rois


def propose_attribute_regions(
    frame: np.ndarray,
    parsed_query: Dict[str, Any],
    anchor_dets: List[Dict[str, Any]],
    *,
    max_proposals: int = 5,
    min_score: float = 0.42,
) -> List[Dict[str, Any]]:
    """Propose localized bounding boxes for opt-in open-vocab / attribute-guided queries.

    Uses spatial-anchor ROIs (when anchors are requested) + HSV/Lab color masks and
    local edge saliency contours. Refuses cleanly (returns []) when anchors are absent
    or no region meets attribute/spatial evidence thresholds.
    """
    if frame is None or frame.size == 0:
        return []
    fh, fw = frame.shape[:2]
    frame_area = float(fh * fw)

    spatial_rels = parsed_query.get("spatial_relations") or []
    wanted_anchors = {c for r in spatial_rels for c in (r.get("anchor_classes") or [])}
    if wanted_anchors and not any(str(a.get("class", "")).lower() in wanted_anchors for a in anchor_dets):
        # Anchor requested (e.g. 'near the television' / 'beside the sofa') but not seen in this frame.
        return []

    rois = _anchor_search_rois(frame.shape, spatial_rels, anchor_dets)
    if not rois:
        return []

    colors = parsed_query.get("colors") or []
    sizes = parsed_query.get("sizes") or []
    max_area_frac = 0.16 if any(s in ("small", "tiny", "mini", "little") for s in sizes) else 0.35
    min_area_px = max(144.0, 0.0005 * frame_area)

    raw_boxes: List[List[int]] = []
    anchor_boxes = [list(map(int, a["bbox"])) for a in anchor_dets if str(a.get("class", "")).lower() in wanted_anchors]

    for (rx1, ry1, rx2, ry2) in rois:
        roi = frame[ry1:ry2, rx1:rx2]
        if roi.size == 0:
            continue
        masks: List[np.ndarray] = []

        if colors:
            hsv_roi = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)
            cmask = np.zeros(hsv_roi.shape[:2], dtype=np.uint8)
            for col in colors:
                cmask = np.maximum(cmask, _hsv_color_mask(hsv_roi, col).astype(np.uint8) * 255)
            kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (5, 5))
            cmask = cv2.morphologyEx(cmask, cv2.MORPH_CLOSE, kernel)
            cmask = cv2.morphologyEx(cmask, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3)))
            masks.append(cmask)

        # Edge/saliency contour mask (essential when color isn't specified, or for thin/metallic frames)
        if not colors or any(s in ("thin", "slim", "round", "rectangular") for s in (parsed_query.get("shapes") or [])):
            gray_roi = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
            blurred = cv2.GaussianBlur(gray_roi, (5, 5), 0)
            edges = cv2.Canny(blurred, 45, 135)
            dil = cv2.dilate(edges, cv2.getStructuringElement(cv2.MORPH_RECT, (5, 5)), iterations=1)
            masks.append(dil)

        for m in masks:
            contours, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            for cnt in contours:
                x, y, w, h = cv2.boundingRect(cnt)
                if w < 12 or h < 12:
                    continue
                area = float(w * h)
                if area < min_area_px or area > max_area_frac * frame_area:
                    continue
                gb = [rx1 + x, ry1 + y, rx1 + x + w, ry1 + y + h]
                # Never propose the anchor object box itself as the missing item beside/on it.
                if any(_iou(gb, ab) > 0.65 for ab in anchor_boxes):
                    continue
                raw_boxes.append(gb)

    if not raw_boxes:
        return []

    scored: List[Dict[str, Any]] = []
    target_lbl = parsed_query.get("target_object") or "visual_candidate"
    for box in raw_boxes:
        sc = score_candidate(
            frame,
            box,
            det_class=target_lbl,
            det_conf=0.45,
            parsed_query=parsed_query,
            anchor_dets=anchor_dets,
            is_region_proposal=True,
        )
        # Strict gates so we don't return noise
        if colors and (sc["color_score"] is None or sc["color_score"] < 0.35):
            continue
        if wanted_anchors and (sc["spatial_score"] is None or sc["spatial_score"] < 0.35):
            continue
        if sc["relevance_score"] < min_score:
            continue
        scored.append({
            "bbox": box,
            "object_class": f"candidate:{target_lbl}",
            "proposal_score": sc["relevance_score"],
            "score_info": sc,
        })

    # NMS deduplication by relevance score
    scored.sort(key=lambda d: -d["proposal_score"])
    kept: List[Dict[str, Any]] = []
    for item in scored:
        if any(_iou(item["bbox"], k["bbox"]) > 0.50 for k in kept):
            continue
        kept.append(item)
        if len(kept) >= max_proposals:
            break
    return kept


def compute_osnet_embeddings_batch(
    crops_bgr: List[np.ndarray],
    *,
    force_cpu: bool = False,
) -> Optional[np.ndarray]:
    """Extract L2-normalized 512-d OSNet embeddings using services/correlation/osnet.py.

    Must only be called AFTER YOLO has been deleted and GPU cache cleared.
    Routes device choice through services/gpu_coordinator.py with automatic CPU fallback.
    """
    if not crops_bgr:
        return None
    try:
        import torch
        from services import gpu_coordinator
        from services.correlation.osnet import WEIGHTS, load_osnet
    except Exception as exc:
        logger.debug("OSNet dependencies unavailable: %s", exc)
        return None

    if not WEIGHTS.is_file():
        logger.info("OSNet weights not present at %s; skipping OSNet similarity.", WEIGHTS)
        return None

    def _preprocess(img_bgr: np.ndarray) -> torch.Tensor:
        rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
        resized = cv2.resize(rgb, (128, 256), interpolation=cv2.INTER_LINEAR)
        arr = resized.astype(np.float32) / 255.0
        mean = np.array([0.485, 0.456, 0.406], dtype=np.float32)
        std = np.array([0.229, 0.224, 0.225], dtype=np.float32)
        arr = (arr - mean) / std
        return torch.from_numpy(arr.transpose(2, 0, 1))

    tensors = [_preprocess(c) for c in crops_bgr]
    batch_tensor = torch.stack(tensors, dim=0)

    def _run_on_device(use_cpu: bool) -> np.ndarray:
        if use_cpu:
            device_str = "cpu"
        else:
            dev, _desc = gpu_coordinator.choose_device()
            device_str = "cpu" if str(dev).startswith("cpu") or dev == "cpu" else "cuda:0"
        model = load_osnet()
        try:
            model = model.to(device_str)
            with torch.no_grad():
                embs: List[np.ndarray] = []
                # Bounded mini-batches to keep RTX 3050 4 GB VRAM safe
                for i in range(0, len(batch_tensor), 8):
                    chunk = batch_tensor[i:i + 8].to(device_str)
                    out = model(chunk)
                    out = torch.nn.functional.normalize(out, p=2, dim=1)
                    embs.append(out.detach().cpu().numpy())
                return np.concatenate(embs, axis=0)
        finally:
            del model
            gpu_coordinator.release_cached_memory()

    try:
        return _run_on_device(use_cpu=force_cpu)
    except Exception as exc:
        if not force_cpu and gpu_coordinator.is_cuda_oom(exc):
            logger.warning("OSNet CUDA OOM; retrying on CPU: %s", exc)
            gpu_coordinator.release_cached_memory()
            try:
                return _run_on_device(use_cpu=True)
            except Exception as cpu_exc:
                logger.warning("OSNet CPU fallback failed: %s", cpu_exc)
                return None
        logger.warning("OSNet embedding extraction skipped: %s", exc)
        return None
