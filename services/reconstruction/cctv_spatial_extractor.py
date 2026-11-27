"""CCTV Spatial Event Extractor: Converts stored YOLO + ByteTrack observations into 3D spatial events.

First and last sightings of a track are OBSERVED (the detection itself) and link back to
their source_id, camera_id, timestamp, track_id and saved frame. Movement between sampled
detections is ESTIMATED (projected floor positions) and is only drawn between samples at
most GAP_S apart. Cross-camera associations are INFERRED and placed as stationary markers
at the later sighting's time: the route between the cameras is not observed, so no walk is
generated. (The evidence-driven 3D path is services/reconstruction/scene_spec.py.)
"""

from __future__ import annotations

import json
import uuid
from typing import Any, Dict, List, Optional

from services.reconstruction.event_schema import (
    EPISTEMIC_ESTIMATED,
    EPISTEMIC_INFERRED,
    EPISTEMIC_OBSERVED,
    Event3D,
    SOURCE_CCTV,
)
from storage import db_manager

GAP_S = 2.5   # sampled detections further apart than this are not connected by a movement


def _parse_bbox_center(bbox_raw: Any, frame_w: float, frame_h: float) -> tuple[float, float]:
    """Return normalized (nx, ny) in [0, 1] from stored bbox JSON/string."""
    try:
        vals = json.loads(bbox_raw) if isinstance(bbox_raw, str) else list(bbox_raw)
        if len(vals) >= 4:
            cx = (float(vals[0]) + float(vals[2])) / 2.0
            cy = float(vals[3])  # feet/ground contact point near bottom of box
            nx = max(0.0, min(1.0, cx / max(frame_w, 1.0)))
            ny = max(0.0, min(1.0, cy / max(frame_h, 1.0)))
            return nx, ny
    except Exception:
        pass
    return 0.5, 0.5


def _project_to_scene(nx: float, ny: float, cam_idx: int, scene_config: Dict[str, Any]) -> tuple[float, float]:
    """Project normalized 2D image coordinates onto approximate 3D floor coordinates."""
    floor = scene_config.get("floor", {})
    fw = float(floor.get("width", 12.0))
    fd = float(floor.get("depth", 10.0))
    # Map nx in [0,1] -> [-0.4*fw, +0.4*fw], ny in [0,1] -> [-0.4*fd, +0.4*fd]
    # Flip sign for cam_idx % 2 == 1 so opposing cameras view opposite sides
    sign = 1.0 if cam_idx % 2 == 0 else -1.0
    x = round(sign * (nx - 0.5) * fw * 0.78, 2)
    z = round(sign * (0.5 - ny) * fd * 0.78, 2)
    return x, z


def extract_cctv_3d_events(
    source_ids: Optional[List[str]],
    scene_config: Dict[str, Any],
) -> List[Dict[str, Any]]:
    """Build chronological OBSERVED and INFERRED Event3D records from CCTV database observations."""
    obs_df = db_manager.get_all_observations_df(modality="CCTV")
    if obs_df.empty:
        return []

    if source_ids:
        obs_df = obs_df[obs_df["Source ID"].isin(source_ids)]
    if obs_df.empty:
        return []

    sources_by_id = {s["source_id"]: s for s in db_manager.get_all_sources("CCTV")}
    ts_col_all = "Timestamp (seconds)" if "Timestamp (seconds)" in obs_df.columns else "Timestamp Seconds"
    events: List[Event3D] = []

    cam_order: List[str] = []

    # Group by (Source ID, Track ID, Object) to extract trajectory waypoints
    for (src_id, track_id, obj_cls), grp in obs_df.groupby(["Source ID", "Track ID", "Object"]):
        src = sources_by_id.get(src_id, {})
        cam_id = str(src.get("camera_id") or grp["Camera ID"].iloc[0] or "CAM-01")
        if cam_id not in cam_order:
            cam_order.append(cam_id)
        cam_idx = cam_order.index(cam_id)

        fw = float(src.get("width") or 1280.0)
        fh = float(src.get("height") or 720.0)

        ts_col = "Timestamp (seconds)" if "Timestamp (seconds)" in grp.columns else "Timestamp Seconds"
        grp_sorted = grp.sort_values(ts_col)
        rows = grp_sorted.to_dict("records")
        if not rows:
            continue

        # Sample up to 4 trajectory segments per track (entry, midpoints, exit)
        sample_indices = sorted({0, len(rows) // 3, (2 * len(rows)) // 3, len(rows) - 1})
        pts: List[Dict[str, Any]] = []
        for si in sample_indices:
            r = rows[si]
            nx, ny = _parse_bbox_center(r.get("Bounding Box", "[]"), fw, fh)
            sx, sz = _project_to_scene(nx, ny, cam_idx, scene_config)
            pts.append({
                "t": float(r.get(ts_col) or 0.0),
                "t_label": str(r.get("Timestamp") or ""),
                "x": sx,
                "z": sz,
                "conf": float(r.get("Confidence") or 0.7),
                "ev_path": str(r.get("Evidence Path") or ""),
                "obs_id": str(r.get("Observation ID") or ""),
                "review": str(r.get("Review Status") or "Pending"),
            })

        entity_type = "vehicle" if str(obj_cls).lower() in ("car", "truck", "bus", "motorcycle") else (
            "person" if str(obj_cls).lower() == "person" else "object"
        )
        entity_label = f"{str(obj_cls).title()} [{track_id}]"

        for k in range(len(pts)):
            cur = pts[k]
            nxt = pts[k + 1] if k + 1 < len(pts) else cur
            connected = nxt is not cur and 0 < nxt["t"] - cur["t"] <= GAP_S
            if not connected:
                nxt = cur                     # no movement across a gap or after the last sighting
            dist = ((nxt["x"] - cur["x"]) ** 2 + (nxt["z"] - cur["z"]) ** 2) ** 0.5
            if k == 0:
                action = "appears"
            elif k == len(pts) - 1 and len(pts) > 1:
                action = "last_seen"
            elif dist < 0.4:
                action = "stops"
            else:
                action = "walks" if entity_type == "person" else "moves"
            moving = connected and dist >= 0.05
            status = EPISTEMIC_ESTIMATED if moving else EPISTEMIC_OBSERVED

            end_t = nxt["t"] if connected else cur["t"] + 0.5
            events.append(Event3D(
                event_id=f"EV-CCTV-{uuid.uuid4().hex[:8].upper()}",
                timestamp_sec=round(cur["t"], 2),
                end_sec=round(end_t, 2),
                time_label=cur["t_label"] or f"{cur['t']:.1f}s",
                entity_id=f"{cam_id}:{track_id}",
                entity_label=entity_label,
                entity_type=entity_type,
                action=action,
                location=f"{cam_id} Field of View",
                target_object="" if entity_type == "person" else str(obj_cls).lower(),
                pos_x=cur["x"],
                pos_y=0.0,
                pos_z=cur["z"],
                dest_x=nxt["x"],
                dest_y=0.0,
                dest_z=nxt["z"],
                source_type=SOURCE_CCTV,
                source_ref=cur["ev_path"],
                evidence_id=cur["obs_id"] or src_id,
                camera_id=cam_id,
                confidence=round(cur["conf"], 2),
                epistemic_status=status,
                uncertainty_reason=("Detection observed; floor position projected from 2D pixels onto an approximate "
                                    "floor plane." if not moving else
                                    "Straight-line movement between two sampled detections (projected positions); "
                                    "the frames in between were not sampled here."),
                review_status=cur["review"],
            ))

    # INFERRED cross-camera associations: stationary markers at the later sighting, no walk
    first_seen = {(r["Source ID"], r["Track ID"]): float(r[ts_col_all])
                  for r in obs_df.sort_values(ts_col_all, ascending=False).to_dict("records")}
    try:
        with db_manager.get_db_connection() as conn:
            assoc_rows = conn.execute(
                "SELECT * FROM track_associations WHERE LOWER(review_status) != 'rejected'"
            ).fetchall()
        for lr in assoc_rows:
            lr_d = dict(lr)
            a_key, b_key = (lr_d.get("source_a"), lr_d.get("track_a")), (lr_d.get("source_b"), lr_d.get("track_b"))
            if a_key not in first_seen or b_key not in first_seen:
                continue          # one side not in the selected (or current) evidence: nothing to place
            later = max(first_seen[a_key], first_seen[b_key])
            sim = float(lr_d.get("appearance_similarity") or 0.0)
            cam_a = lr_d.get("camera_a") or "?"
            cam_b = lr_d.get("camera_b") or "?"
            cls = str(lr_d.get("object_class") or "person")
            events.append(Event3D(
                event_id=f"EV-XCAM-{uuid.uuid4().hex[:8].upper()}",
                timestamp_sec=round(later, 2),
                end_sec=round(later + 0.5, 2),
                time_label=f"Possible same {cls} ({cam_a} / {cam_b})",
                entity_id=str(lr_d.get("association_id") or "XCAM-ENT"),
                entity_label=f"Association {cam_a} / {cam_b}",
                entity_type="vehicle" if cls in ("car", "truck", "bus", "motorcycle") else ("person" if cls == "person" else "object"),
                action="possible_same_object",
                location=f"{cam_a} / {cam_b} (route not observed)",
                source_type=SOURCE_CCTV,
                source_ref=str(lr_d.get("reasoning") or "Cross-camera appearance/temporal association"),
                evidence_id=str(lr_d.get("association_id") or ""),
                camera_id=f"{cam_a}->{cam_b}",
                confidence=round(sim, 2),
                epistemic_status=EPISTEMIC_INFERRED,
                uncertainty_reason="Possibly the same object on two cameras; the route between them was not observed "
                                   "and is not drawn. Requires investigator confirmation.",
                review_status=str(lr_d.get("review_status") or "Pending"),
            ))
    except Exception:
        pass

    events.sort(key=lambda e: (e.timestamp_sec, e.event_id))
    return [e.to_dict() for e in events]
