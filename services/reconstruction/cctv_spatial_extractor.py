"""CCTV Spatial Event Extractor: Converts stored YOLO + ByteTrack observations into 3D spatial events.

Each event links back to its source_id, camera_id, timestamp, track_id and saved frame. The
frame itself is OBSERVED evidence (media_epistemic), but the floor position of every event is
projected from pixels onto an approximate, uncalibrated floor, so the event's epistemic_status
is ESTIMATED (AGENTS.md D7: detections, tracks and projected positions are ESTIMATED).
Movement between sampled detections is only drawn between samples at most GAP_S apart.
Elevated classes (traffic light, stop sign ...) get floor_position_valid False: the bottom of
their box is not a floor contact point and they are not placed on the floor. Cross-camera associations are INFERRED and placed as stationary markers
at the later sighting's time: the route between the cameras is not observed, so no walk is
generated. (The evidence-driven 3D path is services/reconstruction/scene_spec.py.)

Calibration (R3D, 2026-12-06): with use_calibration=True a camera that has a usable calibration
(the same case- and resolution-checked rule as the Evidence 3D tab, scene_spec usable_calibrations)
is projected through its ground-plane homography (calibration.project) into metres, with an
uncertainty radius (calibration.uncertainty_m). Those positions are still ESTIMATED (calibration
provenance and reprojection RMS are recorded). A camera without one keeps the schematic projection
below, labelled "uncalibrated / schematic, not metric". The default (use_calibration=False) is the
original behaviour, so earlier callers and saved sessions are unchanged.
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
from services.reconstruction.spec_validation import NON_GROUND_CLASSES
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


SCHEMATIC_BASIS = "uncalibrated / schematic, not metric: image position on an approximate floor"


def _calibration_frames(sources: List[Dict[str, Any]]) -> Dict[str, Dict[str, Any]]:
    """Per-source calibration status (recorded in the session and the spec).

    Usable calibrations come from the Evidence 3D tab's rule (scene_spec._calibration_decisions):
    another case's calibration is never applied; one measured at another resolution is excluded
    with its reason. Cameras calibrated in a shared 'site' frame keep that frame; separately
    calibrated cameras are each centred on their own floor points and laid side by side, and that
    display offset is stated (their relative placement was not measured).
    """
    from services.reconstruction.scene_spec import ASSUMED_METHODS, ZONE_SPACING, _calibration_decisions

    usable, excluded = _calibration_decisions(sources)
    out: Dict[str, Dict[str, Any]] = {}
    cursor = 0.0
    for s in sources:
        cam, sid = s.get("camera_id"), s["source_id"]
        cal = usable.get(cam)
        base = {"source_id": sid, "camera_id": cam, "image_size": [int(s.get("width") or 0), int(s.get("height") or 0)]}
        if not cal:
            base.update({"status": "excluded" if cam in excluded else "uncalibrated",
                         "reason": excluded.get(cam, "no calibration recorded for this camera"),
                         "position_basis": SCHEMATIC_BASIS, "metric": False})
            out[sid] = base
            continue
        site = (cal.get("camera_position") or {}).get("frame") == "site"
        offset = [0.0, 0.0]
        if not site:
            xs = [float(p[0]) for p in cal["floor_points"]]
            ys = [float(p[1]) for p in cal["floor_points"]]
            offset = [round(cursor - min(xs), 3), round(-(min(ys) + max(ys)) / 2.0, 3)]
            cursor += (max(xs) - min(xs)) + ZONE_SPACING
        assumed = cal.get("method") in ASSUMED_METHODS
        base.update({"status": "calibrated", "method": cal.get("method"), "metric": True,
                     "reprojection_rms_m": cal.get("reprojection_rms_m"),
                     "calibration_source_id": cal.get("source_id") or "",
                     "calibration_updated_at": cal.get("updated_at", ""),
                     "frame": "site" if site else "camera", "frame_offset_m": offset,
                     "frame_note": ("shared site frame" if site else
                                    "own calibrated floor frame, shifted by frame_offset_m for display; the relative "
                                    "placement of separately calibrated cameras was not measured"),
                     "position_basis": ("calibrated homography (scale from ASSUMED reference dimensions)" if assumed
                                        else "calibrated homography (measured floor points)") +
                                       "; metric estimate, ESTIMATED", "H": cal["H"]})
        out[sid] = base
    return out


def calibration_status_public(status: Dict[str, Dict[str, Any]]) -> Dict[str, Dict[str, Any]]:
    """Calibration status without the homography matrix (stored in the session's scene config)."""
    return {sid: {k: v for k, v in d.items() if k != "H"} for sid, d in (status or {}).items()}


def extract_cctv_3d_events_calibrated(source_ids: Optional[List[str]], scene_config: Dict[str, Any]) -> Dict[str, Any]:
    """Calibration-aware extraction: {"events": [...], "calibration": {source_id: status}}."""
    report: Dict[str, Dict[str, Any]] = {}
    events = extract_cctv_3d_events(source_ids, scene_config, use_calibration=True, calibration_out=report)
    return {"events": events, "calibration": calibration_status_public(report)}


def extract_cctv_3d_events(
    source_ids: Optional[List[str]],
    scene_config: Dict[str, Any],
    use_calibration: bool = False,
    calibration_out: Optional[Dict[str, Any]] = None,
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
    cal_status: Dict[str, Dict[str, Any]] = {}
    if use_calibration:
        sel = [sources_by_id[sid] for sid in sorted(set(obs_df["Source ID"])) if sid in sources_by_id]
        cal_status = _calibration_frames(sel)
        if calibration_out is not None:
            calibration_out.update(cal_status)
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
        cal = cal_status.get(src_id) if cal_status.get(src_id, {}).get("status") == "calibrated" else None
        for si in sample_indices:
            r = rows[si]
            nx, ny = _parse_bbox_center(r.get("Bounding Box", "[]"), fw, fh)
            unc = None
            if cal:
                from services.reconstruction import calibration as CAL

                px, py = nx * fw, ny * fh
                fx_m, fy_m = CAL.project(cal["H"], px, py)
                unc = round(CAL.uncertainty_m(cal["H"], px, py, float(cal.get("reprojection_rms_m") or 0.0)), 3)
                # floor (x, y) metres -> legacy Three.js event coordinates (x, z = -y)
                sx = round(fx_m + cal["frame_offset_m"][0], 3)
                sz = round(-(fy_m + cal["frame_offset_m"][1]), 3)
            else:
                sx, sz = _project_to_scene(nx, ny, cam_idx, scene_config)
            pts.append({"unc": unc,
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
        cls_low = str(obj_cls).lower()
        ground = cls_low not in NON_GROUND_CLASSES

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
            status = EPISTEMIC_ESTIMATED          # projected floor position, moving or not, calibrated or not
            if cal:
                floor_note = (f"floor position from the camera's ground-plane calibration ({cal['method']}, reprojection "
                              f"RMS {float(cal.get('reprojection_rms_m') or 0):.3f} m, uncertainty about "
                              f"{cur['unc']:.2f} m; metric estimate, ESTIMATED)")
                pos_text = ("Detection in the original frame (pixels OBSERVED); " + floor_note + "."
                            if not moving else "Straight-line movement between two sampled detections; " + floor_note +
                            "; the frames in between were not sampled here.")
            else:
                pos_text = ("Detection in the original frame (pixels OBSERVED); floor position projected from "
                            "2D pixels onto an approximate, uncalibrated floor (ESTIMATED, not metric)."
                            if not moving else
                            "Straight-line movement between two sampled detections (projected positions, "
                            "ESTIMATED); the frames in between were not sampled here.")
                if use_calibration and moving:
                    pos_text += " Uncalibrated camera: schematic positions, not metric."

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
                uncertainty_reason=(("Elevated object: the bottom of its box is not a floor contact point, so it has "
                                     "no floor position (timeline only). " if not ground else "") + pos_text),
                review_status=cur["review"],
            ))
            events[-1].__dict__.update({"object_class": cls_low, "media_epistemic": EPISTEMIC_OBSERVED,
                                        "position_epistemic": EPISTEMIC_ESTIMATED, "floor_position_valid": ground})
            if use_calibration:
                events[-1].__dict__.update({"calibration_status": cal_status.get(src_id, {}).get("status", "uncalibrated"),
                                            "position_uncertainty_m": cur["unc"]})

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
    out = []
    for e in events:
        d = e.to_dict()
        d.update({k: v for k, v in e.__dict__.items() if k in ("object_class", "media_epistemic",
                                                                "position_epistemic", "floor_position_valid",
                                                                "calibration_status", "position_uncertainty_m")})
        out.append(d)
    return out
