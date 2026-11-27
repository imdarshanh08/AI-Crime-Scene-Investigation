"""PROTECT Workspace Engine — Real-Time CCTV Intelligence & Emergency Alert System.

Provides live/simulated stream ingestion, visual zone monitoring, acoustic event correlation,
prioritized alerting, evidence capture, notification delivery, and incident graph construction.
"""

from __future__ import annotations

import hashlib
import json
import logging
import re
import uuid
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import cv2
import networkx as nx
import numpy as np

from core.config import PROTECT_CLIPS_DIR, PROTECT_DIR, PROTECT_SNAPSHOTS_DIR, PROTECT_SIMULATION_UPLOADS_DIR
from services.audio.acoustic_forensics import detect_sound_events, extract_audio_waveform
from services.detection.yolo_detector import get_optimal_device, load_model
from services.protect.live_monitor import MultiCameraMonitorRegistry, finalize_segment_with_hash
from services.protect.threat_engine import (
    check_abandoned_object,
    check_after_hours,
    check_camera_tampering,
    check_crowd_surge,
    check_physical_confrontation,
    check_repeated_attempts,
    check_weapon_like_observation,
    check_zone_intrusion as check_zone_intrusion_threat,
    compute_incident_risk_score,
    correlate_security_incidents,
    evaluate_security_event_multi_stage,
    get_temporal_tracker,
)
from storage.db_manager import (
    _now,
    approve_emergency_escalation,
    check_and_process_escalation_deadlines,
    create_protect_alert,
    delete_protect_sim_footage,
    get_db_connection,
    get_protect_acknowledgements,
    get_protect_alert_by_id,
    get_protect_alerts,
    get_protect_cameras,
    get_protect_escalations,
    get_protect_evidence_package,
    get_protect_incident_by_id,
    get_protect_incidents,
    get_protect_notifications,
    get_protect_review_history,
    get_protect_rules,
    get_protect_sim_footage,
    log_investigator_action,
    record_protect_acknowledgement,
    record_protect_notification,
    save_observation,
    save_protect_camera,
    save_protect_incident,
    save_protect_rule,
    save_protect_sim_footage,
    save_source_record,
    update_protect_alert_read_status,
    update_protect_alert_status,
)

from PIL import Image

logger = logging.getLogger(__name__)
PROTECT_SNAPSHOTS_DIR.mkdir(parents=True, exist_ok=True)
PROTECT_CLIPS_DIR.mkdir(parents=True, exist_ok=True)
PROTECT_SIMULATION_UPLOADS_DIR.mkdir(parents=True, exist_ok=True)

# Intrusion-eligible entity classes (dynamic human/vehicle intruders)
INTRUDER_CLASSES = {
    "person", "car", "motorcycle", "bus", "truck", "bicycle",
    "backpack", "suitcase", "handbag",
}

_LIVE_MONITOR_REGISTRY = MultiCameraMonitorRegistry(max_queue_size=32)


def get_live_monitor_registry() -> MultiCameraMonitorRegistry:
    """Return the shared per-camera bounded queue and stream-health monitor registry."""
    return _LIVE_MONITOR_REGISTRY


def validate_and_open_image(path_or_bytes: Any) -> Tuple[bool, Optional[str], Optional[str]]:
    """Validate that path or bytes represents a genuine, uncorrupted, non-empty image file.

    Returns:
        (is_valid, error_reason, verified_path_str)
    """
    if not path_or_bytes:
        return False, "No snapshot path specified", None

    p = Path(path_or_bytes)
    if not p.is_file():
        return False, f"File not found: {p.name}", None

    if p.stat().st_size == 0:
        return False, "Snapshot file is empty (0 bytes)", None

    valid_exts = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
    if p.suffix.lower() not in valid_exts:
        return False, f"Not an image file (extension {p.suffix})", None

    try:
        with Image.open(p) as img:
            img.verify()
        return True, None, str(p)
    except Exception as exc:
        return False, f"Corrupted or invalid image: {exc}", None


def extract_video_clip(
    source_video_path: str,
    event_timestamp_sec: float,
    output_clip_path: str,
    pre_window_sec: float = 3.0,
    post_window_sec: float = 3.0,
) -> Tuple[bool, str, Dict[str, Any]]:
    """Extract a short, forensically verified video clip around an incident timestamp without modifying the original footage.

    Calculates SHA-256 integrity hashes for both the source footage and the extracted clip.
    """
    if not source_video_path or not Path(source_video_path).exists():
        return False, f"Source video not found: {source_video_path}", {}

    cap = cv2.VideoCapture(str(source_video_path))
    if not cap.isOpened():
        cap.release()
        return False, f"Cannot open video source: {source_video_path}", {}

    try:
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

        start_frame = max(0, int((event_timestamp_sec - pre_window_sec) * fps))
        end_frame = min(total_frames - 1, int((event_timestamp_sec + post_window_sec) * fps))

        if end_frame <= start_frame:
            end_frame = min(total_frames - 1, start_frame + int(fps * 2))

        out_path = Path(output_clip_path)
        out_path.parent.mkdir(parents=True, exist_ok=True)

        fourcc = cv2.VideoWriter_fourcc(*'mp4v')
        writer = cv2.VideoWriter(str(out_path), fourcc, fps, (width, height))

        cap.set(cv2.CAP_PROP_POS_FRAMES, start_frame)
        current_f = start_frame
        frames_written = 0

        while current_f <= end_frame:
            ret, frame = cap.read()
            if not ret or frame is None:
                break
            writer.write(frame)
            frames_written += 1
            current_f += 1

        writer.release()
    finally:
        cap.release()

    if not out_path.exists() or out_path.stat().st_size == 0:
        return False, "Failed to write video clip to disk or file is empty", {}

    # Compute SHA-256 hashes
    clip_sha256 = ""
    source_sha256 = ""
    try:
        clip_sha256 = hashlib.sha256(out_path.read_bytes()).hexdigest()
        src_p = Path(source_video_path)
        if src_p.exists() and src_p.stat().st_size < 250 * 1024 * 1024:
            source_sha256 = hashlib.sha256(src_p.read_bytes()).hexdigest()
    except Exception as exc:
        logger.warning(f"Error computing evidence hash: {exc}")

    clip_duration = round(frames_written / fps, 2) if fps > 0 else 0.0

    return True, "Clip extracted successfully", {
        "clip_path": str(out_path),
        "sha256": clip_sha256,
        "source_sha256": source_sha256,
        "frames_extracted": frames_written,
        "duration_sec": clip_duration,
        "start_sec": round(start_frame / fps, 2) if fps > 0 else 0.0,
        "end_sec": round(end_frame / fps, 2) if fps > 0 else 0.0,
    }


def save_uploaded_sim_video(uploaded_file, camera_id: str = "CAM-SIM-01") -> Dict[str, Any]:
    """Save an uploaded simulation video file and record metadata."""
    PROTECT_SIMULATION_UPLOADS_DIR.mkdir(parents=True, exist_ok=True)
    clean_name = re.sub(r'[^a-zA-Z0-9_\-\.]', '_', uploaded_file.name)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    dest_path = PROTECT_SIMULATION_UPLOADS_DIR / f"{timestamp}_{clean_name}"

    bytes_data = uploaded_file.getvalue()
    with open(dest_path, "wb") as f:
        f.write(bytes_data)

    size_mb = round(len(bytes_data) / (1024 * 1024), 2)
    duration_sec = 0.0
    try:
        cap = cv2.VideoCapture(str(dest_path))
        if cap.isOpened():
            fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
            frames = cap.get(cv2.CAP_PROP_FRAME_COUNT)
            duration_sec = round(frames / fps, 2)
            cap.release()
    except Exception:
        pass

    record = save_protect_sim_footage(
        filename=uploaded_file.name,
        file_path=str(dest_path),
        file_size_mb=size_mb,
        duration_sec=duration_sec,
        camera_id=camera_id,
    )
    # Simulation footage is examined too, and the examination is marked as simulation.
    try:
        from services.forensics import examination as FX

        record["exam_id"] = FX.submit_file(dest_path, "PROTECT", record.get("sim_footage_id", ""), is_simulation=True)
    except Exception as exc:
        logging.getLogger(__name__).error("could not queue forensic examination for %s: %s", dest_path, exc)
        record["exam_id"] = None
    return record


def extract_simulation_frame(
    video_path: str,
    target_frame_idx: int = 0,
    rules: Optional[List[Dict[str, Any]]] = None,
    camera_id: str = "CAM-SIM-01",
) -> Dict[str, Any]:
    """Extract, analyze, and annotate a single frame for progressive simulation playback."""
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        cap.release()
        return {"success": False, "error": f"Cannot open video: {video_path}"}

    try:
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
        duration_sec = round(total_frames / fps, 2) if fps > 0 else 0.0

        target_idx = min(max(0, target_frame_idx), max(0, total_frames - 1))
        cap.set(cv2.CAP_PROP_POS_FRAMES, target_idx)
        ret, frame = cap.read()
    finally:
        cap.release()

    if not ret or frame is None:
        return {"success": False, "error": "Failed to read frame"}

    if rules is None:
        rules = get_protect_rules(camera_id=camera_id)
        if not rules:
            rules = [{
                "rule_id": "RULE-SIM-01",
                "camera_id": camera_id,
                "name": "Simulated Intrusion Zone Detection",
                "rule_type": "ZONE_INTRUSION",
                "parameters_json": '{"zone_coords": [[50, 50], [550, 50], [550, 450], [50, 450]], "dwell_sec": 1.0, "target_classes": ["person", "car", "motorcycle", "bicycle", "backpack"]}',
                "priority": "HIGH",
                "is_enabled": 1,
            }]

    ts_sec = round(target_idx / fps, 2)
    model = load_model()
    device, _ = get_optimal_device()

    results = model.track(frame, persist=True, device=device, verbose=False, tracker="bytetrack.yaml")
    annotated = frame.copy()
    h_f, w_f = frame.shape[:2]

    # Extract zone coordinates from active rule if available
    active_zone_rule = next((r for r in rules if r.get("rule_type") == "ZONE_INTRUSION" and r.get("is_enabled", 1)), None)
    if active_zone_rule:
        try:
            r_p = json.loads(active_zone_rule.get("parameters_json", "{}"))
            zone_poly = r_p.get("zone_coords") or [
                [int(w_f * 0.1), int(h_f * 0.35)],
                [int(w_f * 0.9), int(h_f * 0.35)],
                [int(w_f * 0.9), int(h_f * 0.85)],
                [int(w_f * 0.1), int(h_f * 0.85)],
            ]
        except Exception:
            zone_poly = [
                [int(w_f * 0.1), int(h_f * 0.35)],
                [int(w_f * 0.9), int(h_f * 0.35)],
                [int(w_f * 0.9), int(h_f * 0.85)],
                [int(w_f * 0.1), int(h_f * 0.85)],
            ]
    else:
        zone_poly = [
            [int(w_f * 0.1), int(h_f * 0.35)],
            [int(w_f * 0.9), int(h_f * 0.35)],
            [int(w_f * 0.9), int(h_f * 0.85)],
            [int(w_f * 0.1), int(h_f * 0.85)],
        ]

    # Draw simulated security boundary overlay
    cv2.polylines(annotated, [np.array(zone_poly, np.int32)], isClosed=True, color=(0, 165, 255), thickness=2)
    cv2.putText(
        annotated,
        "[SIMULATION ZONE 1 - RESTRICTED]",
        (zone_poly[0][0] + 10, max(25, zone_poly[0][1] + 25)),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.55,
        (0, 165, 255),
        2,
    )

    detections = []
    sim_alerts = []

    if results and results[0].boxes is not None:
        boxes = results[0].boxes
        for idx in range(len(boxes)):
            cls_id = int(boxes.cls[idx].item())
            cls_name = model.names.get(cls_id, "unknown")
            conf = float(boxes.conf[idx].item())
            if conf < 0.25:
                continue

            xyxy = boxes.xyxy[idx].tolist()
            x1, y1, x2, y2 = [int(v) for v in xyxy]
            track_id = f"TRK-{int(boxes.id[idx].item())}" if (boxes.id is not None and boxes.id[idx] is not None) else "Untracked"

            # Check eligibility against active rules
            target_classes = INTRUDER_CLASSES
            if active_zone_rule:
                try:
                    r_p = json.loads(active_zone_rule.get("parameters_json", "{}"))
                    target_classes = [c.lower() for c in r_p.get("target_classes", INTRUDER_CLASSES)]
                except Exception:
                    pass

            is_intruder_class = cls_name.lower() in target_classes
            is_in_zone = is_intruder_class and check_zone_intrusion([x1, y1, x2, y2], zone_poly)
            box_color = (0, 0, 255) if is_in_zone else ((0, 255, 0) if is_intruder_class else (180, 180, 180))

            # Draw bbox
            cv2.rectangle(annotated, (x1, y1), (x2, y2), box_color, 2)
            label = f"{cls_name.upper()} {conf:.2f} [{track_id}]"
            if is_in_zone:
                label += " !INTRUDER BREACH!"
            cv2.putText(annotated, label, (x1, max(20, y1 - 8)), cv2.FONT_HERSHEY_SIMPLEX, 0.5, box_color, 2)

            detections.append({
                "class": cls_name,
                "confidence": round(conf, 3),
                "track_id": track_id,
                "is_intruder": is_intruder_class,
                "in_zone": is_in_zone,
                "bbox": [x1, y1, x2, y2],
            })

            if is_in_zone:
                # Deduplicate: check if an identical alert was generated within 3 seconds
                recent_alerts = get_protect_alerts(camera_id=camera_id, is_simulation=True)
                is_dup = any(
                    abs(float(a.get("timestamp_sec", 0)) - ts_sec) < 3.0 and cls_name.upper() in a.get("title", "")
                    for a in recent_alerts[:5]
                )
                if not is_dup:
                    alert_id = f"ALT-SIM-{camera_id}-{datetime.now().strftime('%H%M%S%f')[:8]}"
                    snap_name = f"ALERT_SIM_{alert_id}.jpg"
                    snap_path = PROTECT_SNAPSHOTS_DIR / snap_name
                    cv2.imwrite(str(snap_path), annotated)

                    rule_id_used = active_zone_rule.get("rule_id", "RULE-SIM-01") if active_zone_rule else "RULE-SIM-01"
                    base_prio = active_zone_rule.get("priority", "HIGH") if active_zone_rule else "HIGH"

                    # Extract short forensic video clip around this incident
                    clip_name = f"CLIP_SIM_{alert_id}.mp4"
                    clip_dest = PROTECT_CLIPS_DIR / clip_name
                    clip_path_str = ""
                    try:
                        ok_clip, _, clip_meta = extract_video_clip(
                            source_video_path=video_path,
                            event_timestamp_sec=ts_sec,
                            output_clip_path=str(clip_dest),
                            pre_window_sec=3.0,
                            post_window_sec=3.0,
                        )
                        if ok_clip:
                            clip_path_str = str(clip_dest)
                    except Exception as exc:
                        logger.warning(f"Failed to generate evidence clip for simulation alert {alert_id}: {exc}")

                    risk_score, severity, factors = compute_incident_risk_score(
                        event_category="ZONE_INTRUSION",
                        ai_confidence=conf,
                        is_off_hours=check_after_hours(datetime.now().hour),
                        dwell_sec=1.5,
                        breach_count=1,
                        is_in_restricted_zone=True,
                    )

                    alert_rec = create_protect_alert(
                        alert_id=alert_id,
                        event_id=f"EVT-{alert_id}",
                        camera_id=camera_id,
                        rule_id=rule_id_used,
                        priority=base_prio,
                        title=f"[SIMULATION] Restricted Zone Intrusion ({cls_name.upper()})",
                        description=f"[SIMULATION] {cls_name.title()} [{track_id}] detected inside Zone 1 boundary at {ts_sec:.2f}s.",
                        timestamp_str=datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                        timestamp_sec=ts_sec,
                        snapshot_path=str(snap_path),
                        clip_path=clip_path_str,
                        category="ZONE_INTRUSION",
                        ai_confidence=conf,
                        incident_risk_score=risk_score,
                        risk_factors_json=json.dumps(factors),
                    )
                    record_protect_notification(
                        notification_id=f"NOTIF-{alert_id}",
                        alert_id=alert_id,
                        channel="SIMULATION_SANDBOX",
                        recipient="Security Operator (Simulation Sandbox - Isolated)",
                        payload_json=json.dumps({
                            "title": alert_rec["title"],
                            "priority": base_prio,
                            "ai_confidence": round(conf * 100, 1),
                            "incident_risk_score": risk_score,
                            "camera_id": camera_id,
                            "recommended_action": "Verify simulated detection overlay.",
                        }),
                        delivery_status="SIMULATED",
                    )
                    sim_alerts.append(alert_rec)

    # Convert annotated to RGB for streamlit
    rgb_frame = cv2.cvtColor(annotated, cv2.COLOR_BGR2RGB)

    return {
        "success": True,
        "frame_rgb": rgb_frame,
        "frame_idx": target_idx,
        "total_frames": total_frames,
        "fps": fps,
        "timestamp_sec": ts_sec,
        "duration_sec": duration_sec,
        "detections": detections,
        "sim_alerts": sim_alerts,
    }


def mask_rtsp_credentials(rtsp_url: str) -> str:
    """Mask user credentials in RTSP stream URL to protect privacy."""
    return re.sub(r"://([^:@]+):([^@]+)@", r"://\1:******@", rtsp_url)


def test_camera_connection(rtsp_url: str, timeout_sec: float = 3.0) -> Tuple[bool, str, Dict[str, Any]]:
    """Test RTSP or local video stream accessibility."""
    try:
        cap = cv2.VideoCapture(rtsp_url)
        if not cap.isOpened():
            return False, "Failed to connect to stream. Verify network route, port, and credentials.", {}

        ret, frame = cap.read()
        if not ret or frame is None:
            cap.release()
            return False, "Connected but failed to receive video frames.", {}

        h, w = frame.shape[:2]
        fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
        cap.release()

        return True, "Stream online and transmitting frames.", {
            "resolution": f"{w}x{h}",
            "fps": round(fps, 1),
            "channels": frame.shape[2] if len(frame.shape) > 2 else 1,
        }
    except Exception as exc:
        return False, str(exc), {}


def check_zone_intrusion(bbox: List[int], zone_poly: List[List[int]]) -> bool:
    """Check if bottom center of object bounding box falls inside restricted zone polygon."""
    x1, y1, x2, y2 = bbox
    cx = int((x1 + x2) / 2)
    cy = int(y2)  # Base/feet position

    pts = np.array(zone_poly, np.int32).reshape((-1, 1, 2))
    dist = cv2.pointPolygonTest(pts, (float(cx), float(cy)), False)
    return dist >= 0


def process_protect_stream_sample(
    stream_source: str,
    camera_id: str,
    camera_name: str,
    location: str,
    max_frames_to_sample: int = 150,
    is_simulation_mode: bool = False,
) -> Dict[str, Any]:
    """Ingest and analyze a chunk of live or simulated CCTV stream.

    Applies visual detection, zone intrusion check, acoustic correlation,
    evidence snapshot capture, and alert creation.
    """
    monitor = get_live_monitor_registry().get(camera_id)
    cap = cv2.VideoCapture(stream_source)
    if not cap.isOpened():
        cap.release()
        monitor.mark_disconnected()
        if is_simulation_mode:
            return {
                "status": "SIMULATION_FILE_UNREADABLE",
                "error": f"Cannot open simulation video file '{stream_source}'",
                "alerts_created": 0,
                "alerts_generated": 0,
                "frames_sampled": 0,
                "is_simulation_mode": True,
            }
        else:
            # Genuine live camera disconnection on physical RTSP stream
            create_protect_alert(
                alert_id=f"ALT-TECH-{camera_id}-{datetime.now().strftime('%Y%m%d%H%M%S')}",
                event_id=f"EVT-TECH-{camera_id}",
                camera_id=camera_id,
                rule_id="SYS-CONN",
                priority="INFORMATIONAL",
                title=f"[SYSTEM HEALTH] Live RTSP Stream Disconnected",
                description=f"Stream source '{mask_rtsp_credentials(stream_source)}' on {camera_name} is unreachable.",
                timestamp_str=datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                timestamp_sec=0.0,
            )
            return {"status": "STREAM_DISCONNECTED", "alerts_created": 1, "alerts_generated": 0, "frames_sampled": 0, "is_simulation_mode": False}

    alerts_generated = []
    sampled_count = 0

    try:
        fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
        model = load_model()
        device, _ = get_optimal_device()
        rules = get_protect_rules(camera_id=camera_id)
        if not rules and is_simulation_mode:
            rules = [{
                "rule_id": "RULE-SIM-01",
                "camera_id": camera_id,
                "name": "Simulated Intrusion Zone Detection",
                "rule_type": "ZONE_INTRUSION",
                "parameters_json": '{"zone_coords": [[50, 50], [550, 50], [550, 450], [50, 450]], "dwell_sec": 1.0, "target_classes": ["person", "car", "motorcycle", "bicycle", "backpack"]}',
                "priority": "HIGH",
                "is_enabled": 1,
            }]

        frame_count = 0
        latest_health = None
        if not monitor.connected:
            monitor.mark_reconnected()

        while frame_count < max_frames_to_sample:
            ret, frame = cap.read()
            if not ret or frame is None:
                break

            frame_count += 1
            if frame_count % 5 != 0:
                continue

            sampled_count += 1
            ts_sec = round(frame_count / fps, 2)
            ts_str = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

            monitor.push_frame(frame, frame_count, ts=ts_sec)
            _, latest_health = monitor.pop_and_inspect()

            results = model.track(frame, persist=True, device=device, verbose=False, tracker="bytetrack.yaml")
            if not results or results[0].boxes is None:
                continue

            boxes = results[0].boxes
            for idx in range(len(boxes)):
                cls_id = int(boxes.cls[idx].item())
                cls_name = model.names.get(cls_id, "unknown")
                conf = float(boxes.conf[idx].item())

                if conf < 0.35:
                    continue

                xyxy = boxes.xyxy[idx].tolist()
                x1, y1, x2, y2 = [int(v) for v in xyxy]

                track_id = "Untracked"
                if boxes.id is not None and boxes.id[idx] is not None:
                    track_id = f"TRK-{int(boxes.id[idx].item())}"

                # Check rules
                for rule in rules:
                    if not rule.get("is_enabled", 1):
                        continue

                    r_type = rule.get("rule_type")
                    r_params = json.loads(rule.get("parameters_json", "{}"))
                    triggered = False
                    alert_title = ""
                    alert_desc = ""

                    if r_type == "ZONE_INTRUSION":
                        zone_coords = r_params.get("zone_coords", [[50, 50], [400, 50], [400, 300], [50, 300]])
                        allowed_classes = r_params.get("target_classes", ["person", "car", "motorcycle", "truck", "backpack", "bicycle"])
                        if cls_name in allowed_classes and check_zone_intrusion([x1, y1, x2, y2], zone_coords):
                            triggered = True
                            alert_title = f"Restricted Zone Intrusion ({cls_name.upper()})"
                            alert_desc = f"{cls_name.title()} [Track {track_id}] breached restricted boundary in {location} at {ts_sec:.1f}s."

                    elif r_type == "SCHEDULE_ENTRY":
                        target_classes = r_params.get("target_classes", ["person", "car"])
                        if cls_name in target_classes:
                            current_hour = datetime.now().hour
                            start_h = r_params.get("start_hour", 22)
                            end_h = r_params.get("end_hour", 6)
                            is_late_night = (current_hour >= start_h) or (current_hour < end_h)
                            if is_late_night:
                                triggered = True
                                alert_title = f"Off-Hours / Night Entry ({cls_name.upper()})"
                                alert_desc = f"Observed {cls_name} [Track {track_id}] during scheduled lockdown window ({start_h}:00 - {end_h}:00)."

                    if triggered and len(alerts_generated) < 3:
                        # Save evidence snapshot
                        snap_name = f"ALERT_{camera_id}_{datetime.now().strftime('%Y%m%d_%H%M%S_%f')}.jpg"
                        snap_path = PROTECT_SNAPSHOTS_DIR / snap_name

                        # Draw annotated overlay on snapshot
                        annotated_frame = frame.copy()
                        cv2.rectangle(annotated_frame, (x1, y1), (x2, y2), (0, 0, 255), 2)
                        cv2.putText(
                            annotated_frame,
                            f"ALERT: {cls_name.upper()} {conf:.2f} [{track_id}]",
                            (x1, max(20, y1 - 8)),
                            cv2.FONT_HERSHEY_SIMPLEX,
                            0.6,
                            (0, 0, 255),
                            2,
                        )
                        cv2.imwrite(str(snap_path), annotated_frame)

                        if is_simulation_mode:
                            alert_title = f"[SIMULATION] {alert_title}"
                            alert_desc = f"[SIMULATION] {alert_desc}"

                        alert_id = f"ALT-{camera_id[:6]}-{datetime.now().strftime('%H%M%S%f')[:8]}"
                        event_id = f"EVT-{alert_id}"

                        risk_score, severity, factors = compute_incident_risk_score(
                            event_category=r_type,
                            ai_confidence=conf,
                            is_off_hours=check_after_hours(datetime.now().hour),
                            dwell_sec=2.0,
                            breach_count=1,
                            is_in_restricted_zone=True,
                        )
                        assigned_prio = rule.get("priority", severity)

                        # Extract video clip if stream_source is an accessible file on disk
                        clip_path_str = ""
                        if Path(stream_source).exists():
                            clip_name = f"CLIP_{alert_id}.mp4"
                            clip_dest = PROTECT_CLIPS_DIR / clip_name
                            try:
                                ok_clip, _, _ = extract_video_clip(
                                    source_video_path=stream_source,
                                    event_timestamp_sec=ts_sec,
                                    output_clip_path=str(clip_dest),
                                    pre_window_sec=3.0,
                                    post_window_sec=3.0,
                                )
                                if ok_clip:
                                    clip_path_str = str(clip_dest)
                            except Exception as exc:
                                logger.warning(f"Failed to generate evidence clip for alert {alert_id}: {exc}")

                        alert_rec = create_protect_alert(
                            alert_id=alert_id,
                            event_id=event_id,
                            camera_id=camera_id,
                            rule_id=rule.get("rule_id", ""),
                            priority=assigned_prio,
                            title=alert_title,
                            description=alert_desc,
                            timestamp_str=ts_str,
                            timestamp_sec=ts_sec,
                            snapshot_path=str(snap_path),
                            clip_path=clip_path_str,
                            category=r_type,
                            ai_confidence=conf,
                            incident_risk_score=risk_score,
                            risk_factors_json=json.dumps(factors),
                        )

                        # Send In-App & Browser notification
                        notif_channel = "SIMULATION_SANDBOX" if is_simulation_mode else "IN_APP"
                        notif_recipient = "Security Operator (Simulation Sandbox - Isolated)" if is_simulation_mode else "Authorized Security Operator"
                        notif_status = "SIMULATED" if is_simulation_mode else "DELIVERED"

                        record_protect_notification(
                            notification_id=f"NOTIF-{alert_id}",
                            alert_id=alert_id,
                            channel=notif_channel,
                            recipient=notif_recipient,
                            payload_json=json.dumps({
                                "title": alert_title,
                                "priority": assigned_prio,
                                "ai_confidence": round(conf * 100, 1),
                                "incident_risk_score": risk_score,
                                "camera_id": camera_id,
                                "camera_name": camera_name,
                                "recommended_action": "Verify visual evidence and acknowledge alert.",
                            }),
                            delivery_status=notif_status,
                        )

                        alerts_generated.append(alert_rec)
    finally:
        cap.release()

    if len(alerts_generated) >= 2:
        try:
            corr_incidents = correlate_security_incidents(alerts_generated)
            for inc in corr_incidents:
                save_protect_incident(
                    incident_id=inc["incident_id"],
                    title=inc["title"],
                    primary_camera_id=inc["primary_camera_id"],
                    severity=inc["severity"],
                    incident_risk_score=inc["incident_risk_score"],
                    summary=inc["summary"],
                    participating_cameras=inc["participating_cameras"],
                    related_alert_ids=inc["related_alert_ids"],
                )
        except Exception as e:
            logger.warning(f"Error correlating multi-camera incidents: {e}")

    return {
        "camera_id": camera_id,
        "frames_sampled": sampled_count,
        "alerts_generated": len(alerts_generated),
        "alerts": alerts_generated,
        "is_simulation_mode": is_simulation_mode,
        "stream_health": {
            "status": latest_health.status if latest_health else "UNKNOWN",
            "processed_frames": monitor.processed_frames,
            "dropped_frames": monitor.dropped_frames,
            "frozen_streak": monitor.frozen_streak,
            "blackout_detected": monitor.blackout_detected,
            "reconnect_count": monitor.reconnect_count,
        },
    }


def run_progressive_simulation(
    video_path: str,
    camera_id: str = "CAM-SIM-01",
    step_frames: int = 25,
    max_frames: Optional[int] = None,
    progress_callback: Optional[Any] = None,
) -> Dict[str, Any]:
    """Progressive video analysis across entire footage with live progress reporting, frame stepping, active alert generation, and clip extraction."""
    if not video_path or not Path(video_path).exists():
        return {"success": False, "error": f"Video file not found: {video_path}"}

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        cap.release()
        return {"success": False, "error": f"Cannot open video file: {video_path}"}

    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    duration_sec = round(total_frames / fps, 2) if fps > 0 else 0.0
    cap.release()

    limit_frames = min(total_frames, max_frames) if max_frames else total_frames
    frames_analyzed = 0
    all_alerts_generated = []
    latest_frame_data = None

    target_idx = 0
    while target_idx < limit_frames:
        frame_data = extract_simulation_frame(
            video_path=video_path,
            target_frame_idx=target_idx,
            camera_id=camera_id,
        )
        if frame_data.get("success"):
            latest_frame_data = frame_data
            frames_analyzed += 1
            sim_alts = frame_data.get("sim_alerts", [])
            all_alerts_generated.extend(sim_alts)

            if progress_callback:
                progress_pct = min(1.0, target_idx / limit_frames) if limit_frames > 0 else 1.0
                progress_callback(
                    progress_pct=progress_pct,
                    frame_idx=target_idx,
                    total_frames=total_frames,
                    timestamp_sec=frame_data.get("timestamp_sec", 0.0),
                    duration_sec=duration_sec,
                    alerts_count=len(all_alerts_generated),
                    latest_frame_rgb=frame_data.get("frame_rgb"),
                    latest_detections=frame_data.get("detections", []),
                )

        target_idx += step_frames

    # Check for acoustic events if audio track present in file
    acoustic_events = []
    try:
        samples, sr = extract_audio_waveform(video_path)
        if samples is not None and len(samples) > 0:
            acoustic_events = detect_sound_events(samples, sr)
            for ac_ev in acoustic_events:
                if ac_ev.get("confidence", 0.0) >= 0.70:
                    ac_alt_id = f"ALT-SIM-AC-{camera_id}-{datetime.now().strftime('%H%M%S%f')[:8]}"
                    ac_alert = create_protect_alert(
                        alert_id=ac_alt_id,
                        event_id=f"EVT-{ac_alt_id}",
                        camera_id=camera_id,
                        rule_id="RULE-SIM-ACOUSTIC",
                        priority="CRITICAL" if "GUNSHOT" in ac_ev.get("event_type", "") else "HIGH",
                        title=f"[SIMULATION] Acoustic Forensic Candidate: {ac_ev.get('event_type')}",
                        description=f"[SIMULATION] High-energy acoustic transient ({ac_ev.get('event_type')}) detected at {ac_ev.get('timestamp_sec', 0.0):.2f}s with confidence {ac_ev.get('confidence', 0.0)*100:.1f}%.",
                        timestamp_str=datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                        timestamp_sec=float(ac_ev.get("timestamp_sec", 0.0)),
                        category="ACOUSTIC_IMPULSE",
                        ai_confidence=float(ac_ev.get("confidence", 0.8)),
                        incident_risk_score=92.0 if "GUNSHOT" in ac_ev.get("event_type", "") else 78.0,
                    )
                    all_alerts_generated.append(ac_alert)
    except Exception as e:
        logger.debug(f"Acoustic analysis skipped: {e}")

    return {
        "success": True,
        "frames_analyzed": frames_analyzed,
        "total_frames": total_frames,
        "duration_sec": duration_sec,
        "alerts_generated": len(all_alerts_generated),
        "alerts": all_alerts_generated,
        "latest_frame_data": latest_frame_data,
        "acoustic_events": acoustic_events,
    }


def import_protect_alert_to_investigate(alert_id: str, investigation_id: str = "INV-2026-HQ-0941") -> Dict[str, Any]:
    """Import a captured real-time alert evidence snapshot, clip, and structured observation into INVESTIGATE."""
    alert = get_protect_alert_by_id(alert_id)
    if not alert:
        alerts = get_protect_alerts(exclude_test=False)
        matched = [a for a in alerts if a["alert_id"] == alert_id]
        if matched:
            alert = matched[0]
        else:
            raise ValueError(f"Alert ID {alert_id} not found")

    snap_p = alert.get("snapshot_path", "")
    if not snap_p or not Path(snap_p).exists():
        raise FileNotFoundError(f"Snapshot file for alert {alert_id} does not exist: {snap_p}")

    p = Path(snap_p)
    file_size = p.stat().st_size
    sha256 = ""
    try:
        sha256 = hashlib.sha256(p.read_bytes()).hexdigest()
    except Exception:
        pass

    src_id = f"src_prot_{alert_id[:8]}"
    save_source_record(
        source_id=src_id,
        source_name=f"PROTECT Alert Snapshot: {alert['title']}",
        file_path=str(p.resolve()),
        modality="Photo",
        camera_id=alert["camera_id"],
        file_size_bytes=file_size,
        sha256_hash=sha256,
        total_frames=1,
        notes=f"Imported from PROTECT Real-Time Alert {alert_id} ({alert['title']})",
        investigation_id=investigation_id,
    )

    clip_p = alert.get("clip_path", "")
    clip_src_id = ""
    if clip_p and Path(clip_p).exists():
        clip_p_obj = Path(clip_p)
        clip_sha = ""
        try:
            clip_sha = hashlib.sha256(clip_p_obj.read_bytes()).hexdigest()
        except Exception:
            pass
        clip_src_id = f"src_clip_{alert_id[:8]}"
        save_source_record(
            source_id=clip_src_id,
            source_name=f"PROTECT Forensic Video Clip: {alert['title']}",
            file_path=str(clip_p_obj.resolve()),
            modality="CCTV",
            camera_id=alert["camera_id"],
            file_size_bytes=clip_p_obj.stat().st_size,
            sha256_hash=clip_sha,
            notes=f"Forensic sub-clip extracted around timestamp {alert.get('timestamp_sec', 0.0):.2f}s",
            investigation_id=investigation_id,
        )

    obs_id = f"obs_prot_{alert_id[:8]}"
    try:
        save_observation({
            "Observation ID": obs_id,
            "Source ID": src_id,
            "Camera ID": alert["camera_id"],
            "Timestamp (seconds)": float(alert.get("timestamp_sec", 0.0)),
            "Modality": "Photo",
            "Object": alert.get("category", "person").lower(),
            "Confidence": float(alert.get("ai_confidence", 0.85)),
            "Track ID": "TRK-01",
            "Raw Track ID": "TRK-01",
            "Evidence Path": str(p.resolve()),
            "Observation": f"Imported from PROTECT Alert {alert_id} ({alert['title']}): {alert.get('description', '')}",
            "Investigation ID": investigation_id,
            "Bounding Box": "[0, 0, 100, 100]",
        })
    except Exception as e:
        logger.debug(f"Observation record save bypassed: {e}")

    with get_db_connection() as conn:
        try:
            conn.execute("UPDATE protect_alerts SET investigation_id = ? WHERE alert_id = ?", (investigation_id, alert_id))
        except Exception:
            pass
        rev_id = f"REV-{alert_id[:8]}-{uuid.uuid4().hex[:8].upper()}"
        conn.execute("""
            INSERT INTO protect_review_history (
                review_id, alert_id, reviewer_name, reviewer_role, action, reason, timestamp
            ) VALUES (?, ?, 'SEC-OPERATOR-CURRENT', 'Security Operator', 'SEND_TO_INVESTIGATION', ?, ?)
        """, (rev_id, alert_id, f"Transferred evidence package to case {investigation_id}", _now()))

    log_investigator_action(
        action="PROTECT_ALERT_IMPORTED_TO_INVESTIGATE",
        entity_type="EvidenceSource",
        entity_id=src_id,
        details=f"Imported alert {alert_id} snapshot and metadata into investigation {investigation_id}",
    )

    return {
        "source_id": src_id,
        "clip_source_id": clip_src_id,
        "observation_id": obs_id,
        "alert_id": alert_id,
        "investigation_id": investigation_id,
        "message": f"Successfully imported alert {alert_id} and forensic package into case {investigation_id}",
    }


def build_protect_evidence_graph(scope: str = "ALL", camera_id: Optional[str] = None, exclude_test: bool = True) -> nx.DiGraph:
    """Construct a real-time surveillance network graph showing cameras, rules, and alerts."""
    G = nx.DiGraph()
    all_cameras = get_protect_cameras()
    all_rules = get_protect_rules()
    all_alerts = get_protect_alerts(exclude_test=exclude_test)

    # Filter by scope
    if scope == "LIVE":
        cameras = [c for c in all_cameras if c.get("is_live") == 1 or "LIVE" in c["camera_id"].upper()]
        cam_ids = {c["camera_id"] for c in cameras}
        rules = [r for r in all_rules if r["camera_id"] in cam_ids]
        alerts = [a for a in all_alerts if a["camera_id"] in cam_ids and "[SIMULATION]" not in a["title"]]
    elif scope == "SIMULATION":
        cameras = [c for c in all_cameras if "SIM" in c["camera_id"].upper()]
        cam_ids = {c["camera_id"] for c in cameras}
        rules = [r for r in all_rules if r["camera_id"] in cam_ids]
        alerts = [a for a in all_alerts if a["camera_id"] in cam_ids or "[SIMULATION]" in a["title"]]
    else:
        cameras = all_cameras
        rules = all_rules
        alerts = all_alerts

    if camera_id and camera_id != "ALL":
        cameras = [c for c in cameras if c["camera_id"] == camera_id]
        cam_ids = {c["camera_id"] for c in cameras}
        rules = [r for r in rules if r["camera_id"] in cam_ids]
        alerts = [a for a in alerts if a["camera_id"] in cam_ids]

    # Hub Node
    hub = "hub:protect"
    G.add_node(hub, label="PROTECT COMMAND", type="HUB", color="#38bdf8", size=26)

    # Camera Nodes
    for cam in cameras:
        c_node = f"cam:{cam['camera_id']}"
        health = cam.get("health_status", "OFFLINE")
        if "ONLINE" in health:
            cam_color = "#10b981"
        elif "DEMO" in health:
            cam_color = "#38bdf8"
        elif "INTERRUPT" in health or "OFFLINE" in health:
            cam_color = "#ef4444"
        else:
            cam_color = "#a855f7"
        G.add_node(
            c_node,
            label=f"{cam['name']} ({cam['camera_id']})",
            type="CAMERA",
            health_status=health,
            color=cam_color,
            size=22,
        )
        G.add_edge(hub, c_node, relation="MONITORS")

    # Security Rule Nodes
    for rule in rules:
        r_node = f"rule:{rule['rule_id']}"
        G.add_node(
            r_node,
            label=f"Rule: {rule['name']} [{rule['rule_type']}]",
            type="RULE",
            priority=rule.get("priority", "MEDIUM"),
            color="#f59e0b",
            size=18,
        )
        c_node = f"cam:{rule['camera_id']}"
        if G.has_node(c_node):
            G.add_edge(c_node, r_node, relation="ENFORCES_RULE")

    # Alert Nodes
    for alt in alerts[:25]:
        a_node = f"alt:{alt['alert_id']}"
        prio = alt.get("priority", "MEDIUM").upper()
        status = alt.get("status", "NEW").upper()
        if status == "RESOLVED":
            a_color = "#22c55e"
        elif status == "ACKNOWLEDGED":
            a_color = "#3b82f6"
        elif status == "FALSE_POSITIVE":
            a_color = "#64748b"
        elif prio == "CRITICAL":
            a_color = "#dc2626"
        elif prio == "HIGH":
            a_color = "#ef4444"
        elif prio == "MEDIUM":
            a_color = "#f59e0b"
        elif prio == "LOW":
            a_color = "#38bdf8"
        else:
            a_color = "#64748b"

        G.add_node(
            a_node,
            label=f"[{status}:{prio}] {alt['title']}",
            type="ALERT",
            priority=prio,
            status=status,
            color=a_color,
            size=16,
        )

        rule_node = f"rule:{alt.get('rule_id', '')}"
        c_node = f"cam:{alt['camera_id']}"
        if G.has_node(rule_node):
            G.add_edge(rule_node, a_node, relation="TRIGGERED_ALERT")
        elif G.has_node(c_node):
            G.add_edge(c_node, a_node, relation="TRIGGERED_ALERT")

    # Correlated Multi-Camera Incident Nodes
    try:
        incidents = get_protect_incidents(exclude_test=exclude_test)
        for inc in incidents[:15]:
            inc_node = f"inc:{inc['incident_id']}"
            sev = inc.get("severity", "HIGH").upper()
            inc_color = "#dc2626" if sev == "CRITICAL" else ("#ef4444" if sev == "HIGH" else ("#f59e0b" if sev == "MEDIUM" else "#38bdf8"))
            G.add_node(
                inc_node,
                label=f"[INCIDENT:{sev}] {inc['title']}",
                type="INCIDENT",
                severity=sev,
                incident_risk_score=inc.get("incident_risk_score", 0.0),
                color=inc_color,
                size=24,
            )
            G.add_edge(hub, inc_node, relation="MONITORS_INCIDENT")

            # Link participating cameras
            for cam_id_part in inc.get("participating_cameras", []):
                cp_node = f"cam:{cam_id_part}"
                if G.has_node(cp_node):
                    G.add_edge(inc_node, cp_node, relation="CORRELATED_ACROSS")

            # Link related alerts
            for alt_id_rel in inc.get("related_alert_ids", []):
                ap_node = f"alt:{alt_id_rel}"
                if G.has_node(ap_node):
                    G.add_edge(inc_node, ap_node, relation="CONTAINS_ALERT")
    except Exception as e:
        logger.warning(f"Error populating incidents in graph: {e}")

    return G
