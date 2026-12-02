"""PROTECT Workspace Engine — Real-Time CCTV Intelligence & Emergency Alert System.

Provides live/simulated stream ingestion, visual zone monitoring, acoustic event correlation,
prioritized alerting, evidence capture, notification delivery, and incident graph construction.
"""

from __future__ import annotations

import hashlib
import json
import logging
import math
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

    def _write_sim_row(info: Dict[str, Any]) -> Dict[str, Any]:
        duration_sec = 0.0
        try:
            cap = cv2.VideoCapture(str(info["path"]))
            if cap.isOpened():
                fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
                frames = cap.get(cv2.CAP_PROP_FRAME_COUNT)
                duration_sec = round(frames / fps, 2)
                cap.release()
        except Exception:
            pass
        return save_protect_sim_footage(
            filename=uploaded_file.name,
            file_path=str(info["path"]),
            file_size_mb=round(info["size_bytes"] / (1024 * 1024), 2),
            duration_sec=duration_sec,
            camera_id=camera_id,
        )

    from services.media.intake import ingest_evidence

    # Shared intake (stored, hashed, Gatekeeper-validated, INTAKE event with case=UNASSIGNED). Simulation footage
    # is examined too, and the examination is marked as simulation.
    res = ingest_evidence(
        uploaded_file, "CCTV", "PROTECT simulation upload", unassigned=True,
        origin_ref=getattr(uploaded_file, "name", ""),
        dest=PROTECT_SIMULATION_UPLOADS_DIR / f"{timestamp}_{clean_name}",
        quarantine_context="PROTECT simulation upload",
        register_unassigned=_write_sim_row, record_id_key="sim_footage_id",
        queue_examination=True, exam_context="PROTECT", is_simulation=True,
    )
    if res.status == "error" and res.error is not None:
        raise res.error
    if res.status != "stored" or res.record is None:
        note = f" The file was kept unchanged in quarantine as {Path(res.quarantined_path).name}." \
            if res.quarantined_path else ""
        raise ValueError(f"PROTECT simulation upload rejected by Gatekeeper: {res.reason or res.message}{note}")
    return res.record


def extract_simulation_frame(
    video_path: str,
    target_frame_idx: int = 0,
    rules: Optional[List[Dict[str, Any]]] = None,
    camera_id: str = "CAM-SIM-01",
    model: Optional[Any] = None,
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
    owns_model = model is None
    if owns_model:
        try:
            model = load_model(fresh=True)
        except Exception as exc:
            logger.error("Simulation model load failed: %s", exc)
            return {
                "success": False,
                "error": f"Model load failed: {exc}",
                "error_type": "model_load_failed",
                "detections": [],
            }

    if model is None:
        return {
            "success": False,
            "error": "Detection model is unavailable.",
            "error_type": "model_unavailable",
            "detections": [],
        }

    device, _ = get_optimal_device()
    model_names = getattr(model, "names", None) or {}

    try:
        results = model.track(frame, persist=True, device=device, verbose=False, tracker="bytetrack.yaml")
    except Exception as exc:
        logger.error("Simulation model inference failed: %s", exc)
        return {
            "success": False,
            "error": f"Model inference failed: {exc}",
            "error_type": "inference_failed",
            "detections": [],
        }
    finally:
        if owns_model:
            try:
                del model
            except Exception:
                pass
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
            cls_name = model_names.get(cls_id, "unknown")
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


MASK = "******"
NETWORK_SCHEMES = ("rtsp://", "rtsps://", "rtmp://", "http://", "https://", "udp://", "tcp://")
_SECRET_QUERY = re.compile(r"(?i)([?&;](?:password|passwd|pwd|pass|token|key|auth|secret)=)[^&;#]*")


def mask_rtsp_credentials(rtsp_url: str) -> str:
    """Mask credentials in a stream URL wherever it is stored, logged or shown.

    The user-info part ends at the LAST '@' (a password may itself contain '@'); the user name is
    kept, the password replaced. A user-info without ':' is kept (a user name). Secrets passed as
    query parameters (password=, pwd=, token=, ...) are masked too. Masking more than needed is
    preferred to leaking part of a secret.
    """
    s = str(rtsp_url or "")
    i = s.find("://")
    if i >= 0:
        rest = s[i + 3:]
        at = rest.rfind("@")
        if at >= 0 and ":" in rest[:at]:
            user = rest[:at].split(":", 1)[0]
            s = f"{s[:i + 3]}{user}:{MASK}@{rest[at + 1:]}"
    return _SECRET_QUERY.sub(lambda m: m.group(1) + MASK, s)


def unmask_with_stored(entered: str, stored: str) -> str:
    """The page shows the masked URL; if it comes back unchanged, use the stored URL (with its secret)."""
    entered = str(entered or "").strip()
    if stored and MASK in entered and entered == mask_rtsp_credentials(stored):
        return stored
    return entered


def is_network_stream(source: str) -> bool:
    return str(source or "").strip().lower().startswith(NETWORK_SCHEMES)


def open_stream(source: str, open_timeout_s: float = 5.0, read_timeout_s: float = 5.0):
    """Open a file or a network stream; network streams get bounded open and read timeouts.

    Without them OpenCV's FFmpeg backend can wait a long time on an unreachable camera and block
    the page.
    """
    src = str(source)
    if is_network_stream(src):
        params = [cv2.CAP_PROP_OPEN_TIMEOUT_MSEC, int(max(0.5, open_timeout_s) * 1000),
                  cv2.CAP_PROP_READ_TIMEOUT_MSEC, int(max(0.5, read_timeout_s) * 1000)]
        try:
            return cv2.VideoCapture(src, cv2.CAP_FFMPEG, params)
        except (cv2.error, TypeError, AttributeError) as exc:     # OpenCV without timeout properties
            logger.warning("Stream timeouts not supported (%s); opening without them", type(exc).__name__)
    return cv2.VideoCapture(src)


def test_camera_connection(rtsp_url: str, timeout_sec: float = 3.0,
                           keep_frame: bool = False) -> Tuple[bool, str, Dict[str, Any]]:
    """Test RTSP or local video stream accessibility, waiting at most about ``timeout_sec`` per step.

    ``meta["stage"]`` says where it stopped (``open_failed``, ``no_frame``, ``error`` or ``ok``). With
    ``keep_frame`` a small RGB preview of the received frame is returned in ``meta["preview_rgb"]``; it is
    kept in memory only, never written to disk or registered as evidence.
    """
    try:
        cap = open_stream(rtsp_url, timeout_sec, timeout_sec)
        if not cap.isOpened():
            cap.release()
            return False, "Failed to connect to stream. Verify network route, port, and credentials.", \
                {"stage": "open_failed"}

        ret, frame = cap.read()
        if not ret or frame is None:
            cap.release()
            return False, "Connected but failed to receive video frames.", {"stage": "no_frame"}

        h, w = frame.shape[:2]
        fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
        cap.release()

        meta: Dict[str, Any] = {
            "stage": "ok",
            "resolution": f"{w}x{h}",
            "fps": round(fps, 1),
            "channels": frame.shape[2] if len(frame.shape) > 2 else 1,
        }
        if keep_frame:
            scale = min(1.0, 480.0 / max(1, w))
            small = cv2.resize(frame, (max(1, int(w * scale)), max(1, int(h * scale))), interpolation=cv2.INTER_AREA)
            meta["preview_rgb"] = cv2.cvtColor(small, cv2.COLOR_BGR2RGB) if small.ndim == 3 else small
        return True, "Stream online and transmitting frames.", meta
    except Exception as exc:
        return False, mask_rtsp_credentials(str(exc)), {"stage": "error"}


# Connection status of a live camera, derived conservatively from what can actually be observed: the URL
# scheme, whether the host accepts a TCP connection, and what OpenCV/FFmpeg returned. OpenCV does not report
# FFmpeg's RTSP status codes, so a wrong password, a wrong stream path and an unsupported codec usually look
# the same; they are then reported as CONN_UNKNOWN rather than guessed.
CONN_CONNECTED = "Connected"
CONN_CONNECTING = "Connecting"
CONN_DISCONNECTED = "Disconnected"
CONN_AUTH_FAILED = "Authentication failed"
CONN_STREAM_UNAVAILABLE = "Stream unavailable"
CONN_UNSUPPORTED = "Unsupported stream"
CONN_UNKNOWN = "Unavailable (cause unknown)"
CONNECTION_STATUSES = (CONN_CONNECTED, CONN_CONNECTING, CONN_DISCONNECTED, CONN_AUTH_FAILED,
                       CONN_STREAM_UNAVAILABLE, CONN_UNSUPPORTED, CONN_UNKNOWN)
_DEFAULT_PORTS = {"rtsp": 554, "rtsps": 322, "rtmp": 1935, "http": 80, "https": 443}
_AUTH_HINTS = ("401 unauthorized", "unauthorized", "authentication failed", "auth failed", "403 forbidden")


def tcp_reachable(url: str, timeout_sec: float = 3.0) -> Optional[bool]:
    """True/False if the stream's host accepts a TCP connection on its port; None when it cannot be checked
    (UDP, no host, malformed port). Bounded by ``timeout_sec``; nothing is sent."""
    import socket
    from urllib.parse import urlsplit

    try:
        parts = urlsplit(str(url or "").strip())
        scheme = parts.scheme.lower()
        host = parts.hostname
        port = parts.port or _DEFAULT_PORTS.get(scheme)
    except ValueError:
        return None
    if scheme not in _DEFAULT_PORTS and scheme != "tcp":
        return None
    if not host or not port:
        return None
    try:
        with socket.create_connection((host, int(port)), timeout=max(0.2, float(timeout_sec))):
            return True
    except OSError:
        return False


def classify_connection(url: str, ok: bool, message: str = "", reachable: Optional[bool] = None,
                        stage: str = "") -> Tuple[str, str]:
    """(status, explanation) for a connection attempt; conservative, see the CONN_* note above."""
    if not is_network_stream(url):
        return CONN_UNSUPPORTED, ("LIVE accepts only network stream URLs (rtsp://, rtsps://, rtmp://, http(s)://, "
                                  "udp://, tcp://). Use RECORDED for video files.")
    if ok:
        return CONN_CONNECTED, ("The stream opened and returned a frame. This is a software check only; "
                                "physical-camera compatibility has not been validated.")
    if reachable is False:
        return CONN_DISCONNECTED, ("The host did not accept a network connection on the stream port (unreachable, "
                                   "refused, or the name did not resolve). Check the address, port and network.")
    low = str(message or "").lower()
    if any(h in low for h in _AUTH_HINTS):
        return CONN_AUTH_FAILED, "The stream reported an authentication error. Check the user name and password."
    if stage == "no_frame" or "failed to receive video frames" in low:
        return CONN_STREAM_UNAVAILABLE, ("The stream opened but sent no video frame within the timeout. The camera "
                                         "may be busy, the path may point to a stream without video, or the network "
                                         "may be too slow.")
    where = ("The host accepted a network connection, but" if reachable
             else "No TCP check is possible for this scheme, and")
    return CONN_UNKNOWN, (f"{where} OpenCV/FFmpeg could not open the stream. A wrong password, a wrong stream path "
                          "and an unsupported codec cannot be told apart from this result.")


def probe_camera_connection(url: str, timeout_sec: float = 3.0, keep_frame: bool = False) -> Dict[str, Any]:
    """Bounded connection test with a classified status. The URL in the result is masked; a preview frame (if
    requested) stays in memory and is never stored as evidence."""
    url = str(url or "").strip()
    out: Dict[str, Any] = {"masked_url": mask_rtsp_credentials(url), "meta": {}, "reachable": None,
                           "tested_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S")}
    if not is_network_stream(url):
        out["status"], out["detail"] = classify_connection(url, False)
        return out
    reach = tcp_reachable(url, timeout_sec)
    out["reachable"] = reach
    if reach is False:                    # no point waiting for OpenCV's own timeout
        out["status"], out["detail"] = classify_connection(url, False, "", False)
        return out
    ok, msg, meta = test_camera_connection(url, timeout_sec=timeout_sec, keep_frame=keep_frame)
    out["meta"] = meta
    out["message"] = mask_rtsp_credentials(msg)
    out["status"], out["detail"] = classify_connection(url, ok, msg, reach, meta.get("stage", ""))
    return out


def health_from_connection(status: str) -> str:
    """Stored ``protect_cameras.health_status`` for a classified status (ONLINE / OFFLINE (<status>))."""
    return "ONLINE" if status == CONN_CONNECTED else f"OFFLINE ({status})"


def check_zone_intrusion(bbox: List[int], zone_poly: List[List[int]]) -> bool:
    """Check if bottom center of object bounding box falls inside restricted zone polygon."""
    x1, y1, x2, y2 = bbox
    cx = int((x1 + x2) / 2)
    cy = int(y2)  # Base/feet position

    pts = np.array(zone_poly, np.int32).reshape((-1, 1, 2))
    dist = cv2.pointPolygonTest(pts, (float(cx), float(cy)), False)
    return dist >= 0


MAX_ALERTS_PER_PASS = 3
_RULE_KEYS = {
    "ZONE_INTRUSION": ("zone_coords", "target_classes", "dwell_sec"),
    "SCHEDULE_ENTRY": ("start_hour", "end_hour", "target_classes", "dwell_sec"),
    "CROWD_SURGE": ("threshold",),
    "CAMERA_TAMPERING": (),
    "CONFRONTATION": (),
    "WEAPON_LIKE": (),
    "ABANDONED_OBJECT": ("threshold_sec",),
}


def parse_zone(text: str) -> List[List[int]]:
    """'50,50; 400,50; 400,300' -> [[50, 50], [400, 50], [400, 300]] (pixels of the camera image)."""
    pts = []
    for part in re.split(r"[;\n]+", str(text or "").strip()):
        if not part.strip():
            continue
        xy = [v for v in re.split(r"[,\s]+", part.strip()) if v]
        if len(xy) != 2:
            raise ValueError(f"'{part.strip()}' is not an x,y pair")
        pts.append([int(float(xy[0])), int(float(xy[1]))])
    if len(pts) < 3:
        raise ValueError("a zone needs at least 3 points")
    return pts


def build_rule_params(rule_type: str, fields: Dict[str, Any]) -> Dict[str, Any]:
    """Parameters for a rule from form fields, keeping only the keys its type uses. Raises ValueError if invalid."""
    if rule_type not in _RULE_KEYS:
        raise ValueError(f"unknown rule type {rule_type}")
    out: Dict[str, Any] = {}
    for key in _RULE_KEYS[rule_type]:
        if key == "zone_coords":
            out[key] = parse_zone(fields.get("zone_text", ""))
        elif key == "target_classes":
            classes = [c for c in fields.get("target_classes") or [] if c]
            if not classes:
                raise ValueError("choose at least one object class")
            out[key] = classes
        elif key in ("start_hour", "end_hour"):
            h = int(fields.get(key, 0))
            if not 0 <= h <= 23:
                raise ValueError(f"{key} must be 0-23")
            out[key] = h
        elif key == "dwell_sec":
            out[key] = max(0.0, float(fields.get(key) or 0.0))
        elif key == "threshold":
            out[key] = max(2, int(fields.get(key) or 4))
        elif key == "threshold_sec":
            out[key] = max(1.0, float(fields.get(key) or 10.0))
    return out
# Rule types the stream pass applies, with their parameters (shown in the PROTECT rule editor).
RULE_TYPE_HELP = {
    "ZONE_INTRUSION": 'zone_coords [[x,y],...], target_classes, dwell_sec (measured over sampled frames; 0 = first frame)',
    "SCHEDULE_ENTRY": "start_hour, end_hour, target_classes, dwell_sec",
    "CROWD_SURGE": "threshold (person detections in one sampled frame)",
    "CAMERA_TAMPERING": "none (image check: darkness, glare, defocus; a heuristic, not a confirmed act)",
    "CONFRONTATION": "none (two person boxes closer than 45 px; a proximity rule, not a recognised action)",
    "WEAPON_LIKE": "none (COCO class names knife, scissors, baseball bat; no weapon model is installed)",
    "ABANDONED_OBJECT": "threshold_sec (backpack, suitcase or handbag stationary with no person within 100 px)",
}


def _union(boxes: List[List[int]]) -> List[int]:
    return [min(b[0] for b in boxes), min(b[1] for b in boxes), max(b[2] for b in boxes), max(b[3] for b in boxes)]


def _health_alert(camera_id: str, camera_name: str, stream_source: str, what: str, detail: str) -> None:
    """An INFORMATIONAL stream-health record (rule SYS-CONN); never a security alert. The URL is masked."""
    create_protect_alert(
        alert_id=f"ALT-TECH-{camera_id}-{datetime.now().strftime('%Y%m%d%H%M%S%f')}",
        event_id=f"EVT-TECH-{camera_id}",
        camera_id=camera_id,
        rule_id="SYS-CONN",
        priority="INFORMATIONAL",
        title=f"[SYSTEM HEALTH] Live RTSP Stream {what}",
        description=f"Stream source '{mask_rtsp_credentials(stream_source)}' on {camera_name} {detail}.",
        timestamp_str=datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        timestamp_sec=0.0,
    )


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
    cap = open_stream(stream_source)
    if not cap.isOpened():
        cap.release()
        was_connected = monitor.connected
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
            # A disconnection is a health event, reported once per disconnection (not on every pass while
            # the camera stays down, which flooded the alert centre).
            created = 0
            if was_connected:
                _health_alert(camera_id, camera_name, stream_source, "Disconnected", "is unreachable")
                created = 1
            return {"status": "STREAM_DISCONNECTED", "alerts_created": created, "alerts_generated": 0,
                    "frames_sampled": 0, "is_simulation_mode": False,
                    "health_alert": "raised" if created else "already reported: the camera is still disconnected"}

    alerts_generated = []
    sampled_count = 0
    model = None
    interrupted = False
    suppressed = 0
    live_network = is_network_stream(stream_source) and not is_simulation_mode

    try:
        fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
        model = load_model(fresh=True)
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

        # Per-pass rule state: zone entry time per (rule, track), entries (breaches), what already fired.
        inside: Dict[Tuple[str, str], float] = {}
        entries: Dict[Tuple[str, str], int] = {}
        fired: set = set()
        fired_frame: set = set()
        bad_rules: set = set()
        stationary: Dict[str, Tuple[float, float, float]] = {}

        def _raise(rule, r_type, alert_title, alert_desc, det, dwell, breaches, in_zone):
            """Snapshot, optional clip, alert, local notification. Values are measured, never assumed."""
            nonlocal suppressed
            if len(alerts_generated) >= MAX_ALERTS_PER_PASS:
                suppressed += 1
                return
            x1, y1, x2, y2 = det["box"]
            conf = det.get("conf")
            snap_path = PROTECT_SNAPSHOTS_DIR / f"ALERT_{camera_id}_{datetime.now().strftime('%Y%m%d_%H%M%S_%f')}.jpg"
            annotated_frame = frame.copy()
            cv2.rectangle(annotated_frame, (x1, y1), (x2, y2), (0, 0, 255), 2)
            conf_txt = f" {conf:.2f}" if conf is not None else ""
            cv2.putText(annotated_frame, f"ALERT: {str(det['cls']).upper()}{conf_txt} [{det['track']}]",
                        (x1, max(20, y1 - 8)), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2)
            cv2.imwrite(str(snap_path), annotated_frame)
            if is_simulation_mode:
                alert_title = f"[SIMULATION] {alert_title}"
                alert_desc = f"[SIMULATION] {alert_desc}"
            alert_id = f"ALT-{camera_id[:6]}-{datetime.now().strftime('%H%M%S%f')[:8]}"
            risk_score, severity, factors = compute_incident_risk_score(
                event_category=r_type, ai_confidence=conf, is_off_hours=check_after_hours(datetime.now().hour),
                dwell_sec=float(dwell), breach_count=int(breaches), is_in_restricted_zone=bool(in_zone),
                is_weapon_observed=r_type in ("WEAPON_LIKE", "WEAPON_OBSERVATION"))
            factors["dwell_basis"] = ("measured over sampled frames of this pass" if dwell else
                                      "not measured (rule fires on a single sampled frame)")
            assigned_prio = rule.get("priority", severity)
            clip_path_str = ""
            if Path(stream_source).exists():
                clip_dest = PROTECT_CLIPS_DIR / f"CLIP_{alert_id}.mp4"
                try:
                    ok_clip, _, _ = extract_video_clip(source_video_path=stream_source, event_timestamp_sec=ts_sec,
                                                       output_clip_path=str(clip_dest), pre_window_sec=3.0,
                                                       post_window_sec=3.0)
                    if ok_clip:
                        clip_path_str = str(clip_dest)
                except Exception as exc:
                    logger.warning(f"Failed to generate evidence clip for alert {alert_id}: {exc}")
            alert_rec = create_protect_alert(
                alert_id=alert_id, event_id=f"EVT-{alert_id}", camera_id=camera_id, rule_id=rule.get("rule_id", ""),
                priority=assigned_prio, title=alert_title, description=alert_desc, timestamp_str=ts_str,
                timestamp_sec=ts_sec, snapshot_path=str(snap_path), clip_path=clip_path_str, category=r_type,
                # Column convention for "no model confidence" (as for acoustic alerts): 0.0, with the risk factors
                # stating NO_MODEL_CONFIDENCE.
                ai_confidence=0.0 if conf is None else conf, incident_risk_score=risk_score,
                risk_factors_json=json.dumps(factors))
            # Local-only notification (C2): never an external delivery.
            record_protect_notification(
                notification_id=f"NOTIF-{alert_id}", alert_id=alert_id,
                channel="SIMULATION_SANDBOX" if is_simulation_mode else "IN_APP",
                recipient=("Security Operator (Simulation Sandbox - Isolated)" if is_simulation_mode
                           else "Authorized Security Operator (Local)"),
                payload_json=json.dumps({
                    "title": alert_title, "priority": assigned_prio,
                    "ai_confidence": None if conf is None else round(conf * 100, 1),
                    "incident_risk_score": risk_score, "camera_id": camera_id, "camera_name": camera_name,
                    "recommended_action": "Verify visual evidence and acknowledge alert.",
                }),
                delivery_status="SIMULATED" if is_simulation_mode else "LOGGED_LOCAL",
            )
            alerts_generated.append(alert_rec)

        while frame_count < max_frames_to_sample:
            ret, frame = cap.read()
            if not ret or frame is None:
                interrupted = live_network     # a live stream does not end; a file may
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
            # No detections still runs the frame-level rules (for example camera tampering).
            boxes = results[0].boxes if results and results[0].boxes is not None else []
            dets = []
            for idx in range(len(boxes)):
                cls_id = int(boxes.cls[idx].item())
                conf = float(boxes.conf[idx].item())
                if conf < 0.35:
                    continue
                x1, y1, x2, y2 = [int(v) for v in boxes.xyxy[idx].tolist()]
                track_id = "Untracked"
                if boxes.id is not None and boxes.id[idx] is not None:
                    track_id = f"TRK-{int(boxes.id[idx].item())}"
                dets.append({"cls": model.names.get(cls_id, "unknown"), "conf": conf, "box": [x1, y1, x2, y2],
                             "track": track_id})
            person_boxes = [d["box"] for d in dets if d["cls"] == "person"]

            for rule in rules:
                if not rule.get("is_enabled", 1):
                    continue
                r_type = rule.get("rule_type")
                rid = rule.get("rule_id", "")
                try:
                    r_params = json.loads(rule.get("parameters_json", "{}") or "{}")
                    if not isinstance(r_params, dict):
                        raise ValueError("parameters are not a JSON object")
                except ValueError as exc:          # a malformed rule is skipped, not fatal for the pass
                    if rid not in bad_rules:
                        bad_rules.add(rid)
                        logger.warning("PROTECT rule %s skipped: invalid parameters (%s)", rid, exc)
                    continue
                need_dwell = float(r_params.get("dwell_sec", 0) or 0)

                if r_type in ("ZONE_INTRUSION", "SCHEDULE_ENTRY"):
                    for d in dets:
                        cls_name, track_id = d["cls"], d["track"]
                        if r_type == "ZONE_INTRUSION":
                            zone_coords = r_params.get("zone_coords", [[50, 50], [400, 50], [400, 300], [50, 300]])
                            allowed = r_params.get("target_classes", ["person", "car", "motorcycle", "truck", "backpack", "bicycle"])
                            hit = cls_name in allowed and check_zone_intrusion(d["box"], zone_coords)
                        else:
                            start_h, end_h = r_params.get("start_hour", 22), r_params.get("end_hour", 6)
                            hour = datetime.now().hour
                            hit = (cls_name in r_params.get("target_classes", ["person", "car"])
                                   and ((hour >= start_h) or (hour < end_h)))
                        key = (rid, track_id)
                        if not hit:
                            inside.pop(key, None)
                            continue
                        if key not in inside:                  # entering (again): a new breach
                            inside[key] = ts_sec
                            entries[key] = entries.get(key, 0) + 1
                        dwell = ts_sec - inside[key]
                        if key in fired:
                            continue
                        if need_dwell > 0 and (track_id == "Untracked" or dwell < need_dwell):
                            continue                           # dwell not reached, or cannot be measured
                        if r_type == "ZONE_INTRUSION":
                            title = f"Restricted Zone Intrusion ({cls_name.upper()})"
                            desc = (f"{cls_name.title()} [Track {track_id}] inside the restricted zone in {location} at "
                                    f"{ts_sec:.1f}s (measured dwell {dwell:.1f}s over sampled frames, entry {entries[key]}).")
                        else:
                            title = f"Off-Hours / Night Entry ({cls_name.upper()})"
                            desc = (f"Observed {cls_name} [Track {track_id}] during the scheduled lockdown window "
                                    f"({r_params.get('start_hour', 22)}:00 - {r_params.get('end_hour', 6)}:00).")
                        fired.add(key)
                        _raise(rule, r_type, title, desc, d, dwell, entries[key], r_type == "ZONE_INTRUSION")
                    continue

                # Frame-level rules: each fires at most once per pass and only when configured for this camera.
                if rid in fired_frame:
                    continue
                d_hit, title, desc, conf_for_score = None, "", "", None
                if r_type == "CROWD_SURGE":
                    threshold = int(r_params.get("threshold", 4))
                    if check_crowd_surge(len(person_boxes), threshold):
                        d_hit = {"cls": "person", "conf": None, "box": _union(person_boxes), "track": "Multiple"}
                        title = f"Crowd Formation ({len(person_boxes)} people, threshold {threshold})"
                        desc = f"{len(person_boxes)} person detections in one sampled frame at {ts_sec:.1f}s in {location}."
                elif r_type == "CAMERA_TAMPERING":
                    tampered, why = check_camera_tampering(frame)
                    if tampered:
                        h, w = frame.shape[:2]
                        d_hit = {"cls": "frame", "conf": None, "box": [0, 0, w - 1, h - 1], "track": "Not applicable"}
                        title = "Possible Camera Tampering (image check)"
                        desc = f"{why} at {ts_sec:.1f}s; an image heuristic, not a confirmed act of tampering."
                elif r_type == "CONFRONTATION":
                    close, _proximity = check_physical_confrontation(person_boxes)
                    if close:
                        d_hit = {"cls": "person", "conf": None, "box": _union(person_boxes), "track": "Multiple"}
                        title = "Possible Confrontation (proximity rule)"
                        desc = (f"Two person boxes closer than 45 px at {ts_sec:.1f}s in {location}: a pixel-distance "
                                "rule, not a recognised action; perspective overlap often triggers it.")
                elif r_type in ("WEAPON_LIKE", "WEAPON_OBSERVATION"):
                    found, lbl = check_weapon_like_observation([d["cls"] for d in dets])
                    if found:
                        d_hit = max((d for d in dets if d["cls"] == lbl), key=lambda d: d["conf"])
                        conf_for_score = d_hit["conf"]
                        title = f"Weapon-like Object Candidate ('{lbl}', requires human verification)"
                        desc = (f"The general detector reported the COCO class '{lbl}' at {ts_sec:.1f}s. No weapon model "
                                "is installed; this is a class-name rule, not a weapon detection.")
                elif r_type == "ABANDONED_OBJECT":
                    threshold = float(r_params.get("threshold_sec", 10.0))
                    for d in dets:
                        if d["track"] == "Untracked":
                            continue
                        cx, cy = (d["box"][0] + d["box"][2]) / 2, (d["box"][1] + d["box"][3]) / 2
                        first = stationary.get(d["track"])
                        if first is None or math.hypot(cx - first[1], cy - first[2]) > 20:
                            stationary[d["track"]] = (ts_sec, cx, cy)
                            continue
                        still = ts_sec - first[0]
                        if check_abandoned_object(d["cls"], d["box"], person_boxes, still, threshold):
                            d_hit = d
                            title = f"Unattended Object Candidate ({d['cls']})"
                            desc = (f"{d['cls'].title()} [Track {d['track']}] stationary for {still:.1f}s with no person "
                                    f"box within 100 px at {ts_sec:.1f}s; furniture-like objects can trigger this.")
                            break
                if d_hit is not None:
                    fired_frame.add(rid)
                    hit = dict(d_hit, conf=conf_for_score)
                    _raise(rule, r_type, title, desc, hit, 0.0, 1, False)
    finally:
        cap.release()
        if model is not None:
            try:
                del model
            except Exception:
                pass
        try:
            import torch

            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except Exception:
            pass

    health_alert = ""
    if interrupted:
        monitor.mark_disconnected()
        _health_alert(camera_id, camera_name, stream_source, "Interrupted",
                      f"stopped sending frames after {frame_count} frame(s) of this pass")
        health_alert = "raised"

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
        "status": "STREAM_INTERRUPTED" if interrupted else "OK",
        "health_alert": health_alert,
        "camera_id": camera_id,
        "frames_sampled": sampled_count,
        "alerts_generated": len(alerts_generated),
        "alerts_suppressed": suppressed,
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

    try:
        sim_model = load_model(fresh=True)
    except Exception as exc:
        logger.error("Progressive simulation model load failed: %s", exc)
        return {"success": False, "error": f"Model load failed: {exc}", "error_type": "model_load_failed"}

    if sim_model is None:
        return {"success": False, "error": "Detection model is unavailable.", "error_type": "model_unavailable"}

    target_idx = 0
    try:
        while target_idx < limit_frames:
            frame_data = extract_simulation_frame(
                video_path=video_path,
                target_frame_idx=target_idx,
                camera_id=camera_id,
                model=sim_model,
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
    finally:
        if sim_model is not None:
            try:
                del sim_model
            except Exception:
                pass
        try:
            import torch

            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except Exception:
            pass

    # Check for acoustic events if audio track present in file
    acoustic_events = []
    try:
        samples, sr = extract_audio_waveform(video_path)
        if samples is not None and len(samples) > 0:
            acoustic_events = detect_sound_events(samples, sr, source_id=f"SIM-{camera_id}")
            # Alert only on what was measured: a fast-rising, high-energy impulse. The event label
            # is a rule-based candidate with no model confidence, and the alert says so.
            for n, ac_ev in enumerate(e for e in acoustic_events if e.get("is_impulse")):
                risk_score, severity, factors = compute_incident_risk_score(
                    event_category="ACOUSTIC_IMPULSE", ai_confidence=None,
                    is_off_hours=check_after_hours(datetime.now().hour), dwell_sec=0.0, breach_count=1,
                    is_in_restricted_zone=False,
                )
                ac_alt_id = f"ALT-SIM-AC-{camera_id}-{datetime.now().strftime('%H%M%S%f')}-{n:03d}"
                label = str(ac_ev.get("event_label") or "ACOUSTIC_IMPULSE")
                start = float(ac_ev.get("start_sec") or 0.0)
                ac_alert = create_protect_alert(
                    alert_id=ac_alt_id,
                    event_id=f"EVT-{ac_alt_id}",
                    camera_id=camera_id,
                    rule_id="RULE-SIM-ACOUSTIC",
                    priority=severity,
                    title=f"[SIMULATION] Acoustic impulse candidate: {label}",
                    description=(f"[SIMULATION] Fast-rising, high-energy sound at {start:.2f}s "
                                 f"({ac_ev.get('spectral_summary', '')}). The label comes from fixed acoustic "
                                 "rules and has no model confidence; listen to the recording before acting."),
                    timestamp_str=datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                    timestamp_sec=start,
                    category="ACOUSTIC_IMPULSE",
                    ai_confidence=0.0,  # column convention for "no model confidence"
                    incident_risk_score=risk_score,
                    risk_factors_json=json.dumps(factors),
                )
                all_alerts_generated.append(ac_alert)
    except Exception as e:
        logger.warning(f"Acoustic analysis of the simulation recording failed: {e}")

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


def _import_ids(alert_id: str) -> Dict[str, str]:
    """Record IDs derived from the whole alert ID, so two alerts can never share a record."""
    h = hashlib.sha256(str(alert_id).encode("utf-8")).hexdigest()[:16].upper()
    return {"snapshot": f"PRT-SNAP-{h}", "clip": f"PRT-CLIP-{h}", "observation": f"PRT-OBS-{h}"}


def _file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while chunk := f.read(1024 * 1024):
            h.update(chunk)
    return h.hexdigest()


OPERATOR_LABEL = "Self-declared operator (not authenticated)"


def import_protect_alert_to_investigate(alert_id: str, investigation_id: str) -> Dict[str, Any]:
    """Import a captured real-time alert evidence snapshot, clip, and structured observation into INVESTIGATE.

    The investigation must exist. Re-importing an alert into the same investigation updates its
    own records; importing it into a different investigation is refused. Nothing is registered
    without a SHA-256, and the observation carries only what the alert actually recorded.
    """
    from storage.db_manager import get_investigation, get_source_by_id

    investigation_id = (investigation_id or "").strip()
    if not investigation_id or not get_investigation(investigation_id):
        raise ValueError("Select an existing investigation before importing an alert; nothing was imported.")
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
    sha256 = _file_sha256(p)  # an unreadable file raises: unhashed evidence is never registered

    ids = _import_ids(alert_id)
    for existing_id in (ids["snapshot"], ids["clip"]):
        existing = get_source_by_id(existing_id)
        if existing and existing.get("investigation_id") != investigation_id:
            raise ValueError(f"Alert {alert_id} was already imported into another investigation; nothing was changed.")
        if existing and existing_id == ids["snapshot"] and existing.get("sha256_hash") != sha256:
            raise ValueError(f"The snapshot of alert {alert_id} no longer matches its registered SHA-256; "
                             "nothing was changed.")

    src_id = ids["snapshot"]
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
        clip_sha = _file_sha256(clip_p_obj)
        clip_src_id = ids["clip"]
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

    obs_id = ids["observation"]
    confidence = alert.get("ai_confidence")
    incident_id = str(alert.get("incident_id") or "")
    incident_note = f" Part of PROTECT incident {incident_id}." if incident_id else ""
    observation_error = ""
    try:
        # Only what the alert recorded: no invented confidence, box or track.
        save_observation({
            "Observation ID": obs_id,
            "Source ID": src_id,
            "Camera ID": alert["camera_id"],
            "Timestamp (seconds)": float(alert.get("timestamp_sec") or 0.0),
            "Modality": "Photo",
            "Object": str(alert.get("category") or "unspecified").lower(),
            "Confidence": float(confidence) if confidence is not None else None,
            "Track ID": "Not applicable",
            "Raw Track ID": "Not applicable",
            "Evidence Path": str(p.resolve()),
            "Observation": (f"Imported from PROTECT Alert {alert_id} ({alert['title']}): {alert.get('description', '')}. "
                            "The alert stored no bounding box or track." + incident_note),
            "Investigation ID": investigation_id,
            "Bounding Box": "",
        })
    except Exception as e:  # reported to the caller: an import must not claim a record it did not save
        observation_error = f"{type(e).__name__}: {e}"
        logger.warning("PROTECT import %s: observation not saved (%s)", alert_id, observation_error)

    # Chain of custody: the snapshot (and clip) entered this case from PROTECT, with their hashes.
    from services.gatekeeper.gatekeeper import record_custody_event

    custody = [record_custody_event(investigation_id, src_id, OPERATOR_LABEL, "IMPORTED_FROM_PROTECT",
                                    sha256_after=sha256,
                                    details=f"Snapshot of PROTECT alert {alert_id} ({alert['title']}).{incident_note}")]
    if clip_src_id:
        custody.append(record_custody_event(investigation_id, clip_src_id, OPERATOR_LABEL, "IMPORTED_FROM_PROTECT",
                                            sha256_after=clip_sha,
                                            details=f"Clip of PROTECT alert {alert_id}.{incident_note}"))
    # Gatekeeper lifecycle at intake (after the import events); an existing state is never reset.
    from services.media.intake import ensure_lifecycle

    ensure_lifecycle(src_id, investigation_id, sha256, f"Imported from PROTECT alert {alert_id}")
    if clip_src_id:
        ensure_lifecycle(clip_src_id, investigation_id, clip_sha, f"Imported from PROTECT alert {alert_id} (clip)")

    with get_db_connection() as conn:
        try:
            conn.execute("UPDATE protect_alerts SET investigation_id = ? WHERE alert_id = ?", (investigation_id, alert_id))
        except Exception:
            pass
        rev_id = f"REV-{alert_id[:8]}-{uuid.uuid4().hex[:8].upper()}"
        conn.execute("""
            INSERT INTO protect_review_history (
                review_id, alert_id, reviewer_name, reviewer_role, action, reason, timestamp
            ) VALUES (?, ?, ?, 'not authenticated', 'SEND_TO_INVESTIGATION', ?, ?)
        """, (rev_id, alert_id, OPERATOR_LABEL, f"Transferred evidence package to case {investigation_id}", _now()))

    log_investigator_action(
        action="PROTECT_ALERT_IMPORTED_TO_INVESTIGATE",
        entity_type="EvidenceSource",
        entity_id=src_id,
        details=f"Imported alert {alert_id} snapshot and metadata into investigation {investigation_id}"
                + (f"; incident {incident_id}" if incident_id else "")
                + (f"; observation NOT saved: {observation_error}" if observation_error else ""),
    )

    return {
        "source_id": src_id,
        "clip_source_id": clip_src_id,
        "observation_id": obs_id,
        "alert_id": alert_id,
        "investigation_id": investigation_id,
        "incident_id": incident_id,
        "custody_events": custody,
        "observation_saved": not observation_error,
        "message": (f"Imported alert {alert_id} and its forensic package into case {investigation_id}"
                    + (f"; the observation could not be saved ({observation_error})" if observation_error else "")),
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
