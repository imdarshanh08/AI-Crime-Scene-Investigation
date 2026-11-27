"""FIND Workspace Engine — Smart Home & Shop Object Finder.

Provides automated object tracking across recorded CCTV footage:
- Query-to-class matching (phones, keys, remotes, bags, bottles, laptops, boxes, products)
- Frame-level object detection & ByteTrack tracking
- High-resolution crop extraction with SHA-256 provenance
- Chronological appearance timeline (First Seen -> Subsequent Appearances -> Last Visible Appearance)
- Strict single-search evidence graph construction
- Database persistence in find_sessions, find_searches, and find_appearances
"""

from __future__ import annotations

import json
import logging
import re
from dataclasses import asdict, dataclass
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import cv2
import networkx as nx
import numpy as np

from core.config import FIND_CROPS_DIR, FIND_DIR, FIND_HOME_DIR, FIND_SHOP_DIR, FIND_REF_IMAGES_DIR
from services.detection.yolo_detector import get_optimal_device, load_model
from storage.db_manager import (
    create_find_session,
    delete_find_footage,
    get_find_appearances,
    get_find_footage,
    get_find_footage_by_id,
    get_find_searches,
    get_find_sessions,
    get_source_by_id,
    log_investigator_action,
    record_find_appearances,
    record_find_search,
    save_find_footage,
)

logger = logging.getLogger(__name__)
FIND_CROPS_DIR.mkdir(parents=True, exist_ok=True)
FIND_HOME_DIR.mkdir(parents=True, exist_ok=True)
FIND_SHOP_DIR.mkdir(parents=True, exist_ok=True)
FIND_REF_IMAGES_DIR.mkdir(parents=True, exist_ok=True)


def compute_image_similarity(ref_img: np.ndarray, crop_img: np.ndarray) -> float:
    """Compute color histogram correlation between reference image and detected crop."""
    try:
        if ref_img is None or crop_img is None or crop_img.size == 0 or ref_img.size == 0:
            return 0.5
        hsv_ref = cv2.cvtColor(ref_img, cv2.COLOR_BGR2HSV)
        hsv_crop = cv2.cvtColor(crop_img, cv2.COLOR_BGR2HSV)
        hist_ref = cv2.calcHist([hsv_ref], [0, 1], None, [30, 32], [0, 180, 0, 256])
        hist_crop = cv2.calcHist([hsv_crop], [0, 1], None, [30, 32], [0, 180, 0, 256])
        cv2.normalize(hist_ref, hist_ref, 0, 1, cv2.NORM_MINMAX)
        cv2.normalize(hist_crop, hist_crop, 0, 1, cv2.NORM_MINMAX)
        score = cv2.compareHist(hist_ref, hist_crop, cv2.HISTCMP_CORREL)
        return float(max(0.0, min(1.0, score)))
    except Exception as e:
        logger.debug(f"Histogram comparison fallback: {e}")
        return 0.5


def save_uploaded_find_video(uploaded_file, environment: str, camera_id: Optional[str] = None) -> Dict[str, Any]:
    """Save an uploaded CCTV video to the environment's isolated storage and record metadata."""
    env_dir = FIND_HOME_DIR if environment.upper() == "HOME" else FIND_SHOP_DIR
    env_dir.mkdir(parents=True, exist_ok=True)

    if not camera_id:
        camera_id = "CAM-HOME-01" if environment.upper() == "HOME" else "CAM-SHOP-01"

    clean_name = re.sub(r'[^a-zA-Z0-9_\-\.]', '_', uploaded_file.name)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    dest_path = env_dir / f"{timestamp}_{clean_name}"

    bytes_data = uploaded_file.getvalue()
    with open(dest_path, "wb") as f:
        f.write(bytes_data)

    size_mb = round(len(bytes_data) / (1024 * 1024), 2)

    from services.gatekeeper.gatekeeper import validate_evidence_file

    ok_file, val_reason, val_details = validate_evidence_file(dest_path, expected_modality="CCTV")
    if not ok_file:
        try:
            dest_path.unlink(missing_ok=True)
        except OSError:
            pass
        raise ValueError(f"FIND upload rejected by Gatekeeper: {val_reason}")

    # Probe duration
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

    record = save_find_footage(
        environment=environment.upper(),
        filename=uploaded_file.name,
        file_path=str(dest_path),
        file_size_mb=size_mb,
        duration_sec=duration_sec,
        camera_id=camera_id,
    )
    record["sha256_hash"] = val_details.get("sha256", "")
    # Every uploaded video is hashed and queued for the Digital Forensics examination.
    try:
        from services.forensics import examination as FX

        record["exam_id"] = FX.submit_file(dest_path, "FIND", record.get("footage_id", ""))
    except Exception as exc:
        logger.error("could not queue forensic examination for %s: %s", dest_path, exc)
        record["exam_id"] = None
    return record


def save_uploaded_reference_image(uploaded_file, environment: str) -> str:
    """Save an optional reference photo of a target object."""
    FIND_REF_IMAGES_DIR.mkdir(parents=True, exist_ok=True)
    clean_name = re.sub(r'[^a-zA-Z0-9_\-\.]', '_', uploaded_file.name)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    dest_path = FIND_REF_IMAGES_DIR / f"REF_{environment.upper()}_{timestamp}_{clean_name}"

    with open(dest_path, "wb") as f:
        f.write(uploaded_file.getvalue())

    return str(dest_path)


def validate_footage_integrity(
    footage_id: str,
    expected_file_path: Optional[str] = None,
    expected_camera_id: Optional[str] = None,
    expected_filename: Optional[str] = None,
    tolerance_sec: float = 2.0,
) -> Tuple[bool, str, Dict[str, Any]]:
    """Validate source footage integrity prior to processing.

    Verifies:
    1. footage_id exists in find_footage repository (or source_videos as fallback).
    2. The underlying video file exists on disk and is non-empty.
    3. If expected_file_path provided, it matches the registered path.
    4. If expected_filename provided, it matches the registered filename.
    5. Opens video with cv2.VideoCapture, computing actual fps, frames, and duration.
    6. Verifies actual duration matches stored metadata within ±tolerance_sec.
    7. Verifies camera channel matches stored camera record if expected_camera_id provided.

    Returns:
        (is_valid: bool, error_message: str, footage_metadata: Dict[str, Any])
    """
    if not footage_id:
        return False, "Footage ID is required for source integrity verification.", {}

    rec = get_find_footage_by_id(footage_id)
    if not rec:
        rec = get_source_by_id(footage_id)
        if rec:
            rec = {
                "footage_id": rec.get("source_id", footage_id),
                "filename": rec.get("source_name") or rec.get("filename", ""),
                "file_path": rec.get("file_path", ""),
                "camera_id": rec.get("camera_id", ""),
                "duration_sec": rec.get("duration_seconds") or rec.get("duration_sec", 0.0),
                "file_size_mb": rec.get("file_size_mb", 0.0),
            }

    if not rec:
        return False, f"Footage ID '{footage_id}' was not found in database registry.", {}

    file_path = rec.get("file_path", "")
    if not file_path:
        return False, f"Footage record '{footage_id}' has no associated file path.", rec

    p = Path(file_path)
    if not p.exists():
        return False, f"Footage file does not exist on disk: {file_path}", rec

    if p.stat().st_size == 0:
        return False, f"Footage file on disk is empty (0 bytes): {file_path}", rec

    if expected_file_path:
        try:
            if p.resolve() != Path(expected_file_path).resolve():
                return False, f"File path mismatch for footage '{footage_id}': expected '{expected_file_path}', registry points to '{file_path}'.", rec
        except Exception:
            if str(p) != str(expected_file_path):
                return False, f"File path mismatch for footage '{footage_id}': expected '{expected_file_path}', registry points to '{file_path}'.", rec

    if expected_filename:
        reg_fn = Path(rec.get("filename", "")).name.lower()
        exp_fn = Path(expected_filename).name.lower()
        if reg_fn and exp_fn and reg_fn != exp_fn and (reg_fn not in exp_fn and exp_fn not in reg_fn):
            return False, f"Filename mismatch for footage '{footage_id}': expected '{expected_filename}', registry has '{rec.get('filename')}'.", rec

    cap = cv2.VideoCapture(str(p))
    if not cap.isOpened():
        return False, f"Unable to open video stream from file: {file_path}", rec

    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    cap.release()

    actual_duration = round(total_frames / fps, 2) if fps > 0 else 0.0
    stored_duration = float(rec.get("duration_sec") or 0.0)

    if stored_duration > 0 and abs(actual_duration - stored_duration) > tolerance_sec:
        return False, (
            f"Footage duration mismatch for '{rec.get('filename')}': stored duration is {stored_duration:.2f}s "
            f"but actual video stream duration is {actual_duration:.2f}s (tolerance: ±{tolerance_sec}s)."
        ), rec

    stored_camera = rec.get("camera_id")
    if expected_camera_id and stored_camera and stored_camera not in ("CAM-01", ""):
        if expected_camera_id != stored_camera:
            return False, (
                f"Camera channel mismatch for '{rec.get('filename')}': expected '{expected_camera_id}' "
                f"but footage is registered to camera '{stored_camera}'."
            ), rec

    meta = dict(rec)
    meta["actual_duration_sec"] = actual_duration
    meta["actual_total_frames"] = total_frames
    meta["actual_fps"] = fps
    return True, "", meta
    meta["actual_fps"] = fps
    return True, "", meta

# Synonym and natural language mapping to YOLO detection classes
QUERY_CLASS_SYNONYMS = {
    "phone": ["cell phone"],
    "mobile": ["cell phone"],
    "mobile phone": ["cell phone"],
    "smartphone": ["cell phone"],
    "remote": ["remote"],
    "tv remote": ["remote"],
    "television remote": ["remote"],
    "bag": ["backpack", "handbag", "suitcase"],
    "backpack": ["backpack"],
    "handbag": ["handbag"],
    "wallet": ["handbag", "book", "cell phone"],  # fallback proxy
    "keys": ["remote", "scissors"],  # small metallic object proxy
    "bike keys": ["remote", "scissors"],
    "shop keys": ["remote", "scissors"],
    "spectacles": ["sports ball", "cup"],  # proxy
    "glasses": ["sports ball", "cup"],
    "bottle": ["bottle"],
    "water bottle": ["bottle"],
    "laptop": ["laptop"],
    "computer": ["laptop"],
    "tablet": ["laptop", "book"],
    "book": ["book"],
    "box": ["suitcase", "backpack", "refrigerator"],
    "delivery box": ["suitcase", "backpack"],
    "product": ["bottle", "cup", "bowl", "book", "vase"],
    "scanner": ["remote", "cell phone"],
    "barcode scanner": ["remote", "cell phone"],
}


@dataclass
class ObjectAppearance:
    appearance_id: str
    search_id: str
    source_video_id: str
    camera_id: str
    frame_idx: int
    timestamp_sec: float
    object_class: str
    confidence: float
    bbox: List[int]
    tracking_id: str
    crop_path: str
    is_last_appearance: bool = False


def resolve_target_classes(query: str) -> List[str]:
    """Map natural language object query to matching detector classes."""
    q = query.lower().strip()
    target_classes = set()

    for keyword, mapped_classes in QUERY_CLASS_SYNONYMS.items():
        if keyword in q:
            target_classes.update(mapped_classes)

    if not target_classes:
        # Default fallback to common portable everyday objects
        target_classes = {"cell phone", "backpack", "handbag", "bottle", "laptop", "remote", "book"}

    return list(target_classes)


def search_object_in_video(
    video_path: str,
    source_video_id: str,
    camera_id: str,
    search_query: str,
    environment: str = "HOME",  # "HOME" or "SHOP"
    session_id: Optional[str] = None,
    sample_every_n_frames: int = 5,
    min_confidence: float = 0.25,
    reference_image_path: Optional[str] = None,
    footage_id: Optional[str] = None,
    enforce_integrity: bool = True,
    expected_filename: Optional[str] = None,
) -> Dict[str, Any]:
    """Analyze video frames to locate appearances of the requested object."""
    target_footage_id = footage_id or source_video_id
    sub_filename = expected_filename or Path(video_path).name

    # STAGE 2 DIAGNOSTIC LOG: Submitted footage ID and filename
    logger.info(
        f"[FIND INTEGRITY PIPELINE - STAGE 2/5] Submitted Footage ID: '{target_footage_id}', "
        f"Submitted Filename: '{sub_filename}', Camera: '{camera_id}', Query: '{search_query}', Environment: '{environment}'"
    )

    # Mandatory source-integrity validation
    meta: Dict[str, Any] = {}
    if enforce_integrity and target_footage_id:
        is_valid, err_msg, meta = validate_footage_integrity(
            footage_id=target_footage_id,
            expected_file_path=video_path,
            expected_camera_id=camera_id,
            expected_filename=expected_filename,
            tolerance_sec=2.0,
        )
        if not is_valid:
            logger.error(f"[FIND INTEGRITY FAILURE] Pre-flight validation failed: {err_msg}")
            raise ValueError(f"Mandatory Source Integrity Failure: {err_msg}")
        if meta.get("file_path"):
            video_path = meta["file_path"]
        if meta.get("camera_id"):
            camera_id = meta["camera_id"]

    vid_p = Path(video_path)
    if not vid_p.exists():
        logger.error(f"[FIND INTEGRITY FAILURE] Resolved physical file does not exist: {video_path}")
        raise FileNotFoundError(f"Video file not found: {video_path}")

    # STAGE 3 DIAGNOSTIC LOG: Resolved physical file path
    logger.info(
        f"[FIND INTEGRITY PIPELINE - STAGE 3/5] Resolved Physical File Path: '{vid_p.resolve()}', "
        f"File Size: {vid_p.stat().st_size / (1024*1024):.2f} MB, Resolved Filename: '{vid_p.name}'"
    )

    # Preserve explicit environment camera ID and prevent generic downgrade
    if not camera_id or camera_id == "CAM-01":
        camera_id = "CAM-HOME-01" if environment.upper() == "HOME" else "CAM-SHOP-01"

    # Ensure active session
    if not session_id:
        sess = create_find_session(environment, f"{environment} Search: {search_query}")
        session_id = sess["session_id"]

    search_id = f"SRCH-{environment[:4]}-{datetime.now().strftime('%Y%m%d%H%M%S%f')}"
    target_classes = resolve_target_classes(search_query)

    cap = cv2.VideoCapture(str(vid_p))
    if not cap.isOpened():
        logger.error(f"[FIND INTEGRITY FAILURE] Could not open video file: {video_path}")
        raise ValueError(f"Could not open video file: {video_path}")

    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    total_duration_sec = round(total_frames / fps, 2) if fps > 0 else 0.0

    # STAGE 4 DIAGNOSTIC LOG: Actual video duration read by OpenCV
    logger.info(
        f"[FIND INTEGRITY PIPELINE - STAGE 4/5] Actual Video Duration read by OpenCV: {total_duration_sec:.2f}s "
        f"(FPS: {fps:.2f}, Total Frames: {total_frames})"
    )

    # Pre-flight agreement check: OpenCV duration vs registered duration
    if meta and meta.get("duration_sec"):
        reg_dur = float(meta["duration_sec"])
        if reg_dur > 0 and abs(total_duration_sec - reg_dur) > 2.0:
            cap.release()
            err_msg = (
                f"Resolved OpenCV video duration ({total_duration_sec:.2f}s) disagrees with registered "
                f"footage duration ({reg_dur:.2f}s) for footage ID '{target_footage_id}'."
            )
            logger.error(f"[FIND INTEGRITY FAILURE] {err_msg}")
            raise ValueError(f"Mandatory Source Integrity Failure: {err_msg}. Aborting detection.")

    # Load reference image if provided for visual verification
    ref_img = None
    if reference_image_path and Path(reference_image_path).exists():
        try:
            ref_img = cv2.imread(str(reference_image_path))
        except Exception as e:
            logger.warning(f"Could not load reference image for visual comparison: {e}")

    model = load_model()
    device, _ = get_optimal_device()

    appearances: List[ObjectAppearance] = []
    frame_idx = 0
    frames_analyzed = 0
    frames_skipped = 0
    analysis_status = "COMPLETED"

    try:
        while True:
            ret, frame = cap.read()
            if not ret:
                break

            if frame_idx % sample_every_n_frames != 0:
                frame_idx += 1
                frames_skipped += 1
                continue

            frames_analyzed += 1
            ts_sec = round(frame_idx / fps, 2)

            # Run YOLO with ByteTrack
            results = model.track(frame, persist=True, device=device, verbose=False, tracker="bytetrack.yaml")
            if results and results[0].boxes is not None:
                boxes = results[0].boxes
                for idx in range(len(boxes)):
                    cls_id = int(boxes.cls[idx].item())
                    cls_name = model.names.get(cls_id, "unknown")
                    conf = float(boxes.conf[idx].item())

                    if conf < min_confidence:
                        continue

                    # Check if detected class matches target query
                    if cls_name.lower() in target_classes:
                        xyxy = boxes.xyxy[idx].tolist()
                        x1, y1, x2, y2 = [int(v) for v in xyxy]
                        h_frame, w_frame = frame.shape[:2]
                        x1, y1 = max(0, x1), max(0, y1)
                        x2, y2 = min(w_frame, x2), min(h_frame, y2)

                        # Crop object
                        crop = frame[y1:y2, x1:x2]
                        crop_filename = f"{search_id}_f{frame_idx}_{cls_name}.jpg"
                        crop_path = FIND_CROPS_DIR / crop_filename
                        if crop.size > 0:
                            cv2.imwrite(str(crop_path), crop)
                        else:
                            crop_path = ""

                        # If reference image was supplied, blend confidence with visual similarity
                        if ref_img is not None and crop.size > 0:
                            sim = compute_image_similarity(ref_img, crop)
                            conf = round(0.55 * conf + 0.45 * sim, 3)

                        # Extract tracking ID if assigned
                        track_id = "Untracked"
                        if boxes.id is not None and boxes.id[idx] is not None:
                            track_id = f"TRK-{int(boxes.id[idx].item())}"

                        app_id = f"{search_id}-A{len(appearances)+1:03d}"
                        appearances.append(
                            ObjectAppearance(
                                appearance_id=app_id,
                                search_id=search_id,
                                source_video_id=source_video_id,
                                camera_id=camera_id,
                                frame_idx=frame_idx,
                                timestamp_sec=ts_sec,
                                object_class=cls_name,
                                confidence=round(conf, 3),
                                bbox=[x1, y1, x2, y2],
                                tracking_id=track_id,
                                crop_path=str(crop_path),
                                is_last_appearance=False,
                            )
                        )

            frame_idx += 1
    except Exception as exc:
        logger.error(f"Search interrupted by exception: {exc}")
        analysis_status = "INTERRUPTED"
    finally:
        cap.release()

    analyzed_duration_sec = round(frame_idx / fps, 2) if fps > 0 else 0.0

    # Determine first and last appearances
    first_seen = appearances[0].timestamp_sec if appearances else None
    last_seen = appearances[-1].timestamp_sec if appearances else None
    if appearances:
        appearances[-1].is_last_appearance = True
        status_message = f"Found {len(appearances)} appearance(s) of '{search_query}' across the monitored recording."
    else:
        if analysis_status == "COMPLETED":
            status_message = (
                "No matching detection was found in the analysed CCTV footage. "
                "Not seen since CCTV recording began."
            )
        else:
            status_message = (
                f"No matching detection was found in the analysed CCTV footage (Analysis Incomplete: {analysis_status}). "
                f"Only {frames_analyzed}/{total_frames} frames ({analyzed_duration_sec:.1f}s) were evaluated."
            )

    final_recording_name = meta.get("filename") or vid_p.name

    # Persist in SQLite
    record_find_search(
        search_id=search_id,
        session_id=session_id,
        environment=environment,
        target_object_query=search_query,
        source_video_id=target_footage_id,
        camera_id=camera_id,
        total_appearances=len(appearances),
        first_seen_sec=first_seen,
        last_seen_sec=last_seen,
        reference_image_path=reference_image_path,
        recording_name=final_recording_name,
        start_sec=0.0,
        end_sec=total_duration_sec,
        duration_sec=total_duration_sec,
        analyzed_duration_sec=analyzed_duration_sec,
        frames_analyzed=frames_analyzed,
        frames_total=total_frames,
        frames_skipped=frames_skipped,
        analysis_status=analysis_status,
        footage_id=target_footage_id,
        file_path=str(vid_p),
    )

    # STAGE 5 DIAGNOSTIC LOG: Search session persisted footage ID
    logger.info(
        f"[FIND INTEGRITY PIPELINE - STAGE 5/5] Search Session Persisted: Search ID: '{search_id}', "
        f"Footage ID: '{target_footage_id}', Recording Name: '{final_recording_name}', Duration: {total_duration_sec:.2f}s"
    )

    app_dicts = []
    for a in appearances:
        d = asdict(a)
        d["bbox_json"] = json.dumps(d.pop("bbox"))
        app_dicts.append(d)

    record_find_appearances(app_dicts)

    log_investigator_action(
        action="FIND_OBJECT_SEARCH_COMPLETED",
        entity_type="FindSearch",
        entity_id=search_id,
        details=f"Query '{search_query}' in {environment}: {len(appearances)} appearances found. {status_message}",
    )

    return {
        "search_id": search_id,
        "session_id": session_id,
        "environment": environment,
        "target_classes": target_classes,
        "total_appearances": len(appearances),
        "first_seen_sec": first_seen,
        "last_seen_sec": last_seen,
        "appearances": app_dicts,
        "found": len(appearances) > 0,
        "status_message": status_message,
        "start_sec": 0.0,
        "end_sec": total_duration_sec,
        "duration_sec": total_duration_sec,
        "analyzed_duration_sec": analyzed_duration_sec,
        "frames_analyzed": frames_analyzed,
        "frames_total": total_frames,
        "frames_skipped": frames_skipped,
        "analysis_status": analysis_status,
        "camera_id": camera_id,
        "source_video_name": final_recording_name,
        "recording_name": final_recording_name,
        "footage_id": target_footage_id,
        "file_path": str(vid_p),
        "reference_image_used": bool(ref_img is not None),
        "reference_image_path": reference_image_path,
        "latest_appearance": app_dicts[-1] if app_dicts else None,
    }


def build_find_evidence_graph(search_id: str) -> nx.DiGraph:
    """Construct an isolated interactive NetworkX graph strictly for the given FIND search."""
    appearances = get_find_appearances(search_id)
    G = nx.DiGraph()

    if not appearances:
        return G

    # Root Target Object Node
    obj_class = appearances[0]["object_class"]
    root_node = f"obj:{search_id}"
    G.add_node(
        root_node,
        label=f"Target: {obj_class.upper()}",
        type="TARGET_OBJECT",
        color="#38bdf8",
        size=26,
    )

    # Add Camera Node
    cam_id = appearances[0]["camera_id"]
    cam_node = f"cam:{cam_id}"
    G.add_node(cam_node, label=f"Camera {cam_id}", type="CAMERA", color="#a855f7", size=22)

    for a in appearances:
        app_node = f"app:{a['appearance_id']}"
        is_last = bool(a.get("is_last_appearance", 0))
        color = "#ef4444" if is_last else "#10b981"
        label = f"LAST SEEN ({a['timestamp_sec']:.1f}s)" if is_last else f"Seen at {a['timestamp_sec']:.1f}s"

        G.add_node(
            app_node,
            label=label,
            type="LAST_APPEARANCE" if is_last else "APPEARANCE",
            timestamp_sec=a["timestamp_sec"],
            crop_path=a.get("crop_path", ""),
            confidence=a["confidence"],
            color=color,
            size=22 if is_last else 16,
        )

        G.add_edge(root_node, app_node, relation="APPEARED_AT", timestamp=a["timestamp_sec"])
        G.add_edge(app_node, cam_node, relation="CAPTURED_BY")

    return G
