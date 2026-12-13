"""YOLOv8 Object Detection and Tracking Engine.
Optimized for NVIDIA RTX 3050 (4 GB VRAM) on Windows 11 with CPU fallback.
Generates:
- Real-time bounding boxes and tracking IDs (ByteTrack)
- Keyframe evidence snapshots
- Full annotated MP4 video output for investigator review
- Structured observation records for SQLite persistence
"""

import hashlib
import os
import re
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

import cv2
import numpy as np
import torch

from core.config import ROOT  # noqa: E402
os.environ.setdefault("YOLO_CONFIG_DIR", str(ROOT / ".ultralytics"))
from ultralytics import YOLO
from core.config import OUTPUT_DIR  # honours TRACE_AI_OUTPUT_DIR (was ROOT / "outputs", which leaked isolated runs)
EVIDENCE_FRAMES_DIR = OUTPUT_DIR / "evidence_frames"
ANNOTATED_VIDEOS_DIR = OUTPUT_DIR / "annotated_videos"
PHOTO_EVIDENCE_DIR = OUTPUT_DIR / "photo_evidence"

for d in [EVIDENCE_FRAMES_DIR, ANNOTATED_VIDEOS_DIR, PHOTO_EVIDENCE_DIR]:
    d.mkdir(parents=True, exist_ok=True)


def get_optimal_device() -> Tuple[Any, str]:
    """Device for the calling thread, decided by the shared GPU coordinator.

    CUDA when it is available, has enough free memory and the thread is not running a job
    that fell back to the CPU; otherwise the CPU, with the reason in the description.
    """
    from services import gpu_coordinator

    return gpu_coordinator.choose_device()


_yolo_instance = None


# Detector selection (2026-12-02, real-world benchmarks; TRACE_AI_REALWORLD_TEST_LEDGER.md RW-01 and RW-04):
# on VisDrone2019-DET-val YOLO11s at 1280 px reached mAP50 0.305 vs 0.115 for YOLOv8n at 640 (small-object recall
# 0.180 vs 0.028), and on MOT16 MOTA 0.468 vs 0.362 with ByteTrack. YOLO11s is used when its weights are installed in
# models/; YOLOv8n stays the fallback. TRACE_AI_DETECTOR_WEIGHTS / TRACE_AI_DETECTOR_IMGSZ override both.
DETECTOR_CANDIDATES = ("yolo11s.pt", "yolov8n.pt")
HIGH_RES_MODELS = ("yolo11s",)          # benchmarked at 1280 px on the 4 GB GPU (303 MB peak VRAM)


def _weights_path() -> str:
    override = os.environ.get("TRACE_AI_DETECTOR_WEIGHTS", "").strip()
    if override:
        for p in (Path(override), ROOT / "models" / override, ROOT / override):
            if p.is_file():
                return str(p)
    for name in DETECTOR_CANDIDATES:
        for p in (ROOT / "models" / name, ROOT / name):
            if p.is_file():
                return str(p)
    return "yolov8n.pt"  # Ultralytics downloads it on first use


def detector_name() -> str:
    """Name of the detector weights in use, for provenance and the interface (e.g. 'yolo11s')."""
    return Path(_weights_path()).stem


def detector_label() -> str:
    """Human-readable detector name for the interface and reports."""
    return {"yolo11s": "YOLO11s", "yolov8n": "YOLOv8n"}.get(detector_name(), detector_name())


def configure_inference(model, device) -> None:
    """Apply the benchmarked inference size to a model. Ultralytics merges model.overrides into every predict/track
    call, so callers that never passed imgsz get it without changing their call (objects without overrides are left
    alone)."""
    overrides = getattr(model, "overrides", None)
    if isinstance(overrides, dict):
        overrides["imgsz"] = inference_imgsz(device)


def inference_imgsz(device=None) -> int:
    """Inference size: 1280 px for the benchmarked high-resolution model on a GPU, otherwise 640 px (CPU fallback
    keeps the old speed)."""
    override = os.environ.get("TRACE_AI_DETECTOR_IMGSZ", "").strip()
    if override.isdigit():
        return int(override)
    on_gpu = device is not None and str(device) not in ("cpu", "") and not str(device).startswith("cpu")
    return 1280 if on_gpu and detector_name() in HIGH_RES_MODELS else 640


def load_model(fresh: bool = False) -> YOLO:
    """Load YOLOv8 Nano. The cached instance is shared for stateless photo detection.

    fresh=True returns a new instance. Tracking needs this: ByteTrack state lives on the
    model's predictor, so with a shared model track IDs leaked from one video (or camera)
    into the next run.
    """
    global _yolo_instance
    if fresh:
        return YOLO(_weights_path())
    if _yolo_instance is None:
        _yolo_instance = YOLO(_weights_path())
    return _yolo_instance


def class_slug(name: str) -> str:
    return re.sub(r"[^a-z0-9]+", "-", str(name).lower()).strip("-")


def format_timestamp(seconds: float) -> str:
    if seconds is None or np.isnan(seconds):
        return "00:00.00"
    minutes = int(seconds // 60)
    remaining = seconds % 60
    return f"{minutes:02d}:{remaining:05.2f}"


def run_cctv_detection_tracking(*args, **kwargs) -> Tuple[List[Dict[str, Any]], str, List[Dict[str, Any]]]:
    """CCTV analysis as a shared-GPU batch job; repeated from the start on the CPU if the GPU runs out of memory.

    See ``_run_cctv_detection_tracking`` for the parameters and return value.
    """
    from services import gpu_coordinator

    return gpu_coordinator.run_with_cpu_retry("CCTV analysis", _run_cctv_detection_tracking, *args, **kwargs)


# Trackers bundled with the installed Ultralytics (no download). Track IDs stay anonymous and ESTIMATED either way.
TRACKERS = {
    "bytetrack": "ByteTrack (default): fast, associates low-confidence boxes",
    "botsort": "BoT-SORT: adds camera-motion compensation (sparse optical flow); ReID off, no extra model",
    "ocsort": "OC-SORT: observation-centric recovery, aimed at occlusions and non-linear motion",
}


def _run_cctv_detection_tracking(
    video_path: str,
    video_id: str,
    source_name: str,
    camera_id: str = "CAM-01",
    conf_threshold: float = 0.35,
    frame_interval_sec: float = 1.0,
    target_classes: Optional[List[str]] = None,
    progress_callback: Optional[Callable[[float, str], None]] = None,
    tracker: str = "bytetrack",
) -> Tuple[List[Dict[str, Any]], str, List[Dict[str, Any]]]:
    """Process CCTV recording with YOLOv8 and a tracker (ByteTrack by default; see TRACKERS).
    Returns:
    - detections: list of observation records
    - annotated_video_path: path to output annotated MP4 video
    - preview_images: list of {image, caption} dicts for UI display
    """
    from services.gatekeeper import authorize_operation, validate_evidence_file
    from storage import db_manager

    if tracker not in TRACKERS:
        raise ValueError(f"Unknown tracker '{tracker}'; choose one of {', '.join(TRACKERS)}")
    if db_manager.get_source_by_id(video_id) is not None:
        decision = authorize_operation(video_id, "VIDEO_DETECTION")
        if not decision.allowed:
            raise PermissionError(f"Gatekeeper blocked VIDEO_DETECTION: {decision.reason}")
    else:
        ok, reason, _ = validate_evidence_file(video_path, expected_modality="CCTV")
        if not ok:
            raise RuntimeError(f"Evidence validation failed: {reason}")

    device, device_desc = get_optimal_device()
    model = load_model(fresh=True)

    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise RuntimeError(f"Could not open video file: {video_path}")

    fps = cap.get(cv2.CAP_PROP_FPS)
    if fps is None or np.isnan(fps) or fps <= 0:
        fps = 25.0

    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    frame_step = max(1, int(round(fps * frame_interval_sec)))

    # Output annotated video setup - H.264 Web-compatible MP4 encoder
    from services.media import media_processor
    out_video_name = f"{video_id}_annotated.mp4"
    out_video_path = ANNOTATED_VIDEOS_DIR / out_video_name
    # Written under a temporary name and moved into place only after a complete pass, so a stopped,
    # failed or cancelled run never replaces the last complete annotated video with a partial one
    # (the partial file keeps its .partial.mp4 name and is never listed as a result).
    partial_video_path = ANNOTATED_VIDEOS_DIR / f"{video_id}_annotated.partial.mp4"
    out_writer = media_processor.WebVideoWriter(str(partial_video_path), fps, width, height)

    detections: List[Dict[str, Any]] = []
    previews: List[Dict[str, Any]] = []
    frame_idx = 0

    try:
        with torch.inference_mode():
            while True:
                ret, frame = cap.read()
                if not ret or frame is None:
                    break

                # Run tracking with ByteTrack
                results = model.track(
                    source=frame,
                    persist=True,
                    tracker=f"{tracker}.yaml",
                    device=device,
                    imgsz=inference_imgsz(device),
                    conf=conf_threshold,
                    verbose=False
                )

                result = results[0]
                annotated_frame = result.plot()
                out_writer.write(annotated_frame)

                # Process detections at specified interval
                is_sample_frame = (frame_idx % frame_step == 0)
                timestamp = frame_idx / fps

                if is_sample_frame and result.boxes is not None and len(result.boxes) > 0:
                    saved_frame_path = ""
                    frame_has_target = False

                    # Check boxes
                    for box_idx, box in enumerate(result.boxes):
                        class_id = int(box.cls[0])
                        obj_name = model.names[class_id]

                        if target_classes and obj_name not in target_classes:
                            continue

                        frame_has_target = True
                        score = float(box.conf[0])
                        coords = [round(float(v), 1) for v in box.xyxy[0].tolist()]

                        if box.id is not None and len(box.id) > 0:
                            raw_id = int(box.id[0].item())
                            raw_track_id = f"T{raw_id}"
                            track_id = f"{camera_id}-T{raw_id}-{class_slug(obj_name)}"
                        else:
                            raw_track_id = "Untracked"
                            track_id = "Untracked"

                        # Save keyframe image if not saved yet for this sample frame
                        if not saved_frame_path:
                            keyframe_file = EVIDENCE_FRAMES_DIR / f"frame_{video_id}_{frame_idx}.jpg"
                            cv2.imwrite(str(keyframe_file), annotated_frame)
                            # Unannotated copy: drawn boxes/labels must not leak into
                            # appearance analysis (colour, similarity) of the crops.
                            cv2.imwrite(str(keyframe_file.with_name(keyframe_file.stem + "_raw.jpg")), frame)
                            saved_frame_path = str(keyframe_file)

                        # Untracked boxes of the same class in one frame used to share an ID
                        # and overwrite each other; the box index keeps them distinct.
                        id_key = track_id if track_id != "Untracked" else f"untracked{box_idx}"
                        obs_id = hashlib.sha1(
                            f"{video_id}_{frame_idx}_{id_key}_{obj_name}".encode("utf-8")
                        ).hexdigest()[:12]

                        row = {
                            "Observation ID": obs_id,
                            "Modality": "CCTV",
                            "Source": source_name,
                            "Source ID": video_id,
                            "Camera ID": camera_id,
                            "Timestamp": format_timestamp(timestamp),
                            "Timestamp (seconds)": round(timestamp, 2),
                            "Segment End (seconds)": None,
                            "Object": obj_name,
                            "Raw Track ID": raw_track_id,
                            "Track ID": track_id,
                            "Confidence": round(score, 3),
                            "Bounding Box": str(coords),
                            "Observation": f"{obj_name} detected in CCTV footage ({camera_id}) with {score:.1%} confidence.",
                            "Original Transcript": "",
                            "English Translation": "",
                            "Detected Language": "",
                            "Language Probability": None,
                            "Evidence Path": saved_frame_path,
                            "Review Status": "Pending",
                            "Review Notes": "",
                            "Reviewed At": ""
                        }
                        detections.append(row)

                    if frame_has_target and len(previews) < 6:
                        rgb = cv2.cvtColor(annotated_frame, cv2.COLOR_BGR2RGB)
                        previews.append({
                            "image": rgb,
                            "caption": f"{camera_id} | {source_name} | {format_timestamp(timestamp)}"
                        })

                frame_idx += 1

                # Periodically update progress and clear CUDA cache to protect 4GB VRAM
                if frame_idx % 30 == 0:
                    if torch.cuda.is_available():
                        torch.cuda.empty_cache()
                    if progress_callback and total_frames > 0:
                        pct = min(frame_idx / total_frames, 1.0)
                        progress_callback(pct, f"Processing frame {frame_idx}/{total_frames} ({pct:.0%})")

    finally:
        cap.release()
        out_writer.release()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    if progress_callback:
        progress_callback(1.0, f"Analysis complete: {frame_idx} frames processed.")

    os.replace(partial_video_path, out_video_path)
    return detections, str(out_video_path), previews


def run_photo_detection(
    image_path: str,
    photo_id: str,
    source_name: str,
    camera_id: str = "SCENE-PHOTO",
    conf_threshold: float = 0.35,
    target_classes: Optional[List[str]] = None
) -> Tuple[List[Dict[str, Any]], str, np.ndarray]:
    """Detect objects in a still crime scene photograph."""
    device, _ = get_optimal_device()
    model = load_model()

    image = cv2.imread(image_path)
    if image is None:
        raise RuntimeError(f"Could not read image file: {image_path}")

    with torch.inference_mode():
        results = model.predict(
            source=image,
            device=device,
            imgsz=inference_imgsz(device),
            conf=conf_threshold,
            verbose=False
        )

    result = results[0]
    annotated = result.plot()

    out_annotated_path = PHOTO_EVIDENCE_DIR / f"annotated_{photo_id}.jpg"
    cv2.imwrite(str(out_annotated_path), annotated)

    detections = []
    if result.boxes is not None and len(result.boxes) > 0:
        for idx, box in enumerate(result.boxes):
            class_id = int(box.cls[0])
            obj_name = model.names[class_id]

            if target_classes and obj_name not in target_classes:
                continue

            score = float(box.conf[0])
            coords = [round(float(v), 1) for v in box.xyxy[0].tolist()]

            obs_id = hashlib.sha1(
                f"{photo_id}_{idx}_{obj_name}".encode("utf-8")
            ).hexdigest()[:12]

            row = {
                "Observation ID": obs_id,
                "Modality": "Photo",
                "Source": source_name,
                "Source ID": photo_id,
                "Camera ID": camera_id,
                "Timestamp": "Scene Snapshot",
                "Timestamp (seconds)": None,
                "Segment End (seconds)": None,
                "Object": obj_name,
                "Raw Track ID": "Not applicable",
                "Track ID": "Not applicable",
                "Confidence": round(score, 3),
                "Bounding Box": str(coords),
                "Observation": f"{obj_name} identified in scene photograph with {score:.1%} confidence.",
                "Original Transcript": "",
                "English Translation": "",
                "Detected Language": "",
                "Language Probability": None,
                "Evidence Path": str(out_annotated_path),
                "Review Status": "Pending",
                "Review Notes": "",
                "Reviewed At": ""
            }
            detections.append(row)

    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    rgb = cv2.cvtColor(annotated, cv2.COLOR_BGR2RGB)
    return detections, str(out_annotated_path), rgb

