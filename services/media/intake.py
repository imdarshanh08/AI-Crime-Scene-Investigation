"""Evidence intake: store an uploaded file, hash it, validate it and register it.

The original upload is written once to uploads/ under its SHA-256 prefix and never
modified afterwards; all derived artefacts (frames, annotated video, WAV) go to
outputs/. Identical files (same SHA-256) are recognised and not registered twice.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, Optional

from core.config import UPLOAD_DIR, get_logger
from services.media import media_processor
from storage import db_manager

log = get_logger("intake")

ID_PREFIX = {"CCTV": "CAM", "Photo": "PHOTO", "Audio": "AUDIO"}


@dataclass
class IntakeResult:
    status: str                 # "registered" | "duplicate" | "invalid" | "error"
    message: str
    source: Optional[Dict[str, Any]] = None
    exam_id: Optional[str] = None   # forensic examination queued for this video


def _queue_examination(source: Dict[str, Any], batch_id: Optional[str]) -> Optional[str]:
    """Every registered CCTV video enters the Digital Forensics examination queue."""
    try:
        from services.forensics import examination as FX

        return FX.submit_file(source["file_path"], "INVESTIGATE", source["source_id"], batch_id=batch_id,
                              expected_sha256=source.get("sha256_hash"),
                              recorded_start=source.get("recorded_start") or "")
    except Exception as exc:  # examination failure must not lose the evidence registration
        log.error("could not queue forensic examination for %s: %s", source.get("source_id"), exc)
        return None


def register_upload(
    uploaded_file,
    modality: str,
    batch_id: Optional[str] = None,
    investigation_id: str = "INV-2026-HQ-0941",
) -> IntakeResult:
    """Persist and register one Streamlit UploadedFile as evidence of the given modality and case."""
    name = getattr(uploaded_file, "name", "upload")
    try:
        info = media_processor.save_uploaded_stream(uploaded_file, UPLOAD_DIR)
    except OSError as exc:
        log.error("could not store %s: %s", name, exc)
        return IntakeResult("error", f"{name}: could not be stored ({exc}).")

    existing = db_manager.get_source_by_id(info["id"])
    if existing:
        exam_id = None
        if modality == "CCTV":
            from storage import forensic_store

            prev = forensic_store.latest_for_hash(existing["sha256_hash"])
            exam_id = prev["exam_id"] if prev else _queue_examination(existing, batch_id)
        return IntakeResult("duplicate", f"{name} is already registered as {existing['camera_id']} "
                                         f"in case {existing.get('investigation_id', 'INV-2026-HQ-0941')} (identical SHA-256).", existing, exam_id)

    meta: Dict[str, Any] = {}
    if modality == "CCTV":
        meta = media_processor.get_video_metadata(info["path"])
        if not meta["is_valid"]:
            return IntakeResult("invalid", f"{name}: not a readable video ({meta['error']}).")
        meta = {k: meta[k] for k in ("duration_seconds", "fps", "total_frames", "width", "height")}

    device_id = db_manager.next_camera_id(ID_PREFIX.get(modality, "SRC"))
    db_manager.save_source_record(
        source_id=info["id"], source_name=name, file_path=info["path"], modality=modality,
        camera_id=device_id, file_size_bytes=info["size_bytes"], sha256_hash=info["sha256"],
        investigation_id=investigation_id, **meta,
    )
    db_manager.log_investigator_action(
        action=f"Registered {modality} evidence", entity_type=modality, entity_id=info["id"],
        details=f"File: {name}, ID: {device_id}, SHA-256: {info['sha256']}",
    )
    log.info("registered %s %s as %s", modality, name, device_id)
    source = db_manager.get_source_by_id(info["id"])
    try:
        from services.gatekeeper import register_evidence_lifecycle
        register_evidence_lifecycle(
            source_id=info["id"],
            case_id=investigation_id,
            sha256=info["sha256"],
            state="REGISTERED",
            reason=f"Intake registration ({modality})",
        )
    except Exception as gk_exc:
        log.warning("gatekeeper registration warning for %s: %s", info["id"], gk_exc)
    exam_id = _queue_examination(source, batch_id) if modality == "CCTV" else None
    return IntakeResult("registered", f"{name} registered as {device_id}.", source, exam_id)
