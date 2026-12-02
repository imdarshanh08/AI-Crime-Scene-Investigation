"""Voice Dictation & Transcription Helper for Hybrid 3D Reconstruction (Input C).

Preserves the original microphone/audio recording on disk, transcribes via Faster-Whisper
(CPU int8 so GPU VRAM stays free for YOLO), and preserves BOTH original-language text
and English translation.
"""

from __future__ import annotations

import hashlib
from datetime import datetime
from pathlib import Path
from typing import Any, Dict

from core.config import AUDIO_EVIDENCE_DIR, WHISPER_DEFAULT_MODEL, WHISPER_DEVICE, get_logger
from services.audio import whisper_transcriber
from storage import db_manager

log = get_logger("voice_input")
AUDIO_EVIDENCE_DIR.mkdir(parents=True, exist_ok=True)


def save_and_transcribe_voice_narrative(
    audio_bytes: bytes,
    filename: str = "voice_dictation.wav",
    model_size: str = WHISPER_DEFAULT_MODEL,
    case_id: str = "",
) -> Dict[str, Any]:
    """Persist original voice dictation audio and transcribe + translate with Faster-Whisper."""
    if not audio_bytes:
        raise ValueError("Empty audio buffer received.")

    sha = hashlib.sha256(audio_bytes).hexdigest()
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    safe_name = Path(filename).name
    out_path = AUDIO_EVIDENCE_DIR / f"voice_{stamp}_{sha[:8]}_{safe_name}"
    out_path.write_bytes(audio_bytes)

    src_id = f"VOICE-{sha[:12]}"
    rows = whisper_transcriber.transcribe_and_translate_audio(
        audio_file_path=str(out_path),
        source_id=src_id,
        source_name=out_path.name,
        camera_id="VOICE-DICTATION",
        model_size=model_size,
        device=WHISPER_DEVICE,
    )

    orig_parts = [str(r.get("Original Transcript", "")).strip() for r in rows if r.get("Original Transcript")]
    en_parts = [str(r.get("English Translation", "")).strip() for r in rows if r.get("English Translation")]
    lang = str(rows[0].get("Detected Language", "en")) if rows else "unknown"

    orig_text = " ".join(orig_parts).strip()
    en_text = " ".join(en_parts).strip() or orig_text

    db_manager.log_investigator_action(
        action="VOICE_NARRATIVE_TRANSCRIBED",
        entity_type="VoiceNarrative",
        entity_id=src_id,
        details=f"File: {out_path.name}, SHA-256: {sha[:16]}, Language: {lang}, Segments: {len(rows)}",
    )
    try:   # custody record: an investigator narration (HYPOTHETICAL input), stored unmodified with its hash
        from services.media.intake import record_intake

        record_intake(case_id, src_id, sha, "Voice narration (3D reconstruction)", origin_ref=out_path.name)
    except Exception:
        pass

    return {
        "source_id": src_id,
        "audio_path": str(out_path),
        "sha256": sha,
        "language": lang,
        "original_transcript": orig_text,
        "english_translation": en_text,
        "segments": rows,
    }
