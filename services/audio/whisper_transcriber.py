"""Audio Intelligence and Transcription Engine using Faster-Whisper.
Supports:
- Original-language speech-to-text with timestamping
- English translation
- Language detection with confidence
- Association with source CCTV recording or standalone audio files
- Optimized on CPU int8 to leave 4 GB VRAM exclusively for YOLOv8
"""

import hashlib
import json
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

from faster_whisper import WhisperModel

from core.config import ROOT  # noqa: E402
OUTPUT_DIR = ROOT / "outputs"
AUDIO_EVIDENCE_DIR = OUTPUT_DIR / "audio_evidence"
AUDIO_EVIDENCE_DIR.mkdir(parents=True, exist_ok=True)

_model_cache: Dict[str, WhisperModel] = {}


def resolve_whisper_model(model_size: str = "tiny") -> Tuple[str, Optional[str]]:
    """(model actually loaded, local download folder) for a requested size.

    A size installed under ``models/whisper_<size>`` is used as asked. Otherwise the installed
    tiny model is used and the caller must say so (see ``model_in_use``); nothing is downloaded
    while a local model exists. Previously every request silently ran the tiny model while the
    UI and the audit log named the requested one.
    """
    wanted = (model_size or "tiny").strip().lower()
    own = ROOT / "models" / f"whisper_{wanted}"
    if own.is_dir():
        return wanted, str(own)
    tiny = ROOT / "models" / "whisper_tiny"
    if tiny.is_dir():
        return "tiny", str(tiny)
    return wanted, None  # nothing installed locally: faster-whisper downloads the requested size


def model_in_use(model_size: str) -> str:
    """Plain description of the model a request will run, naming any substitution."""
    actual, _ = resolve_whisper_model(model_size)
    wanted = (model_size or "tiny").strip().lower()
    return actual if actual == wanted else f"{actual} (requested {wanted}; only {actual} is installed)"


def load_whisper_engine(model_size: str = "tiny", device: str = "cpu") -> WhisperModel:
    """Load Faster-Whisper model cached in memory (see ``resolve_whisper_model``)."""
    actual, dl_root = resolve_whisper_model(model_size)
    cache_key = f"{actual}_{device}"
    if cache_key in _model_cache:
        return _model_cache[cache_key]

    compute_type = "float16" if device == "cuda" else "int8"
    model = WhisperModel(actual, device=device, compute_type=compute_type, download_root=dl_root)
    _model_cache[cache_key] = model
    return model


def word_timings_path(source_id: str) -> Path:
    return AUDIO_EVIDENCE_DIR / f"{source_id}_word_timings.json"


def read_word_timings(source_id: str) -> Optional[Dict[str, Any]]:
    """Word timings saved by the latest transcription of ``source_id``, or None."""
    p = word_timings_path(source_id)
    if not p.is_file():
        return None
    try:
        return json.loads(p.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None


def read_vocabulary(source_id: str) -> List[str]:
    """Investigator vocabulary used by any transcription of the source: mono and per channel (AUD-CH)."""
    terms: List[str] = list((read_word_timings(source_id) or {}).get("vocabulary") or [])
    for p in sorted(AUDIO_EVIDENCE_DIR.glob(f"{source_id}_ch*_word_timings.json")):
        try:
            terms += list(json.loads(p.read_text(encoding="utf-8")).get("vocabulary") or [])
        except (OSError, ValueError):
            continue
    return clean_vocabulary(terms)


def clean_vocabulary(vocabulary: Optional[List[str]]) -> List[str]:
    """Distinct, trimmed terms in the order given."""
    seen, out = set(), []
    for term in vocabulary or []:
        t = " ".join(str(term).split())
        if t and t.lower() not in seen:
            seen.add(t.lower())
            out.append(t)
    return out


def format_seconds(seconds: float) -> str:
    if seconds is None:
        return "00:00.00"
    m = int(seconds // 60)
    s = seconds % 60
    return f"{m:02d}:{s:05.2f}"


def _best_overlap(start: float, end: float, segments: List[Any]) -> str:
    """Return the text of the segment that overlaps [start, end] the most.

    Transcription and translation are two separate Whisper passes, so their segment
    boundaries differ; pairing them by list index misaligned translations.
    """
    best_text, best_overlap = "", 0.0
    for seg in segments:
        overlap = min(end, float(seg.end)) - max(start, float(seg.start))
        if overlap > best_overlap:
            best_overlap, best_text = overlap, seg.text.strip()
    if not best_text and segments:
        mid = (start + end) / 2
        nearest = min(segments, key=lambda s: abs((float(s.start) + float(s.end)) / 2 - mid))
        best_text = nearest.text.strip()
    return best_text


def _gatekeeper_check(source_id: str) -> None:
    """Registered evidence must pass the Gatekeeper (lifecycle, quarantine, SHA-256) before transcription.

    An unregistered path (voice dictation, test audio) is not evidence and is not checked, as for video
    detection. For a CCTV source the registered video is what is checked, not the extracted WAV copy.
    """
    from storage import db_manager

    if not source_id or db_manager.get_source_by_id(source_id) is None:
        return
    from services.gatekeeper import authorize_operation

    decision = authorize_operation(source_id, "SPEECH_TRANSCRIPTION")
    if not decision.allowed:
        raise PermissionError(f"Gatekeeper blocked SPEECH_TRANSCRIPTION: {decision.reason}")


def transcribe_and_translate_audio(
    audio_file_path: str,
    source_id: str,
    source_name: str,
    camera_id: str = "AUDIO-01",
    model_size: str = "base",
    device: str = "cpu",
    progress_callback: Optional[Callable[[str], None]] = None,
    vocabulary: Optional[List[str]] = None,
    channel: Optional[int] = None,
) -> List[Dict[str, Any]]:
    """Generate timestamped original transcripts and English translations.

    ``vocabulary``: investigator terms (names, places, jargon) passed to Whisper as hotwords to
    bias recognition toward them; it can also make Whisper hear a listed term that was not said,
    so transcripts stay for review. Word-level timings are written next to the audio evidence
    (``word_timings_path``). A segment's "Confidence" is the mean word probability Whisper
    reports: uncalibrated, and not the language-detection probability (kept separately).
    """
    path = Path(audio_file_path)
    if not path.is_file():
        raise FileNotFoundError(f"Audio file not found: {audio_file_path}")
    _gatekeeper_check(source_id)
    # One channel of a multichannel recording (AUD-CH): its own segment IDs and word-timing file, so channels never
    # overwrite each other. Without a channel everything is exactly as before.
    key = source_id if channel is None else f"{source_id}_ch{int(channel)}"

    if progress_callback:
        progress_callback(f"Loading Whisper ({model_size}) engine on {device}...")

    whisper = load_whisper_engine(model_size, device)
    terms = clean_vocabulary(vocabulary)

    if progress_callback:
        progress_callback("Transcribing original speech segments...")

    orig_segments, info = whisper.transcribe(
        str(path),
        task="transcribe",
        beam_size=5,
        vad_filter=True,
        word_timestamps=True,
        hotwords=", ".join(terms) if terms else None,
    )
    orig_segments = list(orig_segments)

    detected_lang = getattr(info, "language", None) or "unknown"
    lang_prob = getattr(info, "language_probability", 0.0)

    # English speech needs no second (slow) translation pass.
    trans_segments: List[Any] = []
    if detected_lang != "en" and orig_segments:
        if progress_callback:
            progress_callback("Generating English translations...")
        trans_segments, _ = whisper.transcribe(
            str(path),
            task="translate",
            beam_size=5,
            vad_filter=True
        )
        trans_segments = list(trans_segments)

    observations: List[Dict[str, Any]] = []
    timed_segments: List[Dict[str, Any]] = []

    for idx, seg in enumerate(orig_segments):
        start_sec = float(seg.start)
        end_sec = float(seg.end)
        orig_text = seg.text.strip()

        # Match translation by time overlap
        if detected_lang == "en":
            eng_text = orig_text
        else:
            eng_text = _best_overlap(start_sec, end_sec, trans_segments)

        obs_id = hashlib.sha1(
            f"{key}_{idx}_{start_sec:.2f}".encode("utf-8")
        ).hexdigest()[:12]

        row = {
            "Observation ID": obs_id,
            "Modality": "Audio",
            "Source": source_name,
            "Source ID": source_id,
            "Camera ID": camera_id,
            "Timestamp": f"{format_seconds(start_sec)} - {format_seconds(end_sec)}",
            "Timestamp (seconds)": round(start_sec, 2),
            "Segment End (seconds)": round(end_sec, 2),
            "Object": "Speech",
            "Raw Track ID": "Not applicable",
            "Track ID": "Not applicable",
            "Confidence": _mean_word_probability(seg),
            "Bounding Box": "",
            "Observation": (f"[Channel {channel}] " if channel is not None else "")
                           + f"Speech detected [{detected_lang.upper()}]: \"{orig_text}\"",
            "Original Transcript": orig_text,
            "English Translation": eng_text,
            "Detected Language": detected_lang,
            "Language Probability": round(float(lang_prob), 3) if lang_prob else None,
            "Evidence Path": str(path),
            "Review Status": "Pending",
            "Review Notes": "",
            "Reviewed At": ""
        }
        observations.append(row)
        timed_segments.append({
            "observation_id": obs_id, "start": round(start_sec, 3), "end": round(end_sec, 3), "text": orig_text,
            "words": [{"word": w.word.strip(), "start": round(float(w.start), 3), "end": round(float(w.end), 3),
                       "probability": round(float(w.probability), 4)} for w in (getattr(seg, "words", None) or [])],
        })

    _write_word_timings(source_id, path, model_size, terms, detected_lang, timed_segments, key=key, channel=channel)

    if progress_callback:
        progress_callback(f"Transcribed {len(observations)} speech segments.")

    return observations


def _mean_word_probability(seg: Any) -> Optional[float]:
    words = getattr(seg, "words", None) or []
    if not words:
        return None
    return round(sum(float(w.probability) for w in words) / len(words), 3)


def _write_word_timings(source_id: str, audio: Path, model_size: str, terms: List[str], language: str,
                        segments: List[Dict[str, Any]], key: Optional[str] = None,
                        channel: Optional[int] = None) -> None:
    """Derived file: word timings of the latest transcription, tied to the audio by its SHA-256."""
    sha = hashlib.sha256()
    with open(audio, "rb") as f:
        while chunk := f.read(1024 * 1024):
            sha.update(chunk)
    AUDIO_EVIDENCE_DIR.mkdir(parents=True, exist_ok=True)
    record = {"source_id": source_id, "audio_file": audio.name, "audio_sha256": sha.hexdigest(),
              "model": model_in_use(model_size), "vocabulary": terms, "language": language,
              "note": "Derived from the audio by Faster-Whisper; word times and probabilities are model output.",
              "segments": segments, "channel": channel}
    target = word_timings_path(key or source_id)
    part = target.with_suffix(".json.tracepart")
    part.write_text(json.dumps(record, indent=1), encoding="utf-8")
    part.replace(target)

