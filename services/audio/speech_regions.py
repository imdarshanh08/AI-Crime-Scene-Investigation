"""Speech regions (voice activity) and the spoken language of each region (AUD-VAD, AUD-LID).

Uses only models already installed: the Silero VAD bundled with faster-whisper, and the local
Whisper model for language detection. Both are model output for review:
  - a region is where the VAD model heard speech-like sound, not proof that someone spoke there;
  - the language is Whisper's guess for that region with its probability; regions shorter than
    MIN_LID_SECONDS are left without a language, because a guess from so little audio is unreliable.
Nothing here identifies a speaker. Results are saved as a derived file tied to the audio's SHA-256.
"""
from __future__ import annotations

import hashlib
import json
import os
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional

SAMPLE_RATE = 16000
MIN_LID_SECONDS = 1.0
LIMITATION = ("Speech regions come from the Silero voice-activity model and languages from Whisper: both are model "
              "output to check by listening. A region is not proof that a person spoke, and no speaker is identified.")


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while chunk := f.read(1024 * 1024):
            h.update(chunk)
    return h.hexdigest()


def regions_path(source_id: str, folder: Optional[Path] = None) -> Path:
    from services.audio import whisper_transcriber as WT

    return Path(folder or WT.AUDIO_EVIDENCE_DIR) / f"{source_id}_speech_regions.json"


def find_speech_regions(audio_path: str | Path, threshold: float = 0.5, min_silence_ms: int = 500,
                        speech_pad_ms: int = 100, min_speech_ms: int = 250) -> Dict[str, Any]:
    """Speech regions of a recording, with the silent stretches between them."""
    from faster_whisper.audio import decode_audio
    from faster_whisper.vad import VadOptions, get_speech_timestamps

    audio = decode_audio(str(audio_path), sampling_rate=SAMPLE_RATE)
    options = VadOptions(threshold=threshold, min_silence_duration_ms=min_silence_ms, speech_pad_ms=speech_pad_ms,
                         min_speech_duration_ms=min_speech_ms)
    stamps = get_speech_timestamps(audio, options, sampling_rate=SAMPLE_RATE)
    duration = len(audio) / SAMPLE_RATE
    regions = [{"start_s": round(s["start"] / SAMPLE_RATE, 2), "end_s": round(s["end"] / SAMPLE_RATE, 2)}
               for s in stamps]
    for r in regions:
        r["duration_s"] = round(r["end_s"] - r["start_s"], 2)
    gaps, cursor = [], 0.0
    for r in regions:
        if r["start_s"] - cursor >= 0.5:
            gaps.append({"start_s": round(cursor, 2), "end_s": r["start_s"]})
        cursor = r["end_s"]
    if duration - cursor >= 0.5:
        gaps.append({"start_s": round(cursor, 2), "end_s": round(duration, 2)})
    noise = add_speech_quality(audio, regions, gaps)
    return {"duration_s": round(duration, 2), "speech_s": round(sum(r["duration_s"] for r in regions), 2),
            "regions": regions, "silences": gaps, "_audio": audio, "noise_floor_dbfs": noise,
            "settings": {"threshold": threshold, "min_silence_ms": min_silence_ms, "speech_pad_ms": speech_pad_ms,
                         "min_speech_ms": min_speech_ms}}


QUALITY_NOTE = ("SNR compares each speech region with the recording's own silences. Rule of thumb, not a "
                "measurement of accuracy: below about 10 dB, transcription errors become common; clipping distorts "
                "speech. Empty means no silence long enough to measure the noise, or digital silence.")


def _power(x) -> float:
    import numpy as np

    return float(np.mean(np.square(x.astype("float64")))) if len(x) else 0.0


def add_speech_quality(audio, regions: List[Dict[str, Any]], silences: List[Dict[str, Any]]) -> Optional[float]:
    """AUD-SQ: per region SNR (dB, against the recording's silences) and clipped share; returns the noise floor."""
    import math

    import numpy as np

    noise_parts = [audio[int(s["start_s"] * SAMPLE_RATE): int(s["end_s"] * SAMPLE_RATE)] for s in silences]
    noise = np.concatenate(noise_parts) if noise_parts else np.zeros(0, dtype="float32")
    p_noise = _power(noise) if len(noise) >= SAMPLE_RATE // 2 else 0.0
    for r in regions:
        seg = audio[int(r["start_s"] * SAMPLE_RATE): int(r["end_s"] * SAMPLE_RATE)]
        p_speech = _power(seg)
        r["snr_db"] = (round(10 * math.log10(max(p_speech - p_noise, 1e-12) / p_noise), 1)
                       if p_noise > 1e-10 and p_speech > 0 else None)
        r["clipped_pct"] = round(100.0 * float(np.mean(np.abs(seg) >= 0.999)), 2) if len(seg) else 0.0
    return round(10 * math.log10(p_noise), 1) if p_noise > 1e-10 else None


def add_region_languages(result: Dict[str, Any], model_size: str = "tiny", device: str = "cpu") -> Dict[str, Any]:
    """Whisper's language guess (code and probability) for each region of at least MIN_LID_SECONDS."""
    from services.audio import whisper_transcriber as WT

    model = WT.load_whisper_engine(model_size, device=device)
    audio = result["_audio"]
    for r in result["regions"]:
        if r["duration_s"] < MIN_LID_SECONDS:
            r.update(language=None, language_probability=None, language_note="too short to tell")
            continue
        clip = audio[int(r["start_s"] * SAMPLE_RATE): int(r["end_s"] * SAMPLE_RATE)]
        language, probability, _ = model.detect_language(clip)
        r.update(language=language, language_probability=round(float(probability), 3), language_note="")
    result["language_model"] = WT.model_in_use(model_size)
    return result


def analyse_recording(source_id: str, audio_path: str | Path, model_size: str = "tiny", device: str = "cpu",
                      folder: Optional[Path] = None) -> Dict[str, Any]:
    """Find speech regions and their languages, save them as a derived file and return them."""
    audio_path = Path(audio_path)
    result = add_region_languages(find_speech_regions(audio_path), model_size=model_size, device=device)
    result.pop("_audio", None)
    result.update(source_id=source_id, audio_file=audio_path.name, audio_sha256=_sha256(audio_path),
                  vad_model="Silero VAD (bundled with faster-whisper)",
                  created_at=datetime.now().isoformat(timespec="seconds"))
    out = regions_path(source_id, folder)
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_name(out.name + ".tmp")
    tmp.write_text(json.dumps(result, indent=1), encoding="utf-8")
    os.replace(tmp, out)
    return result


def read_speech_regions(source_id: str, folder: Optional[Path] = None) -> Optional[Dict[str, Any]]:
    path = regions_path(source_id, folder)
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None


CO_OCCURRENCE_NOTE = ("The speech and the detections come from the same file, so they share one clock. A detection "
                      "during speech is a co-occurrence to check, not evidence that the detected person spoke.")


def regions_with_detections(result: Dict[str, Any], detections: List[Dict[str, Any]],
                            margin_s: float = 0.5) -> List[Dict[str, Any]]:
    """AV-SYNC: what the camera detected during each speech region of the SAME recording's audio track.

    ``detections`` are that recording's observations as dicts with ``t`` (seconds), ``object`` and ``id``.
    Only the same file is combined, so no clock alignment between devices is assumed.
    """
    out = []
    for r in result.get("regions", []):
        lo, hi = r["start_s"] - margin_s, r["end_s"] + margin_s
        seen = [d for d in detections if d.get("t") is not None and lo <= float(d["t"]) <= hi]
        objects: Dict[str, int] = {}
        for d in seen:
            objects[str(d.get("object"))] = objects.get(str(d.get("object")), 0) + 1
        out.append({**r, "detections": len(seen), "objects": dict(sorted(objects.items())),
                    "observation_ids": [d.get("id") for d in seen]})
    return out


def languages_heard(result: Dict[str, Any]) -> List[Dict[str, Any]]:
    """Seconds of speech per detected language (regions without a language counted as 'not determined')."""
    totals: Dict[str, float] = {}
    for r in result.get("regions", []):
        key = r.get("language") or "not determined"
        totals[key] = totals.get(key, 0.0) + r["duration_s"]
    return [{"language": k, "seconds": round(v, 2)} for k, v in sorted(totals.items(), key=lambda kv: -kv[1])]
