"""Module 2: Advanced Acoustic Forensics & Sound Event Detection Engine.

Provides deep forensic audio analytics beyond speech transcription:
- PyAV 16 kHz stream demuxing
- Mel-Spectrogram & Spectral feature extraction via torchaudio / numpy
- Forensic impulse & transient detection (gunshot candidate, impact, shatter)
- Tonal & periodic sound event classification (alarms, footsteps, door movement)
- Spectrogram artifact visualization rendering
- SQLite persistence in acoustic_events with Human-in-the-Loop review trail
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import av
import cv2
import numpy as np
import torch
import torchaudio

from core.config import ACOUSTIC_DIR
from storage.db_manager import (
    get_acoustic_events,
    log_investigator_action,
    save_acoustic_events,
    update_acoustic_event_review,
)

logger = logging.getLogger(__name__)
ACOUSTIC_DIR.mkdir(parents=True, exist_ok=True)


def extract_audio_waveform(media_path: str, target_sr: int = 16000) -> Tuple[np.ndarray, int]:
    """Decode audio stream from video or audio container to 16 kHz mono float32 waveform."""
    path_obj = Path(media_path)
    if not path_obj.exists():
        raise FileNotFoundError(f"Media file not found: {media_path}")

    container = av.open(str(path_obj))
    if not container.streams.audio:
        container.close()
        return np.array([], dtype=np.float32), 0

    stream = container.streams.audio[0]
    resampler = av.AudioResampler(format="flt", layout="mono", rate=target_sr)

    chunks: List[np.ndarray] = []
    for frame in container.decode(stream):
        frame.pts = None
        for resampled in resampler.resample(frame):
            plane = resampled.to_ndarray()
            chunks.append(plane.flatten())

    container.close()
    if not chunks:
        return np.array([], dtype=np.float32), 0

    waveform = np.concatenate(chunks).astype(np.float32)
    return waveform, target_sr


def extract_audio_metadata(media_path: str) -> Dict[str, Any]:
    """Extract container audio stream metadata (sample rate, channels, codec, bit rate)."""
    path_obj = Path(media_path)
    meta: Dict[str, Any] = {
        "has_audio": False,
        "codec": "N/A",
        "native_sample_rate": 0,
        "channels": 0,
        "bit_rate": 0,
        "sample_format": "N/A",
    }
    if not path_obj.is_file():
        return meta
    try:
        container = av.open(str(path_obj))
        if container.streams.audio:
            s = container.streams.audio[0]
            meta = {
                "has_audio": True,
                "codec": s.codec_context.name or "unknown",
                "native_sample_rate": int(s.codec_context.sample_rate or 0),
                "channels": int(s.codec_context.channels or 0),
                "bit_rate": int(s.bit_rate or getattr(s.codec_context, "bit_rate", 0) or 0),
                "sample_format": str(getattr(s.codec_context.format, "name", "unknown")),
            }
        container.close()
    except Exception as exc:
        meta["error"] = str(exc)
    return meta


def render_waveform_image(waveform: np.ndarray, sr: int, output_path: Path) -> str:
    """Render time-domain amplitude waveform PNG with clipping threshold guides."""
    if len(waveform) < sr * 0.05:
        return ""
    w, h = 1000, 220
    canvas = np.full((h, w, 3), (15, 23, 42), dtype=np.uint8)
    mid = h // 2
    cv2.line(canvas, (0, mid), (w, mid), (51, 65, 85), 1)
    # Clipping guide lines at +/- 0.98
    clip_y_top = int(mid - 0.98 * (h * 0.42))
    clip_y_bot = int(mid + 0.98 * (h * 0.42))
    cv2.line(canvas, (0, clip_y_top), (w, clip_y_top), (127, 29, 29), 1)
    cv2.line(canvas, (0, clip_y_bot), (w, clip_y_bot), (127, 29, 29), 1)

    step = max(1, len(waveform) // w)
    for x in range(w):
        seg = waveform[x * step : (x + 1) * step]
        if seg.size == 0:
            continue
        hi = int(mid - float(np.max(seg)) * (h * 0.42))
        lo = int(mid - float(np.min(seg)) * (h * 0.42))
        color = (56, 189, 248) if (np.max(np.abs(seg)) < 0.98) else (68, 68, 239)
        cv2.line(canvas, (x, max(0, hi)), (x, min(h - 1, lo)), color, 1)

    cv2.putText(
        canvas,
        f"AUDIO WAVEFORM | SR: {sr}Hz | DURATION: {len(waveform)/sr:.2f}s",
        (12, 20),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.5,
        (226, 232, 240),
        1,
        cv2.LINE_AA,
    )
    cv2.imwrite(str(output_path), canvas)
    return str(output_path)


def render_spectrogram_image(waveform: np.ndarray, sr: int, output_path: Path) -> str:
    """Compute Mel-Spectrogram using torchaudio and render an annotated high-resolution PNG."""
    if len(waveform) < sr * 0.1:
        return ""

    tensor = torch.from_numpy(waveform).unsqueeze(0)
    transform = torchaudio.transforms.MelSpectrogram(
        sample_rate=sr,
        n_fft=1024,
        win_length=1024,
        hop_length=256,
        n_mels=80,
        f_min=20.0,
        f_max=sr // 2,
    )
    mel = transform(tensor).squeeze(0)  # Shape: (80, T)
    log_mel = 10.0 * torch.log10(torch.clamp(mel, min=1e-5)).numpy()

    # Normalize to 0-255 for cv2 colormap
    norm = ((log_mel - log_mel.min()) / (log_mel.max() - log_mel.min() + 1e-6) * 255.0).astype(np.uint8)
    # Flip vertically so low frequencies are at bottom
    norm = np.flipud(norm)

    # Resize to clear visual resolution
    spec_w = max(600, min(1800, norm.shape[1] * 2))
    spec_h = 320
    resized = cv2.resize(norm, (spec_w, spec_h), interpolation=cv2.INTER_LINEAR)
    heatmap = cv2.applyColorMap(resized, cv2.COLORMAP_INFERNO)

    # Overlay forensic grid lines and labels
    cv2.putText(
        heatmap,
        f"MEL-SPECTROGRAM FORENSICS | SR: {sr}Hz | DURATION: {len(waveform)/sr:.2f}s",
        (15, 25),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.55,
        (255, 255, 255),
        1,
        cv2.LINE_AA,
    )
    cv2.imwrite(str(output_path), heatmap)
    return str(output_path)


def detect_sound_events(
    waveform: np.ndarray,
    sr: int,
    source_id: str,
    investigation_id: str = "",
) -> List[Dict[str, Any]]:
    """Perform frame-wise acoustic signal processing to detect forensic sound events.

    Nothing is saved here. Events carry ``investigation_id`` as given (empty when the caller has
    no case); ``run_acoustic_forensic_audit`` saves them under the source's investigation.
    """
    events: List[Dict[str, Any]] = []
    if len(waveform) < sr * 0.2:
        return events

    duration = len(waveform) / sr
    frame_size = int(sr * 0.05)  # 50ms
    hop_size = int(sr * 0.025)   # 25ms
    num_frames = (len(waveform) - frame_size) // hop_size

    if num_frames <= 0:
        return events

    # Feature buffers
    rms = np.zeros(num_frames, dtype=np.float32)
    zcr = np.zeros(num_frames, dtype=np.float32)
    centroids = np.zeros(num_frames, dtype=np.float32)

    # Precompute FFT frequencies
    freqs = np.fft.rfftfreq(frame_size, d=1.0 / sr)

    for i in range(num_frames):
        start = i * hop_size
        frame = waveform[start : start + frame_size]
        # RMS Energy
        rms[i] = float(np.sqrt(np.mean(frame**2) + 1e-9))
        # Zero-Crossing Rate
        zcr[i] = float(np.mean(np.abs(np.diff(np.sign(frame + 1e-9)))) / 2.0)
        # Spectral Centroid
        mag = np.abs(np.fft.rfft(frame * np.hanning(frame_size)))
        sum_mag = np.sum(mag) + 1e-9
        centroids[i] = float(np.sum(freqs * mag) / sum_mag)

    mean_rms = float(np.mean(rms))
    std_rms = float(np.std(rms))
    noise_floor_db = float(20 * np.log10(max(mean_rms, 1e-5)))

    # Track baseline ambient event
    events.append({
        "event_id": f"AC-{source_id[:6]}-AMB",
        "investigation_id": investigation_id,
        "source_id": source_id,
        "start_sec": 0.0,
        "end_sec": round(duration, 2),
        "event_label": "AMBIENT_NOISE_FLOOR",
        "confidence": None,
        "confidence_status": "NOT_APPLICABLE",
        "is_impulse": 0,
        "spectral_summary": f"Mean RMS: {mean_rms:.4f}, Noise Floor: {noise_floor_db:.1f} dBFS, Centroid: {float(np.mean(centroids)):.0f} Hz",
        "review_status": "Pending",
        "reviewer_notes": "Baseline acoustic noise environment (requires investigator review)",
    })

    # Peak & transient detection
    threshold = mean_rms + 2.5 * std_rms
    event_counter = 1
    i = 0

    while i < num_frames:
        if rms[i] > threshold and rms[i] > 0.02:
            start_frame = i
            peak_val = rms[i]
            peak_idx = i

            while i < num_frames and rms[i] > (mean_rms + 1.0 * std_rms):
                if rms[i] > peak_val:
                    peak_val = rms[i]
                    peak_idx = i
                i += 1

            end_frame = i
            event_dur = (end_frame - start_frame) * 0.025
            start_sec = round(start_frame * 0.025, 2)
            end_sec = round(max(start_sec + 0.1, end_frame * 0.025), 2)

            avg_centroid = float(np.mean(centroids[start_frame:end_frame]))
            avg_zcr = float(np.mean(zcr[start_frame:end_frame]))
            rise_time_ms = (peak_idx - start_frame) * 25.0

            # Classification heuristics: fixed thresholds on measured rise time, peak-to-mean ratio,
            # spectral centroid and zero-crossing rate. The labels are candidates from these rules;
            # the rules were never validated, so no confidence is reported for them (the values
            # 0.65-0.82 that used to be attached per label were invented).
            label = "UNCLASSIFIED_ACOUSTIC_TRANSIENT"
            is_impulse = 0

            if rise_time_ms <= 25.0 and peak_val / (mean_rms + 1e-5) > 6.0 and event_dur < 0.4:
                # Impulse characteristic
                is_impulse = 1
                if avg_centroid > 2800:
                    label = "GLASS_BREAK_OR_SHATTER_CANDIDATE"
                elif avg_centroid < 1200:
                    label = "GUNSHOT_OR_HIGH_ENERGY_IMPULSE_CANDIDATE"
                else:
                    label = "IMPACT_OR_PERCUSSIVE_STRIKE"
            elif avg_centroid < 350 and event_dur > 0.3:
                label = "DOOR_OR_HEAVY_MECHANICAL_CLOSURE"
            elif avg_centroid > 2400 and avg_zcr > 0.25 and event_dur > 0.8:
                label = "ALARM_OR_SIREN_TONAL_EVENT"
            elif 100 < avg_centroid < 600 and event_dur < 0.3:
                label = "FOOTSTEP_THUD_CANDIDATE"

            events.append({
                "event_id": f"AC-{source_id[:6]}-{event_counter:03d}",
                "investigation_id": investigation_id,
                "source_id": source_id,
                "start_sec": start_sec,
                "end_sec": end_sec,
                "event_label": label,
                "confidence": None,
                "confidence_status": "NOT_MEASURED_RULE_BASED_LABEL",
                "is_impulse": is_impulse,
                "spectral_summary": (
                    f"Peak RMS: {peak_val:.3f}, Rise: {rise_time_ms:.1f}ms, "
                    f"Centroid: {avg_centroid:.0f}Hz, ZCR: {avg_zcr:.2f}"
                ),
                "review_status": "Pending",
                "reviewer_notes": "",
            })
            event_counter += 1
        else:
            i += 1

    return events


def run_acoustic_forensic_audit(
    media_path: str,
    source_id: str,
    investigation_id: str = "",
    check_gatekeeper: bool = False,
) -> Dict[str, Any]:
    """Execute complete acoustic forensic pipeline on media evidence.

    ``check_gatekeeper``: when True the registered source must pass the Gatekeeper (case scope, lifecycle,
    quarantine and SHA-256 of the registered file) for ACOUSTIC_FORENSIC_ANALYSIS before anything is decoded;
    a refusal raises PermissionError and nothing is analysed or saved. Callers that have already authorised
    the source themselves (Unified Forensics, the upload workflow, the demo lab) keep the default.
    """
    from storage import db_manager as _db

    src = _db.get_source_by_id(source_id)
    if src is None:
        raise ValueError(f"Unknown evidence source '{source_id}'.")
    src_case = str(src.get("investigation_id") or "").strip()
    if not src_case:
        raise ValueError(f"Source '{source_id}' has no investigation ownership.")
    if investigation_id:
        _db.assert_source_in_case(source_id, investigation_id)
    if check_gatekeeper:
        from services.gatekeeper import authorize_operation

        decision = authorize_operation(source_id, "ACOUSTIC_FORENSIC_ANALYSIS", case_id=investigation_id or src_case)
        if not decision.allowed:
            raise PermissionError(f"Gatekeeper blocked ACOUSTIC_FORENSIC_ANALYSIS: {decision.reason}")
    investigation_id = src_case
    audio_meta = extract_audio_metadata(media_path)
    waveform, sr = extract_audio_waveform(media_path, target_sr=16000)

    if len(waveform) == 0:
        return {
            "source_id": source_id,
            "has_audio": False,
            "metadata": audio_meta,
            "events_detected": 0,
            "spectrogram_path": "",
            "waveform_path": "",
            "message": "No decodeable audio stream present in evidence file.",
        }

    # Signal quality & discontinuity metrics
    clipped_samples = int(np.sum(np.abs(waveform) >= 0.98))
    clipping_ratio = round(clipped_samples / max(len(waveform), 1), 6)
    win = max(1, int(sr * 0.1))
    num_w = len(waveform) // win
    silence_windows = 0
    discontinuities = 0
    prev_rms = None
    for idx in range(num_w):
        seg = waveform[idx * win : (idx + 1) * win]
        r = float(np.sqrt(np.mean(seg**2) + 1e-12))
        if r < 0.003:
            silence_windows += 1
        if prev_rms is not None and abs(r - prev_rms) > 0.25 and (r < 0.002 or prev_rms < 0.002):
            discontinuities += 1
        prev_rms = r
    silence_ratio = round(silence_windows / max(num_w, 1), 3)

    # Render Spectrogram & Waveform Images
    spec_path = ACOUSTIC_DIR / f"{source_id}_spectrogram.png"
    render_spectrogram_image(waveform, sr, spec_path)
    wave_path = ACOUSTIC_DIR / f"{source_id}_waveform.png"
    render_waveform_image(waveform, sr, wave_path)

    # Detect sound events
    events = detect_sound_events(waveform, sr, source_id, investigation_id)

    # Save to SQLite
    save_acoustic_events(events)

    log_investigator_action(
        action="ACOUSTIC_FORENSIC_ANALYSIS",
        entity_type="AcousticForensics",
        entity_id=source_id,
        details=f"Analyzed {len(waveform)/sr:.2f}s audio: {len(events)} events, clipping={clipping_ratio:.4f}, silence={silence_ratio:.2f}",
    )

    return {
        "source_id": source_id,
        "has_audio": True,
        "metadata": audio_meta,
        "duration_sec": round(len(waveform) / sr, 2),
        "clipped_samples": clipped_samples,
        "clipping_ratio": clipping_ratio,
        "silence_ratio": silence_ratio,
        "discontinuities": discontinuities,
        "events_detected": len(events),
        "spectrogram_path": str(spec_path),
        "waveform_path": str(wave_path),
        "events": events,
    }

