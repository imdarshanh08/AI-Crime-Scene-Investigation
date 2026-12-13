"""Audio integrity examination with suspicious-interval localisation (Digital Forensics 2.0, audio).

``examine_audio(source_id, case_id)`` runs a read-only examination of one registered recording:

  1. Gatekeeper ``authorize_operation`` (case scope, lifecycle, file validity, SHA-256) before anything else.
  2. Container / codec / metadata summary (PyAV) and declared-vs-decoded duration.
  3. Waveform discontinuities: sample-level jumps and DC steps beyond robust local thresholds.
  4. Abrupt noise-floor changes between steady non-speech stretches (Silero VAD speech regions excluded).
  5. Spectral discontinuities: level-normalised spectral-shape change points and band-limit (cut-off) changes.
  6. Digital silence: exact-zero runs inside an otherwise noisy recording.
  7. Duplicated segments: windowed normalised correlation of short spectral fingerprints, confirmed on the
     waveform (sample-identical copies are reported as such).
  8. Not available, stated explicitly: ENF analysis; replay / synthetic-speech / voice-conversion screening
     (no approved model); audio-video content sync unless a reference recording is supplied.

Every check reports its method, measured values, thresholds and limitations. Findings are indicators for an
examiner, never proof of editing. The overall assessment reuses the canonical keys of ``findings.py``
(NO_ANOMALY, POTENTIAL_TAMPERING, HIGH_CONCERN, INCONCLUSIVE). Consistent compression or transmission effects
(low bit rate, telephone band limitation, steady codec noise) are reported as context, not as manipulation.

The original is only read. The report is a derived JSON file under ``<outputs>/audio_examinations/``; an audit
entry and an ``AUDIO_EXAMINED`` custody event are written. A matching hash establishes post-acquisition integrity
(the file equals what was registered), not that the recording was authentic before registration.
"""
from __future__ import annotations

import hashlib
import json
import math
import os
import re
import time
import warnings
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from services.forensics.findings import (
    ASSESS_INCONCLUSIVE,
    ASSESSMENT_LABELS,
    COMPLETED,
    FAILED,
    HIGH_CONCERN,
    INCONCLUSIVE,
    INFO,
    MODERATE,
    NO_ANOMALY,
    POTENTIAL_TAMPERING,
    STRONG,
    WEAK,
)

ENGINE = "TRACE-AI audio integrity examination"
ENGINE_VERSION = "1.0.0"
OPERATION = "AUDIO_EXAMINATION"
CUSTODY_ACTION = "AUDIO_EXAMINED"
ACTOR = "AudioExaminationEngine"
NOT_EXAMINED = "NOT_EXAMINED"
NOT_IMPLEMENTED = "NOT_IMPLEMENTED"

HASH_NOTE = ("Hashing establishes post-acquisition integrity (the file is unchanged since it was registered), "
             "not original authenticity.")

# ---- limits ---------------------------------------------------------------------------------------------
MAX_ANALYSIS_S = 30 * 60          # only the first 30 min are examined
MAX_ANALYSIS_RATE = 48000         # higher native rates are resampled to 48 kHz for analysis
MIN_DURATION_S = 2.0              # shorter recordings -> INCONCLUSIVE
SILENT_DBFS = -70.0               # a 16 ms frame quieter than this counts as silent
MIN_ACTIVE_SHARE = 0.2            # fewer audible frames than this -> INCONCLUSIVE

# ---- spectral frames ------------------------------------------------------------------------------------
FRAME_S, HOP_S = 0.032, 0.016
N_BANDS = 64
CHANGE_WIN_S = 0.75               # each side of a change point
NF_STEP_DB, NF_Z, STEADY_MAD_DB, ABRUPT_SHARE = 6.0, 6.0, 3.0, 0.6
SHAPE_DIFF_DB, SHAPE_Z = 3.0, 8.0
BAND_DROP_DB = 20.0               # a filter edge falls at least this far to a flat floor
BAND_WIN_S = 0.8                  # band-limit change points need longer steady stretches
LEVEL_COUPLED_DB = 3.0            # a bandwidth change moving with the level by this much is weak
BAND_MIN_STEP_HZ, BAND_REL_STEP = 1000.0, 0.25

# ---- waveform -------------------------------------------------------------------------------------------
JUMP_Z, JUMP_MIN_ABS, JUMP_BLOCK_S, JUMP_CONTEXT = 8.0, 0.02, 0.02, 5
DC_Z, DC_MIN, DC_PERSIST_S = 10.0, 0.02, 0.1
PERVASIVE_PER_S = 1.0             # more discontinuities than this per second -> impulsive material, not informative
ZERO_ABS, ZERO_MIN_S, ZERO_MODERATE_S, ZERO_STRONG_S, ZERO_CONTEXT_DBFS = 1e-7, 0.02, 0.08, 0.3, -70.0

# ---- duplicates -----------------------------------------------------------------------------------------
DUP_RATE, DUP_WIN, DUP_HOP, DUP_BANDS = 16000, 1024, 256, 12
DUP_SEG_S = 1.0
DUP_CANDIDATE = 0.6               # fingerprint cosine needed to examine a pair on the waveform
DUP_WEAK_FP = 0.8                 # fingerprint-only similarity reported as weak
DUP_WAVE_MODERATE = 0.9           # waveform NCC (second difference) for a moderate finding
DUP_MAX_S = 600.0                 # duplicate search covers the first 10 min
DUP_BLOCK_ROWS = 512

CORROBORATION_S = 0.3             # boundaries from different checks this close are treated as the same place
MAX_ANCHOR_SPAN_S = 0.6           # a boundary located only to a wider span (inside speech) cannot corroborate

LOSSLESS_PREFIXES = ("pcm_", "flac", "alac", "wavpack", "tta", "ape", "mlp", "truehd")
TELEPHONY_CODECS = {"pcm_mulaw", "pcm_alaw", "gsm", "gsm_ms", "amr_nb", "amr_wb", "amrnb", "amrwb", "g722",
                    "g723_1", "g729", "adpcm_g726", "adpcm_g722", "opus", "libopus", "speex", "ilbc"}
ADAPTIVE_BANDWIDTH_CODECS = {"opus", "libopus", "amr_wb", "amrwb", "aac", "speex", "vorbis"}
EDITING_SOFTWARE = ("audacity", "audition", "sound forge", "soundforge", "wavelab", "reaper", "ocenaudio",
                    "goldwave", "logic pro", "garageband", "pro tools", "protools", "cubase", "izotope", "rx ")
ESTIMATED_DURATION_FORMATS = ("mp3", "aac", "adts", "ogg", "amr")

FAMILY_TITLES = {
    "metadata": "Container, codec and metadata",
    "discontinuity": "Waveform discontinuities",
    "noise_floor": "Noise-floor changes",
    "spectral": "Spectral discontinuities",
    "voice_consistency": "Speech-active voice & acoustic consistency",
    "digital_silence": "Digital silence (exact-zero runs)",
    "duplicate": "Duplicated segments",
    "enf": "Electrical network frequency (ENF)",
    "spoofing": "Replay / synthetic speech / voice conversion",
    "av_sync": "Audio-video synchronisation",
}
STRENGTH_ORDER = {INFO: 0, WEAK: 1, MODERATE: 2, STRONG: 3}

ASSESSMENT_MEANING_AUDIO = {
    NO_ANOMALY: "No check found a significant integrity anomaly. This does not prove the recording is authentic or "
                "unedited; observations below the significance rules are still listed for review.",
    POTENTIAL_TAMPERING: "At least one technical indicator is consistent with editing. It is not proof of "
                         "manipulation; the listed intervals need listening and examiner review.",
    HIGH_CONCERN: "Independent indicators coincide (or several strong indicators exist). Detailed examination by "
                  "an audio examiner is required. This is still not proof of manipulation.",
    ASSESS_INCONCLUSIVE: "The recording could not be examined reliably (no or undecodable audio, too short, or too "
                         "little signal), so no assessment is made.",
}
ASSESSMENT_RULES = (
    "INCONCLUSIVE: no decodable audio, shorter than 2 s, or fewer than 20 % audible frames. "
    "HIGH_CONCERN: a boundary where two independent checks both report moderate-or-strong indicators within "
    "0.3 s, or strong indicators from two different checks, or a strong indicator plus a corroborated boundary. "
    "POTENTIAL_TAMPERING: any strong indicator, moderate indicators from two different checks, or a moderate "
    "indicator corroborated by another check at the same time. Otherwise NO_ANOMALY. Info findings (codec, bit rate, "
    "consistent band limitation, leading/trailing silence) never raise the assessment.")
GENERAL_LIMITATIONS = [
    HASH_NOTE,
    "An indicator is not proof of editing, and the absence of indicators is not proof of authenticity.",
    "Thresholds were set on synthetic recordings (tests/test_df_audio_examination.py) and a false-alarm pass on "
    "280 ESC-50 environmental clips (1 Dec 2026: 260 examinable, 5 flagged POTENTIAL_TAMPERING, 0 HIGH_CONCERN; 3 of "
    "the 5 are exact-zero runs). No labelled real-world tampering set has been measured, so the detection rate is "
    "unknown.",
    "Multichannel audio is examined as a mono downmix; per-channel layout is in the Audio page channel analysis.",
    "Skilled edits (cross-fades at matched noise floors, re-recording, full re-encoding) can leave none of the "
    "measured traces.",
]


def _now_iso() -> str:
    return datetime.now().astimezone().isoformat(timespec="seconds")


def _outputs_dir() -> Path:
    from core import config

    return Path(config.OUTPUT_DIR) / "audio_examinations"


def _safe(name: str) -> str:
    return re.sub(r"[^A-Za-z0-9_.-]", "_", str(name))[:80] or "source"


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def _db(power: np.ndarray) -> np.ndarray:
    return 10.0 * np.log10(np.maximum(power, 1e-20))


def _r(x: Optional[float], n: int = 3) -> Optional[float]:
    return None if x is None or not np.isfinite(x) else round(float(x), n)


def _finding(family: str, kind: str, strength: str, explanation: str, t_start: Optional[float] = None,
             t_end: Optional[float] = None, metric_name: str = "", metric_value: Optional[float] = None,
             threshold: Optional[float] = None, **extra) -> Dict[str, Any]:
    f = {"family": family, "kind": kind, "strength": strength, "explanation": explanation,
         "t_start": _r(t_start), "t_end": _r(t_end if t_end is not None else t_start),
         "metric_name": metric_name, "metric_value": _r(metric_value, 4), "threshold": _r(threshold, 4)}
    f.update(extra)
    return f


def _check(key: str, status: str, method: str, measurements: Optional[Dict[str, Any]] = None,
           findings: Optional[List[Dict[str, Any]]] = None, limitations: Optional[List[str]] = None,
           summary: str = "", thresholds: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    return {"key": key, "title": FAMILY_TITLES.get(key, key), "status": status, "summary": summary,
            "method": method, "thresholds": thresholds or {}, "measurements": measurements or {},
            "findings": findings or [], "limitations": limitations or []}


# =========================================================================================================
# Decoding and metadata (read-only)
# =========================================================================================================
def probe_container(path: str | Path) -> Dict[str, Any]:
    """Container / codec / metadata summary from PyAV, without decoding."""
    import av

    out: Dict[str, Any] = {"ok": False}
    try:
        container = av.open(str(path))
    except Exception as exc:
        out["error"] = f"cannot open container: {exc}"
        return out
    try:
        out.update(ok=True, format=str(container.format.name or ""),
                   format_long=str(getattr(container.format, "long_name", "") or ""),
                   container_duration_s=_r(container.duration / 1_000_000.0) if container.duration else None,
                   container_bit_rate=int(container.bit_rate or 0),
                   container_tags={str(k): str(v)[:200] for k, v in (container.metadata or {}).items()},
                   audio_streams=len(container.streams.audio), video_streams=len(container.streams.video))
        if container.streams.audio:
            s = container.streams.audio[0]
            cc = s.codec_context
            stream_dur = float(s.duration * s.time_base) if s.duration and s.time_base else None
            out.update(codec=str(cc.name or ""), codec_long=str(getattr(cc.codec, "long_name", "") or ""),
                       sample_rate=int(cc.sample_rate or 0), channels=int(cc.channels or 0),
                       layout=str(getattr(cc.layout, "name", "") or ""),
                       sample_format=str(getattr(cc.format, "name", "") or ""),
                       stream_bit_rate=int(s.bit_rate or getattr(cc, "bit_rate", 0) or 0),
                       stream_duration_s=_r(stream_dur), declared_frames=int(s.frames or 0),
                       stream_tags={str(k): str(v)[:200] for k, v in (s.metadata or {}).items()})
    except Exception as exc:
        out["error"] = f"metadata read failed: {exc}"
    finally:
        container.close()
    return out


def decode_mono(path: str | Path, rate: int, max_s: float = MAX_ANALYSIS_S) -> Tuple[Optional[np.ndarray], Dict[str, Any]]:
    """Decode the first audio stream to mono float32 at ``rate``. Returns (samples or None, info)."""
    import av

    info: Dict[str, Any] = {"decode_errors": [], "truncated": False}
    try:
        container = av.open(str(path))
    except Exception as exc:
        info["error"] = f"cannot open: {exc}"
        return None, info
    chunks: List[np.ndarray] = []
    total = 0
    try:
        if not container.streams.audio:
            info["error"] = "no audio stream"
            return None, info
        stream = container.streams.audio[0]
        resampler = av.AudioResampler(format="flt", layout="mono", rate=rate)
        packets = container.demux(stream)
        while True:
            try:
                packet = next(packets)
            except StopIteration:
                break
            except Exception as exc:          # demux error: stop, keep what was decoded
                info["decode_errors"].append({"t_s": round(total / rate, 3), "error": str(exc)[:160]})
                break
            try:
                frames = packet.decode()
            except Exception as exc:          # corrupt packet: note it and continue
                info["decode_errors"].append({"t_s": round(total / rate, 3), "error": str(exc)[:160]})
                continue
            for frame in frames:
                frame.pts = None
                for res in resampler.resample(frame):
                    arr = res.to_ndarray().reshape(-1)
                    chunks.append(arr)
                    total += len(arr)
            if total >= max_s * rate:
                info["truncated"] = True
                break
        try:
            for res in resampler.resample(None):
                chunks.append(res.to_ndarray().reshape(-1))
        except Exception:
            pass
    except Exception as exc:
        info["error"] = f"decode failed: {exc}"
    finally:
        container.close()
    if not chunks:
        info.setdefault("error", "audio stream decoded to no samples")
        return None, info
    x = np.concatenate(chunks).astype(np.float32)
    if len(x) > int(max_s * rate):
        x = x[: int(max_s * rate)]
    return x, info


def check_metadata(meta: Dict[str, Any], decoded_s: float, decode_info: Dict[str, Any]) -> Dict[str, Any]:
    findings: List[Dict[str, Any]] = []
    codec = str(meta.get("codec") or "").lower()
    fmt = str(meta.get("format") or "").lower()
    lossless = codec.startswith(LOSSLESS_PREFIXES)
    declared = meta.get("stream_duration_s") or meta.get("container_duration_s")
    bit_rate = int(meta.get("stream_bit_rate") or meta.get("container_bit_rate") or 0)
    measurements = {k: meta.get(k) for k in ("format", "format_long", "codec", "codec_long", "sample_rate",
                                             "channels", "layout", "sample_format", "stream_bit_rate",
                                             "container_bit_rate", "stream_duration_s", "container_duration_s",
                                             "declared_frames", "audio_streams", "video_streams",
                                             "container_tags", "stream_tags")}
    measurements.update(decoded_duration_s=round(decoded_s, 3), lossless=lossless,
                        decode_errors=decode_info.get("decode_errors", []),
                        truncated_at_s=MAX_ANALYSIS_S if decode_info.get("truncated") else None)
    tol = max(0.5, 0.02 * decoded_s)
    if declared and not decode_info.get("truncated"):
        diff = float(declared) - decoded_s
        measurements["duration_difference_s"] = round(diff, 3)
        if abs(diff) > tol:
            estimated = any(f in fmt for f in ESTIMATED_DURATION_FORMATS) or not lossless
            findings.append(_finding(
                "metadata", "DURATION_MISMATCH", WEAK if estimated else MODERATE,
                f"Declared duration {float(declared):.2f} s differs from decoded audio {decoded_s:.2f} s "
                f"({diff:+.2f} s). " + ("For this format the declared duration is often an estimate (bit-rate based), "
                                        "so this is weak." if estimated else
                                        "For uncompressed/lossless audio the header normally matches the samples; "
                                        "a truncated, extended or re-wrapped file produces this."),
                metric_name="duration_difference_s", metric_value=diff, threshold=tol))
    for err in decode_info.get("decode_errors", [])[:10]:
        findings.append(_finding("metadata", "DECODE_ERROR", WEAK,
                                 f"Decoder error near {err['t_s']:.2f} s ({err['error']}). Corruption or a damaged "
                                 "transfer can cause this; it is not by itself an editing indicator.",
                                 t_start=err["t_s"]))
    tags = " ".join(list((meta.get("container_tags") or {}).values()) + list((meta.get("stream_tags") or {}).values()))
    hits = [s.strip() for s in EDITING_SOFTWARE if s in tags.lower()]
    if hits:
        findings.append(_finding("metadata", "EDITING_SOFTWARE_TAG", INFO,
                                 f"Metadata names audio software ({', '.join(hits)}). The file was written or re-saved "
                                 "by that software; re-saving is not editing, but this is not a first-generation file."))
    if not lossless and codec:
        kbps = f" at about {bit_rate / 1000:.0f} kbit/s" if bit_rate else ""
        findings.append(_finding("metadata", "LOSSY_CODEC", INFO,
                                 f"Lossy codec '{codec}'{kbps}. Consistent codec noise, band limitation and low bit "
                                 "rate are compression effects, not manipulation indicators."))
    if codec in TELEPHONY_CODECS or int(meta.get("sample_rate") or 0) <= 8000:
        findings.append(_finding("metadata", "TELEPHONY_FORMAT", INFO,
                                 "Telephone/VoIP-type audio (codec or 8 kHz rate): narrow bandwidth and codec silence "
                                 "handling are expected transmission effects."))
    if int(meta.get("audio_streams") or 0) > 1:
        findings.append(_finding("metadata", "MULTIPLE_AUDIO_STREAMS", INFO,
                                 f"{meta['audio_streams']} audio streams; only the first was examined."))
    summary = (f"{meta.get('format', '?')} / {codec or '?'}, {meta.get('sample_rate', '?')} Hz, "
               f"{meta.get('channels', '?')} ch, decoded {decoded_s:.2f} s"
               + (f", declared {float(declared):.2f} s" if declared else ", no declared duration"))
    return _check("metadata", COMPLETED,
                  "PyAV container and stream fields; declared duration (stream, else container) compared with the "
                  "number of decoded samples.",
                  measurements, findings,
                  ["Container tags and creation times are self-reported by the writing software and can be edited.",
                   "Duration in compressed formats without an index is an estimate; mismatches there are weak."],
                  summary, {"duration_tolerance_s": round(tol, 3)})


# =========================================================================================================
# Speech regions (Silero VAD, via services.audio.speech_regions)
# =========================================================================================================
def speech_regions_for(path: str | Path) -> Tuple[List[Tuple[float, float]], Dict[str, Any]]:
    try:
        from services.audio import speech_regions as SR

        res = SR.find_speech_regions(path)
        res.pop("_audio", None)
        regions = [(float(r["start_s"]), float(r["end_s"])) for r in res.get("regions", [])]
        return regions, {"available": True, "model": "Silero VAD (bundled with faster-whisper)",
                         "speech_s": res.get("speech_s"), "regions": len(regions), "settings": res.get("settings")}
    except Exception as exc:
        return [], {"available": False, "error": f"{type(exc).__name__}: {exc}"[:200]}


# =========================================================================================================
# Frame features
# =========================================================================================================
def frame_features(x: np.ndarray, sr: int) -> Dict[str, Any]:
    """Per-frame band levels (dB re full-scale white noise), frame RMS (dBFS) and frame centre times."""
    from numpy.lib.stride_tricks import sliding_window_view

    n_fft = 1 << int(math.ceil(math.log2(max(16, FRAME_S * sr))))
    hop = max(1, int(round(HOP_S * sr)))
    if len(x) < n_fft + hop:
        return {"n": 0}
    window = np.hanning(n_fft).astype(np.float32)
    wnorm = float(np.sum(window ** 2))
    frames_all = sliding_window_view(x, n_fft)[::hop]
    n = frames_all.shape[0]
    n_bins = n_fft // 2 + 1
    edges = np.linspace(0, n_bins, N_BANDS + 1).astype(int)
    counts = np.diff(edges).astype(np.float64)
    band_db = np.empty((n, N_BANDS), dtype=np.float32)
    rms_db = np.empty(n, dtype=np.float32)
    for a in range(0, n, 4096):
        fr = np.asarray(frames_all[a:a + 4096], dtype=np.float32)
        rms_db[a:a + len(fr)] = _db(np.mean(fr.astype(np.float64) ** 2, axis=1))
        p = np.abs(np.fft.rfft(fr * window, axis=1)) ** 2
        bands = np.add.reduceat(p, edges[:-1], axis=1) / counts / wnorm
        band_db[a:a + len(fr)] = _db(bands)
    times = (np.arange(n) * hop + n_fft / 2.0) / sr
    band_hz = np.linspace(0, sr / 2.0, N_BANDS + 1)
    return {"n": n, "hop": hop, "n_fft": n_fft, "band_db": band_db, "rms_db": rms_db, "times": times,
            "band_edges_hz": band_hz, "hop_s": hop / sr}


def _cutoff_per_frame(band_db: np.ndarray, band_edges_hz: np.ndarray) -> np.ndarray:
    """Upper band limit per frame: the highest filter edge, else the Nyquist frequency.

    A band limit (anti-alias filter, codec low-pass, telephone channel) is a plateau that falls by at least
    BAND_DROP_DB to a flat floor that stays low up to Nyquist. Band k is an edge when the two bands below it are
    within 10 dB of it, every band from k+2 upwards is at least BAND_DROP_DB lower, and that floor spans at most
    20 dB. A single loud partial (bell, whistle) is a peak, not a plateau, and natural roll-off has no flat floor.
    """
    s = np.maximum(band_db, -120.0)
    n = s.shape[1]
    rev = s[:, ::-1]
    suf_max = np.maximum.accumulate(rev, axis=1)[:, ::-1]           # suf_max[:, j] = max(s[:, j:])
    suf_min = np.minimum.accumulate(rev, axis=1)[:, ::-1]
    edge = np.zeros_like(s, dtype=bool)
    for k in range(2, n - 3):
        floor_max, floor_min = suf_max[:, k + 2], suf_min[:, k + 2]
        plateau = np.min(s[:, k - 2:k + 1], axis=1)
        edge[:, k] = ((s[:, k] - floor_max >= BAND_DROP_DB) & (plateau >= s[:, k] - 10.0)
                      & (floor_max - floor_min <= 20.0))
    has = edge.any(axis=1)
    idx = n - 1 - np.argmax(edge[:, ::-1], axis=1)
    return np.where(has, band_edges_hz[np.minimum(idx + 1, n)], band_edges_hz[-1])


# =========================================================================================================
# Change-point helper (rolling medians on non-speech frames)
# =========================================================================================================
def _rolling_median(y: np.ndarray, w: int) -> Tuple[np.ndarray, np.ndarray]:
    from numpy.lib.stride_tricks import sliding_window_view

    sw = sliding_window_view(y, w)
    med = np.median(sw, axis=1)
    mad = np.median(np.abs(sw - med[:, None]), axis=1)
    return med, mad


def _refine_split(y: np.ndarray, lo: int, hi: int) -> int:
    """Index k in (lo, hi) minimising the L1 cost of a two-level model (robust least-squares change point)."""
    best_k, best_cost = lo + 1, float("inf")
    for k in range(lo + 1, hi):
        left, right = y[lo:k], y[k:hi]
        if len(left) < 2 or len(right) < 2:
            continue
        cost = float(np.sum(np.abs(left - np.median(left))) + np.sum(np.abs(right - np.median(right))))
        if cost < best_cost:
            best_k, best_cost = k, cost
    return best_k


def _scalar_change_points(y: np.ndarray, w: int, min_step, z_min: float, steady_mad: float,
                          abrupt_share: float) -> List[Dict[str, Any]]:
    """Abrupt steps between two steady stretches of ``y`` (window ``w`` each side)."""
    n = len(y)
    if n < 2 * w + 1:
        return []
    med, mad = _rolling_median(y, w)
    t_idx = np.arange(w, n - w + 1)
    left, right = med[t_idx - w], med[t_idx]
    step = right - left
    spread = 1.4826 * float(np.median(np.abs(step - np.median(step))))
    z = np.abs(step - np.median(step)) / max(spread, 1e-6)
    min_req = np.array([min_step(lv, rv) for lv, rv in zip(left, right)]) if callable(min_step) else min_step
    cand = (np.abs(step) >= min_req) & (z >= z_min) & (mad[t_idx - w] <= steady_mad) & (mad[t_idx] <= steady_mad)
    order = np.argsort(-np.abs(step))
    taken: List[int] = []
    out = []
    for j in order:
        if not cand[j]:
            continue
        t = int(t_idx[j])
        if any(abs(t - u) < 2 * w for u in taken):
            continue
        k = _refine_split(y, max(0, t - w), min(n, t + w))
        s3 = float(np.median(y[k:k + 3]) - np.median(y[max(0, k - 3):k])) if k >= 1 else 0.0
        if abs(s3) < abrupt_share * abs(step[j]):
            continue
        taken.append(t)
        out.append({"index": k, "step": float(step[j]), "left": float(left[j]), "right": float(right[j]),
                    "z": float(z[j]), "left_mad": float(mad[t - w]), "right_mad": float(mad[min(t, len(mad) - 1)]),
                    "short_step": s3})
    return sorted(out, key=lambda c: c["index"])


def _boundary_time(times: np.ndarray, k: int, hop_s: float) -> Tuple[float, float, bool]:
    """Time span of a boundary between compacted frames k-1 and k (wider if speech frames were removed between)."""
    t_prev, t_next = float(times[max(0, k - 1)]), float(times[k])
    if t_next - t_prev > 2.5 * hop_s:
        return t_prev, t_next, True
    mid = (t_prev + t_next) / 2.0
    return mid, mid, False


# =========================================================================================================
# Checks
# =========================================================================================================
def _valley_floor_change_points(
    feat: Dict[str, Any],
    nf_db: np.ndarray,
    win_s: float = 0.55,
    min_step_nf: float = 10.0,
    min_step_hf: float = 12.0,
    max_side_iqr: float = 7.0,
    min_snr: float = 3.8,
) -> List[Dict[str, Any]]:
    """Detect lower-envelope (q15) floor steps across audible frames, tolerating speech syllables and impulsive spikes."""
    from numpy.lib.stride_tricks import sliding_window_view

    valid = feat["rms_db"] > SILENT_DBFS
    if int(valid.sum()) < 72:
        return []
    times = feat["times"][valid]
    centres = (feat["band_edges_hz"][:-1] + feat["band_edges_hz"][1:]) / 2.0
    sel_hi = (centres >= 1500.0) & (centres <= min(7500.0, float(feat["band_edges_hz"][-1])))
    nf_v = np.clip(nf_db[valid], -95.0, 0.0)
    hf_v = (
        np.clip(np.median(feat["band_db"][valid][:, sel_hi], axis=1), -95.0, 0.0)
        if sel_hi.sum() >= 4
        else nf_v
    )
    w = max(12, int(round(win_s / feat["hop_s"])))
    if len(nf_v) < 2 * w + 2:
        return []

    sw_nf = sliding_window_view(nf_v, w)
    q15_nf = np.percentile(sw_nf, 15, axis=1)
    iqr_nf = np.percentile(sw_nf, 35, axis=1) - np.percentile(sw_nf, 10, axis=1)

    sw_hf = sliding_window_view(hf_v, w)
    q15_hf = np.percentile(sw_hf, 15, axis=1)
    iqr_hf = np.percentile(sw_hf, 35, axis=1) - np.percentile(sw_hf, 10, axis=1)

    idx = np.arange(w, len(q15_nf) - w)
    if len(idx) == 0:
        return []
    st_nf = q15_nf[idx] - q15_nf[idx - w]
    st_hf = q15_hf[idx] - q15_hf[idx - w]
    side_iqr_nf = np.maximum(iqr_nf[idx], iqr_nf[idx - w])
    side_iqr_hf = np.maximum(iqr_hf[idx], iqr_hf[idx - w])
    snr_nf = np.abs(st_nf) / np.maximum(side_iqr_nf, 2.5)
    snr_hf = np.abs(st_hf) / np.maximum(side_iqr_hf, 2.5)

    ok_nf = (np.abs(st_nf) >= min_step_nf) & (side_iqr_nf <= max_side_iqr) & (snr_nf >= min_snr)
    ok_hf = (np.abs(st_hf) >= min_step_hf) & (side_iqr_hf <= max_side_iqr) & (snr_hf >= min_snr)
    cand = ok_nf | ok_hf
    score = np.where(ok_hf & (~ok_nf | (snr_hf >= snr_nf)), np.abs(st_hf), np.abs(st_nf))

    taken: List[int] = []
    out: List[Dict[str, Any]] = []
    for j in np.argsort(-score):
        if not cand[j]:
            continue
        k0 = int(idx[j])
        if any(abs(k0 - u) < int(round(0.9 / feat["hop_s"])) for u in taken):
            continue
        use_hf = bool(ok_hf[j] and (not ok_nf[j] or snr_hf[j] >= snr_nf[j]))
        series = hf_v if use_hf else nf_v
        raw_step = float(st_hf[j] if use_hf else st_nf[j])
        iqr_used = float(side_iqr_hf[j] if use_hf else side_iqr_nf[j])
        snr_used = float(snr_hf[j] if use_hf else snr_nf[j])
        k_ref = _refine_split(series, max(0, k0 - w // 2), min(len(series), k0 + w // 2))
        s4 = float(
            np.percentile(series[k_ref: min(len(series), k_ref + 6)], 20)
            - np.percentile(series[max(0, k_ref - 6): k_ref], 20)
        )
        if abs(s4) < 0.35 * abs(raw_step):
            continue
        taken.append(k0)
        t_pt = float(times[min(max(k_ref, 0), len(times) - 1)])
        both_bands = bool(abs(st_nf[j]) >= 12.0 and abs(st_hf[j]) >= 12.0 and np.sign(st_nf[j]) == np.sign(st_hf[j]))
        # Measure upper-band flatness change at the exact boundary so vocal bursts are not over-graded as noise injection
        flat_delta = 0.0
        if sel_hi.sum() >= 6:
            hi_win = feat["band_db"][valid][:, sel_hi]
            p_win = 10.0 ** (np.clip(hi_win, -95.0, 10.0) / 10.0)
            fl_all = (np.exp(np.mean(np.log(p_win), axis=1)) / (np.mean(p_win, axis=1) + 1e-18)).astype(np.float32)
            fl_l = float(np.percentile(fl_all[max(0, k_ref - w): k_ref], 25)) if k_ref > 0 else 0.0
            fl_r = float(np.percentile(fl_all[k_ref: min(len(fl_all), k_ref + w)], 25)) if k_ref < len(fl_all) else 0.0
            flat_delta = fl_r - fl_l
        out.append({
            "t": t_pt,
            "step": raw_step,
            "mid_step": float(st_nf[j]),
            "high_step": float(st_hf[j]),
            "both_bands": both_bands,
            "flat_delta": round(float(flat_delta), 3),
            "side_iqr": iqr_used,
            "snr": snr_used,
            "band": "broadband (0.1-7.5 kHz)" if both_bands else ("high-band (1.5-7.5 kHz)" if use_hf else "mid-band (0.1-4 kHz)"),
        })
    return sorted(out, key=lambda c: c["t"])


def check_noise_floor(feat: Dict[str, Any], nonspeech: np.ndarray, nf_db: np.ndarray,
                      vad_available: bool) -> Dict[str, Any]:
    method = ("Per 32 ms frame (16 ms hop) the noise floor is the median band level of 64 linear bands, taken "
              "between 100 Hz and half the recording's cut-off (at least 1 kHz), so tonal hum and single tones barely "
              "move it and a change of bandwidth is left to the spectral check. Speech frames "
              "(Silero VAD, padded 0.1 s) are removed; a change point is an abrupt step between the rolling medians "
              f"of {CHANGE_WIN_S} s on each side, with both sides steady. In addition, an adaptive 15th-percentile "
              "lower-envelope floor scan (0.55 s windows) checks between-syllable and inter-impulse valleys when "
              "speech is continuous or sound events are impulsive.")
    thresholds = {"min_step_db": NF_STEP_DB, "robust_z": NF_Z, "max_side_mad_db": STEADY_MAD_DB,
                  "abrupt_share_within_3_frames": ABRUPT_SHARE, "window_s": CHANGE_WIN_S,
                  "valley_min_step_db": 10.0, "valley_max_side_iqr_db": 7.0}
    lim = ["A real change of environment (a fan, engine or air-conditioning switching on/off, a door opening) "
           "produces the same step; one uncorroborated step is not an editing indicator on its own.",
           f"Segments shorter than about {CHANGE_WIN_S} s between two boundaries are not resolved."]
    keep = nonspeech & (feat["rms_db"] > SILENT_DBFS)
    y, times = nf_db[keep], feat["times"][keep]
    w = max(3, int(round(CHANGE_WIN_S / feat["hop_s"])))
    if not vad_available:
        lim.append("Voice-activity detection was unavailable, so speech was not excluded; findings are downgraded "
                   "to weak.")

    findings: List[Dict[str, Any]] = []
    if len(y) >= 2 * w + 1:
        cps = _scalar_change_points(y, w, NF_STEP_DB, NF_Z, STEADY_MAD_DB, ABRUPT_SHARE)
        for c in cps:
            t0, t1, across = _boundary_time(times, c["index"], feat["hop_s"])
            findings.append(_finding(
                "noise_floor", "NOISE_FLOOR_STEP", MODERATE if vad_available else WEAK,
                f"Noise floor steps {c['step']:+.1f} dB ({c['left']:.1f} -> {c['right']:.1f} dB) between two steady "
                f"stretches at {t0:.2f} s" + (f"-{t1:.2f} s (boundary inside a speech region)" if across else "")
                + ". Consistent with material from different recordings joined here, or a real change of environment.",
                t_start=t0, t_end=t1, metric_name="step_db", metric_value=c["step"], threshold=NF_STEP_DB,
                robust_z=_r(c["z"], 1)))

    # Adaptive lower-envelope valley floor scan (covers continuous speech & impulsive sounds)
    valley_cps = _valley_floor_change_points(feat, nf_db)
    all_times = feat["times"]
    for vc in valley_cps:
        vt = vc["t"]
        if any(abs(float(f["t_start"] or -99.0) - vt) <= 0.55 for f in findings):
            continue
        ti = int(np.searchsorted(all_times, vt))
        hw = max(12, int(round(0.55 / feat["hop_s"])))
        left_ns = float(np.mean(nonspeech[max(0, ti - hw): ti])) if ti > 0 else 1.0
        right_ns = float(np.mean(nonspeech[ti: min(len(nonspeech), ti + hw)])) if ti < len(nonspeech) else 1.0
        in_speech = vad_available and (left_ns < 0.65 or right_ns < 0.65)
        if in_speech:
            findings.append(_finding(
                "noise_floor", "SPEECH_ACTIVE_FLOOR_STEP", WEAK,
                f"Between-syllable noise floor ({vc['band']}) shifts {vc['step']:+.1f} dB at {vt:.2f} s during "
                "speech-active audio (local valley SNR {:.1f}). Requires corroboration from waveform or spectral "
                "indicators before escalating.".format(vc["snr"]),
                t_start=vt, t_end=vt, metric_name="valley_step_db", metric_value=round(vc["step"], 2),
                threshold=10.0, valley_snr=_r(vc["snr"], 1)))
        else:
            has_flat_texture = abs(float(vc.get("flat_delta", 0.0))) >= 0.25
            strength = (
                MODERATE
                if (vc.get("both_bands") and has_flat_texture and abs(vc["step"]) >= 14.0 and vc["snr"] >= 4.2 and vc["side_iqr"] <= 6.5)
                else WEAK
            )
            findings.append(_finding(
                "noise_floor", "LOCALIZED_NOISE_FLOOR_SHIFT", strength,
                f"Inter-impulse noise floor ({vc['band']}) shifts {vc['step']:+.1f} dB at {vt:.2f} s "
                f"(valley IQR {vc['side_iqr']:.1f} dB, local SNR {vc['snr']:.1f}, flatness Δ {vc.get('flat_delta', 0.0):+.2f}). "
                "Consistent with localized noise addition/removal or an acoustic environment step.",
                t_start=vt, t_end=vt, metric_name="valley_step_db", metric_value=round(vc["step"], 2),
                threshold=14.0 if strength == MODERATE else 10.0, valley_snr=_r(vc["snr"], 1),
                flatness_delta=vc.get("flat_delta", 0.0)))

    findings.sort(key=lambda f: f["t_start"] or 0.0)
    if len(y) < 2 * w + 1 and not findings:
        return _check("noise_floor", INCONCLUSIVE, method,
                      {"non_speech_frames": int(len(y)), "needed": 2 * w + 1}, [], lim,
                      "Too little non-speech audio to measure the noise floor cleanly.", thresholds)

    ref_y = y if len(y) > 0 else nf_db[feat["rms_db"] > SILENT_DBFS]
    meas = {"non_speech_frames": int(len(y)), "non_speech_s": round(len(y) * feat["hop_s"], 2),
            "noise_floor_median_db": _r(float(np.median(ref_y)), 1) if len(ref_y) else None,
            "noise_floor_p10_p90_db": ([_r(float(np.percentile(ref_y, 10)), 1), _r(float(np.percentile(ref_y, 90)), 1)]
                                       if len(ref_y) else []),
            "change_points": len(findings)}
    return _check("noise_floor", COMPLETED, method, meas, findings, lim,
                  f"{len(findings)} abrupt noise-floor change(s) ({meas['non_speech_s']} s non-speech + valley scan).",
                  thresholds)


def _spectral_flatness_steps(feat: Dict[str, Any], win_s: float = 0.55,
                             min_step: float = 0.35, max_iqr: float = 0.25) -> List[Dict[str, Any]]:
    """Detect localized Wiener spectral-flatness shifts in upper frequencies (1.5-7.5 kHz) across audible frames."""
    from numpy.lib.stride_tricks import sliding_window_view

    centres = (feat["band_edges_hz"][:-1] + feat["band_edges_hz"][1:]) / 2.0
    nyq = float(feat["band_edges_hz"][-1])
    if nyq < 4500.0:
        return []
    sel_hi = (centres >= 1500.0) & (centres <= min(7500.0, nyq))
    if sel_hi.sum() < 6:
        return []
    valid = feat["rms_db"] > SILENT_DBFS
    if int(valid.sum()) < 72:
        return []
    band_hi = feat["band_db"][valid][:, sel_hi]
    p_hi = 10.0 ** (np.clip(band_hi, -95.0, 10.0) / 10.0)
    flat = (np.exp(np.mean(np.log(p_hi), axis=1)) / (np.mean(p_hi, axis=1) + 1e-18)).astype(np.float32)
    times = feat["times"][valid]
    w = max(12, int(round(win_s / feat["hop_s"])))
    if len(flat) < 2 * w + 2:
        return []
    sw = sliding_window_view(flat, w)
    q25 = np.percentile(sw, 25, axis=1)
    iqr = np.percentile(sw, 75, axis=1) - np.percentile(sw, 25, axis=1)
    idx = np.arange(w, len(q25) - w)
    if len(idx) == 0:
        return []
    step = q25[idx] - q25[idx - w]
    side_iqr = np.maximum(iqr[idx], iqr[idx - w])
    cand = (np.abs(step) >= min_step) & (side_iqr <= max_iqr)
    taken: List[int] = []
    out: List[Dict[str, Any]] = []
    for j in np.argsort(-np.abs(step)):
        if not cand[j]:
            continue
        k0 = int(idx[j])
        if any(abs(k0 - u) < int(round(0.9 / feat["hop_s"])) for u in taken):
            continue
        k_ref = _refine_split(flat, max(0, k0 - w // 2), min(len(flat), k0 + w // 2))
        s_span = max(8, w // 3)
        s4 = float(
            np.percentile(flat[k_ref: min(len(flat), k_ref + s_span)], 30)
            - np.percentile(flat[max(0, k_ref - s_span): k_ref], 30)
        )
        if abs(s4) < 0.25 * abs(float(step[j])):
            continue
        taken.append(k0)
        out.append({
            "t": float(times[min(max(k_ref, 0), len(times) - 1)]),
            "step": float(step[j]),
            "left": float(q25[idx[j] - w]),
            "right": float(q25[idx[j]]),
        })
    return sorted(out, key=lambda c: c["t"])


def check_spectral(feat: Dict[str, Any], nonspeech: np.ndarray, nf_db: np.ndarray, band_sel: np.ndarray,
                   cutoff_hz: np.ndarray, global_cutoff: float, codec: str) -> Dict[str, Any]:
    from numpy.lib.stride_tricks import sliding_window_view

    method = ("Three measurements: (a) background spectral shape on non-speech frames; (b) upper band-limit "
              "transitions on non-speech frames; (c) localized Wiener spectral-flatness (1.5-7.5 kHz) steps on all "
              "audible frames to spot localized broadband noise injection or studio-vs-room timbre jumps.")
    thresholds = {"shape_mean_abs_db": SHAPE_DIFF_DB, "shape_robust_z": SHAPE_Z,
                  "band_limit_min_step_hz": BAND_MIN_STEP_HZ, "band_limit_relative_step": BAND_REL_STEP,
                  "band_limit_window_s": BAND_WIN_S, "band_edge_drop_db": BAND_DROP_DB,
                  "level_coupled_db": LEVEL_COUPLED_DB, "window_s": CHANGE_WIN_S,
                  "flatness_step_min": 0.35}
    adaptive = codec in ADAPTIVE_BANDWIDTH_CODECS
    lim = ["Sound events with their own spectrum (a door, a passing vehicle) also change the spectral shape; a "
           "spectral change point alone is weak.",
           "A bandwidth that is limited but constant (telephone audio, low-bit-rate MP3) is a compression or "
           "transmission effect and is not reported as an indicator."]
    if adaptive:
        lim.append(f"Codec '{codec}' can switch its audio bandwidth during a recording, so band-limit changes are "
                   "downgraded to weak.")
    keep = nonspeech & (feat["rms_db"] > SILENT_DBFS)
    times = feat["times"][keep]
    w = max(3, int(round(CHANGE_WIN_S / feat["hop_s"])))
    findings: List[Dict[str, Any]] = []
    dist = np.zeros(1, dtype=np.float32)
    cut = cutoff_hz[keep].astype(np.float64) if keep.any() else cutoff_hz[:1].astype(np.float64)
    has_nonspeech = keep.sum() >= 2 * w + 1 and band_sel.sum() >= 4
    if has_nonspeech:
        # (a) spectral shape
        shape = feat["band_db"][keep][:, band_sel] - nf_db[keep][:, None]
        sw = sliding_window_view(shape, w, axis=0)
        med = np.empty((sw.shape[0], sw.shape[1]), np.float32)
        for a in range(0, sw.shape[0], 2048):
            med[a:a + 2048] = np.median(sw[a:a + 2048], axis=2)
        n = len(shape)
        t_idx = np.arange(w, n - w + 1)
        diff = med[t_idx] - med[t_idx - w]
        dist = np.mean(np.abs(diff), axis=1)
        spread = 1.4826 * float(np.median(np.abs(dist - np.median(dist))))
        z = (dist - np.median(dist)) / max(spread, 1e-6)
        cand = (dist >= SHAPE_DIFF_DB) & (z >= SHAPE_Z)
        taken: List[int] = []
        for j in np.argsort(-dist):
            if not cand[j]:
                continue
            t = int(t_idx[j])
            if any(abs(t - u) < 2 * w for u in taken):
                continue
            taken.append(t)
            direction = diff[j] / (np.linalg.norm(diff[j]) + 1e-9)
            proj = shape @ direction
            k = _refine_split(proj, max(0, t - w), min(n, t + w))
            t0, t1, across = _boundary_time(times, k, feat["hop_s"])
            findings.append(_finding(
                "spectral", "SPECTRAL_SHAPE_CHANGE", WEAK,
                f"Spectral shape of the background changes abruptly at {t0:.2f} s (mean {dist[j]:.1f} dB per band, "
                f"robust z {z[j]:.0f}). Consistent with a join of different material, or with a sound event.",
                t_start=t0, t_end=t1, metric_name="mean_abs_band_change_db", metric_value=float(dist[j]),
                threshold=SHAPE_DIFF_DB, robust_z=_r(float(z[j]), 1)))
        # (b) band limit
        band_w = float(feat["band_edges_hz"][1])

        def min_step(lv, rv):
            return max(BAND_MIN_STEP_HZ, BAND_REL_STEP * max(lv, rv))

        wb = max(3, int(round(BAND_WIN_S / feat["hop_s"])))
        bl = _scalar_change_points(cut, wb, min_step, 0.0, 1.5 * band_w, ABRUPT_SHARE)
        nf_k = nf_db[keep]
        for c in bl:
            k = c["index"]
            t0, t1, across = _boundary_time(times, k, feat["hop_s"])
            level_step = float(np.median(nf_k[k:k + wb]) - np.median(nf_k[max(0, k - wb):k]))
            coupled = abs(level_step) >= LEVEL_COUPLED_DB and np.sign(level_step) == np.sign(c["step"])
            strength = WEAK if (adaptive or coupled) else MODERATE
            why = (" or with the codec's adaptive bandwidth." if adaptive else
                   f"; here the bandwidth moves with the level ({level_step:+.1f} dB), which perceptual codecs (including "
                   "audio that was once MP3/AAC) and loud sounds rising above the floor also produce, so this is weak."
                   if coupled else ".")
            findings.append(_finding(
                "spectral", "BAND_LIMIT_CHANGE", strength,
                f"Upper band limit of the background changes from about {c['left']:.0f} Hz to {c['right']:.0f} Hz at "
                f"{t0:.2f} s, between two steady stretches. A recording made by one device and codec normally keeps "
                "its bandwidth; consistent with joined material of different origin" + why,
                t_start=t0, t_end=t1, metric_name="cutoff_step_hz", metric_value=c["step"],
                threshold=min_step(c["left"], c["right"]), level_step_db=_r(level_step, 1)))

    # (c) Spectral flatness shift across audible frames (supports continuous speech & short impulsive audio)
    for fc in _spectral_flatness_steps(feat):
        if any(abs(float(f["t_start"] or -99.0) - fc["t"]) <= 0.45 for f in findings):
            continue
        findings.append(_finding(
            "spectral", "SPECTRAL_FLATNESS_SHIFT", WEAK,
            f"Upper-band spectral flatness shifts {fc['step']:+.2f} ({fc['left']:.2f} -> {fc['right']:.2f}) at "
            f"{fc['t']:.2f} s. Consistent with a localized noise texture change or cross-source join; weak alone and "
            "requires corroboration.",
            t_start=fc["t"], t_end=fc["t"], metric_name="flatness_step", metric_value=round(fc["step"], 3),
            threshold=0.35))

    if not has_nonspeech and not findings:
        return _check("spectral", INCONCLUSIVE, method, {"non_speech_frames": int(keep.sum())}, [], lim,
                      "Too little non-speech audio for spectral change analysis.", thresholds)

    findings.sort(key=lambda f: f["t_start"] or 0)
    meas = {"non_speech_frames": int(keep.sum()), "recording_cutoff_hz": _r(global_cutoff, 0),
            "cutoff_p10_p90_hz": [_r(float(np.percentile(cut, 10)), 0), _r(float(np.percentile(cut, 90)), 0)],
            "shape_change_median_db": _r(float(np.median(dist)), 2),
            "shape_changes": sum(f["kind"] == "SPECTRAL_SHAPE_CHANGE" for f in findings),
            "band_limit_changes": sum(f["kind"] == "BAND_LIMIT_CHANGE" for f in findings),
            "flatness_changes": sum(f["kind"] == "SPECTRAL_FLATNESS_SHIFT" for f in findings)}
    return _check("spectral", COMPLETED, method, meas, findings, lim,
                  f"Background band limit about {meas['recording_cutoff_hz']} Hz; {meas['shape_changes']} spectral "
                  f"shape, {meas['band_limit_changes']} band-limit, {meas['flatness_changes']} flatness change(s).",
                  thresholds)


def check_discontinuities(x: np.ndarray, sr: int) -> Dict[str, Any]:
    from numpy.lib.stride_tricks import sliding_window_view

    method = ("Sample-to-sample differences are compared with a local robust scale (1.4826 x median absolute "
              f"difference in {JUMP_BLOCK_S * 1000:.0f} ms blocks; the larger of the medians of the {JUMP_CONTEXT} "
              "blocks before and after, so an ordinary loudness change is not a jump). DC steps: change of the mean "
              f"between adjacent {JUMP_BLOCK_S * 1000:.0f} ms blocks against the same kind of local scale, kept only "
              f"if the offset persists for {DC_PERSIST_S} s.")
    thresholds = {"jump_robust_z": JUMP_Z, "jump_min_abs": JUMP_MIN_ABS, "dc_robust_z": DC_Z, "dc_min_abs": DC_MIN,
                  "pervasive_per_s": PERVASIVE_PER_S}
    lim = ["Clicks, impacts, plosives close to the microphone and clipping also produce jumps; a jump is weak on its "
           "own and matters mainly where another check reports a boundary at the same time.",
           "A splice cut near a zero crossing, or with a cross-fade, leaves no jump."]
    blk = max(4, int(JUMP_BLOCK_S * sr))
    d = np.diff(x).astype(np.float32)
    nb = len(d) // blk
    if nb < 2 * JUMP_CONTEXT + 2:
        return _check("discontinuity", INCONCLUSIVE, method, {"blocks": nb}, [], lim, "Recording too short.", thresholds)
    db_ = np.abs(d[: nb * blk]).reshape(nb, blk)
    sig = 1.4826 * np.median(db_, axis=1)
    pad = np.concatenate([np.full(JUMP_CONTEXT, np.nan), sig, np.full(JUMP_CONTEXT, np.nan)])
    win = sliding_window_view(pad, JUMP_CONTEXT)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)           # all-NaN context at the file edges
        left = np.nanmedian(win[:nb], axis=1)
        right = np.nanmedian(win[JUMP_CONTEXT + 1: JUMP_CONTEXT + 1 + nb], axis=1)
        scale_b = np.nanmax(np.vstack([left, right, sig]), axis=0)
    scale_b = np.maximum(scale_b, 1e-6)
    z_blocks = db_ / scale_b[:, None]
    clipped = np.abs(x) >= 0.999
    hits = np.flatnonzero((z_blocks.reshape(-1) >= JUMP_Z) & (np.abs(d[: nb * blk]) >= JUMP_MIN_ABS))
    hits = hits[~(clipped[hits] | clipped[hits + 1])]
    dur = len(x) / sr
    if len(hits) > max(200, 20 * PERVASIVE_PER_S * dur):         # do not walk millions of hits one by one
        meas = {"sample_jumps": int(len(hits)), "dc_steps": None, "per_second": round(len(hits) / dur, 3),
                "analysis_rate_hz": sr}
        f = _finding("discontinuity", "PERVASIVE_IMPULSES", INFO,
                     f"{len(hits)} samples exceed the jump threshold: the material is impulsive or distorted "
                     "throughout, so individual jumps are not informative here.")
        return _check("discontinuity", COMPLETED, method, meas, [f], lim + ["Too many jumps to interpret."],
                      "Pervasive impulsive content; discontinuities not interpreted.", thresholds)
    events: List[Dict[str, Any]] = []
    for h in hits:
        if events and h - events[-1]["last"] <= int(0.005 * sr):
            ev = events[-1]
            ev["last"] = int(h)
            ev["n"] += 1
            if z_blocks.reshape(-1)[h] > ev["z"]:
                ev.update(i=int(h), z=float(z_blocks.reshape(-1)[h]), jump=float(d[h]))
            continue
        events.append({"i": int(h), "last": int(h), "n": 1, "z": float(z_blocks.reshape(-1)[h]), "jump": float(d[h])})
    # DC steps
    m = np.mean(x[: nb * blk].reshape(nb, blk).astype(np.float64), axis=1)
    dm = np.diff(m)
    adm = np.abs(dm)
    padm = np.concatenate([np.full(JUMP_CONTEXT, np.nan), adm, np.full(JUMP_CONTEXT, np.nan)])
    wm = sliding_window_view(padm, JUMP_CONTEXT)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        lm = np.nanmedian(wm[: len(adm)], axis=1)
        rm = np.nanmedian(wm[JUMP_CONTEXT + 1: JUMP_CONTEXT + 1 + len(adm)], axis=1)
        dscale = np.maximum(1.4826 * np.nan_to_num(np.nanmax(np.vstack([lm, rm]), axis=0), nan=1e-6), 1e-6)
    pers = max(1, int(DC_PERSIST_S / JUMP_BLOCK_S))
    dc_steps = []
    for b in np.flatnonzero((adm / dscale >= DC_Z) & (adm >= DC_MIN))[:2000]:
        before = m[max(0, b + 1 - pers): b + 1]
        after = m[b + 1: b + 1 + pers]
        if len(before) and len(after) and abs(np.mean(after) - np.mean(before)) >= 0.5 * adm[b]:
            if not dc_steps or b - dc_steps[-1]["b"] > pers:
                dc_steps.append({"b": int(b), "step": float(dm[b]), "z": float(adm[b] / dscale[b])})
    total = len(events) + len(dc_steps)
    meas = {"sample_jumps": len(events), "dc_steps": len(dc_steps), "per_second": round(total / max(dur, 1e-6), 3),
            "analysis_rate_hz": sr}
    findings: List[Dict[str, Any]] = []
    if total / max(dur, 1e-6) > PERVASIVE_PER_S:
        findings.append(_finding("discontinuity", "PERVASIVE_IMPULSES", INFO,
                                 f"{total} jumps ({total / dur:.1f} per second): the material is impulsive or "
                                 "distorted throughout, so individual jumps are not informative here."))
        return _check("discontinuity", COMPLETED, method, meas, findings, lim + ["Too many jumps to interpret."],
                      "Pervasive impulsive content; discontinuities not interpreted.", thresholds)
    for ev in sorted(events, key=lambda e: -e["z"])[:50]:
        t = (ev["i"] + 1) / sr
        kind = "click (returns within 5 ms)" if ev["n"] > 1 else "step"
        findings.append(_finding("discontinuity", "WAVEFORM_JUMP", WEAK,
                                 f"Sample-level jump of {ev['jump']:+.3f} at {t:.3f} s ({ev['z']:.0f} x the local "
                                 f"scale; {kind}). Consistent with a cut without cross-fade, or with a click.",
                                 t_start=t, t_end=t, metric_name="robust_z", metric_value=ev["z"], threshold=JUMP_Z,
                                 jump=_r(ev["jump"], 4)))
    for st in dc_steps[:50]:
        t = (st["b"] + 1) * blk / sr
        findings.append(_finding("discontinuity", "DC_STEP", WEAK,
                                 f"DC offset steps by {st['step']:+.3f} at about {t:.2f} s and persists. Microphone "
                                 "chains rarely change DC offset abruptly; consistent with material from another "
                                 "recording chain, or a gain/connection change.",
                                 t_start=t, t_end=t, metric_name="robust_z", metric_value=st["z"], threshold=DC_Z,
                                 dc_step=_r(st["step"], 4)))
    findings.sort(key=lambda f: f["t_start"] or 0)
    return _check("discontinuity", COMPLETED, method, meas, findings, lim,
                  f"{len(events)} sample-level jump(s), {len(dc_steps)} DC step(s).", thresholds)


def check_digital_silence(x: np.ndarray, sr: int, codec: str, lossless: bool) -> Dict[str, Any]:
    method = (f"Runs of exact digital zero (|sample| <= {ZERO_ABS:g}) of at least {ZERO_MIN_S * 1000:.0f} ms; a run "
              f"counts as inside the recording when the 0.5 s on both sides are louder than {ZERO_CONTEXT_DBFS:.0f} "
              "dBFS. Microphones and analogue chains do not produce exact zeros.")
    thresholds = {"min_run_s": ZERO_MIN_S, "moderate_run_s": ZERO_MODERATE_S, "strong_run_s": ZERO_STRONG_S,
                  "context_dbfs": ZERO_CONTEXT_DBFS}
    lim = ["Recorder pause/mute, VoIP discontinuous transmission and some codecs' silence frames also write exact "
           "zeros."]
    telephony = codec in TELEPHONY_CODECS or not lossless
    if telephony:
        lim.append(f"Codec '{codec}' may write silence frames itself, so runs are capped at moderate.")
    zero = np.abs(x) <= ZERO_ABS
    edges = np.flatnonzero(np.diff(np.concatenate([[0], zero.view(np.int8), [0]])))
    starts, ends = edges[::2], edges[1::2]
    ctx = int(0.5 * sr)
    findings, inside, edge_runs = [], 0, 0
    for a, b in zip(starts, ends):
        length = (b - a) / sr
        if length < ZERO_MIN_S:
            continue
        if a == 0 or b >= len(x):
            edge_runs += 1
            findings.append(_finding("digital_silence", "LEADING_TRAILING_SILENCE", INFO,
                                     f"{length:.2f} s of digital silence at the {'start' if a == 0 else 'end'} of the "
                                     "recording (normal for recorders and encoders).", t_start=a / sr, t_end=b / sr))
            continue
        before, after = x[max(0, a - ctx):a], x[b:b + ctx]
        lb = float(_db(np.mean(before.astype(np.float64) ** 2))) if len(before) else -200.0
        la = float(_db(np.mean(after.astype(np.float64) ** 2))) if len(after) else -200.0
        if lb <= ZERO_CONTEXT_DBFS or la <= ZERO_CONTEXT_DBFS:
            continue
        inside += 1
        strength = STRONG if length >= ZERO_STRONG_S else MODERATE if length >= ZERO_MODERATE_S else WEAK
        if telephony and strength == STRONG:
            strength = MODERATE
        findings.append(_finding(
            "digital_silence", "DIGITAL_SILENCE_RUN", strength,
            f"{length * 1000:.0f} ms of exact digital zero inside audible sound (before {lb:.0f} dBFS, after "
            f"{la:.0f} dBFS). Consistent with removed or muted audio, or an inserted gap.",
            t_start=a / sr, t_end=b / sr, metric_name="run_s", metric_value=length, threshold=ZERO_MIN_S))
    meas = {"runs_inside_audio": inside, "leading_trailing_runs": edge_runs,
            "zero_sample_share": round(float(np.mean(zero)), 5)}
    return _check("digital_silence", COMPLETED, method, meas, findings[:60], lim,
                  f"{inside} digital-silence run(s) inside audible audio.", thresholds)


def _dup_features(x16: np.ndarray, fmax: float) -> Tuple[np.ndarray, np.ndarray]:
    from numpy.lib.stride_tricks import sliding_window_view

    if len(x16) < DUP_WIN + DUP_HOP:
        return np.zeros((0, DUP_BANDS), np.float32), np.zeros(0, bool)
    frames = sliding_window_view(x16, DUP_WIN)[::DUP_HOP]
    win = np.hanning(DUP_WIN).astype(np.float32)
    freqs = np.fft.rfftfreq(DUP_WIN, 1.0 / DUP_RATE)
    edges_hz = np.geomspace(150.0, max(600.0, min(7000.0, fmax)), DUP_BANDS + 1)
    edges = np.searchsorted(freqs, edges_hz)
    edges = np.maximum.accumulate(np.maximum(edges, np.arange(len(edges)) + 1))
    feats = np.empty((len(frames), DUP_BANDS), np.float32)
    rms = np.empty(len(frames), np.float32)
    for a in range(0, len(frames), 4096):
        fr = np.asarray(frames[a:a + 4096], np.float32)
        rms[a:a + len(fr)] = _db(np.mean(fr.astype(np.float64) ** 2, axis=1))
        p = np.abs(np.fft.rfft(fr * win, axis=1)) ** 2
        e = np.add.reduceat(p, edges[:-1], axis=1)[:, :DUP_BANDS] / np.diff(edges)[:DUP_BANDS]
        feats[a:a + len(fr)] = _db(e)
    valid = rms > -75.0
    feats -= feats.mean(axis=1, keepdims=True)                     # remove broadband level
    k = max(3, int(round(1.5 * DUP_RATE / DUP_HOP)))               # rolling mean over ~1.5 s
    c = np.cumsum(np.vstack([np.zeros((1, DUP_BANDS), np.float64), feats.astype(np.float64)]), axis=0)
    idx = np.arange(len(feats))
    lo, hi = np.maximum(0, idx - k // 2), np.minimum(len(feats), idx + k // 2 + 1)
    feats = feats - ((c[hi] - c[lo]) / (hi - lo)[:, None]).astype(np.float32)
    scale = 1.4826 * np.median(np.abs(feats[valid]), axis=0) if valid.any() else np.ones(DUP_BANDS)
    feats /= np.maximum(scale, 1e-3)
    feats[~valid] = 0.0
    return feats.astype(np.float32), valid


def _dup_candidates(X: np.ndarray, valid: np.ndarray, K: int) -> List[Tuple[int, int, float]]:
    """(window start, lag, cosine) of the best lag per window start where cosine >= DUP_CANDIDATE.

    Row blocks of the frame similarity matrix are skewed into (start, lag) coordinates with a strided view, so
    the K-frame window sums along each diagonal become column-wise cumulative sums (torch on CPU, multi-threaded).
    """
    import torch

    F = len(X)
    if F < 2 * K + 1:
        return []
    Xt = torch.from_numpy(np.ascontiguousarray(X, dtype=np.float32))
    sq = (Xt.double() ** 2).sum(1)
    csq = torch.cat([torch.zeros(1, dtype=torch.float64), torch.cumsum(sq, 0)])
    na = csq[K:] - csq[:-K]                                          # window energy for start g (len F-K+1)
    cv = torch.cat([torch.zeros(1, dtype=torch.int64), torch.cumsum(torch.from_numpy(valid.astype(np.int64)), 0)])
    vshare = (cv[K:] - cv[:-K]).double() / K
    ok = (vshare >= 0.8) & (na > 0.1 * max(float(na.median()), 1e-9))
    root = torch.where(ok, na.clamp(min=0).sqrt(), torch.zeros_like(na)).float()
    nap = torch.zeros(F + DUP_BLOCK_ROWS + K + 2)                     # zero = no valid window starts here
    nap[: len(root)] = root
    out: List[Tuple[int, int, float]] = []
    for r0 in range(0, F - 2 * K + 1, DUP_BLOCK_ROWS):
        B = min(DUP_BLOCK_ROWS, F - 2 * K + 1 - r0)
        rows = Xt[r0: r0 + B + K - 1]
        nr, nc = rows.shape[0], F - r0
        buf = torch.zeros(nr, nc + nr)
        buf[:, :nc] = rows @ Xt[r0:].T
        T = buf.as_strided((nr, nc), (nc + nr + 1, 1))             # T[k, L] = X[r0+k].X[r0+k+L]
        C = torch.zeros(nr + 1, nc)
        torch.cumsum(T, 0, out=C[1:])
        del buf, T
        D = C[K:K + B] - C[:B]                                       # window dot product, start r0+b, lag L
        del C
        M = nap[r0:].as_strided((B, nc), (1, 1))                     # M[b, L] = sqrt(energy of window r0+b+L)
        denom = root[r0:r0 + B, None] * M
        D.div_(denom.clamp(min=1e-9))
        D[denom <= 0] = -1.0
        D[:, :K] = -1.0                                              # lags shorter than a window are not repeats
        val, best = D.max(1)
        for b in torch.nonzero(val >= DUP_CANDIDATE).flatten().tolist():
            out.append((int(r0 + b), int(best[b]), float(val[b])))
    return out


def _wave_ncc(y: np.ndarray, a0: int, n: int, lag0: int, search: int) -> Tuple[float, int]:
    """Best normalised cross-correlation of y[a0:a0+n] with y shifted by lag0 +/- search samples."""
    a = y[a0:a0 + n].astype(np.float64)
    lo = a0 + lag0 - search
    hi = a0 + lag0 + search + n
    if lo < 0 or hi > len(y) or len(a) < n:
        lo, hi = max(0, lo), min(len(y), hi)
    b = y[lo:hi].astype(np.float64)
    if len(b) < n or not np.any(a):
        return 0.0, lag0
    size = 1 << int(math.ceil(math.log2(len(a) + len(b))))
    corr = np.fft.irfft(np.fft.rfft(b, size) * np.conj(np.fft.rfft(a, size)), size)[: len(b) - n + 1]
    cb = np.concatenate([[0.0], np.cumsum(b ** 2)])
    eb = cb[n:] - cb[:-n]
    ncc = corr / np.sqrt(np.maximum(eb * np.sum(a ** 2), 1e-20))
    k = int(np.argmax(ncc))
    return float(ncc[k]), int(lo + k - a0)


def check_duplicates(x: np.ndarray, sr: int, cutoff_hz: float) -> Dict[str, Any]:
    method = (f"Fingerprints: log energies in {DUP_BANDS} log-spaced bands (150 Hz to the cut-off, max 7 kHz) of "
              f"64 ms frames every 16 ms at 16 kHz, with the broadband level, a 1.5 s rolling mean and each band's "
              f"robust scale removed (so steady tones, hum and loudness do not match). Every pair of {DUP_SEG_S:.0f} s "
              f"windows at least {DUP_SEG_S:.0f} s apart is compared by cosine similarity; pairs >= {DUP_CANDIDATE} are "
              "checked on the waveform (normalised cross-correlation of the second difference, sample-accurate lag) "
              "and for sample-identical content at the native rate.")
    thresholds = {"fingerprint_candidate": DUP_CANDIDATE, "fingerprint_weak": DUP_WEAK_FP,
                  "waveform_ncc_moderate": DUP_WAVE_MODERATE, "segment_s": DUP_SEG_S, "searched_s": DUP_MAX_S}
    lim = [f"Repeats shorter than about {DUP_SEG_S:.0f} s are not searched; only the first {DUP_MAX_S / 60:.0f} min "
           "are searched; only the best match per window is kept.",
           "Genuinely repetitive sources (alarms, ring tones, machinery cycles, music loops, repeated recorded "
           "announcements) repeat by nature.",
           "Digital silence and near-silent frames are excluded from matching."]
    t0 = time.perf_counter()
    import torch
    import torchaudio.functional as AF

    seg = x[: int(DUP_MAX_S * sr)]
    x16 = seg if sr == DUP_RATE else AF.resample(torch.from_numpy(np.ascontiguousarray(seg)), sr, DUP_RATE).numpy()
    X, valid = _dup_features(x16.astype(np.float32), cutoff_hz)
    K = max(4, int(round(DUP_SEG_S * DUP_RATE / DUP_HOP)))
    if len(X) < 2 * K + 1:
        return _check("duplicate", INCONCLUSIVE, method, {"frames": len(X)}, [], lim,
                      "Too short to search for repeated segments.", thresholds)
    cands = _dup_candidates(X, valid, K)
    # group candidates into runs along one lag
    runs: List[Dict[str, Any]] = []
    for i, L, v in sorted(cands):
        r = next((r for r in runs if abs(r["lag"] - L) <= 2 and i - r["i1"] <= 2), None)
        if r:
            r["i1"] = i
            if v > r["best"]:
                r.update(best=v, best_i=i, lag=L)
        else:
            runs.append({"i0": i, "i1": i, "lag": L, "best": v, "best_i": i})
    y2 = np.diff(x16.astype(np.float64), n=2)
    findings: List[Dict[str, Any]] = []
    blk = int(0.05 * DUP_RATE)
    for r in sorted(runs, key=lambda r: -r["best"])[:20]:
        a0 = r["best_i"] * DUP_HOP
        n = K * DUP_HOP
        ncc, lag16 = _wave_ncc(y2, a0, n, r["lag"] * DUP_HOP, 2 * DUP_HOP)
        if ncc < DUP_WAVE_MODERATE and r["best"] < DUP_WEAK_FP:
            continue
        # extent on the waveform: 50 ms blocks around the run whose NCC at this lag stays >= 0.5
        lo = max(0, r["i0"] * DUP_HOP - DUP_RATE // 2)
        hi = min(len(y2) - lag16, (r["i1"] + K) * DUP_HOP + DUP_RATE // 2)
        good = []
        for s in range(lo, max(lo, hi - blk), blk):
            a, b = y2[s:s + blk], y2[s + lag16:s + lag16 + blk]
            den = math.sqrt(float(np.sum(a ** 2) * np.sum(b ** 2)))
            good.append(den > 0 and float(np.dot(a, b)) / den >= 0.5)
        span = (r["i0"] * DUP_HOP, (r["i1"] + K) * DUP_HOP)
        if ncc >= DUP_WAVE_MODERATE and any(good):
            g = np.array(good)
            centre = min(len(g) - 1, max(0, (a0 + n // 2 - lo) // blk))
            if g[centre]:
                s_i = centre
                while s_i > 0 and g[s_i - 1]:
                    s_i -= 1
                e_i = centre
                while e_i < len(g) - 1 and g[e_i + 1]:
                    e_i += 1
                span = (lo + s_i * blk, lo + (e_i + 1) * blk)
        ta0, ta1 = span[0] / DUP_RATE, span[1] / DUP_RATE
        lag_s = lag16 / DUP_RATE
        # sample identity at the native rate
        identical = False
        n_a0, n_a1 = int(ta0 * sr), int(min(ta1, len(x) / sr - lag_s) * sr)
        base = int(round(lag_s * sr))
        if n_a1 - n_a0 > int(0.5 * sr):
            ref = x[n_a0:n_a1]
            core = slice(int(0.06 * sr), max(int(0.06 * sr) + 1, len(ref) - int(0.06 * sr)))
            for dl in range(-3, 4):
                s0 = n_a0 + base + dl
                if s0 < 0 or s0 + len(ref) > len(x):
                    continue
                if float(np.max(np.abs(ref[core] - x[s0:s0 + len(ref)][core]))) <= 1e-6 and \
                        float(_db(np.mean(ref.astype(np.float64) ** 2))) > -60.0:
                    identical, base = True, base + dl
                    break
        if identical:
            lag_s = base / sr
            # exact extent: the run of equal samples around the matched core, at the native rate
            e_lo, e_hi = max(0, n_a0 - sr), min(len(x) - base, n_a1 + sr)
            eq = np.abs(x[e_lo:e_hi] - x[e_lo + base:e_hi + base]) <= 1e-6
            mid = (n_a0 + n_a1) // 2 - e_lo
            head = eq[:mid + 1][::-1]
            s_i = mid - (int(np.argmin(head)) - 1) if not head.all() else 0
            tail = eq[mid:]
            e_rel = int(np.argmin(tail)) if not tail.all() else len(tail)
            ta0, ta1 = (e_lo + s_i) / sr, (e_lo + mid + e_rel) / sr
            strength, how = STRONG, "sample-identical"
        elif ncc >= DUP_WAVE_MODERATE:
            strength, how = MODERATE, f"waveform correlation {ncc:.3f}"
        else:
            strength, how = WEAK, f"similar spectral fingerprint only (waveform correlation {ncc:.2f})"
        tb0, tb1 = ta0 + lag_s, ta1 + lag_s
        findings.append(_finding(
            "duplicate", "DUPLICATED_SEGMENT", strength,
            f"Audio at {ta0:.2f}-{ta1:.2f} s repeats at {tb0:.2f}-{tb1:.2f} s ({how}; fingerprint similarity "
            f"{r['best']:.2f}). " + ("Natural recordings do not repeat noise sample-for-sample; consistent with "
                                    "copied (copy-move) audio." if identical else
                                    "Consistent with copied audio or with a genuinely repeated sound."),
            t_start=ta0, t_end=ta1, metric_name="waveform_ncc", metric_value=ncc, threshold=DUP_WAVE_MODERATE,
            pair={"first": [_r(ta0), _r(ta1)], "second": [_r(tb0), _r(tb1)]}, lag_s=_r(lag_s, 4),
            fingerprint_similarity=_r(r["best"], 3), sample_identical=identical))
    findings.sort(key=lambda f: f["t_start"] or 0)
    meas = {"frames": int(len(X)), "candidate_windows": len(cands), "candidate_runs": len(runs),
            "reported_pairs": len(findings), "searched_s": round(min(len(x) / sr, DUP_MAX_S), 2),
            "search_time_s": round(time.perf_counter() - t0, 2)}
    return _check("duplicate", COMPLETED, method, meas, findings, lim,
                  f"{len(findings)} repeated segment pair(s) reported.", thresholds)


def check_voice_consistency(feat: Dict[str, Any], sr: int) -> Dict[str, Any]:
    """Measure anonymous voice/channel MFCC-profile transitions across overlapping active windows.

    Strictly emits WEAK findings only: natural speaker turns and acoustic changes produce high MFCC shifts,
    so a shift raises concern ONLY when corroborated at the same time by another acoustic discontinuity check.
    """
    method = ("Anonymous 13-band spectral/cepstral envelope distance between adjacent 0.85 s speech-active windows "
              "(rms > -50 dBFS, >= 12 active frames each side). No speaker identity is ever inferred.")
    thresholds = {"window_s": 0.85, "min_active_frames": 12, "min_cos_dist": 0.45}
    lim = [
        "Natural speaker turns in conversation, vocal emphasis, or microphone movement produce voice-profile shifts.",
        "This check never assigns speaker identities and NEVER triggers a tampering verdict on its own (weak only).",
    ]
    n = feat.get("n", 0)
    if n < 80:
        return _check("voice_consistency", INCONCLUSIVE, method, {"frames": n}, [], lim,
                      "Too short for speech-active consistency analysis.", thresholds)

    centres = (feat["band_edges_hz"][:-1] + feat["band_edges_hz"][1:]) / 2.0
    sel_sp = (centres >= 100.0) & (centres <= min(7500.0, float(feat["band_edges_hz"][-1])))
    if sel_sp.sum() < 8:
        return _check("voice_consistency", INCONCLUSIVE, method, {"bands": int(sel_sp.sum())}, [], lim,
                      "Too few frequency bands for consistency analysis.", thresholds)

    log_sp = np.clip(feat["band_db"][:, sel_sp], -95.0, 10.0)
    log_sp_norm = log_sp - np.mean(log_sp, axis=1, keepdims=True)
    # 13-dim DCT spectral-envelope vector (equivalent to normalized cepstral/formant shape)
    nb = log_sp_norm.shape[1]
    k_mat = np.arange(1, 14)[:, None]
    m_mat = np.arange(nb)[None, :] + 0.5
    dct = (np.cos(np.pi * k_mat * m_mat / nb) * math.sqrt(2.0 / nb)).astype(np.float32)
    cep = log_sp_norm @ dct.T

    active = feat["rms_db"] > -50.0
    w = max(12, int(round(0.85 / feat["hop_s"])))
    if n < 2 * w + 1 or int(active.sum()) < 24:
        return _check("voice_consistency", COMPLETED, method, {"active_frames": int(active.sum()), "shifts": 0},
                      [], lim, "Insufficient active speech frames for boundary comparison.", thresholds)

    # Vectorized cumulative prefix sums for O(n) window means on active frames
    act_f = active.astype(np.float64)[:, None]
    cep_act = np.where(act_f > 0, cep.astype(np.float64), 0.0)
    cs_c = np.vstack([np.zeros((1, 13)), np.cumsum(cep_act, axis=0)])
    cs_a = np.concatenate([[0], np.cumsum(active.astype(np.int64))])

    idx = np.arange(w, n - w + 1)
    c1_n = cs_a[idx] - cs_a[idx - w]
    c2_n = cs_a[idx + w] - cs_a[idx]
    valid_pair = (c1_n >= 12) & (c2_n >= 12)
    if not valid_pair.any():
        return _check("voice_consistency", COMPLETED, method, {"active_frames": int(active.sum()), "shifts": 0},
                      [], lim, "0 active-window transition candidate(s).", thresholds)

    v1 = (cs_c[idx] - cs_c[idx - w]) / np.maximum(c1_n[:, None], 1)
    v2 = (cs_c[idx + w] - cs_c[idx]) / np.maximum(c2_n[:, None], 1)
    n1 = np.linalg.norm(v1, axis=1)
    n2 = np.linalg.norm(v2, axis=1)
    cos_d = np.where(valid_pair & (n1 > 1e-6) & (n2 > 1e-6),
                     1.0 - np.sum(v1 * v2, axis=1) / np.maximum(n1 * n2, 1e-9), 0.0)

    med_d = float(np.median(cos_d[valid_pair]))
    spread_d = 1.4826 * float(np.median(np.abs(cos_d[valid_pair] - med_d)))
    thr_d = max(0.45, med_d + 3.5 * spread_d)

    taken: List[int] = []
    findings: List[Dict[str, Any]] = []
    for j in np.argsort(-cos_d):
        if not valid_pair[j] or float(cos_d[j]) < thr_d:
            continue
        k0 = int(idx[j])
        if any(abs(k0 - u) < w for u in taken):
            continue
        # Peak-pick local maximum within +/- 0.3s
        lo = max(0, j - 18)
        hi = min(len(cos_d), j + 19)
        if float(cos_d[j]) < float(np.max(cos_d[lo:hi])) - 1e-6:
            continue
        taken.append(k0)
        t_pt = float(feat["times"][k0])
        findings.append(_finding(
            "voice_consistency", "VOICE_CHANNEL_SHIFT", WEAK,
            f"Anonymous voice/spectral-envelope profile shifts at {t_pt:.2f} s (cosine distance {cos_d[j]:.2f}). "
            "Natural speaker turns or vocal emphasis can cause this; requires corroboration with waveform, noise floor, "
            "or spectral continuity checks before raising forensic concern.",
            t_start=t_pt, t_end=t_pt, metric_name="voice_cos_dist", metric_value=round(float(cos_d[j]), 3),
            threshold=round(thr_d, 3)))
        if len(findings) >= 12:
            break

    findings.sort(key=lambda f: f["t_start"] or 0.0)
    meas = {"active_frames": int(active.sum()), "shifts": len(findings), "adaptive_threshold": round(thr_d, 3)}
    return _check("voice_consistency", COMPLETED, method, meas, findings, lim,
                  f"{len(findings)} anonymous voice/channel transition(s) (weak context unless corroborated).",
                  thresholds)


def check_av_sync(path: str, meta: Dict[str, Any], reference: Optional[Dict[str, Any]]) -> Dict[str, Any]:
    lim = ["Shared sounds show the offset between two clocks; they do not show who was where, and an offset is not "
           "an editing indicator.", "Stream-timing A/V checks of video files are in the main forensic examination "
           "(T09)."]
    if not reference:
        why = ("No reference recording was supplied." if int(meta.get("video_streams") or 0) else
               "Audio-only recording and no reference recording was supplied.")
        return _check("av_sync", NOT_EXAMINED, "services.audio.av_alignment onset cross-correlation (not run).",
                      {}, [], lim, f"Not examined: {why}")
    try:
        from services.audio import av_alignment

        res = av_alignment.align_files(reference["file_path"], path)
    except Exception as exc:
        return _check("av_sync", FAILED, "services.audio.av_alignment onset cross-correlation.", {}, [], lim,
                      f"Alignment failed: {exc}")
    finding = _finding("av_sync", "REFERENCE_OFFSET", INFO,
                       f"Offset to reference {reference['source_id']}: {res.get('offset_s')} s "
                       f"(+/- {res.get('uncertainty_s')} s), verdict {res.get('verdict')}. Measurement only.")
    return _check("av_sync", COMPLETED, res.get("method", "onset-envelope cross-correlation"),
                  {"reference_source_id": reference["source_id"], **res}, [finding], lim,
                  f"Offset {res.get('offset_s')} s, verdict {res.get('verdict')}.",
                  {"min_corr": av_alignment.MIN_CORR, "min_ratio": av_alignment.MIN_RATIO, "min_z": av_alignment.MIN_Z})


def _not_available_checks() -> List[Dict[str, Any]]:
    return [
        _check("enf", NOT_IMPLEMENTED, "Not implemented.", {}, [],
               ["ENF analysis needs a reference grid-frequency database and a validated extractor; neither exists in "
                "TRACE-AI."], "Not implemented: electrical network frequency analysis is not available."),
        _check("spoofing", NOT_EXAMINED, "Not examined: no approved model.", {}, [],
               ["Replay, synthetic-speech and voice-conversion detection need a trained model (for example AASIST); "
                "none is installed or approved. No score is produced or implied."],
               "Not examined: replay, synthetic speech and voice conversion were not screened."),
    ]


# =========================================================================================================
# Aggregation
# =========================================================================================================
def _anchors(f: Dict[str, Any]) -> List[Tuple[float, float]]:
    if f["t_start"] is None:
        return []
    if f["kind"] == "DIGITAL_SILENCE_RUN":
        return [(f["t_start"], f["t_start"]), (f["t_end"], f["t_end"])]
    if f["kind"] == "DUPLICATED_SEGMENT":
        p = f["pair"]
        return [(p["first"][0], p["first"][0]), (p["first"][1], p["first"][1]),
                (p["second"][0], p["second"][0]), (p["second"][1], p["second"][1])]
    return [(f["t_start"], f["t_end"])]


def _clusters(findings: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    pts = []
    for idx, f in enumerate(findings):
        if STRENGTH_ORDER[f["strength"]] < STRENGTH_ORDER[WEAK]:
            continue
        for a, b in _anchors(f):
            pts.append((a, b, idx))
    pts.sort()
    clusters: List[Dict[str, Any]] = []
    for a, b, idx in pts:
        if b - a > MAX_ANCHOR_SPAN_S:                               # imprecise: its own cluster, never merged
            clusters.append({"t_start": a, "t_end": b, "members": {idx}, "wide": True})
            continue
        last = next((c for c in reversed(clusters) if not c.get("wide")), None)
        if last is not None and a - last["t_end"] <= CORROBORATION_S:
            last["t_end"] = max(last["t_end"], b)
            last["members"].add(idx)
        else:
            clusters.append({"t_start": a, "t_end": b, "members": {idx}})
    for c in clusters:
        fams: Dict[str, str] = {}
        for idx in c["members"]:
            f = findings[idx]
            if STRENGTH_ORDER[f["strength"]] > STRENGTH_ORDER.get(fams.get(f["family"], INFO), 0) or f["family"] not in fams:
                fams[f["family"]] = f["strength"]
        c["families"] = fams
        c["moderate_families"] = sorted(k for k, v in fams.items() if STRENGTH_ORDER[v] >= 2)
        # Escalate corroboration only when a moderate indicator is joined by another family OR >= 3 distinct
        # independent weak acoustic families converge inside the same 0.3 s boundary window.
        c["corroborated"] = (len(fams) >= 2 and bool(c["moderate_families"])) or (len(fams) >= 3)
    clusters.sort(key=lambda c: c["t_start"])
    return clusters


def assess(checks: List[Dict[str, Any]]) -> Dict[str, Any]:
    findings = [f for c in checks for f in c["findings"]]
    clusters = _clusters(findings)
    strong_fams = sorted({f["family"] for f in findings if f["strength"] == STRONG})
    moderate_fams = sorted({f["family"] for f in findings if STRENGTH_ORDER[f["strength"]] >= 2})
    double = [c for c in clusters if len(c["moderate_families"]) >= 2]
    corroborated = [c for c in clusters if c["corroborated"]]
    reasons: List[str] = []
    if double:
        key = HIGH_CONCERN
        for c in double[:5]:
            reasons.append(f"At {c['t_start']:.2f}-{c['t_end']:.2f} s, independent checks coincide: "
                           + ", ".join(f"{FAMILY_TITLES[k].lower()} ({v})" for k, v in sorted(c["families"].items())))
    elif len(strong_fams) >= 2:
        key = HIGH_CONCERN
        reasons.append("Strong indicators from different checks: " + ", ".join(FAMILY_TITLES[k].lower() for k in strong_fams))
    elif strong_fams and corroborated:
        key = HIGH_CONCERN
        reasons.append(f"Strong indicator ({FAMILY_TITLES[strong_fams[0]].lower()}) plus a corroborated boundary at "
                       f"{corroborated[0]['t_start']:.2f} s.")
    elif strong_fams or len(moderate_fams) >= 2 or corroborated:
        key = POTENTIAL_TAMPERING
        for f in findings:
            if f["strength"] == STRONG:
                reasons.append(f"Strong indicator: {f['explanation']}")
        if len(moderate_fams) >= 2:
            reasons.append("Moderate indicators from different checks: "
                           + ", ".join(FAMILY_TITLES[k].lower() for k in moderate_fams))
        for c in corroborated[:5]:
            reasons.append(f"At {c['t_start']:.2f}-{c['t_end']:.2f} s a moderate indicator is corroborated by "
                           "another check: " + ", ".join(f"{FAMILY_TITLES[k].lower()} ({v})"
                                                         for k, v in sorted(c["families"].items())))
    else:
        key = NO_ANOMALY
        mods = [f for f in findings if f["strength"] == MODERATE]
        weak = [f for f in findings if f["strength"] == WEAK]
        if mods:
            reasons.append(f"{len(mods)} uncorroborated moderate observation(s) in one check only "
                           f"({', '.join(sorted({FAMILY_TITLES[f['family']].lower() for f in mods}))}); listed for review.")
        if weak:
            reasons.append(f"{len(weak)} weak observation(s), none corroborated; listed for review.")
        if not mods and not weak:
            reasons.append("No check reported an indicator above its threshold.")
        reasons.append("Compression and transmission effects (codec, bit rate, band limitation) are not counted as "
                       "manipulation.")
    intervals = []
    for c in clusters:
        if not (c["moderate_families"] or len(c["families"]) >= 2):
            continue
        members = [findings[i] for i in sorted(c["members"])]
        top = max((f["strength"] for f in members), key=lambda s: STRENGTH_ORDER[s])
        intervals.append({"t_start": _r(c["t_start"]), "t_end": _r(c["t_end"]), "max_strength": top,
                          "corroborated": len(c["families"]) >= 2,
                          "checks": sorted(c["families"].keys()),
                          "description": "; ".join(sorted({f["kind"] for f in members}))})
    dup_pairs = [f["pair"] | {"strength": f["strength"], "sample_identical": f.get("sample_identical")}
                 for f in findings if f["kind"] == "DUPLICATED_SEGMENT"]
    return {"assessment": key, "assessment_label": ASSESSMENT_LABELS[key],
            "assessment_meaning": ASSESSMENT_MEANING_AUDIO[key], "assessment_reasons": reasons,
            "suspicious_intervals": intervals, "duplicate_pairs": dup_pairs, "rules": ASSESSMENT_RULES}


# =========================================================================================================
# Main entry point
# =========================================================================================================
def _inconclusive(reason: str) -> Dict[str, Any]:
    return {"assessment": ASSESS_INCONCLUSIVE, "assessment_label": ASSESSMENT_LABELS[ASSESS_INCONCLUSIVE],
            "assessment_meaning": ASSESSMENT_MEANING_AUDIO[ASSESS_INCONCLUSIVE], "assessment_reasons": [reason],
            "suspicious_intervals": [], "duplicate_pairs": [], "rules": ASSESSMENT_RULES}


def analyse_file(path: str | Path, reference: Optional[Dict[str, Any]] = None,
                 use_vad: bool = True) -> Dict[str, Any]:
    """Run every check on one file (read-only) and aggregate. No database access."""
    path = str(path)
    meta = probe_container(path)
    checks: List[Dict[str, Any]] = []
    limitations = list(GENERAL_LIMITATIONS)
    out: Dict[str, Any] = {"container": meta}
    if not meta.get("ok") or not meta.get("audio_streams"):
        reason = meta.get("error") or "The file has no audio stream."
        checks.append(_check("metadata", FAILED if not meta.get("ok") else COMPLETED, "PyAV container probe.",
                             {k: v for k, v in meta.items() if k != "ok"}, [], [], reason))
        out.update(checks=checks + _not_available_checks(), limitations=limitations, **_inconclusive(reason))
        return out
    native = int(meta.get("sample_rate") or 0) or 16000
    sr = min(native, MAX_ANALYSIS_RATE)
    x, dinfo = decode_mono(path, sr)
    if x is None:
        reason = f"Audio could not be decoded ({dinfo.get('error')})."
        checks.append(check_metadata(meta, 0.0, dinfo))
        out.update(checks=checks + _not_available_checks(), limitations=limitations, **_inconclusive(reason))
        return out
    duration = len(x) / sr
    checks.append(check_metadata(meta, duration, dinfo))
    out.update(analysis_rate_hz=sr, decoded_duration_s=round(duration, 3))
    if sr < native:
        limitations.append(f"Analysed at {sr} Hz (native {native} Hz).")
    if dinfo.get("truncated"):
        limitations.append(f"Only the first {MAX_ANALYSIS_S / 60:.0f} min were examined.")
    feat = frame_features(x, sr)
    active_share = float(np.mean(feat["rms_db"] > SILENT_DBFS)) if feat.get("n") else 0.0
    overall_dbfs = float(_db(np.mean(x.astype(np.float64) ** 2)))
    out["level"] = {"rms_dbfs": _r(overall_dbfs, 1), "peak": _r(float(np.max(np.abs(x))), 4),
                    "active_frame_share": _r(active_share, 3),
                    "clipped_share": _r(float(np.mean(np.abs(x) >= 0.999)), 5)}
    pending = [c for c in ("discontinuity", "noise_floor", "spectral", "voice_consistency", "digital_silence", "duplicate")]
    if duration < MIN_DURATION_S or active_share < MIN_ACTIVE_SHARE:
        reason = (f"Recording is {duration:.2f} s long (minimum {MIN_DURATION_S} s)." if duration < MIN_DURATION_S
                  else f"Only {active_share * 100:.0f} % of frames are above {SILENT_DBFS:.0f} dBFS: too little "
                       "signal to examine.")
        for key in pending:
            checks.append(_check(key, INCONCLUSIVE, "Not run.", {}, [], [], reason))
        out.update(checks=checks + _not_available_checks(), limitations=limitations, **_inconclusive(reason))
        return out
    codec = str(meta.get("codec") or "").lower()
    lossless = codec.startswith(LOSSLESS_PREFIXES)
    regions, vad = speech_regions_for(path) if use_vad else ([], {"available": False, "error": "disabled"})
    out["voice_activity"] = vad
    times = feat["times"]
    nonspeech = np.ones(len(times), bool)
    for a, b in regions:
        nonspeech &= ~((times >= a - 0.1) & (times <= b + 0.1))
    cutoff = _cutoff_per_frame(feat["band_db"], feat["band_edges_hz"])
    act = nonspeech & (feat["rms_db"] > SILENT_DBFS)
    global_cutoff = float(np.median(cutoff[act])) if act.any() else float(sr / 2)
    centres = (feat["band_edges_hz"][:-1] + feat["band_edges_hz"][1:]) / 2
    band_sel = (centres >= 100.0) & (centres <= global_cutoff)
    if band_sel.sum() < 4:
        band_sel = centres >= 0
    nf_sel = (centres >= 100.0) & (centres <= max(1000.0, global_cutoff / 2.0))
    if nf_sel.sum() < 4:
        nf_sel = band_sel
    nf_db = np.median(feat["band_db"][:, nf_sel], axis=1)
    checks.append(check_discontinuities(x, sr))
    checks.append(check_noise_floor(feat, nonspeech, nf_db, vad.get("available", False)))
    checks.append(check_spectral(feat, nonspeech, nf_db, band_sel, cutoff, global_cutoff, codec))
    checks.append(check_voice_consistency(feat, sr))
    checks.append(check_digital_silence(x, sr, codec, lossless))
    checks.append(check_duplicates(x, sr, global_cutoff))
    checks.extend(_not_available_checks())
    checks.append(check_av_sync(path, meta, reference))
    if not vad.get("available"):
        limitations.append("Voice-activity detection unavailable: " + str(vad.get("error", "")))
    out.update(checks=checks, limitations=limitations, **assess(checks))
    return out


def examine_audio(source_id: str, case_id: str, reference_source_id: Optional[str] = None,
                  actor: str = ACTOR, use_vad: bool = True) -> Dict[str, Any]:
    """Gatekeeper-authorised, read-only audio integrity examination of one registered source.

    Returns the report dict (also persisted as JSON). If the Gatekeeper refuses, returns
    ``{"status": "REFUSED", ...}`` and nothing is analysed or written.
    """
    from services.gatekeeper import gatekeeper as GK
    from storage import db_manager

    started = time.perf_counter()
    dec = GK.authorize_operation(source_id, OPERATION, case_id=case_id)
    if not dec.allowed:
        return {"status": "REFUSED", "source_id": source_id, "case_id": case_id, "gatekeeper_state": dec.state,
                "reason": dec.reason, "assessment": None,
                "note": "The Gatekeeper refused the operation; no analysis was run."}
    src = db_manager.get_source_by_id(source_id) or {}
    path = Path(src.get("file_path", ""))
    sha_before = str(dec.details.get("sha256") or _sha256(path))
    reference = None
    ref_note = ""
    if reference_source_id:
        rdec = GK.authorize_operation(reference_source_id, OPERATION, case_id=case_id)
        if rdec.allowed:
            reference = db_manager.get_source_by_id(reference_source_id)
        else:
            ref_note = f"Reference {reference_source_id} refused by the Gatekeeper: {rdec.reason}"
    result = analyse_file(path, reference=reference, use_vad=use_vad)
    if ref_note:
        result["limitations"].append(ref_note)
    sha_after = _sha256(path)
    registered = str(src.get("sha256_hash") or "")
    hash_ok = sha_after == sha_before and (not registered or registered.lower() == sha_after.lower())
    incident = None
    if not hash_ok:
        incident = GK.escalate_hash_mismatch(source_id=source_id, expected_sha256=registered or sha_before,
                                             actual_sha256=sha_after, stage=f"POST:{OPERATION}", case_id=dec.case_id,
                                             reason="SHA-256 changed during audio examination")
    created = datetime.now()
    report = {
        "engine": ENGINE, "engine_version": ENGINE_VERSION, "status": "COMPLETED",
        "created_at": _now_iso(), "source_id": source_id, "case_id": dec.case_id,
        "source_name": src.get("source_name", path.name), "modality": src.get("modality", ""),
        "source_sha256_registered": registered, "sha256_before": sha_before, "sha256_after": sha_after,
        "hash_status": "MATCH" if hash_ok else "MISMATCH", "hash_note": HASH_NOTE,
        "hash_incident": incident, "gatekeeper": {"allowed": True, "state": dec.state, "reason": dec.reason},
        "original_modified": False, **result,
        "not_examined": [{"check": c["title"], "status": c["status"], "reason": c["summary"]}
                         for c in result["checks"] if c["status"] in (NOT_EXAMINED, NOT_IMPLEMENTED, INCONCLUSIVE,
                                                                      FAILED)],
        "duration_s": round(time.perf_counter() - started, 2),
    }
    folder = _outputs_dir()
    folder.mkdir(parents=True, exist_ok=True)
    out = folder / f"{_safe(source_id)}_{created.strftime('%Y%m%d_%H%M%S_%f')}.json"
    tmp = out.with_name(out.name + ".tmp")
    tmp.write_text(json.dumps(report, indent=1, default=str), encoding="utf-8")
    os.replace(tmp, out)
    report_sha = _sha256(out)
    report["report_path"], report["report_sha256"] = str(out), report_sha
    details = (f"report={out.name}; report_sha256={report_sha}; assessment={report['assessment']}; "
               f"hash={report['hash_status']}; engine={ENGINE_VERSION}")
    db_manager.log_investigator_action("Audio integrity examination", "Evidence Source", source_id, details)
    report["custody_event_id"] = GK.record_custody_event(dec.case_id, source_id, actor, CUSTODY_ACTION,
                                                         sha256_before=sha_before, sha256_after=sha_after,
                                                         details=details)
    return report


# =========================================================================================================
# Stored reports and append-only reviewer notes
# =========================================================================================================
def list_reports(source_id: str, case_id: str) -> List[Dict[str, Any]]:
    """Stored reports for one source of one case, newest first."""
    folder = _outputs_dir()
    if not folder.is_dir():
        return []
    out = []
    for p in sorted(folder.glob(f"{_safe(source_id)}_*.json"), reverse=True):
        try:
            rep = json.loads(p.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue
        if rep.get("source_id") == source_id and rep.get("case_id") == case_id:
            rep["report_path"] = str(p)
            out.append(rep)
    return out


def _notes_path(report_path: str | Path) -> Path:
    p = Path(report_path)
    return p.with_name(p.stem + ".reviewer_notes.jsonl")


def add_reviewer_note(report_path: str | Path, case_id: str, reviewer_name: str, note: str) -> Dict[str, Any]:
    """Append a reviewer note next to a report (append-only JSON lines). The name is self-declared."""
    from storage import db_manager

    p = Path(report_path)
    if p.parent.resolve() != _outputs_dir().resolve() or not p.is_file():
        raise ValueError("Not an audio examination report.")
    rep = json.loads(p.read_text(encoding="utf-8"))
    if rep.get("case_id") != case_id:
        raise PermissionError("Report belongs to another case.")
    if not note.strip():
        raise ValueError("Empty note.")
    entry = {"timestamp": _now_iso(), "reviewer_name": reviewer_name.strip()[:80] or "(not given)",
             "reviewer_identity": "self-declared name, not authenticated", "note": note.strip()[:4000],
             "report_file": p.name, "report_sha256": _sha256(p), "source_id": rep.get("source_id")}
    with open(_notes_path(p), "a", encoding="utf-8") as f:
        f.write(json.dumps(entry) + "\n")
    db_manager.log_investigator_action("Audio examination reviewer note", "Evidence Source", str(rep.get("source_id")),
                                       f"report={p.name}; reviewer (self-declared)={entry['reviewer_name']}")
    return entry


def read_reviewer_notes(report_path: str | Path) -> List[Dict[str, Any]]:
    p = _notes_path(report_path)
    if not p.is_file():
        return []
    out = []
    for line in p.read_text(encoding="utf-8").splitlines():
        try:
            out.append(json.loads(line))
        except ValueError:
            continue
    return out


def compare_audio_to_reference(
    orig_path: str | Path,
    alt_path: str | Path,
    out_diff_png: Optional[str | Path] = None,
) -> Dict[str, Any]:
    """Diagnostic differential waveform & Mel-spectrogram comparison when an original reference is available."""
    import cv2
    import torch
    import torchaudio

    sr = 16000
    xo, err_o = decode_mono(orig_path, sr)
    xa, err_a = decode_mono(alt_path, sr)
    if xo is None or xa is None:
        return {"available": False, "error": err_o or err_a or "Unable to decode both audio files"}

    n_common = min(len(xo), len(xa))
    diff_sig = np.abs(xa[:n_common] - xo[:n_common])
    win = max(1, int(0.10 * sr))
    nb = n_common // win
    intervals: List[Dict[str, Any]] = []
    block_rms = np.array([float(np.sqrt(np.mean(diff_sig[i * win: (i + 1) * win] ** 2))) for i in range(nb)], dtype=np.float32) if nb else np.zeros(0, dtype=np.float32)
    orig_blk_rms = np.array([float(np.sqrt(np.mean(xo[i * win: (i + 1) * win] ** 2))) for i in range(nb)], dtype=np.float32) if nb else np.zeros(0, dtype=np.float32)

    cur_start: Optional[int] = None
    for i, rv in enumerate(block_rms):
        changed = rv >= 0.004
        if changed and cur_start is None:
            cur_start = i
        elif not changed and cur_start is not None:
            if intervals and (cur_start * 0.10 - intervals[-1]["t_end"]) <= 0.30:
                intervals[-1]["t_end"] = round(i * 0.10, 2)
                intervals[-1]["peak_diff_rms"] = round(max(intervals[-1]["peak_diff_rms"], float(np.max(block_rms[cur_start:i]))), 4)
            else:
                intervals.append({
                    "t_start": round(cur_start * 0.10, 2),
                    "t_end": round(i * 0.10, 2),
                    "peak_diff_rms": round(float(np.max(block_rms[cur_start:i])), 4),
                })
            cur_start = None
    if cur_start is not None and nb > cur_start:
        intervals.append({
            "t_start": round(cur_start * 0.10, 2),
            "t_end": round(nb * 0.10, 2),
            "peak_diff_rms": round(float(np.max(block_rms[cur_start:nb])), 4),
        })

    diff_png_str = ""
    mean_mel_diff_db = 0.0
    max_mel_diff_db = 0.0
    if n_common >= int(0.25 * sr):
        mel_tx = torchaudio.transforms.MelSpectrogram(sample_rate=sr, n_fft=1024, hop_length=256, n_mels=64)
        to_db = torchaudio.transforms.AmplitudeToDB(top_db=80)
        mo = to_db(mel_tx(torch.from_numpy(xo[:n_common]).unsqueeze(0)) + 1e-9).squeeze(0).numpy()
        ma = to_db(mel_tx(torch.from_numpy(xa[:n_common]).unsqueeze(0)) + 1e-9).squeeze(0).numpy()
        mdiff = np.abs(ma - mo)
        mean_mel_diff_db = round(float(np.mean(mdiff)), 2)
        max_mel_diff_db = round(float(np.max(mdiff)), 2)

        if out_diff_png:
            out_p = Path(out_diff_png)
            out_p.parent.mkdir(parents=True, exist_ok=True)
            w_px = 1000
            h_wave, h_spec = 120, 200
            # Top panel: |Altered - Original| amplitude residual
            w_canvas = np.full((h_wave, w_px, 3), (15, 23, 42), dtype=np.uint8)
            step = max(1, n_common // w_px)
            max_r = max(float(np.max(diff_sig)), 0.05)
            for px in range(w_px):
                seg = diff_sig[px * step: (px + 1) * step]
                if seg.size:
                    pk = float(np.max(seg))
                    bar = int((pk / max_r) * (h_wave - 24))
                    col = (68, 68, 239) if pk > 0.01 else (56, 189, 248)
                    cv2.line(w_canvas, (px, h_wave - 8), (px, max(18, h_wave - 8 - bar)), col, 1)
            cv2.putText(w_canvas, "|Altered - Original| Waveform Residual", (10, 16), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (226, 232, 240), 1)
            # Bottom panel: Differential Mel-Spectrogram
            norm_m = np.clip((mdiff[::-1, :] / max(float(np.percentile(mdiff, 99)), 6.0)) * 255.0, 0, 255).astype(np.uint8)
            s_canvas = cv2.resize(cv2.applyColorMap(norm_m, cv2.COLORMAP_INFERNO), (w_px, h_spec))
            cv2.putText(s_canvas, f"Mel-Spectrogram Differential |Alt - Orig| (0-8 kHz) | mean={mean_mel_diff_db:.1f} dB", (10, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (248, 250, 252), 1)
            combined = np.vstack([w_canvas, s_canvas])
            cv2.imwrite(str(out_p), combined)
            diff_png_str = str(out_p)

    return {
        "available": True,
        "duration_orig_s": round(len(xo) / sr, 3),
        "duration_alt_s": round(len(xa) / sr, 3),
        "duration_delta_s": round((len(xa) - len(xo)) / sr, 3),
        "mean_waveform_diff_rms": round(float(np.mean(block_rms)) if len(block_rms) else 0.0, 5),
        "max_waveform_diff_rms": round(float(np.max(block_rms)) if len(block_rms) else 0.0, 5),
        "mean_mel_diff_db": mean_mel_diff_db,
        "max_mel_diff_db": max_mel_diff_db,
        "altered_intervals": intervals,
        "diff_spectrogram_path": diff_png_str,
        "note": "Reference comparison highlights acoustic delta against the supplied original; blind tampering verdicts remain separate.",
    }

