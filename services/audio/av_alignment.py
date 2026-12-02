"""Align two recordings of the same scene by their sound (X-TIME / AV-SYNC across devices).

A CCTV file's soundtrack and a separate phone or recorder file have independent clocks. When both
heard the same sounds, the time offset between them can be measured: each soundtrack becomes an
onset envelope (rises in loudness, 10 ms steps); the envelopes are cross-correlated within
``max_offset_s``, and the peak gives the offset. The result says how sure it is:

  - uncertainty: half the width of the correlation peak at 80 % of its height (at least 10 ms);
  - peak correlation (0-1), peak ratio (peak / best value at least 1 s away from it) and how far the
    peak stands out from all other lags (robust z-score).

Only lags where the recordings overlap by at least half the shorter one are considered: short
overlaps produce chance correlations. Only a CLEAR result (correlation >= 0.25, ratio >= 1.5 and
z-score >= 8) is proposed. A proposal is never
applied automatically: the investigator decides, and the decision is audited. Common sounds
prove only that both devices heard the same sounds, not who was where.
"""
from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, Optional

import numpy as np

RATE = 16000
HOP = 160                      # 10 ms
ENV_RATE = RATE // HOP         # 100 envelope values per second
MIN_CORR, MIN_RATIO, MIN_Z = 0.25, 1.5, 8.0
MIN_OVERLAP_SHARE = 0.5        # lags overlapping less than half the shorter recording are not considered
NOTE = ("Measured from sounds both recordings contain. A proposal is applied only if you accept it, and the "
        "uncertainty is recorded. Shared sounds show the clocks' offset, not who was where.")


def _decode(path: str | Path) -> np.ndarray:
    from faster_whisper.audio import decode_audio

    return decode_audio(str(path), sampling_rate=RATE)


def onset_envelope(samples: np.ndarray) -> np.ndarray:
    n = len(samples) // HOP
    if n < 2:
        return np.zeros(0, dtype=np.float64)
    frames = samples[: n * HOP].astype(np.float64).reshape(n, HOP)
    energy = np.log10(np.mean(frames ** 2, axis=1) + 1e-10)
    onset = np.maximum(np.diff(energy, prepend=energy[0]), 0.0)
    std = onset.std()
    return (onset - onset.mean()) / std if std > 0 else onset * 0.0


def estimate_offset(reference: np.ndarray, other: np.ndarray, max_offset_s: float = 600.0) -> Dict[str, Any]:
    """Offset in seconds such that other_time + offset = reference_time, with its quality."""
    a, b = onset_envelope(reference), onset_envelope(other)
    if len(a) < ENV_RATE * 2 or len(b) < ENV_RATE * 2:
        return {"verdict": "TOO_SHORT", "offset_s": None, "detail": "each recording needs at least 2 s of sound"}
    size = 1 << int(np.ceil(np.log2(len(a) + len(b))))
    corr = np.fft.irfft(np.fft.rfft(a, size) * np.conj(np.fft.rfft(b, size)), size)
    lags = np.concatenate([np.arange(0, len(a)), np.arange(-(len(b) - 1), 0)])
    values = np.concatenate([corr[: len(a)], corr[size - (len(b) - 1):]])
    limit = int(max_offset_s * ENV_RATE)
    keep = np.abs(lags) <= limit
    lags, values = lags[keep], values[keep]
    overlap = (np.minimum(len(a), len(b) + lags) - np.maximum(0, lags)).astype(np.float64)
    valid = overlap >= max(ENV_RATE * 2, MIN_OVERLAP_SHARE * min(len(a), len(b)))
    if not valid.any():
        return {"verdict": "NO_OVERLAP", "offset_s": None, "detail": "the recordings cannot overlap within the limit"}
    lags, values, overlap = lags[valid], values[valid], overlap[valid]
    norm = values / overlap                                        # mean product of z-scores = correlation
    best = int(np.argmax(norm))
    peak = float(norm[best])
    away = np.abs(lags - lags[best]) >= ENV_RATE                   # at least 1 s from the peak
    second = float(norm[away].max()) if away.any() else 0.0
    ratio = peak / second if second > 0 else float("inf")
    order = np.argsort(lags)
    s_lags, s_norm = lags[order], norm[order]
    i = int(np.searchsorted(s_lags, lags[best]))
    lo = hi = i
    while lo > 0 and s_norm[lo - 1] >= 0.8 * peak:
        lo -= 1
    while hi < len(s_norm) - 1 and s_norm[hi + 1] >= 0.8 * peak:
        hi += 1
    uncertainty = max(1.0 / ENV_RATE, (s_lags[hi] - s_lags[lo]) / 2.0 / ENV_RATE)
    median = float(np.median(norm))
    spread = 1.4826 * float(np.median(np.abs(norm - median))) or 1e-9
    peak_z = (peak - median) / spread
    clear = peak >= MIN_CORR and ratio >= MIN_RATIO and peak_z >= MIN_Z
    return {"verdict": "CLEAR" if clear else "WEAK", "offset_s": round(float(lags[best]) / ENV_RATE, 2),
            "uncertainty_s": round(float(uncertainty), 2), "peak_correlation": round(peak, 3),
            "peak_ratio": round(float(min(ratio, 99.0)), 2), "peak_z": round(float(min(peak_z, 999.0)), 1),
            "method": "onset-envelope cross-correlation, 10 ms",
            "detail": "" if clear else "no single offset stands out; the recordings may not share sounds"}


def align_files(reference_path: str | Path, other_path: str | Path, max_offset_s: float = 600.0) -> Dict[str, Any]:
    return estimate_offset(_decode(reference_path), _decode(other_path), max_offset_s=max_offset_s)


def proposed_start(reference_start: Optional[str], offset_s: Optional[float]) -> Optional[str]:
    """The other recording's start on the reference's clock: reference start + offset (ISO, milliseconds)."""
    from datetime import datetime, timedelta

    if not reference_start or offset_s is None:
        return None
    try:
        start = datetime.fromisoformat(reference_start.strip())
    except ValueError:
        return None
    return (start + timedelta(seconds=float(offset_s))).isoformat(sep=" ", timespec="milliseconds")
