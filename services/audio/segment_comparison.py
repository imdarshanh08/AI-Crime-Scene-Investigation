"""Alerted audio segment inspection and comparison (read-only, pure functions).

What this module does
  - collects the segments that TRACE-AI has already flagged for one recording of one case: rule-based acoustic
    events (``acoustic_events`` table) and the findings, suspicious intervals and repeated-segment pairs of the
    stored audio integrity examination reports (``services/forensics/audio_examination.py``);
  - loads a time window of a recording at its NATIVE sample rate, channel by channel (no downmix). PyAV decodes the
    original file directly; nothing is written. Resampling happens only when the caller asks for a target rate,
    and the result records that it happened and how;
  - computes per-channel measurements on the raw samples (peak, RMS, dBFS, crest factor, clipped share, digital
    zero share, DC offset), a min/max envelope for plotting taken from the real samples, and a linear-frequency
    STFT spectrogram in dB relative to full scale;
  - compares two loaded segments: level differences per channel, and a sample-wise difference ONLY when sample
    rate, channel count and length are identical (otherwise it is refused and the reason is given).

What it does not do
  - It never says whether two segments come from the same source, the same device or the same speaker, and it
    never identifies anyone. A level or spectral difference is a measurement, not proof of editing.
  - There is no "trusted reference" in TRACE-AI. A second recording registered in the same case is just another
    case source; nothing here treats it as known-good.
  - Display normalisation (optional, explicit) changes only what is drawn; every number is computed on the raw
    samples.

No database access and no Streamlit: the caller (``ui/pages/acoustic_forensics.py``) loads events and reports,
runs the Gatekeeper and passes the data in.
"""
from __future__ import annotations

import hashlib
import math
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np

ENGINE = "TRACE-AI audio segment comparison"
ENGINE_VERSION = "1.0.0"
OPERATION = "AUDIO_SEGMENT_COMPARISON"

MODE_SINGLE = "Single segment inspection"
MODE_SAME = "Same-recording segment comparison"
MODE_OTHER = "Comparison with another case source (not a trusted reference)"
MODES = (MODE_SINGLE, MODE_SAME, MODE_OTHER)

MAX_SEGMENT_S = 300.0          # one window is at most 5 min (memory and plotting)
CLIP_LEVEL = 0.999             # same clipped-sample threshold as speech_regions / audio_examination
DB_FLOOR = -120.0              # dBFS floor for log values of silence
BOUNDARY_WIDTH_S = 0.05        # a flagged item narrower than this is a boundary (a point in time), not a span
DEFAULT_CONTEXT_S = 1.0
ENVELOPE_POINTS = 1500         # buckets per channel panel (each bucket keeps the real min and max)
SPEC_N_FFT = 1024
SPEC_HOP = 256

LOSSLESS_PREFIXES = ("pcm_", "flac", "alac", "wavpack", "tta", "ape")

ORIGIN_TITLES = {
    "acoustic_event": "Acoustic event (rule-based label, no model confidence)",
    "integrity_interval": "Integrity examination: suspicious interval",
    "integrity_finding": "Integrity examination: finding",
    "duplicate_copy": "Integrity examination: repeated segment",
    "manual": "Manual time range",
}

LIMITATIONS = [
    "Measurements describe the samples in the chosen windows only. A level, clipping or spectral difference between "
    "two segments is not proof of editing: distance, gain, codec and the environment change them too.",
    "Nothing here indicates whether two segments come from the same source, device or speaker, and nothing "
    "identifies a person.",
    "A second recording of the case is another case source, not a trusted reference; TRACE-AI has no trusted-"
    "reference concept.",
    "Times are seconds from the first decoded sample of each recording (the convention of the other TRACE-AI audio "
    "modules). Recordings are not aligned to each other by this tool.",
    "Lossy codecs (AAC, Opus, MP3) are decoded by FFmpeg (PyAV); their samples are a decoder output, not the "
    "original acoustic signal, and are not guaranteed to match another decoder sample for sample.",
    "Rule-based acoustic event labels carry no model confidence. Integrity findings are indicators for an "
    "examiner, not conclusions. Listen to every segment.",
]


# =========================================================================================================
# Small helpers
# =========================================================================================================
def file_sha256(path: str | Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def _dbfs(value: float) -> Optional[float]:
    if value is None or not math.isfinite(value):
        return None
    return round(max(20.0 * math.log10(value), DB_FLOOR) if value > 0 else DB_FLOOR, 2)


def _r(x: Optional[float], n: int = 4) -> Optional[float]:
    return None if x is None or not math.isfinite(float(x)) else round(float(x), n)


def fmt_time(seconds: Optional[float]) -> str:
    if seconds is None:
        return "-"
    m, s = divmod(max(float(seconds), 0.0), 60)
    return f"{int(m):02d}:{s:06.3f}"


# =========================================================================================================
# Flagged segments (from data the caller has already loaded and case-scoped)
# =========================================================================================================
def _segment(source: Dict[str, Any], case_id: str, origin: str, origin_ref: str, t_start: float, t_end: float,
             label: str, **extra) -> Dict[str, Any]:
    t0, t1 = float(t_start), float(t_end if t_end is not None else t_start)
    if t1 < t0:
        t0, t1 = t1, t0
    seg = {
        "segment_id": f"{origin}:{origin_ref}",
        "origin": origin, "origin_title": ORIGIN_TITLES.get(origin, origin), "origin_ref": origin_ref,
        "t_start": round(t0, 4), "t_end": round(t1, 4), "is_boundary": (t1 - t0) < BOUNDARY_WIDTH_S,
        "label": label, "strength": None, "review_status": None,
        "case_id": case_id, "source_id": str(source.get("source_id", "")),
        "source_name": str(source.get("source_name", "")), "file_path": str(source.get("file_path", "")),
        "registered_sha256": str(source.get("sha256_hash", "") or ""),
    }
    seg.update(extra)
    return seg


def collect_flagged_segments(source: Dict[str, Any], case_id: str, events: Iterable[Dict[str, Any]] = (),
                             reports: Sequence[Dict[str, Any]] = (), report_index: int = 0) -> List[Dict[str, Any]]:
    """Flagged segments of one recording of one case, newest integrity report only (``reports[report_index]``).

    ``events``: rows of ``acoustic_events`` (already filtered by source and case by the caller; rows of another
    source or case are ignored here as well). The whole-recording AMBIENT_NOISE_FLOOR baseline is not a flagged
    segment and is skipped. ``reports``: stored integrity examination reports, newest first.
    """
    sid = str(source.get("source_id", ""))
    out: List[Dict[str, Any]] = []
    for ev in events or ():
        if str(ev.get("source_id")) != sid or (case_id and str(ev.get("investigation_id", case_id)) != case_id):
            continue
        if ev.get("event_label") == "AMBIENT_NOISE_FLOOR" or ev.get("start_sec") is None:
            continue
        out.append(_segment(source, case_id, "acoustic_event", str(ev.get("event_id")), ev["start_sec"],
                            ev.get("end_sec"), str(ev.get("event_label", "")),
                            review_status=ev.get("review_status"), is_impulse=bool(int(ev.get("is_impulse") or 0)),
                            detail=str(ev.get("spectral_summary", "") or "")))
    rep = reports[report_index] if reports and 0 <= report_index < len(reports) else None
    if rep and str(rep.get("source_id")) == sid and (not case_id or rep.get("case_id") == case_id):
        name = Path(str(rep.get("report_path", "report"))).name
        common = {"report_file": name, "report_created_at": rep.get("created_at"),
                  "report_audio_sha256": rep.get("sha256_after")}
        for i, iv in enumerate(rep.get("suspicious_intervals", []) or []):
            if iv.get("t_start") is None:
                continue
            out.append(_segment(source, case_id, "integrity_interval", f"{name}#interval{i + 1}", iv["t_start"],
                                iv.get("t_end"), str(iv.get("description", "")), strength=iv.get("max_strength"),
                                corroborated=iv.get("corroborated"), checks=list(iv.get("checks", [])), **common))
        for chk in rep.get("checks", []) or []:
            for j, f in enumerate(chk.get("findings", []) or []):
                if f.get("t_start") is None:
                    continue
                ref = f"{name}#{chk.get('key')}{j + 1}"
                if f.get("kind") == "DUPLICATED_SEGMENT" and isinstance(f.get("pair"), dict):
                    pair = f["pair"]
                    for part, other in (("first", "second"), ("second", "first")):
                        a, b = pair[part]
                        out.append(_segment(source, case_id, "duplicate_copy", f"{ref}:{part}", a, b,
                                            f"Repeated segment, {part} copy", strength=f.get("strength"),
                                            pair_ref=ref, partner_segment_id=f"duplicate_copy:{ref}:{other}",
                                            sample_identical=f.get("sample_identical"),
                                            detail=str(f.get("explanation", "")), **common))
                    continue
                out.append(_segment(source, case_id, "integrity_finding", ref, f["t_start"], f.get("t_end"),
                                    str(f.get("kind", "")), strength=f.get("strength"),
                                    detail=str(f.get("explanation", "")), **common))
    out.sort(key=lambda s: (s["t_start"], s["origin"], s["segment_id"]))
    return out


def manual_segment(source: Dict[str, Any], case_id: str, t_start: float, t_end: float) -> Dict[str, Any]:
    return _segment(source, case_id, "manual", f"{float(t_start):.3f}-{float(t_end):.3f}", t_start, t_end,
                    "Manual time range")


def window_for(segment: Dict[str, Any], context_s: float = DEFAULT_CONTEXT_S) -> Tuple[float, float]:
    """The window to load: the flagged span plus explicit context on both sides (start clamped at 0)."""
    context_s = max(0.0, float(context_s))
    t0 = max(0.0, float(segment["t_start"]) - context_s)
    t1 = float(segment["t_end"]) + context_s
    if t1 - t0 <= 0:
        raise ValueError("The window has no length: a flagged boundary needs some context before and after it.")
    return t0, t1


# =========================================================================================================
# Decoding (read-only)
# =========================================================================================================
def probe(path: str | Path) -> Dict[str, Any]:
    """First audio stream of a container: codec, native rate, channels, layout, sample format, duration."""
    import av

    out: Dict[str, Any] = {"has_audio": False, "file": Path(path).name}
    with av.open(str(path)) as container:
        if not container.streams.audio:
            return out
        s = container.streams.audio[0]
        cc = s.codec_context
        out.update(has_audio=True, codec=str(cc.name or ""), sample_rate=int(cc.sample_rate or 0),
                   channels=int(cc.channels or 0), layout=str(getattr(cc.layout, "name", "") or ""),
                   sample_format=str(getattr(cc.format, "name", "") or ""),
                   container_duration_s=_r(container.duration / 1_000_000.0) if container.duration else None,
                   lossless=str(cc.name or "").lower().startswith(LOSSLESS_PREFIXES))
    return out


_INT_SCALE = {"s16": 32768.0, "s32": 2147483648.0, "s64": 9223372036854775808.0}


def frame_to_array(frame) -> np.ndarray:
    """One decoded PyAV audio frame -> (channels, samples) float32 in [-1, 1), without resampling or mixing.

    Integer PCM is scaled by its full-scale value (s16 / 32768), unsigned 8-bit is centred at 128; float formats are
    taken as decoded. Interleaved (packed) data is de-interleaved by channel.
    """
    arr = frame.to_ndarray()
    n_ch = int(getattr(frame.layout, "nb_channels", 0) or len(frame.layout.channels) or 1)
    arr = arr.reshape(n_ch, -1) if frame.format.is_planar else arr.reshape(-1, n_ch).T
    name = str(frame.format.name).rstrip("p")
    if name == "u8":
        out = (arr.astype(np.float64) - 128.0) / 128.0
    elif name in _INT_SCALE:
        out = arr.astype(np.float64) / _INT_SCALE[name]
    else:
        out = arr
    return np.ascontiguousarray(out, dtype=np.float32)


def load_segment(path: str | Path, t_start: float, t_end: float, target_rate: Optional[int] = None,
                 max_duration_s: float = MAX_SEGMENT_S) -> Dict[str, Any]:
    """Decode [t_start, t_end) seconds of the first audio stream, every channel kept separate.

    Without ``target_rate`` (or when it equals the native rate) the samples are the decoder's output at the native
    rate, cut by sample index ``round(t * rate)``; for PCM WAV and FLAC these are the stored samples. With a
    different ``target_rate`` every decoded frame from the start of the stream is passed through FFmpeg's
    resampler (libswresample, channel layout kept) and the cut is made on the resampled timeline; the result says so.
    """
    import av

    t_start, t_end = float(t_start), float(t_end)
    if t_start < 0 or not t_end > t_start:
        raise ValueError(f"Invalid window {t_start}-{t_end} s.")
    if t_end - t_start > max_duration_s:
        raise ValueError(f"Window of {t_end - t_start:.1f} s exceeds the {max_duration_s:.0f} s limit.")
    p = Path(path)
    if not p.is_file():
        raise FileNotFoundError(str(path))
    errors: List[Dict[str, Any]] = []
    pieces: List[np.ndarray] = []
    with av.open(str(p)) as container:
        if not container.streams.audio:
            raise ValueError(f"{p.name} has no audio stream.")
        stream = container.streams.audio[0]
        cc = stream.codec_context
        native = int(cc.sample_rate or 0)
        n_ch = int(cc.channels or 1)
        if native <= 0:
            raise ValueError(f"{p.name}: the audio stream declares no sample rate.")
        rate = int(target_rate) if target_rate else native
        resampler = None
        if rate != native:
            resampler = av.AudioResampler(format="fltp", layout=cc.layout, rate=rate)
        s0, s1 = int(round(t_start * rate)), int(round(t_end * rate))
        total, first_time = 0, None

        def _take(arr: np.ndarray) -> None:
            nonlocal total
            n = arr.shape[1]
            lo, hi = max(s0 - total, 0), min(s1 - total, n)
            if hi > lo:
                pieces.append(arr[:, lo:hi])
            total += n

        packets = container.demux(stream)
        done = False
        while not done:
            try:
                packet = next(packets)
            except StopIteration:
                break
            except Exception as exc:                       # demux error: keep what was decoded, say so
                errors.append({"t_s": round(total / rate, 3), "error": str(exc)[:160]})
                break
            try:
                frames = packet.decode()
            except Exception as exc:                       # corrupt packet: note it and continue
                errors.append({"t_s": round(total / rate, 3), "error": str(exc)[:160]})
                continue
            for frame in frames:
                if first_time is None:
                    first_time = frame.time
                if resampler is None:
                    _take(frame_to_array(frame))
                else:
                    frame.pts = None
                    for out in resampler.resample(frame):
                        _take(frame_to_array(out))
                if total >= s1:
                    done = True
                    break
        if resampler is not None and not done:
            try:
                for out in resampler.resample(None):
                    _take(frame_to_array(out))
            except Exception as exc:
                errors.append({"t_s": round(total / rate, 3), "error": f"resampler flush: {exc}"[:160]})
        codec = str(cc.name or "")
        layout = str(getattr(cc.layout, "name", "") or "")
        sample_format = str(getattr(cc.format, "name", "") or "")
    samples = np.concatenate(pieces, axis=1) if pieces else np.zeros((n_ch, 0), dtype=np.float32)
    if samples.shape[1] == 0:
        raise ValueError(f"The window {t_start:.3f}-{t_end:.3f} s lies outside the decoded audio "
                         f"({total / rate:.3f} s).")
    n = int(samples.shape[1])
    return {
        "file": p.name, "path": str(p), "samples": samples, "sample_rate": rate, "native_sample_rate": native,
        "resampled": rate != native,
        "resample_method": (f"FFmpeg libswresample via PyAV, {native} Hz -> {rate} Hz, channel layout kept, "
                            "applied from the start of the stream" if rate != native else ""),
        "channels": int(samples.shape[0]), "layout": layout, "codec": codec, "sample_format": sample_format,
        "lossless": codec.lower().startswith(LOSSLESS_PREFIXES),
        "requested_start_s": round(t_start, 6), "requested_end_s": round(t_end, 6),
        "first_sample": s0, "start_s": s0 / rate, "end_s": (s0 + n) / rate, "n_samples": n,
        "truncated": (s0 + n) < s1, "decoded_until_s": round(total / rate, 6),
        "stream_first_frame_time_s": _r(first_time, 6) if first_time is not None else None,
        "decode_errors": errors,
        "method": "PyAV decode of the original file, read-only; no downmix; float32 scaled to full scale",
    }


# =========================================================================================================
# Measurements (raw samples)
# =========================================================================================================
def segment_stats(samples: np.ndarray, sample_rate: int) -> List[Dict[str, Any]]:
    """Per-channel measurements on the raw samples (never on display-normalised values)."""
    x = np.atleast_2d(np.asarray(samples))
    out = []
    for ch in range(x.shape[0]):
        c = x[ch].astype(np.float64)
        n = int(c.size)
        if n == 0:
            out.append({"channel": ch + 1, "n_samples": 0})
            continue
        peak = float(np.max(np.abs(c)))
        rms = float(np.sqrt(np.mean(c * c)))
        peak_db, rms_db = _dbfs(peak), _dbfs(rms)
        out.append({
            "channel": ch + 1, "n_samples": n, "duration_s": round(n / sample_rate, 6),
            "peak": _r(peak, 6), "peak_dbfs": peak_db, "rms": _r(rms, 6), "rms_dbfs": rms_db,
            "crest_factor_db": _r(peak_db - rms_db, 2) if peak > 0 and rms > 0 else None,
            "clipped_share": _r(float(np.mean(np.abs(c) >= CLIP_LEVEL)), 6),
            "digital_zero_share": _r(float(np.mean(c == 0.0)), 6),
            "dc_offset": _r(float(np.mean(c)), 6),
        })
    return out


def region_stats(audio: Dict[str, Any], segment: Dict[str, Any]) -> List[Dict[str, Any]]:
    """Measurements of the parts of a loaded window: the flagged span (or, for a boundary, the context before and
    after it) and the whole window. Each entry: part, t_start, t_end, stats (per channel, raw samples)."""
    sr, x = audio["sample_rate"], audio["samples"]
    n, w0 = x.shape[1], audio["start_s"]

    def idx(t: float) -> int:
        return int(min(max(round((float(t) - w0) * sr), 0), n))

    a, b = idx(segment["t_start"]), idx(segment["t_end"])
    parts: List[Tuple[str, int, int]] = []
    if segment.get("is_boundary"):
        parts += [("Before the boundary", 0, a), ("After the boundary", b, n)]
    else:
        parts.append(("Flagged span", a, b))
    parts.append(("Whole loaded window", 0, n))
    return [{"part": name, "t_start": round(w0 + lo / sr, 6), "t_end": round(w0 + hi / sr, 6),
             "stats": segment_stats(x[:, lo:hi], sr)} for name, lo, hi in parts if hi > lo]


def envelope(samples: np.ndarray, sample_rate: int, start_s: float = 0.0,
             max_points: int = ENVELOPE_POINTS) -> List[Dict[str, Any]]:
    """Per channel min/max envelope for plotting, computed from the real samples.

    If a channel has at most ``max_points`` samples the samples themselves are returned (min == max == sample).
    Otherwise consecutive buckets of ``k`` samples keep their true minimum and maximum; the last, shorter bucket is
    kept (nothing is dropped). No interpolation and no smoothing.
    Returns one dict per channel: t_start (s, recording time of each bucket's first sample), t_end, min, max,
    bucket_samples, raw (bool).
    """
    x = np.atleast_2d(np.asarray(samples))
    n = x.shape[1]
    max_points = max(1, int(max_points))
    k = 1 if n <= max_points else int(math.ceil(n / max_points))
    out = []
    for ch in range(x.shape[0]):
        c = x[ch]
        if k == 1:
            lo = hi = c.astype(np.float64)
            starts = np.arange(n)
            ends = starts + 1
        else:
            full = (n // k) * k
            body = c[:full].reshape(-1, k)
            lo, hi = body.min(axis=1).astype(np.float64), body.max(axis=1).astype(np.float64)
            starts = np.arange(0, full, k)
            ends = starts + k
            if full < n:
                lo = np.append(lo, float(c[full:].min()))
                hi = np.append(hi, float(c[full:].max()))
                starts, ends = np.append(starts, full), np.append(ends, n)
        out.append({"channel": ch + 1, "t_start": start_s + starts / sample_rate,
                    "t_end": start_s + ends / sample_rate, "min": lo, "max": hi,
                    "first_index": starts, "end_index": ends, "bucket_samples": k, "raw": k == 1})
    return out


def normalise_for_display(samples: np.ndarray, mode: Optional[str] = None) -> Tuple[np.ndarray, float, str]:
    """Display-only scaling. ``mode`` None -> unchanged; "peak" -> divided by the largest absolute sample over all
    channels. Returns (scaled copy, factor applied, note). Measurements must use the raw samples."""
    x = np.asarray(samples)
    if not mode:
        return x, 1.0, "Not normalised: amplitude shown on the full-scale axis (-1 to +1)."
    if mode != "peak":
        raise ValueError(f"Unknown normalisation mode {mode!r}.")
    peak = float(np.max(np.abs(x))) if x.size else 0.0
    if peak <= 0:
        return x, 1.0, "Peak normalisation skipped: the segment is digital silence."
    return (x / peak).astype(np.float32), 1.0 / peak, (
        f"Display only: scaled by {1.0 / peak:.3f} so the largest sample reaches 1.0. Measurements use raw samples.")


def spectrogram(signal: np.ndarray, sample_rate: int, n_fft: int = SPEC_N_FFT, hop: int = SPEC_HOP,
                start_s: float = 0.0) -> Dict[str, Any]:
    """Linear-frequency STFT magnitude in dB relative to full scale (a full-scale sine at a bin centre ~ 0 dB).

    Hann window. A signal shorter than ``n_fft`` is zero-padded to one frame (reported).
    """
    x = np.asarray(signal, dtype=np.float64).reshape(-1)
    padded = len(x) < n_fft
    if padded:
        x = np.pad(x, (0, n_fft - len(x)))
    n_frames = 1 + (len(x) - n_fft) // hop
    idx = np.arange(n_fft)[None, :] + hop * np.arange(n_frames)[:, None]
    win = np.hanning(n_fft)
    mag = np.abs(np.fft.rfft(x[idx] * win, axis=1)) * (2.0 / win.sum())
    db = 20.0 * np.log10(np.maximum(mag, 10 ** (DB_FLOOR / 20.0)))
    return {"db": db.T.astype(np.float32),                       # (freq bins, frames)
            "freqs_hz": np.fft.rfftfreq(n_fft, 1.0 / sample_rate),
            "frame_start_s": start_s + np.arange(n_frames) * hop / sample_rate,
            "frame_s": n_fft / sample_rate, "hop_s": hop / sample_rate, "n_fft": n_fft, "hop": hop,
            "zero_padded": padded, "unit": "dB re full scale", "window": "Hann"}


def spectrogram_cells(spec: Dict[str, Any], max_time_bins: int = 100, max_freq_bins: int = 48) -> List[Dict[str, Any]]:
    """Rectangles for a heatmap: adjacent frames / bins are pooled by their MAXIMUM (no value is invented, peaks
    stay visible). Each cell: t0, t1 (s), f0, f1 (Hz), db."""
    db = spec["db"]
    n_f, n_t = db.shape
    kt = max(1, int(math.ceil(n_t / max_time_bins)))
    kf = max(1, int(math.ceil(n_f / max_freq_bins)))
    freqs, starts = spec["freqs_hz"], spec["frame_start_s"]
    df = float(freqs[1] - freqs[0]) if len(freqs) > 1 else 0.0
    cells = []
    for i in range(0, n_t, kt):
        t0 = float(starts[i])
        t1 = float(starts[min(i + kt, n_t) - 1] + spec["hop_s"])
        for j in range(0, n_f, kf):
            block = db[j:j + kf, i:i + kt]
            cells.append({"t0": t0, "t1": t1, "f0": float(freqs[j] - df / 2 if j else 0.0),
                          "f1": float(freqs[min(j + kf, n_f) - 1] + df / 2), "db": float(block.max())})
    return cells


# =========================================================================================================
# Comparison
# =========================================================================================================
def compare_pair(a: Dict[str, Any], b: Dict[str, Any]) -> Dict[str, Any]:
    """Level differences per channel (B minus A, dB) and, only for matching rate / channels / length, a
    sample-wise difference. Never a same/different-source or speaker verdict."""
    sa, sb = segment_stats(a["samples"], a["sample_rate"]), segment_stats(b["samples"], b["sample_rate"])
    rate_ok = a["sample_rate"] == b["sample_rate"]
    ch_ok = a["channels"] == b["channels"]
    len_ok = a["n_samples"] == b["n_samples"]
    levels = []
    for ca, cb in zip(sa, sb):
        def d(key):
            va, vb = ca.get(key), cb.get(key)
            return _r(vb - va, 2) if va is not None and vb is not None else None
        levels.append({"channel": ca["channel"], "rms_dbfs_a": ca.get("rms_dbfs"), "rms_dbfs_b": cb.get("rms_dbfs"),
                       "rms_delta_db": d("rms_dbfs"), "peak_dbfs_a": ca.get("peak_dbfs"),
                       "peak_dbfs_b": cb.get("peak_dbfs"), "peak_delta_db": d("peak_dbfs")})
    refusal = []
    if not rate_ok:
        refusal.append(f"sample rates differ ({a['sample_rate']} Hz vs {b['sample_rate']} Hz)")
    if not ch_ok:
        refusal.append(f"channel counts differ ({a['channels']} vs {b['channels']})")
    if not len_ok:
        refusal.append(f"lengths differ ({a['n_samples']} vs {b['n_samples']} samples)")
    difference = None
    if not refusal:
        diff = b["samples"].astype(np.float64) - a["samples"].astype(np.float64)
        difference = []
        for ch in range(diff.shape[0]):
            dd = diff[ch]
            rms = float(np.sqrt(np.mean(dd * dd)))
            difference.append({"channel": ch + 1, "identical": bool(np.array_equal(a["samples"][ch], b["samples"][ch])),
                               "max_abs_difference": _r(float(np.max(np.abs(dd))), 8),
                               "difference_rms": _r(rms, 8), "difference_rms_dbfs": _dbfs(rms),
                               "differing_samples": int(np.count_nonzero(dd))})
    return {
        "sample_rate_match": rate_ok, "channel_match": ch_ok, "length_match": len_ok,
        "resampled": {"a": bool(a.get("resampled")), "b": bool(b.get("resampled"))},
        "levels": levels, "sample_difference": difference,
        "sample_difference_refused": ("Sample-wise difference not computed: " + "; ".join(refusal) + ". "
                                      "The segments are not aligned or resampled automatically.") if refusal else "",
        "note": ("Level differences are measurements of these windows, not proof of editing, and they do not show "
                 "whether the segments come from the same source or speaker. Identical samples show that the two "
                 "windows contain the same digital audio; they do not show how that came about."),
    }


def build_record(mode: str, case_id: str, items: List[Dict[str, Any]], comparison: Optional[Dict[str, Any]] = None,
                 display: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    """JSON-ready record of one inspection / comparison.

    ``items``: one dict per segment with keys segment (from collect_flagged_segments / manual_segment), audio (from
    load_segment), sha256_before, sha256_after, gatekeeper (state/reason) and optionally role ("A"/"B").
    """
    if mode not in MODES:
        raise ValueError(f"Unknown mode {mode!r}.")
    rows = []
    for it in items:
        seg, au = it["segment"], it["audio"]
        rows.append({
            "role": it.get("role", ""), "segment_id": seg["segment_id"], "origin": seg["origin"],
            "origin_title": seg["origin_title"], "origin_ref": seg["origin_ref"], "label": seg["label"],
            "flagged_t_start": seg["t_start"], "flagged_t_end": seg["t_end"], "is_boundary": seg["is_boundary"],
            "strength": seg.get("strength"), "report_file": seg.get("report_file"),
            "source_id": seg["source_id"], "source_name": seg["source_name"], "file": au["file"],
            "registered_sha256": seg.get("registered_sha256"), "sha256_before": it.get("sha256_before"),
            "sha256_after": it.get("sha256_after"),
            "original_unchanged": bool(it.get("sha256_before")) and it.get("sha256_before") == it.get("sha256_after"),
            "gatekeeper": it.get("gatekeeper"),
            "window_s": [au["start_s"], au["end_s"]], "first_sample": au["first_sample"], "n_samples": au["n_samples"],
            "sample_rate": au["sample_rate"], "native_sample_rate": au["native_sample_rate"],
            "resampled": au["resampled"], "resample_method": au["resample_method"], "channels": au["channels"],
            "layout": au["layout"], "codec": au["codec"], "lossless": au["lossless"], "truncated": au["truncated"],
            "decode_errors": au["decode_errors"], "stats": segment_stats(au["samples"], au["sample_rate"]),
        })
    return {"engine": ENGINE, "engine_version": ENGINE_VERSION, "operation": OPERATION, "mode": mode,
            "created_at": datetime.now().astimezone().isoformat(timespec="seconds"), "case_id": case_id,
            "segments": rows, "comparison": comparison, "display": display or {},
            "limitations": list(LIMITATIONS)}
