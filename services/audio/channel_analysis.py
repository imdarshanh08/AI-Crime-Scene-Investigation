"""Stereo and multichannel analysis of a recording, without downmixing (AUD-CH).

Every other audio path decodes to 16 kHz mono, which hides how a recording was made: a dual-channel
call recorder puts each party on its own channel, a dual-mono file has two identical channels, a
miswired microphone shows one channel phase-inverted, and a dead channel is silent. This module
decodes each channel separately (read-only; the original is never modified) and reports measured
values per channel and per pair of channels.

What it does not do: identify speakers or say who is on a channel. "Separate activity on each
channel" is a layout observation consistent with a two-party call recording, nothing more.
"""
from __future__ import annotations

from itertools import combinations
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np

NOTE = ("Channel figures are measurements of the recording's layout. Separate activity on two channels is consistent "
        "with a dual-channel (one party per channel) call recording; it does not identify who is speaking.")
FRAME_S = 0.05
ACTIVE_DBFS = -40.0       # a frame is "active" above this level
SILENT_DBFS = -60.0


def decode_channels(path: str, target_sr: int = 16000, max_seconds: float = 3600.0) -> Tuple[np.ndarray, int, Dict]:
    """(channels x samples float32, sample rate, stream info). Channels are kept separate."""
    import av

    p = Path(path)
    if not p.is_file():
        raise FileNotFoundError(path)
    with av.open(str(p)) as container:
        if not container.streams.audio:
            return np.zeros((0, 0), dtype=np.float32), 0, {"channels": 0}
        stream = container.streams.audio[0]
        n_ch = int(stream.codec_context.channels or 1)
        info = {"channels": n_ch, "layout": str(getattr(stream.codec_context.layout, "name", "") or ""),
                "codec": stream.codec_context.name, "native_sample_rate": int(stream.codec_context.sample_rate or 0)}
        # Planar float keeps one row per channel; the layout is kept as decoded (no downmix).
        resampler = av.AudioResampler(format="fltp", layout=stream.codec_context.layout, rate=target_sr)
        chunks: List[np.ndarray] = []
        total = 0
        for frame in container.decode(stream):
            frame.pts = None
            for out in resampler.resample(frame):
                arr = out.to_ndarray()
                chunks.append(arr)
                total += arr.shape[1]
            if total >= max_seconds * target_sr:
                info["truncated_at_s"] = max_seconds
                break
    if not chunks:
        return np.zeros((n_ch, 0), dtype=np.float32), target_sr, info
    return np.concatenate(chunks, axis=1).astype(np.float32), target_sr, info


def _db(x: np.ndarray) -> np.ndarray:
    return 20.0 * np.log10(np.maximum(x, 1e-9))


def _frame_levels(sig: np.ndarray, sr: int) -> np.ndarray:
    n = max(1, int(FRAME_S * sr))
    usable = (len(sig) // n) * n
    if usable == 0:
        return np.array([])
    frames = sig[:usable].reshape(-1, n)
    return _db(np.sqrt(np.mean(frames ** 2, axis=1)))


def analyse_channels(path: str) -> Dict[str, Any]:
    """Per-channel and pairwise measurements of one recording."""
    audio, sr, info = decode_channels(path)
    out: Dict[str, Any] = {"file": Path(path).name, **info, "sample_rate_analysed": sr, "per_channel": [],
                           "pairs": [], "layout_observations": [], "note": NOTE}
    if audio.size == 0:
        out["layout_observations"].append("No audio stream.")
        return out
    out["duration_s"] = round(audio.shape[1] / sr, 2)
    levels = []
    for i, ch in enumerate(audio):
        fl = _frame_levels(ch, sr)
        levels.append(fl)
        rms = float(np.sqrt(np.mean(ch ** 2))) if ch.size else 0.0
        out["per_channel"].append({
            "channel": i + 1, "rms_dbfs": round(float(_db(np.array([rms]))[0]), 1),
            "peak_dbfs": round(float(_db(np.array([np.max(np.abs(ch))]))[0]), 1),
            "clipped_pct": round(100.0 * float(np.mean(np.abs(ch) >= 0.999)), 3),
            "active_pct": round(100.0 * float(np.mean(fl > ACTIVE_DBFS)), 1) if fl.size else 0.0,
            "silent": bool(fl.size and np.all(fl < SILENT_DBFS)),
        })
    for a, b in combinations(range(audio.shape[0]), 2):
        x, y = audio[a], audio[b]
        corr = float(np.corrcoef(x, y)[0, 1]) if np.std(x) > 0 and np.std(y) > 0 else float("nan")
        la, lb = levels[a] > ACTIVE_DBFS, levels[b] > ACTIVE_DBFS
        both = float(np.mean(la & lb)) if la.size else 0.0
        either = float(np.mean(la | lb)) if la.size else 0.0
        level_diff = abs(out["per_channel"][a]["rms_dbfs"] - out["per_channel"][b]["rms_dbfs"])
        pair = {"channels": f"{a + 1}-{b + 1}", "correlation": None if np.isnan(corr) else round(corr, 4),
                "level_difference_db": round(level_diff, 1),
                "both_active_pct_of_active_time": round(100.0 * both / either, 1) if either else 0.0}
        if not np.isnan(corr) and corr > 0.999 and level_diff < 0.5:
            pair["observation"] = "identical content (dual mono): the channels add no separate information"
        elif not np.isnan(corr) and corr < -0.95:
            pair["observation"] = "phase-inverted copy: summing to mono would cancel the sound"
        elif either and both / either < 0.2 and not np.isnan(corr) and abs(corr) < 0.3:
            pair["observation"] = ("mostly separate activity on each channel: consistent with one source per channel "
                                   "(for example a dual-channel call recording)")
        else:
            pair["observation"] = "shared or mixed content"
        out["pairs"].append(pair)
    for ch in out["per_channel"]:
        if ch["silent"]:
            out["layout_observations"].append(f"Channel {ch['channel']} is silent throughout.")
    if audio.shape[0] == 1:
        out["layout_observations"].append("Mono recording: no channel separation is possible.")
    return out


def extract_channel_wav(path: str, channel: int, out_dir: Path, source_id: str) -> Dict[str, Any]:
    """Write ONE channel (1-based) of the recording as a 16 kHz mono WAV derivative, with a provenance record.

    The original is only read. The derivative is named after the source, the channel and the original's SHA-256
    prefix, so it is recognisable and never overwrites another recording's channel.
    """
    import hashlib
    import json
    import wave

    audio, sr, info = decode_channels(path)
    if audio.shape[0] < channel or channel < 1:
        raise ValueError(f"channel {channel} does not exist ({audio.shape[0]} channel(s))")
    orig_sha = hashlib.sha256(Path(path).read_bytes()).hexdigest()
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    out = out_dir / f"{source_id}_ch{channel}_{orig_sha[:12]}.wav"
    pcm = (np.clip(audio[channel - 1], -1.0, 1.0) * 32767).astype(np.int16)
    with wave.open(str(out), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(sr)
        w.writeframes(pcm.tobytes())
    record = {"derivative": out.name, "derivative_sha256": hashlib.sha256(out.read_bytes()).hexdigest(),
              "source_id": source_id, "original": Path(path).name, "original_sha256": orig_sha, "channel": channel,
              "channels_in_original": int(audio.shape[0]), "method": f"PyAV decode, channel {channel}, {sr} Hz, 16-bit",
              "note": "Derived copy of one channel for transcription; the original recording is unchanged."}
    out.with_suffix(".provenance.json").write_text(json.dumps(record, indent=1), encoding="utf-8")
    return {"path": str(out), **record}
