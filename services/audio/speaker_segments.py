"""Anonymous speaker turns within ONE recording (baseline; not a diarization model).

Two methods, chosen per recording and named in the result:

1. ``channel`` - when the recording's channels carry mostly separate activity (``channel_analysis``: the layout
   of a dual-channel call recorder), each active stretch of a channel is a turn labelled "Channel 1",
   "Channel 2". A channel is a recording channel, not a person: one channel can hold several voices and
   crosstalk can leak between channels.
2. ``cluster`` - otherwise, speech regions (Silero VAD bundled with faster-whisper, or a plain energy
   threshold when asked) are cut into short windows; each window is described by MFCC statistics (numpy,
   no model) and the windows are grouped by k-means with a silhouette stopping threshold. Groups are
   labelled "Speaker A", "Speaker B" in order of first appearance, for this recording only.

What this is not: speaker identification, verification or a validated diarization system. No labelled
evaluation set has been run; overlapping speech is not resolved; turns shorter than about two windows may
be absorbed by a neighbour; a change of microphone, distance or noise can look like a different speaker and
two similar voices can be merged. Labels never carry across recordings.

Cross-recording comparison (``compare_speakers``) returns the cosine similarity of speaker mean embeddings
of recordings of the SAME investigation as a measurement for review, never as identity (D8).

Derived output: ``<outputs>/audio_speakers/<source_id>.json`` (see ``segment_recording`` for the fields).
The original recording is only read.
"""
from __future__ import annotations

import hashlib
import json
import os
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

VERSION = "aud-spk-baseline-1"
SAMPLE_RATE = 16000
WINDOW_S = 1.5
HOP_S = 0.75
MIN_WINDOW_S = 0.4          # shorter speech regions are assigned to the nearest group, not used to form groups
MIN_REGION_S = 0.2          # shorter regions are ignored (counted in ``skipped_regions``)
N_MFCC = 20
N_MELS = 40
SILHOUETTE_THRESHOLD = 0.25
MAX_SPEAKERS = 4
MIN_GROUP_WINDOWS = 3       # a voice heard in fewer windows is merged into another group
K_STEP_GAIN = 0.15          # a larger k must raise the silhouette by this much to replace a smaller one
HIGH_SIMILARITY_FLAG = 0.98  # sorting aid only; not calibrated and not a decision threshold

METHOD_CLUSTER = ("baseline MFCC clustering - unvalidated, not a diarization model; overlapping speech not resolved "
                  "(MFCC mean+std per {w} s window, k-means with silhouette stopping threshold {t})")
METHOD_CHANNEL = ("channel separation - each active stretch of a channel is a turn of that channel; a channel is not "
                  "a person; crosstalk and several voices on one channel are not resolved")
LIMITATIONS = [
    "Speaker labels are anonymous and valid within this recording only; they never identify a person.",
    "Baseline method with no labelled evaluation: the number of speakers and the turn boundaries can be wrong.",
    "Overlapping speech is not resolved; a turn shorter than about two analysis windows can be merged into a "
    "neighbouring turn.",
    "Microphone, distance, codec and noise changes affect the features and can split one voice or merge two.",
    "No confidence is produced (confidence is null); the silhouette value describes how separable the groups are, "
    "not how likely a label is correct.",
]
SIMILARITY_NOTE = ("Cosine similarity of MFCC-statistics embeddings: a similarity measurement, not identity. It is "
                   "strongly affected by microphone, channel, codec and noise, and is not calibrated. 'High "
                   "similarity, needs review' is a sorting aid for listening, never a 'same person' finding.")


# --------------------------------------------------------------------------- features
def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while chunk := f.read(1024 * 1024):
            h.update(chunk)
    return h.hexdigest()


def _mel_filterbank(sr: int, n_fft: int, n_mels: int, fmin: float = 20.0, fmax: Optional[float] = None) -> np.ndarray:
    fmax = fmax or sr / 2
    mel = lambda f: 2595.0 * np.log10(1.0 + f / 700.0)          # noqa: E731
    inv = lambda m: 700.0 * (10 ** (m / 2595.0) - 1.0)           # noqa: E731
    points = inv(np.linspace(mel(fmin), mel(fmax), n_mels + 2))
    bins = np.floor((n_fft + 1) * points / sr).astype(int)
    fb = np.zeros((n_mels, n_fft // 2 + 1), dtype=np.float64)
    for m in range(1, n_mels + 1):
        lo, c, hi = bins[m - 1], bins[m], bins[m + 1]
        c = max(c, lo + 1)
        hi = max(hi, c + 1)
        for k in range(lo, min(c, fb.shape[1])):
            fb[m - 1, k] = (k - lo) / (c - lo)
        for k in range(c, min(hi, fb.shape[1])):
            fb[m - 1, k] = (hi - k) / (hi - c)
    return fb


_FB_CACHE: Dict[Tuple[int, int, int], np.ndarray] = {}


def mfcc(signal: np.ndarray, sr: int = SAMPLE_RATE, n_mfcc: int = N_MFCC, n_mels: int = N_MELS) -> np.ndarray:
    """MFCC frames (frames x n_mfcc): 25 ms Hamming windows, 10 ms hop, pre-emphasis 0.97, log-mel, DCT-II."""
    win, hop, n_fft = int(0.025 * sr), int(0.010 * sr), 512
    x = np.asarray(signal, dtype=np.float64)
    if len(x) < win:
        return np.zeros((0, n_mfcc))
    x = np.append(x[0], x[1:] - 0.97 * x[:-1])
    n_frames = 1 + (len(x) - win) // hop
    idx = np.arange(win)[None, :] + hop * np.arange(n_frames)[:, None]
    frames = x[idx] * np.hamming(win)
    power = np.abs(np.fft.rfft(frames, n_fft)) ** 2 / n_fft
    key = (sr, n_fft, n_mels)
    if key not in _FB_CACHE:
        _FB_CACHE[key] = _mel_filterbank(sr, n_fft, n_mels)
    logmel = np.log(power @ _FB_CACHE[key].T + 1e-10)
    n = np.arange(n_mels)
    dct = np.cos(np.pi * np.arange(n_mfcc)[:, None] * (2 * n[None, :] + 1) / (2 * n_mels)) * np.sqrt(2.0 / n_mels)
    dct[0] /= np.sqrt(2.0)
    return logmel @ dct.T


def window_embedding(signal: np.ndarray, sr: int = SAMPLE_RATE) -> Optional[np.ndarray]:
    """Mean and standard deviation of MFCC 1..19 (c0, overall loudness, dropped): a 38-value vector."""
    c = mfcc(signal, sr)
    if len(c) < 5:
        return None
    c = c[:, 1:]
    return np.concatenate([c.mean(axis=0), c.std(axis=0)])


# --------------------------------------------------------------------------- regions
def energy_regions(audio: np.ndarray, sr: int = SAMPLE_RATE, frame_s: float = 0.03, merge_gap_s: float = 0.3,
                   min_len_s: float = 0.25) -> List[Dict[str, float]]:
    """Plain energy threshold, a fallback and not a speech detector.

    Threshold: max(-45 dBFS, 10th percentile + 12 dB) when the level range (90th - 10th percentile) is at least
    12 dB; otherwise the recording is uniformly loud or quiet and -45 dBFS alone decides.
    """
    n = max(1, int(frame_s * sr))
    usable = (len(audio) // n) * n
    if usable == 0:
        return []
    rms = np.sqrt(np.mean(audio[:usable].reshape(-1, n).astype(np.float64) ** 2, axis=1))
    db = 20 * np.log10(np.maximum(rms, 1e-9))
    p10, p90 = float(np.percentile(db, 10)), float(np.percentile(db, 90))
    active = db > (max(-45.0, p10 + 12.0) if p90 - p10 >= 12.0 else -45.0)
    return _runs(active, frame_s, merge_gap_s, min_len_s)


def _runs(active: np.ndarray, frame_s: float, merge_gap_s: float, min_len_s: float) -> List[Dict[str, float]]:
    runs: List[List[float]] = []
    start = None
    for i, a in enumerate(list(active) + [False]):
        if a and start is None:
            start = i
        elif not a and start is not None:
            runs.append([start * frame_s, i * frame_s])
            start = None
    merged: List[List[float]] = []
    for r in runs:
        if merged and r[0] - merged[-1][1] < merge_gap_s:
            merged[-1][1] = r[1]
        else:
            merged.append(r)
    return [{"start_s": round(a, 3), "end_s": round(b, 3)} for a, b in merged if b - a >= min_len_s]


def _silero_regions(audio: np.ndarray) -> List[Dict[str, float]]:
    from faster_whisper.vad import VadOptions, get_speech_timestamps

    stamps = get_speech_timestamps(audio, VadOptions(min_silence_duration_ms=300, speech_pad_ms=100),
                                   sampling_rate=SAMPLE_RATE)
    return [{"start_s": round(s["start"] / SAMPLE_RATE, 3), "end_s": round(s["end"] / SAMPLE_RATE, 3)} for s in stamps]


def _decode_mono(path: str) -> np.ndarray:
    from faster_whisper.audio import decode_audio

    return np.asarray(decode_audio(str(path), sampling_rate=SAMPLE_RATE), dtype=np.float32)


# --------------------------------------------------------------------------- clustering (numpy only)
def _kmeans(x: np.ndarray, k: int, seed: int = 0, n_init: int = 8, iters: int = 100) -> Tuple[np.ndarray, np.ndarray, float]:
    rng = np.random.default_rng(seed)
    best: Tuple[np.ndarray, np.ndarray, float] = (np.zeros(len(x), int), x[:k].copy(), np.inf)
    for _ in range(n_init):
        centres = [x[rng.integers(len(x))]]
        for _ in range(1, k):                                  # k-means++ seeding
            d2 = np.min(((x[:, None, :] - np.array(centres)[None]) ** 2).sum(-1), axis=1)
            p = d2 / d2.sum() if d2.sum() > 0 else np.full(len(x), 1 / len(x))
            centres.append(x[rng.choice(len(x), p=p)])
        c = np.array(centres)
        labels = np.zeros(len(x), int)
        for _ in range(iters):
            labels_new = np.argmin(((x[:, None, :] - c[None]) ** 2).sum(-1), axis=1)
            for j in range(k):
                if np.any(labels_new == j):
                    c[j] = x[labels_new == j].mean(axis=0)
            if np.array_equal(labels_new, labels):
                break
            labels = labels_new
        inertia = float(((x - c[labels]) ** 2).sum())
        if inertia < best[2]:
            best = (labels.copy(), c.copy(), inertia)
    return best


def _silhouette(x: np.ndarray, labels: np.ndarray, max_n: int = 1500) -> float:
    if len(set(labels.tolist())) < 2:
        return 0.0
    if len(x) > max_n:                                         # deterministic subsample for long recordings
        idx = np.linspace(0, len(x) - 1, max_n).astype(int)
        x, labels = x[idx], labels[idx]
    sq = (x ** 2).sum(axis=1)
    d = np.sqrt(np.maximum(sq[:, None] + sq[None, :] - 2.0 * (x @ x.T), 0))   # n x n only (no n x n x dims array)
    s = np.zeros(len(x))
    for i in range(len(x)):
        own = labels == labels[i]
        if own.sum() <= 1:
            continue
        a = d[i, own].sum() / (own.sum() - 1)
        b = min(d[i, labels == j].mean() for j in set(labels.tolist()) if j != labels[i])
        s[i] = (b - a) / max(a, b) if max(a, b) > 0 else 0.0
    return float(s.mean())


def cluster_windows(emb: np.ndarray, threshold: float = SILHOUETTE_THRESHOLD,
                    max_speakers: int = MAX_SPEAKERS) -> Dict[str, Any]:
    """Labels for window embeddings.

    Stopping rule: k = 1 unless some k >= 2 reaches the silhouette threshold with every group holding at least
    ``max(MIN_GROUP_WINDOWS, 5 % of windows)`` windows. Among qualifying k the smallest is kept, and a larger k
    replaces it only when it raises the silhouette by at least K_STEP_GAIN (windows straddling a turn change
    otherwise form small groups of their own and inflate k).
    """
    n = len(emb)
    out = {"labels": np.zeros(n, int), "k": 1 if n else 0, "silhouette": None, "tried": []}
    if n < 2 * MIN_GROUP_WINDOWS:
        return out
    mu, sd = emb.mean(axis=0), emb.std(axis=0)
    z = (emb - mu) / np.maximum(sd, 1e-6)
    min_group = max(MIN_GROUP_WINDOWS, int(np.ceil(0.05 * n)))
    chosen = None
    for k in range(2, min(max_speakers, n // min_group) + 1):
        labels, _, _ = _kmeans(z, k)
        counts = np.bincount(labels, minlength=k)
        s = _silhouette(z, labels)
        row = {"k": k, "silhouette": round(s, 4), "smallest_group": int(counts.min())}
        if counts.min() < min_group:
            row["note"] = f"a group with fewer than {min_group} windows"
        elif s >= threshold and (chosen is None or s >= chosen[0] + K_STEP_GAIN):
            chosen = (s, labels, k)
        out["tried"].append(row)
    valid = [r["silhouette"] for r in out["tried"] if "note" not in r]
    out["silhouette"] = round(chosen[0], 4) if chosen else (max(valid) if valid else None)
    if chosen is not None:
        out.update(labels=chosen[1], k=chosen[2])
    out["_z"] = (mu, sd)
    return out


# --------------------------------------------------------------------------- segmentation
def _windows(regions: List[Dict[str, float]]) -> List[Dict[str, Any]]:
    wins = []
    for ri, r in enumerate(regions):
        a, b = float(r["start_s"]), float(r["end_s"])
        if b - a < MIN_REGION_S:
            continue
        if b - a < WINDOW_S:
            wins.append({"region": ri, "start": a, "end": b, "fit": b - a >= MIN_WINDOW_S})
            continue
        t = a
        while t + WINDOW_S <= b + 1e-6:
            wins.append({"region": ri, "start": t, "end": t + WINDOW_S, "fit": True})
            t += HOP_S
        if wins and wins[-1]["end"] < b - HOP_S / 2:          # tail of the region
            wins.append({"region": ri, "start": max(a, b - WINDOW_S), "end": b, "fit": True})
    return wins


def _smooth(labels: List[int]) -> List[int]:
    """Majority of each window with its two neighbours (removes single-window flips)."""
    if len(labels) < 3:
        return labels
    out = labels[:]
    for i in range(1, len(labels) - 1):
        if labels[i - 1] == labels[i + 1] != labels[i]:
            out[i] = labels[i - 1]
    return out


def _turns_from_windows(wins: List[Dict[str, Any]], regions: List[Dict[str, float]]) -> List[Dict[str, Any]]:
    turns: List[Dict[str, Any]] = []
    by_region: Dict[int, List[Dict[str, Any]]] = {}
    for w in wins:
        by_region.setdefault(w["region"], []).append(w)
    for ri in sorted(by_region):
        ws = sorted(by_region[ri], key=lambda w: w["start"])
        labels = _smooth([w["label"] for w in ws])
        r0, r1 = float(regions[ri]["start_s"]), float(regions[ri]["end_s"])
        cur_label, cur_start = labels[0], r0
        for i in range(1, len(ws)):
            if labels[i] != cur_label:
                boundary = ((ws[i - 1]["start"] + ws[i - 1]["end"]) / 2 + (ws[i]["start"] + ws[i]["end"]) / 2) / 2
                turns.append({"start": cur_start, "end": boundary, "label": cur_label})
                cur_label, cur_start = labels[i], boundary
        turns.append({"start": cur_start, "end": r1, "label": cur_label})
    return turns


def _letters(i: int) -> str:
    s = ""
    i += 1
    while i:
        i, r = divmod(i - 1, 26)
        s = chr(65 + r) + s
    return s


def _cluster_segments(audio: np.ndarray, regions: List[Dict[str, float]], threshold: float,
                      max_speakers: int) -> Dict[str, Any]:
    wins = _windows(regions)
    skipped = sum(1 for r in regions if float(r["end_s"]) - float(r["start_s"]) < MIN_REGION_S)
    for w in wins:
        w["emb"] = window_embedding(audio[int(w["start"] * SAMPLE_RATE): int(w["end"] * SAMPLE_RATE)])
    wins = [w for w in wins if w["emb"] is not None]
    fit = [w for w in wins if w["fit"]]
    if not fit:
        return {"segments": [], "speakers": [], "clustering": {"k": 0, "silhouette": None, "tried": []},
                "skipped_regions": skipped + len({w["region"] for w in wins})}
    emb = np.array([w["emb"] for w in fit])
    res = cluster_windows(emb, threshold, max_speakers)
    for w, lab in zip(fit, res["labels"]):
        w["label"] = int(lab)
    k = max(1, res["k"])
    centres = np.array([emb[res["labels"] == j].mean(axis=0) for j in range(k)])
    if "_z" in res:
        mu, sd = res["_z"]
        zc = (centres - mu) / np.maximum(sd, 1e-6)
    for w in wins:                                              # short regions: nearest group
        if not w["fit"]:
            if k == 1 or "_z" not in res:
                w["label"] = 0
            else:
                zw = (w["emb"] - mu) / np.maximum(sd, 1e-6)
                w["label"] = int(np.argmin(((zc - zw) ** 2).sum(-1)))
    turns = _turns_from_windows(wins, regions)
    order: Dict[int, str] = {}
    for t in sorted(turns, key=lambda t: t["start"]):
        order.setdefault(t["label"], f"Speaker {_letters(len(order))}")
    segments = [{"start": round(t["start"], 2), "end": round(t["end"], 2), "speaker": order[t["label"]],
                 "channel": None, "confidence": None} for t in sorted(turns, key=lambda t: t["start"])]
    speakers = []
    for lab, name in order.items():
        member = [w["emb"] for w in wins if w["label"] == lab]
        speakers.append({"label": name, "channel": None,
                         "total_s": round(sum(s["end"] - s["start"] for s in segments if s["speaker"] == name), 2),
                         "segments": sum(1 for s in segments if s["speaker"] == name), "windows": len(member),
                         "mean_embedding": [round(float(v), 5) for v in np.mean(member, axis=0)]})
    clustering = {"k": len(order), "silhouette": res["silhouette"], "tried": res["tried"],
                  "windows": len(wins), "windows_used_for_grouping": len(fit)}
    return {"segments": segments, "speakers": speakers, "clustering": clustering, "skipped_regions": skipped}


def separated_channels(channel_report: Optional[Dict[str, Any]]) -> List[int]:
    """Channels (1-based) that ``channel_analysis`` found to carry mostly separate activity; [] otherwise."""
    if not channel_report or int(channel_report.get("channels") or 0) < 2:
        return []
    silent = {c["channel"] for c in channel_report.get("per_channel", []) if c.get("silent")}
    chans = set()
    for p in channel_report.get("pairs", []):
        if str(p.get("observation", "")).startswith("mostly separate activity"):
            a, b = (int(x) for x in str(p["channels"]).split("-"))
            chans.update({a, b})
    return sorted(chans - silent)


def _channel_segments(path: str, channels: List[int]) -> Dict[str, Any]:
    from services.audio import channel_analysis as CH

    audio, sr, _ = CH.decode_channels(path, target_sr=SAMPLE_RATE)
    segments, speakers = [], []
    for ch in channels:
        sig = audio[ch - 1]
        active = CH._frame_levels(sig, sr) > CH.ACTIVE_DBFS
        runs = _runs(active, CH.FRAME_S, merge_gap_s=0.3, min_len_s=0.25)
        embs = []
        for r in runs:
            for w in _windows([r]):
                e = window_embedding(sig[int(w["start"] * sr): int(w["end"] * sr)], sr)
                if e is not None:
                    embs.append(e)
        label = f"Channel {ch}"
        segs = [{"start": round(r["start_s"], 2), "end": round(r["end_s"], 2), "speaker": label, "channel": ch,
                 "confidence": None} for r in runs]
        segments += segs
        speakers.append({"label": label, "channel": ch, "total_s": round(sum(s["end"] - s["start"] for s in segs), 2),
                         "segments": len(segs), "windows": len(embs),
                         "mean_embedding": [round(float(v), 5) for v in np.mean(embs, axis=0)] if embs else []})
    segments.sort(key=lambda s: (s["start"], s["channel"]))
    return {"segments": segments, "speakers": speakers,
            "activity_rule": f"frame level above {CH.ACTIVE_DBFS} dBFS in {CH.FRAME_S} s frames; gaps < 0.3 s merged"}


def speakers_path(source_id: str, output_dir: Optional[Path] = None) -> Path:
    from core import config

    return Path(output_dir or config.OUTPUT_DIR) / "audio_speakers" / f"{source_id}.json"


def read_speaker_segments(source_id: str, output_dir: Optional[Path] = None) -> Optional[Dict[str, Any]]:
    try:
        return json.loads(speakers_path(source_id, output_dir).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None


def _gatekeeper(source_id: str, case_id: Optional[str]) -> None:
    from storage import db_manager

    if not source_id or db_manager.get_source_by_id(source_id) is None:
        return
    from services.gatekeeper import authorize_operation

    decision = authorize_operation(source_id, "SPEAKER_SEGMENTATION", case_id=case_id)
    if not decision.allowed:
        raise PermissionError(f"Gatekeeper blocked SPEAKER_SEGMENTATION: {decision.reason}")


def segment_recording(source_id: str, audio_path: str | Path, case_id: Optional[str] = None,
                      channel_report: Optional[Dict[str, Any]] = None, vad: str = "silero",
                      threshold: float = SILHOUETTE_THRESHOLD, max_speakers: int = MAX_SPEAKERS,
                      use_channels: bool = True, save: bool = True, check_gatekeeper: bool = True,
                      output_dir: Optional[Path] = None) -> Dict[str, Any]:
    """Anonymous speaker turns of one recording, saved to ``<outputs>/audio_speakers/<source_id>.json``.

    Fields: source_id, case_id, audio_file, sha256 (of the file analysed), mode ("channel" | "cluster"), method,
    version, parameters, created_at, segments [{start, end, speaker, channel (int | null), confidence (null)}],
    speakers [{label, channel, total_s, segments, windows, mean_embedding (38 floats)}], embedding, clustering,
    skipped_regions, limitations.
    ``channel_report``: an ``analyse_channels`` result (computed here when None and ``use_channels``).
    ``vad``: "silero" (default) or "energy" (plain threshold; for synthetic audio and as a documented fallback).
    """
    path = Path(audio_path)
    if not path.is_file():
        raise FileNotFoundError(str(audio_path))
    if check_gatekeeper:
        _gatekeeper(source_id, case_id)
    sha_before = _sha256(path)
    if use_channels and channel_report is None:
        from services.audio import channel_analysis as CH

        try:
            channel_report = CH.analyse_channels(str(path))
        except Exception:                                        # no decodable channels: fall back to clustering
            channel_report = None
    chans = separated_channels(channel_report) if use_channels else []
    params: Dict[str, Any] = {"window_s": WINDOW_S, "hop_s": HOP_S, "n_mfcc": N_MFCC, "n_mels": N_MELS,
                              "sample_rate": SAMPLE_RATE}
    if chans:
        res = _channel_segments(str(path), chans)
        mode, method = "channel", METHOD_CHANNEL
        params.update(channels=chans, activity_rule=res.pop("activity_rule"))
        res.update(clustering=None, skipped_regions=0)
    else:
        audio = _decode_mono(str(path))
        if vad == "energy":
            regions, vad_name = energy_regions(audio), "energy threshold (fallback; not a speech detector)"
        else:
            regions, vad_name = _silero_regions(audio), "Silero VAD (bundled with faster-whisper)"
        res = _cluster_segments(audio, regions, threshold, max_speakers)
        mode, method = "cluster", METHOD_CLUSTER.format(w=WINDOW_S, t=threshold)
        params.update(vad=vad_name, speech_regions=len(regions), silhouette_threshold=threshold,
                      max_speakers=max_speakers)
    record = {"source_id": source_id, "case_id": case_id, "audio_file": path.name, "sha256": sha_before,
              "mode": mode, "method": method, "version": VERSION, "parameters": params,
              "created_at": datetime.now().isoformat(timespec="seconds"),
              "segments": res["segments"], "speakers": res["speakers"],
              "embedding": {"type": "MFCC c1-c19 mean and standard deviation per window (numpy)", "dims": 2 * (N_MFCC - 1)},
              "clustering": res.get("clustering"), "skipped_regions": res.get("skipped_regions", 0),
              "limitations": LIMITATIONS + ([] if mode == "cluster" else
                                            ["Channel mode: a channel is a recording channel; it may carry more than "
                                             "one voice and is never a person."])}
    if _sha256(path) != sha_before:
        raise RuntimeError("The analysed file changed during speaker segmentation; result discarded.")
    if save:
        out = speakers_path(source_id, output_dir)
        out.parent.mkdir(parents=True, exist_ok=True)
        tmp = out.with_name(out.name + ".tmp")
        tmp.write_text(json.dumps(record, indent=1), encoding="utf-8")
        os.replace(tmp, out)
        record["path"] = str(out)
    return record


def speaker_at(record: Optional[Dict[str, Any]], start: float, end: float, channel: Optional[int] = None) -> Optional[str]:
    """The speaker label overlapping [start, end] the most (a transcript segment's channel wins in channel mode)."""
    if not record:
        return None
    if channel is not None and record.get("mode") == "channel":
        return f"Channel {int(channel)}"
    best, best_ov = None, 0.0
    for s in record.get("segments", []):
        ov = min(end, s["end"]) - max(start, s["start"])
        if ov > best_ov:
            best, best_ov = s["speaker"], ov
    return best


def _cosine(a: List[float], b: List[float]) -> Optional[float]:
    x, y = np.asarray(a, float), np.asarray(b, float)
    if x.size == 0 or x.shape != y.shape:
        return None
    den = float(np.linalg.norm(x) * np.linalg.norm(y))
    return float(x @ y / den) if den > 0 else None


def compare_speakers(case_id: str, output_dir: Optional[Path] = None) -> Dict[str, Any]:
    """Cosine similarity between speaker mean embeddings of DIFFERENT recordings of ONE investigation.

    Only recordings registered to ``case_id`` whose saved speaker file also names that case (or no case) are
    used. Returns {"pairs": [...], "skipped": [...], "note": SIMILARITY_NOTE}; each pair has the value and, at or
    above HIGH_SIMILARITY_FLAG, the flag "high similarity, needs review". Never a same-person decision.
    """
    from storage import db_manager

    if not case_id:
        raise ValueError("An investigation is required; similarity is only measured within one case.")
    records, skipped = [], []
    for src in db_manager.get_sources_for_case(case_id, exclude_test=False):
        rec = read_speaker_segments(src["source_id"], output_dir)
        if not rec:
            continue
        if rec.get("case_id") not in (None, "", case_id):
            skipped.append({"source_id": src["source_id"], "reason": "speaker file was made for another case"})
            continue
        records.append((src, rec))
    pairs = []
    for i in range(len(records)):
        for j in range(i + 1, len(records)):
            (sa, ra), (sb, rb) = records[i], records[j]
            if ra.get("version") != rb.get("version"):
                skipped.append({"source_id": f"{sa['source_id']} / {sb['source_id']}",
                                "reason": "different feature versions"})
                continue
            for a in ra.get("speakers", []):
                for b in rb.get("speakers", []):
                    v = _cosine(a.get("mean_embedding") or [], b.get("mean_embedding") or [])
                    if v is None:
                        continue
                    pairs.append({"recording_a": sa["source_name"], "source_a": sa["source_id"], "speaker_a": a["label"],
                                  "recording_b": sb["source_name"], "source_b": sb["source_id"], "speaker_b": b["label"],
                                  "cosine_similarity": round(v, 4), "kind": "similarity measurement, not identity",
                                  "flag": "high similarity, needs review" if v >= HIGH_SIMILARITY_FLAG else ""})
    pairs.sort(key=lambda p: -p["cosine_similarity"])
    return {"case_id": case_id, "pairs": pairs, "skipped": skipped, "flag_threshold": HIGH_SIMILARITY_FLAG,
            "note": SIMILARITY_NOTE}
