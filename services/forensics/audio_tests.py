"""Audio forensics (Test 8) and audio-video synchronisation (Test 9).

Audio is decoded to a temporary in-memory 32 kHz mono array; the original file is
never modified. Sound-event labels come from the PANNs CNN14 AudioSet classifier
and are reported as unverified classifier output (info findings), never as facts.
"""

from __future__ import annotations

import time
from pathlib import Path
from typing import Optional, Tuple

import av
import numpy as np

from services.forensics import panns
from services.forensics.findings import COMPLETED, FAILED, INCONCLUSIVE, INFO, MODERATE, SKIPPED, STRONG, Finding, TestResult
from services.forensics.probe import ProbeResult

SR = panns.SAMPLE_RATE
MAX_AUDIO_S = 30 * 60
SILENCE_ABS = 1e-5            # digital zero
SILENCE_MIN_S = 0.08          # >= 80 ms of digital zero ...
CONTEXT_DBFS = -45.0          # ... inside audio that is otherwise audible
STEP_DB = 25.0                # abrupt level step between two steady regions
STEADY_STD_DB = 3.0
AUDIO_GAP_MIN_S = 0.1
EVENT_THRESHOLD = 0.30        # PANNs probability shown as a candidate event
AV_DURATION_TOL_S = 1.0
AV_START_TOL_S = 0.5


def decode_audio(path: str | Path, max_s: float = MAX_AUDIO_S) -> Tuple[Optional[np.ndarray], str]:
    try:
        container = av.open(str(path))
    except Exception as exc:
        return None, f"cannot open: {exc}"
    try:
        if not container.streams.audio:
            return None, "no audio stream"
        stream = container.streams.audio[0]
        resampler = av.AudioResampler(format="flt", layout="mono", rate=SR)
        chunks, total = [], 0
        for frame in container.decode(stream):
            for out in resampler.resample(frame):
                arr = out.to_ndarray().reshape(-1)
                chunks.append(arr)
                total += len(arr)
            if total >= max_s * SR:
                break
        for out in resampler.resample(None):
            chunks.append(out.to_ndarray().reshape(-1))
        if not chunks:
            return None, "audio stream decoded to no samples"
        return np.concatenate(chunks).astype(np.float32), ""
    except Exception as exc:
        return None, f"decode failed: {exc}"
    finally:
        container.close()


def _db(x: np.ndarray) -> np.ndarray:
    return 20 * np.log10(np.maximum(x, 1e-9))


def run_audio_test(path: str, pr: ProbeResult, spectrogram_path: Optional[Path] = None,
                   classify: bool = True) -> Tuple[TestResult, Optional[np.ndarray]]:
    t0 = time.perf_counter()
    if not pr.ok:
        return TestResult("T08_audio", INCONCLUSIVE, pr.error), None
    if pr.audio is None:
        return TestResult("T08_audio", SKIPPED, "The file has no audio stream, so audio tests do not apply."), None
    wav, err = decode_audio(path)
    if wav is None:
        return TestResult("T08_audio", FAILED, f"Audio could not be decoded ({err})."), None
    findings = []
    dur = len(wav) / SR
    rms_frame = int(0.02 * SR)
    n = len(wav) // rms_frame
    rms = np.sqrt(np.mean(wav[: n * rms_frame].reshape(n, rms_frame) ** 2, axis=1)) if n else np.array([0.0])
    level = _db(rms)
    peak = float(np.max(np.abs(wav))) if len(wav) else 0.0
    clipping = float(np.mean(np.abs(wav) > 0.999))

    # (a) digital-silence dropouts inside audible audio
    zero = np.abs(wav) < SILENCE_ABS
    edges = np.flatnonzero(np.diff(np.concatenate([[0], zero.view(np.int8), [0]])))
    for a, b in zip(edges[::2], edges[1::2]):
        length = (b - a) / SR
        if length < SILENCE_MIN_S:
            continue
        ctx = 0.5
        before = wav[max(0, a - int(ctx * SR)):a]
        after = wav[b:b + int(ctx * SR)]
        if len(before) and len(after) and _db(np.sqrt(np.mean(before ** 2))) > CONTEXT_DBFS \
                and _db(np.sqrt(np.mean(after ** 2))) > CONTEXT_DBFS:
            findings.append(Finding(
                "T08_audio", "AUDIO_DROPOUT", STRONG if length >= 0.3 else MODERATE,
                f"{length * 1000:.0f} ms of exact digital silence inside audible sound. Microphones do not produce "
                "perfect zeros; consistent with removed or muted audio.",
                t_start=a / SR, t_end=b / SR, metric_name="silence_s", metric_value=round(length, 3),
                threshold=SILENCE_MIN_S))
    # (b) abrupt level step between two steady regions (different recordings joined)
    w = int(0.3 / 0.02)
    for i in range(w, len(level) - w):
        left, right = level[i - w:i], level[i:i + w]
        if np.std(left) < STEADY_STD_DB and np.std(right) < STEADY_STD_DB:
            step = abs(np.median(right) - np.median(left))
            if step > STEP_DB and max(np.median(left), np.median(right)) > CONTEXT_DBFS:
                t = i * 0.02
                if not any(f.kind == "AUDIO_LEVEL_STEP" and abs((f.t_start or 0) - t) < 0.5 for f in findings):
                    findings.append(Finding(
                        "T08_audio", "AUDIO_LEVEL_STEP", MODERATE,
                        f"Background level jumps {step:.0f} dB between two steady periods at {t:.2f} s; consistent "
                        "with audio from different recordings being joined (or a sudden change in the environment).",
                        t_start=t, t_end=t, metric_name="step_db", metric_value=round(float(step), 1),
                        threshold=STEP_DB))
    # (c) gaps in the audio packet timeline
    if pr.audio is not None and len(pr.audio.pts) > 5:
        apts = np.sort(pr.audio.pts[~np.isnan(pr.audio.pts)])
        d = np.diff(apts)
        nominal = float(np.median(d[d > 0])) if np.any(d > 0) else 0.0
        thr = max(3 * nominal, AUDIO_GAP_MIN_S)
        for i in np.flatnonzero(d > thr):
            findings.append(Finding(
                "T08_audio", "AUDIO_TIMESTAMP_GAP", STRONG if d[i] >= 1.0 else MODERATE,
                f"Audio packet timestamps jump {d[i]:.3f} s (nominal packet interval {nominal * 1000:.1f} ms).",
                t_start=float(apts[i]), t_end=float(apts[i + 1]), metric_name="gap_s", metric_value=round(float(d[i]), 4),
                threshold=round(thr, 4)))
    # (d) sound events (unverified classifier output)
    events_note = "Sound-event classifier not run."
    if classify and panns.available():
        probs = panns.classify_windows(wav[: int(min(dur, MAX_AUDIO_S) * SR)])
        groups = panns.group_scores(probs)
        for group, scores in groups.items():
            hits = np.flatnonzero(scores >= EVENT_THRESHOLD)
            for a, b in _merge_runs(hits):
                findings.append(Finding(
                    "T08_audio", f"SOUND_EVENT_{group.upper()}", INFO,
                    f"PANNs CNN14 classifier suggests '{group.replace('_', ' ')}' (max probability "
                    f"{scores[a:b + 1].max():.2f}). Unverified classifier output; listen to confirm.",
                    t_start=float(a), t_end=float(b + 2), metric_name="probability",
                    metric_value=round(float(scores[a:b + 1].max()), 3), threshold=EVENT_THRESHOLD))
        events_note = f"Sound-event classifier: PANNs CNN14 (AudioSet), threshold {EVENT_THRESHOLD}."
    elif classify:
        events_note = "Sound-event classifier unavailable (weights not downloaded)."
    if spectrogram_path is not None:
        try:
            from services.audio.acoustic_forensics import render_spectrogram_image

            render_spectrogram_image(wav[: SR * 120], SR, spectrogram_path)
        except Exception:
            spectrogram_path = None
    metrics = {"duration_s": round(dur, 2), "sample_rate_examined": SR, "peak": round(peak, 4),
               "clipping_share": round(clipping, 5), "mean_level_dbfs": round(float(np.mean(level)), 1),
               "dropouts": sum(1 for f in findings if f.kind == "AUDIO_DROPOUT"),
               "level_steps": sum(1 for f in findings if f.kind == "AUDIO_LEVEL_STEP"),
               "timestamp_gaps": sum(1 for f in findings if f.kind == "AUDIO_TIMESTAMP_GAP"),
               "sound_events": sum(1 for f in findings if f.kind.startswith("SOUND_EVENT")),
               "spectrogram": str(spectrogram_path) if spectrogram_path else "", "classifier": events_note}
    summary = (f"{dur:.1f} s audio: {metrics['dropouts']} dropout(s), {metrics['level_steps']} level step(s), "
               f"{metrics['timestamp_gaps']} timestamp gap(s), {metrics['sound_events']} candidate sound event(s). "
               f"{events_note}")
    r = TestResult("T08_audio", COMPLETED, summary, metrics, findings)
    r.duration_s = round(time.perf_counter() - t0, 3)
    return r, wav


def _merge_runs(idx: np.ndarray):
    out = []
    for i in idx:
        if out and i - out[-1][1] <= 1:
            out[-1][1] = int(i)
        else:
            out.append([int(i), int(i)])
    return [tuple(x) for x in out]


def run_av_sync_test(pr: ProbeResult, wav: Optional[np.ndarray]) -> TestResult:
    t0 = time.perf_counter()
    if not pr.ok:
        return TestResult("T09_av_sync", INCONCLUSIVE, pr.error)
    if pr.audio is None:
        return TestResult("T09_av_sync", SKIPPED, "No audio stream, so synchronisation does not apply.")
    v, a = pr.video, pr.audio
    vpts = np.sort(v.pts[~np.isnan(v.pts)])
    apts = np.sort(a.pts[~np.isnan(a.pts)])
    if len(vpts) < 2 or len(apts) < 2:
        return TestResult("T09_av_sync", INCONCLUSIVE, "Too few timestamped packets to compare streams.")
    vdur = float(vpts[-1] - vpts[0])
    adur = (len(wav) / SR) if wav is not None else float(apts[-1] - apts[0])
    start_offset = float(apts[0] - vpts[0])
    findings = []
    if abs(start_offset) > AV_START_TOL_S:
        findings.append(Finding("T09_av_sync", "AV_START_OFFSET", MODERATE,
                                f"Audio starts {start_offset:+.3f} s relative to video (tolerance {AV_START_TOL_S} s).",
                                t_start=float(min(apts[0], vpts[0])), t_end=float(max(apts[0], vpts[0])),
                                metric_name="start_offset_s", metric_value=round(start_offset, 3),
                                threshold=AV_START_TOL_S))
    if abs(vdur - adur) > AV_DURATION_TOL_S:
        findings.append(Finding("T09_av_sync", "AV_DURATION_MISMATCH", MODERATE,
                                f"Audio lasts {adur:.2f} s but video {vdur:.2f} s. Removing or inserting material in one "
                                "stream only produces this; so can some recorders.",
                                metric_name="duration_diff_s", metric_value=round(adur - vdur, 3),
                                threshold=AV_DURATION_TOL_S))
    metrics = {"video_span_s": round(vdur, 3), "audio_span_s": round(adur, 3),
               "start_offset_s": round(start_offset, 4), "duration_diff_s": round(adur - vdur, 4),
               "limitation": "Content-based lip/impact sync is not measured; only stream timing is compared."}
    summary = (f"Audio starts {start_offset:+.3f} s from video; lengths differ by {adur - vdur:+.2f} s. "
               "Stream timing only (content sync not assessed).")
    r = TestResult("T09_av_sync", COMPLETED, summary, metrics, findings)
    r.duration_s = round(time.perf_counter() - t0, 3)
    return r
