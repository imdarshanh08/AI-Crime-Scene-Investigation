"""Real-world AMI Meeting Corpus (CC BY 4.0) diarization DER & SDM ASR + Google FLEURS Hindi ASR/translation benchmark.

Evaluates:
  1. TRACE-AI `services/audio/speaker_segments.segment_recording` on real 16kHz Single Distant Microphone (SDM)
     AMI meetings (`diarizers-community/ami` test split), computing exact 10ms-frame DER (Missed, False Alarm,
     Speaker Confusion) both ALL speech and NO-OVERLAP speech, plus speaker count accuracy and threshold comparison.
  2. Faster-Whisper (`tiny`, `base`, `small`) WER & CER on distant-mic meeting speech (`edinburghcstr/ami` sdm/test).
  3. Multilingual Hindi transcription (WER, CER, language detection accuracy) & English translation runtime on
     Google FLEURS `hi_in` test (`CC BY 4.0`).

Usage:
  python -m evaluation.realworld.ami_diar_asr_bench
"""
from __future__ import annotations

import itertools
import json
import os
import re
import sys
import tempfile
import time
import unicodedata
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

DATA = ROOT / "datasets" / "realworld"
OUT = ROOT / "outputs" / "benchmarks" / "realworld" / "audio"


def norm_en(text: str) -> List[str]:
    return re.sub(r"[^a-z0-9' ]+", " ", text.lower()).split()


def norm_chars(text: str) -> List[str]:
    # Strip punctuation/whitespace variations while preserving Devanagari/Latin characters
    cleaned = "".join(ch for ch in text.lower() if not unicodedata.category(ch).startswith(("P", "Z")))
    return list(cleaned)


def norm_unicode_words(text: str) -> List[str]:
    cleaned = "".join(" " if unicodedata.category(ch).startswith(("P", "Z")) else ch for ch in text.lower())
    return cleaned.split()


def edit_ops(ref: List[str], hyp: List[str]) -> int:
    prev = list(range(len(hyp) + 1))
    for i, r in enumerate(ref, 1):
        cur = [i] + [0] * len(hyp)
        for j, h in enumerate(hyp, 1):
            cur[j] = min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (r != h))
        prev = cur
    return prev[-1]


def compute_der(
    ref_starts: List[float],
    ref_ends: List[float],
    ref_spks: List[str],
    hyp_segs: List[Dict],
    total_dur_s: float,
    step_s: float = 0.01,
) -> Dict[str, float]:
    n_frames = int(round(total_dur_s / step_s))
    ref_map: Dict[int, List[int]] = defaultdict(list)
    spk_idx = {s: idx for idx, s in enumerate(sorted(set(ref_spks)))}
    ref_grid = [[] for _ in range(n_frames)]
    for s, e, sp in zip(ref_starts, ref_ends, ref_spks):
        i0 = max(0, int(round(s / step_s)))
        i1 = min(n_frames, int(round(e / step_s)))
        sid = spk_idx[sp]
        for fi in range(i0, i1):
            if sid not in ref_grid[fi]:
                ref_grid[fi].append(sid)

    hyp_spks = sorted({seg["speaker"] for seg in hyp_segs})
    hyp_idx = {s: idx for idx, s in enumerate(hyp_spks)}
    hyp_grid = [[] for _ in range(n_frames)]
    for seg in hyp_segs:
        i0 = max(0, int(round(float(seg["start"]) / step_s)))
        i1 = min(n_frames, int(round(float(seg["end"]) / step_s)))
        hid = hyp_idx[seg["speaker"]]
        for fi in range(i0, i1):
            if hid not in hyp_grid[fi]:
                hyp_grid[fi].append(hid)

    n_r, n_h = len(spk_idx), len(hyp_idx)
    conf_mat = np.zeros((n_r, n_h), dtype=np.int64)
    for fi in range(n_frames):
        for r in ref_grid[fi]:
            for h in hyp_grid[fi]:
                conf_mat[r, h] += 1

    # Exact optimal one-to-one mapping between reference and predicted speakers
    best_match = {}
    if n_r > 0 and n_h > 0:
        if n_h <= 8 and n_r <= 8:
            best_score = -1
            if n_r <= n_h:
                for perm in itertools.permutations(range(n_h), n_r):
                    sc = sum(int(conf_mat[r, perm[r]]) for r in range(n_r))
                    if sc > best_score:
                        best_score = sc
                        best_match = {r: perm[r] for r in range(n_r)}
            else:
                for perm in itertools.permutations(range(n_r), n_h):
                    sc = sum(int(conf_mat[perm[h], h]) for h in range(n_h))
                    if sc > best_score:
                        best_score = sc
                        best_match = {perm[h]: h for h in range(n_h)}
        else:
            used_r, used_h = set(), set()
            for r, h in sorted(
                ((int(conf_mat[i, j]), i, j) for i in range(n_r) for j in range(n_h)),
                reverse=True,
            ):
                if r not in used_r and h not in used_h:
                    used_r.add(r)
                    used_h.add(h)
                    best_match[r] = h

    def score_frames(ignore_overlap: bool) -> Dict[str, float]:
        tot_ref = miss = fa = conf = 0
        for fi in range(n_frames):
            rs = ref_grid[fi]
            hs = hyp_grid[fi]
            if ignore_overlap and len(rs) > 1:
                continue
            nr, nh = len(rs), len(hs)
            tot_ref += nr
            if nr == 0 and nh > 0:
                fa += nh
            elif nr > 0 and nh == 0:
                miss += nr
            elif nr > 0 and nh > 0:
                if nr > nh:
                    miss += nr - nh
                elif nh > nr:
                    fa += nh - nr
                matched = sum(1 for r in rs if best_match.get(r) in hs)
                conf += min(nr, nh) - matched
        der = (miss + fa + conf) / tot_ref if tot_ref else 0.0
        return {
            "ref_speech_s": round(tot_ref * step_s, 2),
            "miss_pct": round(100.0 * miss / max(tot_ref, 1), 2),
            "fa_pct": round(100.0 * fa / max(tot_ref, 1), 2),
            "confusion_pct": round(100.0 * conf / max(tot_ref, 1), 2),
            "der_pct": round(100.0 * der, 2),
        }

    return {
        "ref_speakers": n_r,
        "hyp_speakers": n_h,
        "all_speech": score_frames(ignore_overlap=False),
        "no_overlap": score_frames(ignore_overlap=True),
    }


def eval_ami_diarization(thresholds=(0.15, 0.25)):
    from services.audio import speaker_segments as SP

    pf = pq.ParquetFile(DATA / "ami_diar" / "sdm_test_00000.parquet")
    tbl = pf.read().to_pydict()
    tmp_dir = Path(tempfile.mkdtemp(prefix="ami_wav_"))
    results = []
    try:
        for thr in thresholds:
            rows_res = []
            t0_all = time.perf_counter()
            for idx in range(len(tbl["audio"])):
                aud = tbl["audio"][idx]
                wav_path = tmp_dir / f"ami_{idx}_{Path(aud['path']).name}"
                if not wav_path.exists():
                    wav_path.write_bytes(aud["bytes"])
                import wave
                with wave.open(str(wav_path), "rb") as w:
                    dur_s = w.getnframes() / float(w.getframerate())
                t0 = time.perf_counter()
                rec = SP.segment_recording(
                    f"AMI-{idx}",
                    wav_path,
                    vad="silero",
                    threshold=thr,
                    max_speakers=6,
                    use_channels=False,
                    save=False,
                    check_gatekeeper=False,
                )
                elapsed = time.perf_counter() - t0
                der = compute_der(
                    tbl["timestamps_start"][idx],
                    tbl["timestamps_end"][idx],
                    tbl["speakers"][idx],
                    rec["segments"],
                    dur_s,
                )
                rows_res.append({
                    "meeting": Path(aud["path"]).stem,
                    "duration_s": round(dur_s, 1),
                    "proc_s": round(elapsed, 2),
                    "segments": len(rec["segments"]),
                    **der,
                })
                print(
                    f"AMI DIAR thr={thr:.2f} | {Path(aud['path']).stem:22s} | dur={dur_s:.0f}s "
                    f"| spk {der['hyp_speakers']}/{der['ref_speakers']} | "
                    f"DER_all={der['all_speech']['der_pct']:.2f}% (no_ov={der['no_overlap']['der_pct']:.2f}%)",
                    flush=True,
                )
            avg_all = float(np.mean([r["all_speech"]["der_pct"] for r in rows_res]))
            avg_no = float(np.mean([r["no_overlap"]["der_pct"] for r in rows_res]))
            results.append({
                "threshold": thr,
                "meetings_count": len(rows_res),
                "mean_der_all_pct": round(avg_all, 2),
                "mean_der_no_overlap_pct": round(avg_no, 2),
                "elapsed_s": round(time.perf_counter() - t0_all, 2),
                "meetings": rows_res,
            })
    finally:
        import shutil
        shutil.rmtree(tmp_dir, ignore_errors=True)
    return results


def eval_ami_asr(limit: int = 200, sizes=("tiny", "base", "small")):
    from faster_whisper import WhisperModel

    pf = pq.ParquetFile(DATA / "ami_asr" / "sdm_test_00000.parquet")
    tbl = pf.read().to_pydict()
    total_rows = len(tbl["text"])
    step = max(1, total_rows // limit)
    indices = list(range(0, total_rows, step))[:limit]
    tmp_dir = Path(tempfile.mkdtemp(prefix="ami_asr_wav_"))
    wavs = []
    for idx in indices:
        wp = tmp_dir / f"seg_{idx}.wav"
        wp.write_bytes(tbl["audio"][idx]["bytes"])
        wavs.append((idx, wp, tbl["text"][idx]))

    out = []
    try:
        for sz in sizes:
            dl = ROOT / "models" / f"whisper_{sz}"
            if not dl.is_dir():
                dl = ROOT / "datasets" / "realworld" / "models" / f"whisper_{sz}"
            t_load = time.perf_counter()
            model = WhisperModel(sz, device="cpu", compute_type="int8", download_root=str(dl))
            load_s = time.perf_counter() - t_load
            w_errs = w_tot = c_errs = c_tot = 0
            proc_s = aud_s = 0.0
            for idx, wp, ref in wavs:
                t0 = time.perf_counter()
                segs, info = model.transcribe(str(wp), beam_size=5, vad_filter=True, language="en")
                hyp = " ".join(s.text for s in segs).strip()
                proc_s += time.perf_counter() - t0
                aud_s += float(getattr(info, "duration", 0.0) or 0.0)
                rw, hw = norm_en(ref), norm_en(hyp)
                w_errs += edit_ops(rw, hw)
                w_tot += len(rw)
                rc, hc = list(" ".join(rw)), list(" ".join(hw))
                c_errs += edit_ops(rc, hc)
                c_tot += len(rc)
            wer = w_errs / max(w_tot, 1)
            cer = c_errs / max(c_tot, 1)
            row = {
                "model": f"faster-whisper-{sz}",
                "samples": len(wavs),
                "words": w_tot,
                "wer_pct": round(100.0 * wer, 2),
                "cer_pct": round(100.0 * cer, 2),
                "audio_s": round(aud_s, 1),
                "proc_s": round(proc_s, 2),
                "load_s": round(load_s, 2),
                "rtf": round(proc_s / max(aud_s, 1e-6), 3),
            }
            out.append(row)
            print(f"AMI ASR | {sz:6s} | n={len(wavs)} words={w_tot} WER={row['wer_pct']:.2f}% CER={row['cer_pct']:.2f}% rtf={row['rtf']:.3f}", flush=True)
    finally:
        import shutil
        shutil.rmtree(tmp_dir, ignore_errors=True)
    return out


def eval_fleurs_hi(limit: int = 80, sizes=("tiny", "base", "small")):
    from faster_whisper import WhisperModel

    pf = pq.ParquetFile(DATA / "fleurs_hi" / "hi_in_test_00000.parquet")
    tbl = pf.read().to_pydict()
    total_rows = len(tbl["transcription"])
    step = max(1, total_rows // limit)
    indices = list(range(0, total_rows, step))[:limit]
    tmp_dir = Path(tempfile.mkdtemp(prefix="fleurs_hi_wav_"))
    wavs = []
    for idx in indices:
        wp = tmp_dir / f"hi_{idx}.wav"
        wp.write_bytes(tbl["audio"][idx]["bytes"])
        wavs.append((idx, wp, tbl["transcription"][idx]))

    out = []
    try:
        for sz in sizes:
            dl = ROOT / "models" / f"whisper_{sz}"
            if not dl.is_dir():
                dl = ROOT / "datasets" / "realworld" / "models" / f"whisper_{sz}"
            model = WhisperModel(sz, device="cpu", compute_type="int8", download_root=str(dl))
            w_errs = w_tot = c_errs = c_tot = lid_ok = tr_nonempty = 0
            proc_s = aud_s = 0.0
            for k, (idx, wp, ref) in enumerate(wavs):
                t0 = time.perf_counter()
                segs, info = model.transcribe(str(wp), beam_size=5, vad_filter=True)
                hyp = " ".join(s.text for s in segs).strip()
                proc_s += time.perf_counter() - t0
                aud_s += float(getattr(info, "duration", 0.0) or 0.0)
                if getattr(info, "language", "") == "hi":
                    lid_ok += 1
                rw, hw = norm_unicode_words(ref), norm_unicode_words(hyp)
                w_errs += edit_ops(rw, hw)
                w_tot += len(rw)
                rc, hc = norm_chars(ref), norm_chars(hyp)
                c_errs += edit_ops(rc, hc)
                c_tot += len(rc)
                if k < 20:
                    tsegs, _ = model.transcribe(str(wp), beam_size=5, task="translate", language="hi", vad_filter=True)
                    if " ".join(s.text for s in tsegs).strip():
                        tr_nonempty += 1
            row = {
                "model": f"faster-whisper-{sz}",
                "samples": len(wavs),
                "words": w_tot,
                "wer_pct": round(100.0 * w_errs / max(w_tot, 1), 2),
                "cer_pct": round(100.0 * c_errs / max(c_tot, 1), 2),
                "lang_id_hi_acc_pct": round(100.0 * lid_ok / len(wavs), 2),
                "translate_en_nonempty_of_20": tr_nonempty,
                "audio_s": round(aud_s, 1),
                "proc_s": round(proc_s, 2),
            }
            out.append(row)
            print(
                f"FLEURS HI | {sz:6s} | n={len(wavs)} WER={row['wer_pct']:.2f}% CER={row['cer_pct']:.2f}% "
                f"LangID={row['lang_id_hi_acc_pct']:.1f}% tr20={tr_nonempty}/20",
                flush=True,
            )
    finally:
        import shutil
        shutil.rmtree(tmp_dir, ignore_errors=True)
    return out


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    stamp = time.strftime("%Y%m%d_%H%M%S")
    p = OUT / f"ami_fleurs_benchmark_{stamp}.json"
    res = {}
    res["ami_diarization"] = eval_ami_diarization(thresholds=(0.15, 0.25))
    p.write_text(json.dumps(res, indent=1), encoding="utf-8")
    res["ami_sdm_asr"] = eval_ami_asr(limit=150)
    p.write_text(json.dumps(res, indent=1), encoding="utf-8")
    res["fleurs_hi_asr_translation"] = eval_fleurs_hi(limit=60)
    p.write_text(json.dumps(res, indent=1), encoding="utf-8")
    print("saved", p)


if __name__ == "__main__":
    main()
