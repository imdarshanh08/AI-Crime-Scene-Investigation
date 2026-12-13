"""Real-world speech-recognition benchmark: Word Error Rate on LibriSpeech test-clean (OpenSLR 12, CC BY 4.0).

A deterministic subset (every k-th utterance across speakers) is transcribed with faster-whisper models on the same
settings TRACE-AI uses (CPU int8, beam 5, VAD filter) and scored against the reference transcripts. Models other than
the installed 'tiny' are downloaded to datasets/realworld/models/whisper_<size> for benchmarking only.
WER = (S + D + I) / N on normalised words (lower case, letters, digits and apostrophes only).

  python -m evaluation.realworld.asr_wer --sizes tiny base small --n 100 [--device cpu|cuda]
"""
from __future__ import annotations

import argparse
import json
import re
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "datasets" / "realworld" / "librispeech" / "LibriSpeech" / "test-clean"
MODELS = ROOT / "datasets" / "realworld" / "models"
OUT = ROOT / "outputs" / "benchmarks" / "realworld" / "asr"


def norm(text: str):
    return re.sub(r"[^a-z0-9' ]+", " ", text.lower()).split()


def edit_ops(ref, hyp):
    """Word-level Levenshtein distance (substitutions + deletions + insertions)."""
    prev = list(range(len(hyp) + 1))
    for i, r in enumerate(ref, 1):
        cur = [i] + [0] * len(hyp)
        for j, h in enumerate(hyp, 1):
            cur[j] = min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (r != h))
        prev = cur
    return prev[-1]


def subset(n: int):
    items = []
    for tr in sorted(DATA.glob("*/*/*.trans.txt")):
        for line in tr.read_text().splitlines():
            uid, text = line.split(" ", 1)
            items.append((uid, tr.parent / f"{uid}.flac", text))
    step = max(1, len(items) // n)
    return items[::step][:n], len(items)


def run(size: str, items, device: str):
    from faster_whisper import WhisperModel
    local = ROOT / "models" / "whisper_tiny" if size == "tiny" else MODELS / f"whisper_{size}"
    t_load = time.perf_counter()
    model = WhisperModel(size, device=device, compute_type="int8" if device == "cpu" else "float16",
                         download_root=str(local))
    load_s = time.perf_counter() - t_load
    errs = words = 0
    audio_s = proc_s = 0.0
    worst = []
    for uid, path, ref in items:
        t0 = time.perf_counter()
        segs, info = model.transcribe(str(path), language="en", beam_size=5, vad_filter=True)
        hyp = " ".join(s.text for s in segs)
        proc_s += time.perf_counter() - t0
        audio_s += info.duration
        r, h = norm(ref), norm(hyp)
        e = edit_ops(r, h)
        errs += e
        words += len(r)
        worst.append((e / max(len(r), 1), uid, " ".join(r)[:90], " ".join(h)[:90]))
    worst.sort(reverse=True)
    return {"model": size, "device": device, "utterances": len(items), "ref_words": words, "word_errors": errs,
            "WER": errs / words, "audio_seconds": audio_s, "processing_seconds": proc_s,
            "real_time_factor": proc_s / audio_s, "load_seconds": load_s, "worst5": worst[:5]}


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--sizes", nargs="+", default=["tiny", "base"])
    ap.add_argument("--n", type=int, default=100)
    ap.add_argument("--device", default="cpu")
    a = ap.parse_args(argv)
    items, total = subset(a.n)
    OUT.mkdir(parents=True, exist_ok=True)
    rows = []
    for s in a.sizes:
        r = run(s, items, a.device)
        r["population"] = total
        rows.append(r)
        print(f"whisper-{s:6s} {a.device}: WER={r['WER']:.3%} ({r['word_errors']}/{r['ref_words']} words, "
              f"{len(items)} utt) RTF={r['real_time_factor']:.3f}", flush=True)
    stamp = time.strftime("%Y%m%d_%H%M%S")
    (OUT / f"asr_wer_{stamp}.json").write_text(json.dumps(rows, indent=1), encoding="utf-8")
    print("saved", OUT / f"asr_wer_{stamp}.json")


if __name__ == "__main__":
    main()
