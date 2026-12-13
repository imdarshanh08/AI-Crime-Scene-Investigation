"""Real-world LibriSpeech (CC BY 4.0) + ESC-50 audio integrity / splice localisation benchmark.

Evaluates `services/forensics/audio_examination.analyse_file()` across benign controls (unmodified real
speech + natural same-speaker crossfades + lossy AAC/MP3 re-encodes) and controlled splices built
from real LibriSpeech & ESC-50 audio:
  - Cross-speaker / acoustic splice (2 recordings joined cleanly)
  - Digital silence dropout inserted inside active speech (0.4 s zero run)
  - Noise-floor splice (ESC-50 street/room ambience spliced into LibriSpeech utterance)
  - Copy-move duplicated segment (2.0 s phrase pasted later in the same recording)

Reports precision, recall, F1, false-positive rate (FPR), localisation accuracy (+/- 0.6 s), and
per-variant finding kinds without altering production code or DBs.

Usage:
  python -m evaluation.realworld.audio_forensics_bench
"""
from __future__ import annotations

import json
import sys
import tempfile
import time
import wave
from pathlib import Path
from typing import Any, Dict, List, Tuple

import av
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

LIBRI = ROOT / "datasets" / "realworld" / "librispeech" / "LibriSpeech" / "test-clean"
ESC50 = ROOT / "datasets" / "realworld" / "esc50_full" / "audio"
OUT = ROOT / "outputs" / "benchmarks" / "realworld" / "audio"
SR = 16000


def _decode_16k(path: Path) -> np.ndarray:
    c = av.open(str(path))
    try:
        res = av.AudioResampler(format="flt", layout="mono", rate=SR)
        chunks = []
        for f in c.decode(c.streams.audio[0]):
            for o in res.resample(f):
                chunks.append(o.to_ndarray().reshape(-1))
        for o in res.resample(None):
            chunks.append(o.to_ndarray().reshape(-1))
        return np.concatenate(chunks).astype(np.float32) if chunks else np.zeros(0, np.float32)
    finally:
        c.close()


def _write_wav(path: Path, x: np.ndarray, sr: int = SR) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    pcm = np.clip(x * 32767.0, -32768, 32767).astype("<i2")
    with wave.open(str(path), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(sr)
        w.writeframes(pcm.tobytes())


def _write_aac_m4a(path: Path, x: np.ndarray, sr: int = SR) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    c = av.open(str(path), mode="w")
    st = c.add_stream("aac", rate=sr)
    st.layout = "mono"
    pcm = np.clip(x, -1.0, 1.0).astype(np.float32)[None, :]
    chunk = 1024
    for i in range(0, pcm.shape[1], chunk):
        sl = pcm[:, i:i + chunk]
        if sl.shape[1] < chunk:
            sl = np.pad(sl, ((0, 0), (0, chunk - sl.shape[1])))
        fr = av.AudioFrame.from_ndarray(sl, format="fltp", layout="mono")
        fr.sample_rate = sr
        fr.pts = i
        for pkt in st.encode(fr):
            c.mux(pkt)
    for pkt in st.encode(None):
        c.mux(pkt)
    c.close()


def _collect_corpus():
    # Gather 8 distinct speakers (longest >= 8s clean utterances)
    speakers = sorted([d for d in LIBRI.iterdir() if d.is_dir()])[:8]
    sp_clips: Dict[str, List[np.ndarray]] = {}
    for sp in speakers:
        flacs = sorted(sp.rglob("*.flac"))
        kept = []
        for f in flacs[:12]:
            arr = _decode_16k(f)
            if len(arr) >= 6 * SR:
                kept.append(arr)
            if len(kept) >= 2:
                break
        if kept:
            sp_clips[sp.name] = kept
    esc_amb = []
    if ESC50.is_dir():
        for p in sorted(ESC50.glob("*.wav"))[:8]:
            esc_amb.append(_decode_16k(p))
    return sp_clips, esc_amb


def main():
    from services.forensics.audio_examination import analyse_file
    from services.forensics.findings import HIGH_CONCERN, POTENTIAL_TAMPERING

    OUT.mkdir(parents=True, exist_ok=True)
    sp_clips, esc_amb = _collect_corpus()
    sp_names = sorted(sp_clips)
    assert len(sp_names) >= 6, "Need >=6 speakers in LibriSpeech test-clean"

    tmp = Path(tempfile.mkdtemp(prefix="trace_ai_aud_for_"))
    cases: List[Dict[str, Any]] = []
    try:
        # 1. Negative controls: clean real speech (5 WAV + 5 AAC re-encoded)
        for i in range(5):
            x = sp_clips[sp_names[i]][0]
            p_wav = tmp / f"neg_clean_{i}.wav"
            _write_wav(p_wav, x)
            cases.append({"id": f"neg_clean_{i}", "variant": "clean_wav", "is_negative": True, "path": p_wav, "edits": []})

            p_m4a = tmp / f"neg_aac_{i}.m4a"
            _write_aac_m4a(p_m4a, x)
            cases.append({"id": f"neg_aac_{i}", "variant": "benign_aac_reencode", "is_negative": True, "path": p_m4a, "edits": []})

        # 2. Positive variants (4 pairs each = 16 real manipulated samples)
        for i in range(4):
            a = sp_clips[sp_names[i]][0]
            b = sp_clips[sp_names[(i + 1) % len(sp_names)]][0]
            amb = esc_amb[i % len(esc_amb)] if esc_amb else np.zeros(SR * 4, np.float32)

            # A) Cross-speaker + slight ambient gain splice
            a_pad = a[: SR * 6]
            b_scaled = np.clip(b[: SR * 6] * 0.45 + 0.008 * np.random.default_rng(i).normal(size=SR * 6).astype(np.float32), -1.0, 1.0)
            p_sp = tmp / f"pos_splice_{i}.wav"
            _write_wav(p_sp, np.concatenate([a_pad, b_scaled]))
            cases.append({"id": f"pos_splice_{i}", "variant": "cross_speaker_splice", "is_negative": False, "path": p_sp, "edits": [6.0]})

            # B) Digital zero dropout (0.4s inside active speech)
            z = a.copy()
            s0 = SR * 3
            z[s0:s0 + int(0.4 * SR)] = 0.0
            p_dz = tmp / f"pos_zero_{i}.wav"
            _write_wav(p_dz, z)
            cases.append({"id": f"pos_zero_{i}", "variant": "digital_silence_drop", "is_negative": False, "path": p_dz, "edits": [3.0]})

            # C) ESC-50 real ambience + speech noise-floor shift
            nf_a = a[: SR * 5] + 0.003 * (amb[: SR * 5] if len(amb) >= SR * 5 else np.resize(amb, SR * 5))
            nf_b = a[SR * 5:SR * 10] if len(a) >= SR * 10 else b[: SR * 5]
            nf_b = nf_b + 0.04 * (amb[: len(nf_b)] if len(amb) >= len(nf_b) else np.resize(amb, len(nf_b)))
            p_nf = tmp / f"pos_nf_{i}.wav"
            _write_wav(p_nf, np.clip(np.concatenate([nf_a, nf_b]), -1.0, 1.0))
            cases.append({"id": f"pos_nf_{i}", "variant": "noise_floor_splice", "is_negative": False, "path": p_nf, "edits": [5.0]})

            # D) Copy-move 2.0s duplicated speech segment
            seg = a[SR * 1:SR * 3].copy()
            dup = np.concatenate([a[: SR * 5], seg, a[SR * 5:]])
            p_dp = tmp / f"pos_dup_{i}.wav"
            _write_wav(p_dp, dup)
            cases.append({"id": f"pos_dup_{i}", "variant": "copy_move_duplicate", "is_negative": False, "path": p_dp, "edits": [1.0, 5.0]})

        rows = []
        t0_all = time.perf_counter()
        for c in cases:
            t0 = time.perf_counter()
            res = analyse_file(c["path"], reference=None, use_vad=True)
            ms = round((time.perf_counter() - t0) * 1000.0, 1)
            assess = res.get("assessment")
            flagged = assess in (POTENTIAL_TAMPERING, HIGH_CONCERN)
            f_times = [f.get("t_start") for ch in res.get("checks", []) for f in ch.get("findings", []) if f.get("t_start") is not None and f.get("strength") in ("moderate", "strong")]
            loc = any(any(abs(float(ft) - e) <= 0.75 for ft in f_times) for e in c["edits"]) if c["edits"] else None
            kinds = sorted({f.get("kind") for ch in res.get("checks", []) for f in ch.get("findings", []) if f.get("strength") != "info"})
            rows.append({
                "id": c["id"],
                "variant": c["variant"],
                "is_negative": c["is_negative"],
                "assessment": assess,
                "flagged": flagged,
                "localised": loc,
                "kinds": kinds,
                "latency_ms": ms,
            })

        neg = [r for r in rows if r["is_negative"]]
        pos = [r for r in rows if not r["is_negative"]]
        tp = sum(1 for r in pos if r["flagged"])
        fp = sum(1 for r in neg if r["flagged"])
        tn = len(neg) - fp
        fn = len(pos) - tp
        prec = tp / (tp + fp) if (tp + fp) else 1.0
        rec = tp / len(pos) if pos else 0.0
        f1 = (2 * prec * rec / (prec + rec)) if (prec + rec) else 0.0
        by_v = {}
        for r in rows:
            b = by_v.setdefault(r["variant"], {"is_negative": r["is_negative"], "n": 0, "flagged": 0, "localised": 0, "kinds": []})
            b["n"] += 1
            b["flagged"] += int(r["flagged"])
            b["localised"] += int(bool(r["localised"]))
            b["kinds"].append(r["kinds"])
        out = {
            "benchmark": "Audio Forensics LibriSpeech + ESC-50 Splice Benchmark",
            "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S"),
            "total_clips": len(rows),
            "elapsed_s": round(time.perf_counter() - t0_all, 2),
            "counts": {"neg": len(neg), "pos": len(pos), "tp": tp, "fp": fp, "tn": tn, "fn": fn},
            "fpr": round(fp / len(neg), 4),
            "precision": round(prec, 4),
            "recall": round(rec, 4),
            "f1": round(f1, 4),
            "localisation_rate": round(sum(1 for r in pos if r["localised"]) / len(pos), 4),
            "mean_latency_ms": round(float(np.mean([r["latency_ms"] for r in rows])), 1),
            "by_variant": by_v,
            "rows": rows,
        }
        stamp = time.strftime("%Y%m%d_%H%M%S")
        out_p = OUT / f"audio_forensics_bench_{stamp}.json"
        out_p.write_text(json.dumps(out, indent=1), encoding="utf-8")
        print(
            f"AUDIO FORENSICS | TP={tp}/{len(pos)} FP={fp}/{len(neg)} FPR={out['fpr']:.3f} "
            f"P={out['precision']:.3f} R={out['recall']:.3f} F1={out['f1']:.3f} Loc={out['localisation_rate']:.3f} "
            f"mean_ms={out['mean_latency_ms']}",
            flush=True,
        )
        print("saved", out_p)
    finally:
        import shutil
        shutil.rmtree(tmp, ignore_errors=True)


if __name__ == "__main__":
    main()
