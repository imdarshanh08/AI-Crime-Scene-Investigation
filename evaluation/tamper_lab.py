"""Controlled-tampering validation for the Digital Forensics Core.

For each clean source video, writes manipulated variants with *known* edit times,
then examines originals and variants with the same engine used in the application
and measures: detection rate per manipulation type, localisation (a moderate/strong
finding within +/-1 s of a true edit point), and false-positive rate on
untampered files (the original and a plain re-encode).

Variants
  reencode              all frames, re-encoded (negative: transcoding is not tampering)
  delete_reencoded      1.5 s removed, timestamps made continuous (hardest case)
  delete_timestamp_gap  1.5 s removed, original timestamps kept (gap in the timeline)
  insert_foreign        2 s from a different video inserted
  duplicate_sequence    1.5 s copied from earlier in the same video over later frames
  freeze                2 s replaced by one repeated frame
  audio_dropout         (audio sources only) 0.5 s of audio replaced by digital silence

Usage:  python -m evaluation.tamper_lab
"""

from __future__ import annotations

import json
import time
from fractions import Fraction
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import av
import cv2
import numpy as np

from core.config import OUTPUT_DIR, ROOT, get_logger
from evaluation.results import save_result
from services.forensics.examination import examine_now
from services.forensics.findings import HIGH_CONCERN, MODERATE, POTENTIAL_TAMPERING, STRONG

log = get_logger("tamper_lab")
LAB = OUTPUT_DIR / "evaluation" / "tamper_lab"
TB = Fraction(1, 90000)
LOCALISE_S = 1.0
MAX_SOURCE_S = 30.0

NEGATIVE = {"original", "reencode"}


def _load_frames(path: Path, max_s: float = MAX_SOURCE_S) -> Tuple[List[bytes], float, Tuple[int, int]]:
    c = av.open(str(path))
    s = c.streams.video[0]
    fps = float(s.average_rate or s.guessed_rate or 25)
    frames = []
    size = None
    for fr in c.decode(s):
        img = fr.to_ndarray(format="bgr24")
        size = (img.shape[1] - img.shape[1] % 2, img.shape[0] - img.shape[0] % 2)
        frames.append(cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 95])[1].tobytes())
        if len(frames) >= max_s * fps:
            break
    c.close()
    return frames, fps, size


def _decode(b: bytes, size) -> np.ndarray:
    img = cv2.imdecode(np.frombuffer(b, np.uint8), cv2.IMREAD_COLOR)
    if (img.shape[1], img.shape[0]) != size:
        img = cv2.resize(img, size)
    return img


def _write(out: Path, frames: List[bytes], times: List[float], fps: float, size) -> None:
    c = av.open(str(out), mode="w")
    st = c.add_stream("libx264", rate=Fraction(round(fps * 1000), 1000))
    st.width, st.height = size
    st.pix_fmt = "yuv420p"
    st.time_base = TB
    st.options = {"crf": "20", "preset": "veryfast"}
    for b, t in zip(frames, times):
        fr = av.VideoFrame.from_ndarray(_decode(b, size), format="bgr24")
        fr.pts = int(round(t / TB))
        fr.time_base = TB
        for pkt in st.encode(fr):
            c.mux(pkt)
    for pkt in st.encode(None):
        c.mux(pkt)
    c.close()


def _audio_dropout(src: Path, out: Path, at: float, length: float = 0.5) -> bool:
    """Copy video packets unchanged; decode audio, zero a window, re-encode audio (AAC)."""
    cin = av.open(str(src))
    if not cin.streams.audio:
        cin.close()
        return False
    vin, ain = cin.streams.video[0], cin.streams.audio[0]
    cout = av.open(str(out), mode="w")
    vout = cout.add_stream_from_template(vin)
    aout = cout.add_stream("aac", rate=ain.codec_context.sample_rate)
    aout.layout = ain.codec_context.layout.name
    for pkt in cin.demux(vin):
        if pkt.dts is None:
            continue
        pkt.stream = vout
        cout.mux(pkt)
    cin.close()
    cin = av.open(str(src))
    ain = cin.streams.audio[0]
    resampler = av.AudioResampler(format="fltp", layout=ain.codec_context.layout.name, rate=ain.codec_context.sample_rate)
    sr = ain.codec_context.sample_rate
    for fr in cin.decode(ain):
        for r in resampler.resample(fr):
            arr = r.to_ndarray().copy()
            t0 = float(r.pts * r.time_base) if r.pts is not None else 0.0
            a = int(max(0, (at - t0)) * sr)
            b = int(max(0, (at + length - t0)) * sr)
            if b > 0 and a < arr.shape[1]:
                arr[:, a:min(b, arr.shape[1])] = 0.0
            nf = av.AudioFrame.from_ndarray(arr, format="fltp", layout=ain.codec_context.layout.name)
            nf.sample_rate = sr
            nf.pts = r.pts
            nf.time_base = r.time_base
            for pkt in aout.encode(nf):
                cout.mux(pkt)
    for pkt in aout.encode(None):
        cout.mux(pkt)
    cin.close()
    cout.close()
    return True


def make_variants(src: Path, foreign: Path) -> List[Dict]:
    frames, fps, size = _load_frames(src)
    ffr, _, _ = _load_frames(foreign, max_s=5)
    n = len(frames)
    mid, L = n // 2, int(round(1.5 * fps))
    out_dir = LAB / src.stem[:40]
    out_dir.mkdir(parents=True, exist_ok=True)
    variants = [{"variant": "original", "path": str(src), "edits": []}]

    def emit(name, seq, times, edits):
        p = out_dir / f"{name}.mp4"
        _write(p, seq, times, fps, size)
        variants.append({"variant": name, "path": str(p), "edits": edits})

    cont = lambda k: [i / fps for i in range(k)]  # noqa: E731
    emit("reencode", frames, cont(n), [])
    seq = frames[:mid] + frames[mid + L:]
    emit("delete_reencoded", seq, cont(len(seq)), [mid / fps])
    idx = list(range(mid)) + list(range(mid + L, n))
    emit("delete_timestamp_gap", [frames[i] for i in idx], [i / fps for i in idx], [mid / fps])
    ins = ffr[: int(2 * fps)]
    seq = frames[:mid] + ins + frames[mid:]
    emit("insert_foreign", seq, cont(len(seq)), [mid / fps, (mid + len(ins)) / fps])
    s = max(int(0.1 * n), 1)
    seq = frames[:mid] + frames[s:s + L] + frames[mid + L:]
    emit("duplicate_sequence", seq, cont(len(seq)), [mid / fps, (mid + L) / fps])
    seq = frames[:mid] + [frames[mid]] * int(2 * fps) + frames[mid + int(2 * fps):]
    emit("freeze", seq, cont(len(seq)), [mid / fps, (mid + int(2 * fps)) / fps])
    ad = out_dir / "audio_dropout.mp4"
    dur = n / fps
    if _audio_dropout(src, ad, dur / 2):
        variants.append({"variant": "audio_dropout", "path": str(ad), "edits": [dur / 2]})
    return variants


def _evaluate(v: Dict, res: Dict) -> Dict:
    flagged = res["assessment"] in (POTENTIAL_TAMPERING, HIGH_CONCERN)
    ts = [f.t_start for t in res["tests"] for f in t.findings if f.strength in (MODERATE, STRONG) and f.t_start is not None]
    localised = any(any(abs(t - e) <= LOCALISE_S for t in ts) for e in v["edits"]) if v["edits"] else None
    return {"variant": v["variant"], "assessment": res["assessment"], "flagged": flagged, "localised": localised,
            "reason": res["reason"], "strong": res["summary"]["strong"], "moderate": res["summary"]["moderate"]}


def run(sources: Optional[List[str]] = None) -> Dict:
    if sources is None:
        # Unedited real recordings only: a source that is itself edited cannot serve as a clean negative.
        cands = sorted((ROOT / "archived_videos").glob("*.mp4")) + sorted((OUTPUT_DIR / "find_evidence" / "home").glob("*.mp4"))
        seen, sources = set(), []
        for p in cands:
            key = p.stat().st_size
            if key not in seen:
                seen.add(key)
                sources.append(str(p))
    rows = []
    t0 = time.perf_counter()
    for i, s in enumerate(sources):
        src = Path(s)
        foreign = Path(sources[(i + 1) % len(sources)])
        log.info("building variants for %s", src.name)
        for v in make_variants(src, foreign):
            res = examine_now(v["path"], out_dir=LAB / "_exam" / f"{src.stem[:30]}_{v['variant']}", classify_audio=False)
            row = {"source": src.name, **_evaluate(v, res)}
            rows.append(row)
            log.info("%s %s -> %s", src.name[:30], v["variant"], row["assessment"])
    by_variant: Dict[str, Dict] = {}
    for r in rows:
        b = by_variant.setdefault(r["variant"], {"n": 0, "flagged": 0, "localised": 0, "high": 0})
        b["n"] += 1
        b["flagged"] += int(r["flagged"])
        b["high"] += int(r["assessment"] == HIGH_CONCERN)
        b["localised"] += int(bool(r["localised"]))
    for name, b in by_variant.items():
        b["rate"] = b["flagged"] / b["n"]
        b["kind"] = "negative (should not be flagged)" if name in NEGATIVE else "manipulated (should be flagged)"
    neg = [r for r in rows if r["variant"] in NEGATIVE]
    pos = [r for r in rows if r["variant"] not in NEGATIVE]
    metrics = {
        "sources": len(sources), "files_examined": len(rows),
        "false_positive_rate": sum(r["flagged"] for r in neg) / len(neg) if neg else None,
        "detection_rate": sum(r["flagged"] for r in pos) / len(pos) if pos else None,
        "localisation_rate": sum(bool(r["localised"]) for r in pos) / len(pos) if pos else None,
        "by_variant": by_variant, "rows": rows, "elapsed_s": round(time.perf_counter() - t0, 1),
    }
    path = save_result("forensics", metrics,
                       dataset={"name": "controlled tampering of case videos", "sources": [Path(s).name for s in sources],
                                "variants_per_source": len(by_variant)},
                       method=f"Engine {json.dumps('dfc-1.0')}; flagged = Potential tampering or High concern; "
                              f"localised = moderate/strong finding within +/-{LOCALISE_S} s of a true edit",
                       notes="Edits are synthetic but applied to real footage; real-world manipulations can be subtler.")
    metrics["path"] = str(path)
    return metrics


if __name__ == "__main__":
    m = run()
    print("FPR", m["false_positive_rate"], "detection", m["detection_rate"], "localisation", m["localisation_rate"])
    for k, b in m["by_variant"].items():
        print(f"{k:22s} flagged {b['flagged']}/{b['n']}  high {b['high']}  localised {b['localised']}")
