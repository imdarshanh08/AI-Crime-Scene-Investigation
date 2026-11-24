"""Long-recording check: examination time and peak memory on a multi-minute video.

Builds a long 720p test video by looping a real clip (re-encoded with continuous
timestamps), runs the full forensic examination and records wall time, frames/second
and peak process memory. The loop points are real splices, so the examination is
expected to report them; the point of this benchmark is resource use, not accuracy.

Usage:  python -m evaluation.bench_long_video [--minutes 5]
"""

from __future__ import annotations

import argparse
import threading
import time
from fractions import Fraction
from pathlib import Path

import av
import psutil

from core.config import OUTPUT_DIR
from evaluation.results import save_result
from services.forensics.examination import examine_now

SRC_GLOB = "find_evidence/home/*.mp4"


def build(minutes: float, out: Path) -> Path:
    src = sorted(OUTPUT_DIR.glob(SRC_GLOB))[0]
    c = av.open(str(src))
    s = c.streams.video[0]
    fps = float(s.average_rate or 25)
    frames = [f.to_ndarray(format="yuv420p") for f in c.decode(s)]
    w, h = s.width, s.height
    c.close()
    total = int(minutes * 60 * fps)
    tmp = out.with_suffix(".part.mp4")
    tb = Fraction(1, 90000)
    o = av.open(str(tmp), mode="w")
    v = o.add_stream("libx264", rate=Fraction(round(fps * 1000), 1000))
    v.width, v.height, v.pix_fmt = w, h, "yuv420p"
    v.time_base = tb
    v.options = {"preset": "ultrafast", "crf": "26"}
    for i in range(total):
        fr = av.VideoFrame.from_ndarray(frames[i % len(frames)], format="yuv420p")
        fr.pts = int(round(i / fps / tb))
        fr.time_base = tb
        for p in v.encode(fr):
            o.mux(p)
    for p in v.encode(None):
        o.mux(p)
    o.close()
    tmp.replace(out)   # only a complete file ever gets the final name
    return out


def run(minutes: float = 5.0) -> dict:
    out = OUTPUT_DIR / "evaluation" / f"long_{int(minutes)}min.mp4"
    if not out.is_file():
        build(minutes, out)
    proc = psutil.Process()
    peak = [proc.memory_info().rss]
    stop = threading.Event()

    def sample():
        while not stop.is_set():
            peak[0] = max(peak[0], proc.memory_info().rss)
            time.sleep(0.2)

    th = threading.Thread(target=sample, daemon=True)
    th.start()
    t0 = time.perf_counter()
    res = examine_now(out, classify_audio=False)
    elapsed = time.perf_counter() - t0
    stop.set()
    th.join()
    frames = res["summary"]["frames"]
    metrics = {"minutes": minutes, "frames": frames, "elapsed_s": round(elapsed, 1),
               "frames_per_second": round(frames / elapsed, 1), "peak_process_ram_mb": round(peak[0] / 1024 ** 2, 1),
               "file_mb": round(out.stat().st_size / 1024 ** 2, 1), "assessment": res["assessment"],
               "tests": res["summary"]["tests"]}
    save_result("long_video", metrics, dataset={"name": f"{minutes:.0f}-minute 720p looped real clip"},
                method="Full forensic examination (audio classifier off), single process, CPU decoding",
                notes="Loop points are genuine splices; this benchmark measures resource use.")
    return metrics


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--minutes", type=float, default=5.0)
    print(run(ap.parse_args().minutes))
