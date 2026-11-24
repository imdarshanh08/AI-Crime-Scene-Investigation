"""System performance on the case's own CCTV recordings.

Measures, per recording: decode + YOLOv8n + ByteTrack throughput (frames/s and
real-time factor), peak GPU memory, average CPU utilisation and peak process RAM.
Nothing is written to the case database; this only times the processing loop.

Usage:  python -m evaluation.bench_performance [--max-seconds 60]
"""

from __future__ import annotations

import argparse
import threading
import time
from pathlib import Path

from core.config import get_logger
from evaluation.results import save_result

log = get_logger("bench.performance")


class _Sampler:
    """Samples process CPU% and RSS every 0.25 s on a background thread."""

    def __init__(self):
        import psutil

        self.proc = psutil.Process()
        self.cpu, self.rss = [], []
        self._stop = threading.Event()
        self.proc.cpu_percent(None)
        self.t = threading.Thread(target=self._run, daemon=True)

    def _run(self):
        while not self._stop.is_set():
            self.cpu.append(self.proc.cpu_percent(None))
            self.rss.append(self.proc.memory_info().rss)
            time.sleep(0.25)

    def __enter__(self):
        self.t.start()
        return self

    def __exit__(self, *exc):
        self._stop.set()
        self.t.join()


def bench_video(model, path: str, device, max_seconds: float) -> dict:
    import cv2
    import psutil
    import torch

    cap = cv2.VideoCapture(path)
    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    limit = int(fps * max_seconds)
    frames = 0
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()
        torch.cuda.synchronize()
    with _Sampler() as s:
        t0 = time.perf_counter()
        with torch.inference_mode():
            while frames < limit:
                ok, frame = cap.read()
                if not ok:
                    break
                model.track(frame, persist=True, tracker="bytetrack.yaml", device=device, imgsz=640,
                            conf=0.35, verbose=False)
                frames += 1
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        elapsed = time.perf_counter() - t0
    cap.release()
    cores = psutil.cpu_count() or 1
    return {
        "frames": frames, "video_fps": round(fps, 2), "seconds_of_video": round(frames / fps, 2),
        "processing_fps": round(frames / elapsed, 2) if elapsed else None,
        "realtime_factor": round((frames / fps) / elapsed, 2) if elapsed else None,
        "peak_gpu_memory_mb": round(torch.cuda.max_memory_allocated() / 1024 ** 2, 1) if torch.cuda.is_available() else None,
        "mean_cpu_percent_of_machine": round(sum(s.cpu) / len(s.cpu) / cores, 1) if s.cpu else None,
        "peak_process_ram_mb": round(max(s.rss) / 1024 ** 2, 1) if s.rss else None,
        "elapsed_s": round(elapsed, 2),
    }


def run(max_seconds: float = 60.0) -> dict:
    import torch
    from ultralytics import YOLO

    from services.detection.yolo_detector import _weights_path
    from storage import db_manager

    device = 0 if torch.cuda.is_available() else "cpu"
    sources = [s for s in db_manager.get_all_sources("CCTV") if Path(s["file_path"]).is_file()]
    if not sources:
        raise SystemExit("No CCTV recordings registered.")
    per_video = {}
    t_load = time.perf_counter()
    model = YOLO(_weights_path())
    load_s = time.perf_counter() - t_load
    for src in sources:
        model = YOLO(_weights_path())  # fresh tracker state per video, as in the application
        r = bench_video(model, src["file_path"], device, max_seconds)
        r["resolution"] = f"{src['width']}x{src['height']}"
        per_video[src["camera_id"]] = r
        log.info("%s: %s", src["camera_id"], r)
    total_frames = sum(v["frames"] for v in per_video.values())
    total_time = sum(v["elapsed_s"] for v in per_video.values())
    metrics = {
        "videos": len(per_video), "total_frames": total_frames,
        "overall_processing_fps": round(total_frames / total_time, 2) if total_time else None,
        "model_load_s": round(load_s, 2),
        "max_peak_gpu_memory_mb": max((v["peak_gpu_memory_mb"] or 0) for v in per_video.values()) or None,
        "max_peak_process_ram_mb": max((v["peak_process_ram_mb"] or 0) for v in per_video.values()) or None,
        "per_video": per_video,
    }
    path = save_result(
        "performance", metrics,
        dataset={"name": "case CCTV recordings", "videos": len(per_video),
                 "files": [s["source_name"] for s in sources]},
        method=f"OpenCV decode + YOLOv8n + ByteTrack on every frame, imgsz=640, device={device}",
        notes="Excludes keyframe saving, annotated-video encoding and database writes.",
    )
    return {"path": str(path), **metrics}


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--max-seconds", type=float, default=60.0)
    out = run(ap.parse_args().max_seconds)
    print({k: v for k, v in out.items() if k != "per_video"})
    for cam, v in out["per_video"].items():
        print(cam, v)
