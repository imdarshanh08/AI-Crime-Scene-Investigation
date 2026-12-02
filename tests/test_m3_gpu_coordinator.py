"""Milestone 3: shared GPU coordination.

The coordinator policy is tested directly, with the CUDA probes replaced so the tests do not
depend on the machine. One end-to-end test drives CCTV analysis and a FIND search at the same
time through their public functions, with a fake YOLO model that records the device it is
asked to use; it needs a real CUDA device to be meaningful and is skipped without one.
Temporary databases and folders only.
"""

from __future__ import annotations

import os
import sys
import threading
import time
import unittest
from pathlib import Path
from unittest.mock import patch

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from tests.helpers import TempDatabaseCase  # noqa: E402  (must come before core.config)

import cv2  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402

from services import gpu_coordinator as GC  # noqa: E402
from services.detection import yolo_detector  # noqa: E402
from services.find import finder_engine as FE  # noqa: E402
from services.forensics import examination as FX  # noqa: E402


def fake_gpu(free_mb: float = 3000.0):
    return (patch.object(GC, "cuda_available", lambda: True), patch.object(GC, "free_vram_mb", lambda: free_mb),
            patch.object(GC, "device_name", lambda: "Fake GPU"), patch.object(GC, "release_cached_memory", lambda: None))


class _Patched(unittest.TestCase):
    free_mb = 3000.0

    def setUp(self):
        for p in fake_gpu(self.free_mb):
            p.start()
            self.addCleanup(p.stop)


class CoordinatorPolicyTests(_Patched):
    def test_second_batch_job_waits_then_runs_on_the_cpu_and_says_why(self):
        holding, release = threading.Event(), threading.Event()

        def hold():
            with GC.gpu_job("first job") as job:
                self.assertEqual(GC.choose_device()[0], 0)
                self.assertTrue(job["slot"])
                holding.set()
                release.wait(5)

        t = threading.Thread(target=hold)
        t.start()
        self.assertTrue(holding.wait(5))
        try:
            start = time.monotonic()
            with GC.gpu_job("second job", wait_s=0.2) as job:
                self.assertGreaterEqual(time.monotonic() - start, 0.15, "it waited for the slot first")
                self.assertFalse(job["slot"])
                device, why = GC.choose_device()
                self.assertEqual(device, "cpu")
                self.assertIn("busy", why)
        finally:
            release.set()
            t.join(5)
        with GC.gpu_job("third job", wait_s=0.2) as job:      # control: the slot is free again
            self.assertTrue(job["slot"])
            self.assertEqual(GC.choose_device()[0], 0)
        self.assertTrue(any(e["event"] == "cpu_fallback" and e["owner"] == "second job" for e in GC.recent_events()))

    def test_nested_jobs_in_one_thread_do_not_wait_for_themselves(self):
        with GC.gpu_job("outer"):
            start = time.monotonic()
            with GC.gpu_job("inner", wait_s=5) as inner:
                self.assertTrue(inner["nested"])
                self.assertEqual(GC.choose_device()[0], 0)
            self.assertLess(time.monotonic() - start, 1.0)

    def test_choice_outside_any_job_is_unchanged_after_a_fallback(self):
        with GC.cpu_only("test reason"):
            self.assertEqual(GC.choose_device(), ("cpu", "CPU (test reason)"))
        self.assertEqual(GC.choose_device()[0], 0)

    def test_out_of_memory_repeats_the_whole_job_on_the_cpu_once(self):
        devices = []

        def job():
            device, _ = GC.choose_device()
            devices.append(device)
            if device != "cpu":
                raise RuntimeError("CUDA out of memory. Tried to allocate 20.00 MiB")
            return "result"

        self.assertEqual(GC.run_with_cpu_retry("test job", job), "result")
        self.assertEqual(devices, [0, "cpu"])
        self.assertTrue(GC._SLOTS.acquire(blocking=False), "the slot was released")
        GC._SLOTS.release()

    def test_other_errors_are_not_retried(self):
        calls = []

        def job():
            calls.append(1)
            raise ValueError("bad input")

        with self.assertRaises(ValueError):
            GC.run_with_cpu_retry("test job", job)
        self.assertEqual(len(calls), 1)

    def test_cctv_analysis_goes_through_the_coordinator(self):
        devices = []

        def inner(*args, **kwargs):
            device, _ = yolo_detector.get_optimal_device()
            devices.append(device)
            if device != "cpu":
                raise torch.cuda.OutOfMemoryError("CUDA out of memory")
            return [], "annotated.mp4", []

        with patch.object(yolo_detector, "_run_cctv_detection_tracking", inner):
            out = yolo_detector.run_cctv_detection_tracking(video_path="v.mp4", video_id="V", source_name="v.mp4")
        self.assertEqual(out, ([], "annotated.mp4", []))
        self.assertEqual(devices, [0, "cpu"])


class LowMemoryAndNoCudaTests(_Patched):
    free_mb = 100.0

    def test_low_free_gpu_memory_selects_the_cpu(self):
        device, why = GC.choose_device()
        self.assertEqual(device, "cpu")
        self.assertIn("MB of GPU memory free", why)

    def test_without_cuda_nothing_waits(self):
        barrier, results = threading.Barrier(2, timeout=3), []

        def job(name):
            with GC.gpu_job(name, wait_s=5) as rec:
                barrier.wait()        # both jobs are inside at once: neither waited for a slot
                results.append((rec["slot"], GC.choose_device()[0]))

        with patch.object(GC, "cuda_available", lambda: False):
            threads = [threading.Thread(target=job, args=(n,)) for n in ("a", "b")]
            for t in threads:
                t.start()
            for t in threads:
                t.join(5)
        self.assertEqual(results, [(False, "cpu"), (False, "cpu")])


class _RecordingModel:
    """Stands in for YOLOv8: records how many calls run on a GPU device at the same time."""

    names = {0: "person"}
    lock = threading.Lock()
    active_gpu = 0
    peak_gpu = 0
    devices = []

    def track(self, frame=None, source=None, device="cpu", **kwargs):
        image = frame if frame is not None else source
        cls = _RecordingModel
        with cls.lock:
            cls.devices.append(device)
            if device != "cpu":
                cls.active_gpu += 1
                cls.peak_gpu = max(cls.peak_gpu, cls.active_gpu)
        time.sleep(0.02)
        with cls.lock:
            if device != "cpu":
                cls.active_gpu -= 1

        class _Result:
            boxes = None

            def plot(self_inner):
                return image
        return [_Result()]


@unittest.skipUnless(torch.cuda.is_available(), "needs a CUDA device: without one every job already runs on the CPU")
class ConcurrentBatchJobTests(TempDatabaseCase):
    def setUp(self):
        super().setUp()
        self.tmp = Path(self._saved_env["tmp_root"])
        self.addCleanup(FE.drain)
        self.addCleanup(FX.drain)
        _RecordingModel.active_gpu = _RecordingModel.peak_gpu = 0
        _RecordingModel.devices = []

    def _video(self, name: str, frames: int = 40) -> Path:
        path = self.tmp / name
        writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), 10.0, (64, 48))
        for i in range(frames):
            writer.write(np.full((48, 64, 3), (i * 6) % 255, dtype=np.uint8))
        writer.release()
        return path

    def test_cctv_analysis_and_a_find_search_never_use_the_gpu_at_the_same_time(self):
        cctv_video, find_video = self._video("cctv.mp4"), self._video("find.mp4")
        with patch.object(yolo_detector, "load_model", lambda fresh=False: _RecordingModel()), \
                patch.object(FE, "load_model", lambda fresh=False: _RecordingModel()), \
                patch.dict(os.environ, {"TRACE_AI_GPU_WAIT_S": "0.2"}):
            errors = []

            def cctv():
                try:
                    yolo_detector.run_cctv_detection_tracking(video_path=str(cctv_video), video_id="SRC-GPU-1",
                                                              source_name="cctv.mp4", frame_interval_sec=1.0)
                except Exception as exc:  # reported below
                    errors.append(exc)

            t = threading.Thread(target=cctv)
            t.start()
            sid = FE.submit_find_search(video_path=str(find_video), source_video_id="FF-GPU", camera_id="CAM-HOME-01",
                                        search_query="person", environment="HOME", footage_id="FF-GPU",
                                        enforce_integrity=False, sample_every_n_frames=1)
            t.join(60)
            FE.drain()
        self.assertEqual(errors, [])
        self.assertEqual(FE.get_find_job_status(sid)["status"], FE.JOB_COMPLETED, FE.get_find_job_status(sid))
        self.assertGreater(len(_RecordingModel.devices), 40, "control: both jobs ran frames")
        self.assertIn(0, _RecordingModel.devices, "control: the GPU was used")
        self.assertLessEqual(_RecordingModel.peak_gpu, 1, "two batch jobs ran on the GPU at the same time")


class FindOutOfMemoryTests(TempDatabaseCase):
    def setUp(self):
        super().setUp()
        self.addCleanup(FE.drain)
        for p in fake_gpu():
            p.start()
            self.addCleanup(p.stop)

    def test_find_search_out_of_memory_fails_with_a_plain_message_and_frees_the_slot(self):
        def fake_search(**kwargs):
            raise RuntimeError("CUDA out of memory. Tried to allocate 64.00 MiB")

        with patch.object(FE, "search_object_in_video", fake_search):
            sid = FE.submit_find_search(video_path="v.mp4", source_video_id="FF-OOM", camera_id="CAM-HOME-01",
                                        search_query="person", environment="HOME", footage_id="FF-OOM")
            FE.drain()
        job = FE.get_find_job_status(sid)
        self.assertEqual(job["status"], FE.JOB_FAILED)
        self.assertIn("ran out of memory", job["error_message"])
        self.assertTrue(GC._SLOTS.acquire(blocking=False), "the GPU slot was released")
        GC._SLOTS.release()


if __name__ == "__main__":
    unittest.main()
