"""Milestones 1 and 2: FIND job lifecycle edge cases, and chunked, atomic uploads.

Temporary databases and folders only (TempDatabaseCase). The detector is replaced by a fake in
the job tests so that the moment a cancel arrives can be controlled; everything else (job
registry, state machine, persistence, upload, gatekeeper validation, intake) is the real code.
"""

from __future__ import annotations

import hashlib
import io
import os
import sys
import threading
import tracemalloc
import unittest
from pathlib import Path
from unittest.mock import patch

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from tests.helpers import TempDatabaseCase  # noqa: E402  (must come before core.config)

import cv2  # noqa: E402
import numpy as np  # noqa: E402

from services.find import finder_engine as FE  # noqa: E402
from services.forensics import examination as FX  # noqa: E402
from services.media import intake, media_processor, safe_upload  # noqa: E402
from services.protect import protect_engine as PE  # noqa: E402
from storage import db_manager  # noqa: E402


def make_video(path: Path, frames: int = 8, size=(64, 48), noise: bool = False) -> bytes:
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), 10.0, size)
    rng = np.random.default_rng(7)
    for i in range(frames):
        frame = rng.integers(0, 255, (size[1], size[0], 3), dtype=np.uint8) if noise else \
            np.full((size[1], size[0], 3), (i * 20) % 255, dtype=np.uint8)
        writer.write(frame)
    writer.release()
    return path.read_bytes()


class NoCopyUpload(io.BytesIO):
    """A Streamlit-like upload that fails if getvalue() is used: the code must read it in chunks,
    so the size limit applies while reading and the hash covers exactly the bytes written."""

    def __init__(self, data: bytes, name: str):
        super().__init__(data)
        self.name, self.size = name, len(data)
        self.largest_read = 0

    def getvalue(self):  # noqa: D401
        raise AssertionError("getvalue() was used instead of chunked reads")

    def read(self, n=-1):
        chunk = super().read(n)
        self.largest_read = max(self.largest_read, len(chunk))
        return chunk


class FailingUpload(NoCopyUpload):
    """Raises after the first chunk, like a dropped connection."""

    def read(self, n=-1):
        if self.tell() > 0:
            raise OSError("connection lost")
        return super().read(n)


def leftovers(folder: Path):
    return sorted(p.name for p in folder.rglob(f"*{safe_upload.PART_SUFFIX}"))


# ============================================================ Milestone 1: job lifecycle
class FindJobLifecycleTests(TempDatabaseCase):
    def setUp(self):
        super().setUp()
        self.assertTrue(str(db_manager.MASTER_DB_PATH).startswith(str(self._saved_env["tmp_root"])))
        self.addCleanup(FE.drain)
        FE.clear_find_worker_errors()

    def _run_with_late_cancel(self, result_kind: str):
        """Start a job whose search finishes only after a cancel has been requested."""
        started, may_finish = threading.Event(), threading.Event()

        def fake_search(**kwargs):
            started.set()
            self.assertTrue(may_finish.wait(10))
            return {"analysis_status": "COMPLETED", "overall_candidate_type": result_kind,
                    "frames_analyzed": 10, "frames_total": 10, "total_appearances": 0,
                    "status_message": "fake search finished", "found": False}

        with patch.object(FE, "search_object_in_video", fake_search):
            sid = FE.submit_find_search(video_path=str(self._saved_env["tmp_root"] / "v.mp4"),
                                        source_video_id="FF-1", camera_id="CAM-HOME-01",
                                        search_query="backpack", environment="HOME", footage_id="FF-1")
            self.assertTrue(started.wait(10))
            self.assertTrue(FE.cancel_find_search(sid)["accepted"])
            self.assertEqual(FE.get_find_job_status(sid)["status"], FE.JOB_CANCELLING, "control")
            may_finish.set()
            FE.drain()
        return FE.get_find_job_status(sid)

    def test_cancel_arriving_after_an_unsupported_class_result_is_not_a_failure(self):
        job = self._run_with_late_cancel(FE.CANDIDATE_UNSUPPORTED_CLASS)
        self.assertEqual(job["status"], FE.JOB_UNSUPPORTED_CLASS)
        self.assertTrue(job["cancel_requested_late"])
        self.assertIsNone(job["error_message"])
        self.assertEqual(FE.get_find_worker_errors(), [])

    def test_cancel_arriving_after_completion_is_recorded_not_hidden(self):
        job = self._run_with_late_cancel(FE.CANDIDATE_NO_MATCH)
        self.assertEqual(job["status"], FE.JOB_COMPLETED)
        self.assertTrue(job["cancel_requested_late"])
        self.assertEqual(FE.get_find_worker_errors(), [])

    def test_other_callers_still_cannot_jump_from_cancelling_to_completed(self):
        with FE._FIND_LOCK:
            FE._FIND_JOBS["SM-LATE"] = {"search_id": "SM-LATE", "status": FE.JOB_CANCELLING, "updated_at": ""}
        try:
            for outcome in (FE.JOB_COMPLETED, FE.JOB_UNSUPPORTED_CLASS):
                with self.assertRaises(FE.InvalidJobTransitionError):
                    FE.transition_find_job_state("SM-LATE", outcome)
        finally:
            with FE._FIND_LOCK:
                FE._FIND_JOBS.pop("SM-LATE", None)

    def test_finished_jobs_do_not_accumulate_without_bound(self):
        def fake_search(**kwargs):
            return {"analysis_status": "COMPLETED", "overall_candidate_type": FE.CANDIDATE_NO_MATCH,
                    "frames_analyzed": 1, "frames_total": 1, "total_appearances": 0, "found": False}

        ids = []
        with patch.object(FE, "search_object_in_video", fake_search):
            for n in range(FE.FINISHED_JOBS_KEPT + 30):
                ids.append(FE.submit_find_search(video_path="v.mp4", source_video_id=f"FF-{n}",
                                                 camera_id="CAM-HOME-01", search_query="backpack",
                                                 environment="HOME", footage_id=f"FF-{n}"))
                FE.drain()
        with FE._FIND_LOCK:
            kept = len(FE._FIND_JOBS)
        self.assertLessEqual(kept, FE.FINISHED_JOBS_KEPT + 1)
        self.assertIsNotNone(FE.get_find_job_status(ids[-1]), "the latest job is still visible")
        self.assertIsNone(FE.get_find_job_status(ids[0]), "the oldest finished job was released")
        with db_manager.get_db_connection() as conn:
            sessions = conn.execute("SELECT COUNT(*) FROM find_sessions").fetchone()[0]
        self.assertGreaterEqual(sessions, len(ids), "pruning memory never removes stored records")


# ============================================================ Milestone 2: uploads
class StreamingUploadTests(TempDatabaseCase):
    def setUp(self):
        super().setUp()
        self.tmp = Path(self._saved_env["tmp_root"])
        for folder in (FE.FIND_HOME_DIR, intake.UPLOAD_DIR, PE.PROTECT_SIMULATION_UPLOADS_DIR):
            self.assertTrue(str(folder).startswith(str(self.tmp)), f"not isolated: {folder}")
        self.addCleanup(FX.drain)
        self.video = make_video(self.tmp / "clip.mp4")
        self.sha = hashlib.sha256(self.video).hexdigest()
        self.case = db_manager.create_investigation("Upload Case")["investigation_id"]

    def test_find_upload_is_chunked_hashed_and_atomic(self):
        up = NoCopyUpload(self.video, "home cam.mp4")
        rec = FE.save_uploaded_find_video(up, environment="HOME", camera_id="CAM-HOME-01")
        stored = Path(rec["file_path"])
        self.assertEqual(stored.read_bytes(), self.video)
        self.assertEqual(rec["sha256_hash"], self.sha)
        self.assertLessEqual(up.largest_read, safe_upload.CHUNK_BYTES)
        self.assertEqual(leftovers(FE.FIND_HOME_DIR), [])

    def test_reference_image_and_protect_simulation_uploads_use_the_same_path(self):
        png = cv2.imencode(".png", np.zeros((8, 8, 3), np.uint8))[1].tobytes()
        ref = Path(FE.save_uploaded_reference_image(NoCopyUpload(png, "ref.png"), "HOME"))
        self.assertEqual(ref.read_bytes(), png)
        sim = PE.save_uploaded_sim_video(NoCopyUpload(self.video, "sim.mp4"))
        self.assertEqual(Path(sim["file_path"]).read_bytes(), self.video)
        self.assertEqual(leftovers(self.tmp), [])

    def test_oversized_upload_is_refused_and_leaves_nothing(self):
        big = make_video(self.tmp / "big.mp4", frames=80, size=(320, 240), noise=True)
        self.assertGreater(len(big), 1024 * 1024, "control: the test file is over 1 MB")
        before = sorted(p.name for p in FE.FIND_HOME_DIR.iterdir())
        with patch.dict(os.environ, {"TRACE_AI_MAX_UPLOAD_MB": "1"}):
            with self.assertRaises(safe_upload.UploadTooLargeError):
                FE.save_uploaded_find_video(NoCopyUpload(big, "big.mp4"), environment="HOME")
        self.assertEqual(sorted(p.name for p in FE.FIND_HOME_DIR.iterdir()), before)
        with db_manager.get_db_connection() as conn:
            self.assertEqual(conn.execute("SELECT COUNT(*) FROM find_footage").fetchone()[0], 0)

    def test_interrupted_or_empty_upload_leaves_nothing(self):
        before = sorted(p.name for p in FE.FIND_HOME_DIR.iterdir())
        with self.assertRaises(OSError):
            safe_upload.stream_upload_to_disk(FailingUpload(self.video * 4, "x.mp4"), FE.FIND_HOME_DIR / "x.mp4",
                                              chunk_bytes=1024)
        with self.assertRaises(safe_upload.EmptyUploadError):
            safe_upload.stream_upload_to_disk(NoCopyUpload(b"", "e.mp4"), FE.FIND_HOME_DIR / "e.mp4")
        self.assertEqual(sorted(p.name for p in FE.FIND_HOME_DIR.iterdir()), before)

    def test_an_existing_file_is_never_overwritten(self):
        target = self.tmp / "same_name.mp4"
        target.write_bytes(b"earlier evidence")
        out = safe_upload.stream_upload_to_disk(NoCopyUpload(self.video, "same_name.mp4"), target)
        self.assertEqual(target.read_bytes(), b"earlier evidence")
        self.assertNotEqual(out["path"], target)
        self.assertEqual(Path(out["path"]).read_bytes(), self.video)

    def test_stale_temporary_files_are_swept_but_nothing_else(self):
        folder = self.tmp / "sweep"
        folder.mkdir()
        stale, fresh, other = folder / f".a{safe_upload.PART_SUFFIX}", folder / f".b{safe_upload.PART_SUFFIX}", folder / "evidence.part"
        for p in (stale, fresh, other):
            p.write_bytes(b"x")
        os.utime(stale, (1, 1))
        os.utime(other, (1, 1))
        self.assertEqual(safe_upload.sweep_stale_parts(folder), 1)
        self.assertEqual(sorted(p.name for p in folder.iterdir()), sorted([fresh.name, other.name]))

    def test_intake_never_registers_a_partial_file_left_under_the_evidence_name(self):
        png = cv2.imencode(".png", np.full((64, 64, 3), 90, np.uint8))[1].tobytes()
        sha = hashlib.sha256(png).hexdigest()
        partial = intake.UPLOAD_DIR / f"{sha[:12]}_scene.png"
        partial.write_bytes(png[: len(png) // 2])            # an interrupted earlier write
        result = intake.register_upload(NoCopyUpload(png, "scene.png"), "Photo", investigation_id=self.case)
        self.assertEqual(result.status, "registered")
        stored = Path(result.source["file_path"])
        self.assertEqual(hashlib.sha256(stored.read_bytes()).hexdigest(), result.source["sha256_hash"])
        self.assertEqual(result.source["sha256_hash"], sha)
        self.assertEqual(partial.read_bytes(), png[: len(png) // 2], "the earlier file is left untouched")

    def test_identical_reupload_reuses_the_stored_file(self):
        png = cv2.imencode(".png", np.full((16, 16, 3), 30, np.uint8))[1].tobytes()
        first = media_processor.save_uploaded_stream(NoCopyUpload(png, "p.png"), intake.UPLOAD_DIR)
        second = media_processor.save_uploaded_stream(NoCopyUpload(png, "p.png"), intake.UPLOAD_DIR)
        self.assertEqual(first["path"], second["path"])
        self.assertEqual(len(list(intake.UPLOAD_DIR.glob("*_p.png"))), 1)

    def test_find_upload_memory_stays_below_the_file_size(self):
        # A measurement, not a regression test: it passes on the old code too, because CPython's
        # BytesIO.getvalue() shares its buffer instead of copying it. Streamlit holds the whole
        # upload in memory before this code runs; that is not changed here.
        big = make_video(self.tmp / "mem.mp4", frames=90, size=(640, 480), noise=True)
        self.assertGreater(len(big), 4 * 1024 * 1024, "control: a multi-megabyte file")
        up = NoCopyUpload(big, "mem.mp4")
        up.getvalue = lambda: io.BytesIO.getvalue(up)       # allow the old code path to run, so it can be measured
        tracemalloc.start()
        try:
            FE.save_uploaded_find_video(up, environment="HOME")
            _, peak = tracemalloc.get_traced_memory()
        finally:
            tracemalloc.stop()
        self.assertLess(peak, len(big) // 2, f"peak Python allocation {peak} bytes for a {len(big)}-byte upload")


if __name__ == "__main__":
    unittest.main()
