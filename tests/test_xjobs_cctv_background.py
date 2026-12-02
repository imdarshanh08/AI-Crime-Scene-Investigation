"""X-JOBS: CCTV detection and tracking as a cancellable background job.

Also covers the detector change that makes cancelling safe: the annotated video is written under
a .partial.mp4 name and moved into place only after a complete pass, so a stopped, failed or
cancelled run never replaces the last complete annotated video with a partial one.
"""
from __future__ import annotations

import io
import json
import sys
import threading
import time
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from tests.helpers import TempDatabaseCase, obs  # noqa: E402  (must come before core.config)

from core import config  # noqa: E402
from services.detection import cctv_jobs, yolo_detector  # noqa: E402
from storage import db_manager  # noqa: E402


class _MemUpload(io.BytesIO):
    def __init__(self, data: bytes, name: str):
        super().__init__(data)
        self.name = name


def _mp4_bytes(frames: int, shade: int) -> bytes:
    import tempfile

    with tempfile.TemporaryDirectory() as td:
        p = Path(td) / "clip.mp4"
        vw = cv2.VideoWriter(str(p), cv2.VideoWriter_fourcc(*"mp4v"), 10.0, (160, 120))
        for i in range(frames):
            frame = np.full((120, 160, 3), shade, dtype=np.uint8)
            cv2.rectangle(frame, (10 + i, 30), (40 + i, 100), (240, 240, 240), -1)
            vw.write(frame)
        vw.release()
        return p.read_bytes()


class BackgroundJobTests(TempDatabaseCase):
    def setUp(self):
        super().setUp()
        self.case = db_manager.create_investigation("CCTV Jobs")["investigation_id"]
        self.other = db_manager.create_investigation("CCTV Other")["investigation_id"]
        for sid, cam, case in (("SRC-J1", "CAM-J1", self.case), ("SRC-J2", "CAM-J2", self.case),
                               ("SRC-JX", "CAM-JX", self.other)):
            db_manager.save_source_record(sid, f"{sid}.mp4", f"{sid}.mp4", "CCTV", camera_id=cam,
                                          sha256_hash=sid[-1] * 64, investigation_id=case)
        self.gate, self.started = threading.Event(), threading.Event()
        self.calls = []
        self.blocking = False
        real = yolo_detector.run_cctv_detection_tracking

        def fake(**kw):
            self.calls.append(kw["video_id"])
            progress = kw["progress_callback"]
            progress(0.1, "frame 3")
            self.started.set()
            if self.blocking:
                self.gate.wait(30)
            progress(0.5, "frame 15")      # raises AnalysisCancelled once a cancel was requested
            progress(1.0, "done")
            rows = [obs(f"OBS-{kw['video_id']}-{i}", kw["video_id"], kw["camera_id"], float(i), track="T1")
                    for i in range(2)]
            return rows, str(config.ANNOTATED_VIDEOS_DIR / f"{kw['video_id']}_annotated.mp4"), []

        yolo_detector.run_cctv_detection_tracking = fake
        self.addCleanup(setattr, yolo_detector, "run_cctv_detection_tracking", real)
        self.addCleanup(cctv_jobs.drain, 60)          # runs before the patch is undone
        self.addCleanup(self.gate.set)

    def _observations(self, sid):
        df = db_manager.get_all_observations_df(modality="CCTV", investigation_id=self.case)
        return sorted(df[df["Source ID"] == sid]["Observation ID"]) if not df.empty else []

    def _job(self, job_id, case=None):
        return next(j for j in cctv_jobs.list_jobs(case or self.case) if j["job_id"] == job_id)

    def test_a_background_job_saves_marks_and_audits_each_recording(self):
        job_id = cctv_jobs.submit_analysis(self.case, ["SRC-J1", "SRC-J2"], 0.4, 2.0, ["person"])
        cctv_jobs.drain(60)
        job = self._job(job_id)
        self.assertEqual((job["status"], job["done"], job["total"]), ("COMPLETED", 2, 2))
        self.assertEqual([r["outcome"] for r in job["results"]], ["analysed", "analysed"])
        self.assertEqual(self._observations("SRC-J1"), ["OBS-SRC-J1-0", "OBS-SRC-J1-1"])
        self.assertEqual(db_manager.get_source_by_id("SRC-J2")["processing_status"], "Processed")
        with db_manager.get_db_connection() as conn:
            audit = conn.execute("SELECT details FROM audit_logs WHERE action = 'Ran YOLO detection' AND entity_id = ?",
                                 ("SRC-J1",)).fetchall()
        self.assertEqual(len(audit), 1)
        self.assertIn(job_id, audit[0][0])
        status_file = Path(config.OUTPUT_DIR) / "cctv_analysis_jobs" / f"{job_id}.json"
        self.assertEqual(json.loads(status_file.read_text(encoding="utf-8"))["status"], "COMPLETED")

    def test_cancel_stops_mid_recording_and_saves_nothing_for_it(self):
        self.blocking = True
        job_id = cctv_jobs.submit_analysis(self.case, ["SRC-J1", "SRC-J2"])
        self.assertTrue(self.started.wait(30))
        self.assertFalse(cctv_jobs.cancel_analysis(job_id, self.other), "another case cannot cancel it")
        self.assertTrue(cctv_jobs.cancel_analysis(job_id, self.case))
        self.gate.set()
        cctv_jobs.drain(60)
        job = self._job(job_id)
        self.assertEqual(job["status"], "CANCELLED")
        self.assertEqual(self.calls, ["SRC-J1"], "the second recording is not started")
        self.assertEqual(len(job["results"]), 1)
        self.assertTrue(job["results"][0]["outcome"].startswith("cancelled part-way"))
        self.assertEqual(self._observations("SRC-J1"), [], "nothing saved from a partial pass")
        self.assertNotEqual(db_manager.get_source_by_id("SRC-J1").get("processing_status"), "Processed")

    def test_other_cases_recordings_and_duplicates_are_refused(self):
        with self.assertRaises(ValueError):
            cctv_jobs.submit_analysis(self.case, ["SRC-J1", "SRC-JX"])
        self.assertEqual(cctv_jobs.list_jobs(self.case), [], "nothing queued")
        self.blocking = True
        job_id = cctv_jobs.submit_analysis(self.case, ["SRC-J1"])
        with self.assertRaises(ValueError):
            cctv_jobs.submit_analysis(self.case, ["SRC-J1"])
        self.assertEqual(cctv_jobs.list_jobs(self.other), [], "not listed under another case")
        self.gate.set()
        cctv_jobs.drain(60)
        self.assertEqual(self._job(job_id)["status"], "COMPLETED")

    def test_a_job_left_by_a_stopped_server_is_reported_interrupted(self):
        folder = Path(config.OUTPUT_DIR) / "cctv_analysis_jobs"
        folder.mkdir(parents=True, exist_ok=True)
        (folder / "CCTVJOB-20200101000000-DEAD.json").write_text(json.dumps(
            {"job_id": "CCTVJOB-20200101000000-DEAD", "case_id": self.case, "status": "RUNNING", "done": 0, "total": 1,
             "results": [], "pid": 999999, "process_started": 1.0}), encoding="utf-8")
        job = self._job("CCTVJOB-20200101000000-DEAD")
        self.assertEqual(job["status"], "INTERRUPTED")
        self.assertIn("run it again", job["error"])

    def test_page_queues_lists_and_cancels(self):
        from streamlit.testing.v1 import AppTest

        self.blocking = True
        at = AppTest.from_file(str(ROOT / "app.py"), default_timeout=180)
        at.session_state["active_investigation_id"] = self.case
        at.run()
        at.switch_page("ui/pages/cctv_analysis.py").run()
        picker = next(m for m in at.multiselect if m.label == "Recordings to analyse")
        picker.set_value(list(picker.options)).run()
        at.button(key="btn_run_yolo_bg").click().run()
        self.assertEqual([e.value.splitlines()[0] for e in at.exception], [])
        (job,) = cctv_jobs.list_jobs(self.case)
        self.assertTrue(self.started.wait(30))
        at.run()
        at.button(key=f"btn_cctv_job_cancel_{job['job_id']}").click().run()
        self.assertEqual([e.value.splitlines()[0] for e in at.exception], [])
        self.gate.set()
        cctv_jobs.drain(60)
        at.run()
        self.assertEqual(self._job(job["job_id"])["status"], "CANCELLED")
        self.assertTrue(any("CANCELLED" in m.value for m in at.markdown))


class PartialAnnotatedVideoTests(TempDatabaseCase):
    """Real YOLO pass on a small synthetic clip (no evidence involved)."""

    def test_an_interrupted_pass_never_replaces_the_complete_annotated_video(self):
        from services.media.intake import register_upload

        case = db_manager.create_investigation("Partial Video")["investigation_id"]
        reg = register_upload(_MemUpload(_mp4_bytes(40, 70), "partial_cam.mp4"), "CCTV", investigation_id=case)
        self.assertEqual(reg.status, "registered")
        src = reg.source
        final = config.ANNOTATED_VIDEOS_DIR / f"{src['source_id']}_annotated.mp4"
        partial = config.ANNOTATED_VIDEOS_DIR / f"{src['source_id']}_annotated.partial.mp4"
        final.parent.mkdir(parents=True, exist_ok=True)
        final.write_bytes(b"PREVIOUS-COMPLETE-VIDEO")

        def stop(pct, msg):
            raise cctv_jobs.AnalysisCancelled("test stop")

        kwargs = dict(video_path=src["file_path"], video_id=src["source_id"], source_name=src["source_name"],
                      camera_id=src["camera_id"])
        with self.assertRaises(cctv_jobs.AnalysisCancelled):
            yolo_detector.run_cctv_detection_tracking(progress_callback=stop, **kwargs)
        self.assertEqual(final.read_bytes(), b"PREVIOUS-COMPLETE-VIDEO", "the complete video is untouched")
        self.assertTrue(partial.is_file(), "the partial pass keeps its .partial name")
        _, path, _ = yolo_detector.run_cctv_detection_tracking(**kwargs)
        self.assertEqual(Path(path), final)
        self.assertNotEqual(final.read_bytes(), b"PREVIOUS-COMPLETE-VIDEO", "a complete pass replaces it")
        self.assertFalse(partial.exists(), "moved into place")
        listed = [p.name for p in config.ANNOTATED_VIDEOS_DIR.glob("*_annotated.mp4")]
        self.assertEqual(listed, [final.name])


if __name__ == "__main__":
    import unittest

    unittest.main()
