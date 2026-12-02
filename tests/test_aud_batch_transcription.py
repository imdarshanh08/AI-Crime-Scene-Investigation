"""AUD-BATCH: all of a case's recordings transcribed as one background job (Whisper replaced by a fake)."""
from __future__ import annotations

import json
import sys
import threading
from pathlib import Path
from unittest.mock import patch

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from tests.helpers import TempDatabaseCase  # noqa: E402  (must come before core.config)

from core import config  # noqa: E402
from services.audio import batch_transcription as BT  # noqa: E402
from services.audio import whisper_transcriber as WT  # noqa: E402
from services.media import media_processor  # noqa: E402
from storage import db_manager  # noqa: E402


def _rows(source_id, camera_id, n=2):
    return [{"Observation ID": f"{source_id}-SEG{i}", "Modality": "Audio", "Source": source_id, "Source ID": source_id,
             "Camera ID": camera_id, "Timestamp": f"00:0{i}", "Timestamp (seconds)": float(i), "Object": "speech",
             "Confidence": 0.5, "Observation": f"words {i}", "Original Transcript": f"words {i}",
             "English Translation": f"words {i}", "Detected Language": "en", "Review Status": "Pending"} for i in range(n)]


class BatchTranscriptionTests(TempDatabaseCase):
    def setUp(self):
        super().setUp()
        self.addCleanup(BT.drain)
        tmp = Path(self._saved_env["tmp_root"])
        self.case = db_manager.create_investigation("Batch Case")["investigation_id"]
        self.other = db_manager.create_investigation("Other Case")["investigation_id"]
        for sid, mod, c in (("SRC-AU1", "Audio", self.case), ("SRC-AU2", "Audio", self.case),
                            ("SRC-CV1", "CCTV", self.case), ("SRC-OTH", "Audio", self.other)):
            db_manager.save_source_record(sid, f"{sid}.wav", str(tmp / f"{sid}.wav"), mod, camera_id=f"CAM-{sid}",
                                          sha256_hash=sid[-1] * 64, investigation_id=c)

    def _fake(self, gate=None):
        def transcribe(audio_file_path, source_id, source_name, camera_id, **kw):
            if gate is not None:
                gate.wait(10)
            return _rows(source_id, camera_id)
        return transcribe

    def test_every_recording_is_transcribed_saved_and_reported(self):
        with patch.object(WT, "transcribe_and_translate_audio", self._fake()), \
                patch.object(media_processor, "extract_audio_from_cctv", return_value=None):
            job_id = BT.submit_batch(self.case, model_size="tiny")
            BT.drain()
        job = next(j for j in BT.list_batches(self.case) if j["job_id"] == job_id)
        self.assertEqual((job["status"], job["done"], job["total"]), ("COMPLETED", 3, 3))
        outcomes = {r["source_id"]: r["outcome"] for r in job["results"]}
        self.assertEqual(outcomes, {"SRC-AU1": "transcribed", "SRC-AU2": "transcribed", "SRC-CV1": "no audio track"})
        obs = db_manager.get_all_observations_df(investigation_id=self.case)
        self.assertEqual(len(obs), 4)
        self.assertTrue(db_manager.get_all_observations_df(investigation_id=self.other).empty, "other case untouched")
        self.assertEqual(db_manager.get_source_by_id("SRC-AU1")["processing_status"], "Processed")
        logs = db_manager.get_audit_logs(limit=None)
        self.assertTrue(logs["details"].str.contains(f"batch {job_id}").any())

    def test_cancel_between_recordings_and_one_batch_per_case(self):
        gate = threading.Event()
        with patch.object(WT, "transcribe_and_translate_audio", self._fake(gate)), \
                patch.object(media_processor, "extract_audio_from_cctv", return_value=None):
            job_id = BT.submit_batch(self.case)
            with self.assertRaises(ValueError):
                BT.submit_batch(self.case)                  # already running for this case
            self.assertTrue(BT.cancel_batch(job_id))
            gate.set()                                       # the recording in progress finishes
            BT.drain()
        job = next(j for j in BT.list_batches(self.case) if j["job_id"] == job_id)
        self.assertEqual(job["status"], "CANCELLED")
        self.assertLess(job["done"], job["total"])

    def test_a_job_from_a_stopped_server_is_interrupted_and_failures_do_not_stop_the_batch(self):
        folder = Path(config.OUTPUT_DIR) / "audio_batch_jobs"
        folder.mkdir(parents=True, exist_ok=True)
        (folder / "ABATCH-20000101000000-DEAD.json").write_text(json.dumps(
            {"job_id": "ABATCH-20000101000000-DEAD", "case_id": self.case, "status": "RUNNING", "done": 1, "total": 3,
             "results": [], "pid": 999999, "process_started": 0}), encoding="utf-8")
        self.assertEqual(next(j for j in BT.list_batches(self.case) if j["job_id"].endswith("DEAD"))["status"],
                         "INTERRUPTED")

        def flaky(audio_file_path, source_id, source_name, camera_id, **kw):
            if source_id == "SRC-AU1":
                raise RuntimeError("decoder error")
            return _rows(source_id, camera_id, 1)

        with patch.object(WT, "transcribe_and_translate_audio", flaky), \
                patch.object(media_processor, "extract_audio_from_cctv", return_value=None):
            job_id = BT.submit_batch(self.case)
            BT.drain()
        job = next(j for j in BT.list_batches(self.case) if j["job_id"] == job_id)
        self.assertEqual(job["status"], "COMPLETED")
        self.assertEqual([r["outcome"] for r in job["results"]], ["failed", "transcribed", "no audio track"])
        for bad in ("", "INV-NOPE"):
            with self.subTest(case=bad), self.assertRaises(ValueError):
                BT.submit_batch(bad)

    def test_audio_page_starts_the_batch(self):
        from streamlit.testing.v1 import AppTest

        with patch.object(WT, "transcribe_and_translate_audio", self._fake()), \
                patch.object(media_processor, "extract_audio_from_cctv", return_value=None):
            at = AppTest.from_file(str(ROOT / "app.py"), default_timeout=180)
            at.session_state["active_investigation_id"] = self.case
            at.run()
            at.switch_page("ui/pages/audio_analysis.py").run()
            at.button(key=f"btn_audio_batch_{self.case}").click().run()
            BT.drain()
            at.run()
        self.assertEqual([e.value.split("\n")[0] for e in at.exception], [])
        self.assertEqual(BT.list_batches(self.case)[0]["status"], "COMPLETED")
        self.assertTrue(any("Latest batch" in e.label for e in at.expander))


if __name__ == "__main__":
    import unittest

    unittest.main()
