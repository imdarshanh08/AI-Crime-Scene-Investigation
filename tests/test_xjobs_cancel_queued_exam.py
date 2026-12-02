"""X-JOBS: a forensic examination that is still waiting in the queue can be cancelled.

The forensic queue has one worker, so a long examination makes the others wait. Cancelling is only
allowed before an examination starts: one guarded update (QUEUED -> CANCELLED) races against the
worker's own guarded claim (QUEUED -> RUNNING), so exactly one wins. A running or finished
examination is never touched. Each cancel is audited and recorded in the case's custody chain.
"""
from __future__ import annotations

import hashlib
import sys
import threading
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from tests.helpers import TempDatabaseCase  # noqa: E402  (must come before core.config)

from services.forensics import examination as FX  # noqa: E402
from storage import db_manager  # noqa: E402
from storage import forensic_store as store  # noqa: E402


class CancelQueuedExaminationTests(TempDatabaseCase):
    def setUp(self):
        super().setUp()
        self.tmp = Path(self._saved_env["tmp_root"])
        self.case = db_manager.create_investigation("Queue Case")["investigation_id"]
        self.other = db_manager.create_investigation("Queue Other")["investigation_id"]
        self.started, self.release = threading.Event(), threading.Event()
        self.calls = []

        def blocking_run_tests(path, *args, **kwargs):
            self.calls.append(Path(path).name)
            self.started.set()
            self.release.wait(60)
            raise RuntimeError("stopped by the test")

        patcher = mock.patch.object(FX, "run_tests", blocking_run_tests)
        patcher.start()
        # Cleanups run last-in first-out: release the worker, let the queue drain, then unpatch.
        self.addCleanup(patcher.stop)
        self.addCleanup(FX.drain, 60)
        self.addCleanup(self.release.set)

    def _file(self, name, case, source_id):
        p = self.tmp / name
        p.write_bytes(name.encode() * 64)
        db_manager.save_source_record(source_id, name, str(p), "CCTV", camera_id=f"CAM-{source_id}",
                                      sha256_hash=hashlib.sha256(p.read_bytes()).hexdigest(), investigation_id=case)
        return p

    def _queue_behind_a_running_exam(self):
        first = FX.submit_file(self._file("first.mp4", self.case, "SRC-Q1"), "INVESTIGATE", "SRC-Q1")
        self.assertTrue(self.started.wait(30), "the first examination should have started")
        second = FX.submit_file(self._file("second.mp4", self.case, "SRC-Q2"), "INVESTIGATE", "SRC-Q2")
        self.assertEqual(store.get_examination(second)["status"], "QUEUED")
        return first, second

    def _custody(self, source_id):
        with db_manager.get_db_connection() as conn:
            return conn.execute("SELECT case_id, action, sha256_before, details FROM chain_of_custody_events "
                                "WHERE source_id = ? AND action = 'EXAM_CANCELLED'", (source_id,)).fetchall()

    def test_a_queued_examination_is_cancelled_and_never_runs(self):
        first, second = self._queue_behind_a_running_exam()
        self.assertTrue(FX.cancel_queued(second, reason="Wrong file queued"))
        ex = store.get_examination(second)
        self.assertEqual((ex["status"], ex["assessment"]), ("CANCELLED", "INCONCLUSIVE"))
        self.assertIn("Wrong file queued", ex["error"])
        self.release.set()
        FX.drain(60)
        self.assertEqual(store.get_examination(second)["status"], "CANCELLED", "the worker must not start it later")
        self.assertEqual(self.calls, ["first.mp4"], "only the first examination ran")
        self.assertEqual(store.get_tests(second), [])
        self.assertTrue(store.get_findings(second).empty)
        FX.wait_for([second], timeout=5)   # a cancelled examination counts as finished
        custody = self._custody("SRC-Q2")
        self.assertEqual(len(custody), 1)
        self.assertEqual(custody[0][0], self.case)
        self.assertEqual(custody[0][2], ex["sha256_at_intake"], "the hash at intake is carried into the custody record")
        with db_manager.get_db_connection() as conn:
            audit = conn.execute("SELECT details FROM audit_logs WHERE entity_id = ? AND action LIKE "
                                 "'Forensic examination cancelled%'", (second,)).fetchall()
        self.assertEqual(len(audit), 1)
        self.assertIn("self-declared", audit[0][0])

    def test_running_and_finished_examinations_cannot_be_cancelled(self):
        first, second = self._queue_behind_a_running_exam()
        self.assertEqual(store.get_examination(first)["status"], "RUNNING")
        self.assertFalse(FX.cancel_queued(first), "a running examination is not cancelled")
        self.assertEqual(store.get_examination(first)["status"], "RUNNING")
        self.assertTrue(FX.cancel_queued(second))
        self.assertFalse(FX.cancel_queued(second), "a second cancel changes nothing")
        self.release.set()
        FX.drain(60)
        self.assertEqual(store.get_examination(first)["status"], "FAILED")
        self.assertFalse(FX.cancel_queued(first), "a finished examination is not cancelled")
        self.assertEqual(self._custody("SRC-Q1"), [], "nothing recorded for the refused cancels")
        self.assertEqual(len(self._custody("SRC-Q2")), 1)
        with self.assertRaises(ValueError):
            FX.cancel_queued("FX-DOES-NOT-EXIST")

    def test_the_worker_does_not_start_a_cancelled_examination(self):
        # Claim and cancel are both single guarded updates: once cancelled, the claim fails.
        first, second = self._queue_behind_a_running_exam()
        self.assertTrue(store.cancel_if_queued(second, "test"))
        self.assertFalse(store.claim_for_run(second))
        self.assertFalse(store.cancel_if_queued(first, "test"), "running: the cancel is refused")

    def test_settings_cancels_only_this_cases_queued_examinations(self):
        from streamlit.testing.v1 import AppTest

        first, second = self._queue_behind_a_running_exam()
        foreign = FX.submit_file(self._file("foreign.mp4", self.other, "SRC-Q9"), "INVESTIGATE", "SRC-Q9")
        at = AppTest.from_file(str(ROOT / "app.py"), default_timeout=180)
        at.session_state["active_investigation_id"] = self.case
        at.run()
        at.switch_page("ui/pages/settings.py").run()
        pick = at.selectbox(key=f"cancel_exam_pick_{self.case}")
        self.assertEqual([o.split(" · ")[0] for o in pick.options], [second], "only this case's queued examination")
        at.button(key=f"btn_cancel_exam_{self.case}").click().run()
        self.assertEqual([e.value.splitlines()[0] for e in at.exception], [])
        self.assertEqual(store.get_examination(second)["status"], "CANCELLED")
        self.assertEqual(store.get_examination(foreign)["status"], "QUEUED", "another case's examination is untouched")
        self.assertEqual(store.get_examination(first)["status"], "RUNNING")
        self.assertTrue(FX.cancel_queued(foreign))   # leave nothing queued behind

    def test_status_line_says_cancelled_not_an_assessment(self):
        from streamlit.testing.v1 import AppTest

        p = self._file("solo.mp4", self.case, "SRC-Q5")
        store.create_examination({"exam_id": "FX-CANCEL-1", "batch_id": "", "context": "INVESTIGATE",
                                  "context_ref": "SRC-Q5", "is_simulation": 0, "file_name": p.name, "file_path": str(p),
                                  "file_size_bytes": p.stat().st_size, "sha256_at_intake": "a" * 64, "status": "QUEUED",
                                  "stage": "Queued", "progress": 0.0, "engine_version": FX.ENGINE_VERSION})
        self.assertTrue(store.cancel_if_queued("FX-CANCEL-1", "test"))

        def page(path):
            from ui.views.forensic_check_view import render_file_status

            render_file_status(path, "INVESTIGATE", "SRC-Q5", "t1")

        at = AppTest.from_function(page, args=(str(p),), default_timeout=60).run()
        self.assertEqual([e.value.splitlines()[0] for e in at.exception], [])
        captions = " ".join(c.value for c in at.caption)
        self.assertIn("cancelled before it started", captions)
        self.assertEqual([i.value for i in at.info] + [s.value for s in at.success], [], "no assessment is shown")
        self.assertEqual(at.button(key="fx_status_run_t1").label, "Examine now")


if __name__ == "__main__":
    import unittest

    unittest.main()
