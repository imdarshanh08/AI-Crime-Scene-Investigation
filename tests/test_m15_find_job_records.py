"""FND-A3: FIND job status survives a server restart.

Every job keeps a small status file. A job whose server process stopped before it finished is
reported as INTERRUPTED afterwards, instead of vanishing with the in-memory job list.
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
import textwrap
import unittest
from pathlib import Path
from unittest.mock import patch

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from tests.helpers import TempDatabaseCase  # noqa: E402  (must come before core.config)

from core import config  # noqa: E402
from services.find import finder_engine as FE  # noqa: E402
from storage import db_manager  # noqa: E402

# Runs in a separate Python process with this test's isolated folders (inherited environment):
# start a search that never ends, wait until it is RUNNING, then stop the process abruptly.
CHILD = textwrap.dedent('''
    import os, sys, threading, time
    sys.path.insert(0, sys.argv[1])
    from unittest.mock import patch
    from services.find import finder_engine as FE
    never = threading.Event()
    with patch.object(FE, "search_object_in_video", lambda **kw: never.wait()):
        sid = FE.submit_find_search(video_path="v.mp4", source_video_id="FF-RESTART", camera_id="CAM-HOME-01",
                                    search_query="backpack", environment="HOME", footage_id="FF-RESTART")
        for _ in range(400):
            if (FE.get_find_job_status(sid) or {}).get("status") == "RUNNING":
                break
            time.sleep(0.05)
        print(sid, FE.get_find_job_status(sid)["status"], flush=True)
        os._exit(3)
''')


def _fake_search(**kwargs):
    return {"analysis_status": "COMPLETED", "overall_candidate_type": FE.CANDIDATE_NO_MATCH,
            "frames_analyzed": 4, "frames_total": 4, "total_appearances": 0, "found": False,
            "status_message": "fake search finished"}


class FindJobRecordTests(TempDatabaseCase):
    def setUp(self):
        super().setUp()
        self.assertTrue(str(db_manager.MASTER_DB_PATH).startswith(str(self._saved_env["tmp_root"])))
        self.addCleanup(FE.drain)
        self.folder = Path(config.OUTPUT_DIR) / FE.JOB_RECORD_DIRNAME

    def _record(self, sid):
        return json.loads((self.folder / f"{sid}.json").read_text(encoding="utf-8"))

    def test_a_finished_job_leaves_a_status_file_with_its_outcome(self):
        with patch.object(FE, "search_object_in_video", _fake_search):
            sid = FE.submit_find_search(video_path="v.mp4", source_video_id="FF-1", camera_id="CAM-HOME-01",
                                        search_query="backpack", environment="HOME", footage_id="FF-1")
            FE.drain()
        self.assertEqual(FE.get_find_job_status(sid)["status"], FE.JOB_COMPLETED, "control")
        rec = self._record(sid)
        self.assertEqual((rec["status"], rec["frames_analyzed"], rec["search_query"]),
                         (FE.JOB_COMPLETED, 4, "backpack"))
        self.assertEqual(rec["pid"], os.getpid())
        self.assertNotIn("result", rec, "status only: results stay in the database")
        self.assertNotIn("_record_dir", FE.get_find_job_status(sid), "internal path not exposed")
        history = FE.list_find_job_history("HOME")
        self.assertEqual([(h["search_id"], h["status"]) for h in history], [(sid, FE.JOB_COMPLETED)])

    def test_a_job_whose_server_stopped_is_reported_as_interrupted(self):
        child = subprocess.run([sys.executable, "-B", "-c", CHILD, str(ROOT)], capture_output=True, text=True,
                               timeout=300, env=dict(os.environ))
        self.assertEqual(child.returncode, 3, child.stderr[-2000:])
        sid, status_then = child.stdout.split()[:2]
        self.assertEqual(status_then, FE.JOB_RUNNING, "control: the job was running when the server stopped")
        self.assertEqual(self._record(sid)["status"], FE.JOB_RUNNING, "control: the file still says RUNNING")
        self.assertIsNone(FE.get_find_job_status(sid), "this process never knew the job")

        history = {h["search_id"]: h for h in FE.list_find_job_history("HOME")}
        self.assertEqual(history[sid]["status"], FE.JOB_INTERRUPTED)
        self.assertEqual(history[sid]["error"], FE.INTERRUPTED_MESSAGE)
        self.assertEqual(self._record(sid)["status"], FE.JOB_INTERRUPTED, "the file now says so too")
        self.assertIn(FE.JOB_INTERRUPTED, FE.TERMINAL_JOB_STATES)

    def test_a_running_job_of_a_live_server_is_not_called_interrupted(self):
        self.folder.mkdir(parents=True, exist_ok=True)
        me = FE._process_identity()
        live = {"search_id": "SRCH-HOME-20990101000000000000-LIVE", "environment": "HOME",
                "status": FE.JOB_RUNNING, "stage": FE.JOB_RUNNING, **me}
        gone = dict(live, search_id="SRCH-HOME-20990101000000000001-GONE", pid=me["pid"],
                    process_started=(me["process_started"] or 0) - 3600)
        for rec in (live, gone):
            (self.folder / f"{rec['search_id']}.json").write_text(json.dumps(rec), encoding="utf-8")
        status = {h["search_id"]: h["status"] for h in FE.list_find_job_history("HOME")}
        self.assertEqual(status[live["search_id"]], FE.JOB_RUNNING, "same PID and start time: still running")
        self.assertEqual(status[gone["search_id"]], FE.JOB_INTERRUPTED, "same PID, other start time: reused PID")

    def test_unreadable_or_foreign_files_are_skipped_and_nothing_is_deleted(self):
        self.folder.mkdir(parents=True, exist_ok=True)
        (self.folder / "SRCH-HOME-broken.json").write_text("{not json", encoding="utf-8")
        (self.folder / "notes.txt").write_text("keep me", encoding="utf-8")
        self.assertEqual(FE.list_find_job_history("HOME"), [])
        self.assertEqual(sorted(p.name for p in self.folder.iterdir()), ["SRCH-HOME-broken.json", "notes.txt"])


if __name__ == "__main__":
    unittest.main()
