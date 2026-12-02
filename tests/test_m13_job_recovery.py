"""X-JOBS: processing jobs interrupted by an application stop no longer block new work; one jobs view.

Before: gatekeeper.recover_interrupted_jobs existed but nothing called it, so a FORENSIC_EXAMINATION
job left RUNNING by a stopped server made every later examination of that recording fail with
DuplicateJobError, permanently.
"""
from __future__ import annotations

import sys
from datetime import datetime, timedelta
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from tests.helpers import TempDatabaseCase  # noqa: E402  (must come before core.config)

from streamlit.testing.v1 import AppTest  # noqa: E402

from services.gatekeeper import gatekeeper as GK  # noqa: E402
from storage import db_manager  # noqa: E402


def _stamp(delta: timedelta) -> str:
    return (datetime.now().astimezone() + delta).strftime("%Y-%m-%d %H:%M:%S %Z")


class JobRecoveryTests(TempDatabaseCase):
    def setUp(self):
        super().setUp()
        self.case = db_manager.create_investigation("Jobs Case")["investigation_id"]
        self.other = db_manager.create_investigation("Jobs Other")["investigation_id"]

    def _insert(self, job_id, case, status, created):
        with db_manager.get_db_connection() as conn:
            conn.execute("INSERT INTO processing_jobs (job_id, case_id, source_id, operation, status, progress, "
                         "payload_json, created_at, updated_at) VALUES (?, ?, 'SRC-J1', 'FORENSIC_EXAMINATION', ?, "
                         "0.4, '{}', ?, ?)", (job_id, case, status, created, created))

    def _job(self, job_id):
        return next(j for j in GK.list_jobs(limit=100) if j["job_id"] == job_id)

    def test_a_job_from_before_the_restart_no_longer_blocks_the_same_work(self):
        self._insert("JOB-STUCK", self.case, "RUNNING", _stamp(-timedelta(days=1)))
        new = GK.create_job(self.case, "FORENSIC_EXAMINATION", source_id="SRC-J1")
        self.assertNotEqual(new, "JOB-STUCK")
        stuck = self._job("JOB-STUCK")
        self.assertEqual(stuck["status"], "FAILED")
        self.assertIn("Interrupted by application restart", stuck["error"])

    def test_jobs_of_the_running_application_are_left_alone(self):
        first = GK.create_job(self.case, "FORENSIC_EXAMINATION", source_id="SRC-J1")
        GK.update_job(first, "RUNNING", 0.5)
        with self.assertRaises(GK.DuplicateJobError):
            GK.create_job(self.case, "FORENSIC_EXAMINATION", source_id="SRC-J1")
        self.assertEqual(self._job(first)["status"], "RUNNING", "control: still active, still blocking")

    def test_settings_lists_this_cases_jobs_only(self):
        mine = GK.create_job(self.case, "FORENSIC_EXAMINATION", source_id="SRC-J1")
        theirs = GK.create_job(self.other, "FORENSIC_EXAMINATION", source_id="SRC-J9")
        at = AppTest.from_file(str(ROOT / "app.py"), default_timeout=180)
        at.session_state["active_investigation_id"] = self.case
        at.run()
        at.switch_page("ui/pages/settings.py").run()
        self.assertEqual([e.value.split("\n")[0] for e in at.exception], [])
        self.assertIn("Background jobs", [h.value for h in at.subheader])
        shown = " ".join(f.value.to_csv(index=False) for f in at.dataframe)
        self.assertIn(mine, shown, "control")
        self.assertNotIn(theirs, shown)


if __name__ == "__main__":
    import unittest

    unittest.main()
