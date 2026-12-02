"""Unified intake, steps 2-4: intake custody event with route, lifecycle at import, no reset of a quarantine."""
from __future__ import annotations

import io
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from tests.helpers import TempDatabaseCase  # noqa: E402  (must come before core.config)

from services.gatekeeper.gatekeeper import get_lifecycle_state, register_evidence_lifecycle  # noqa: E402
from services.media import intake  # noqa: E402
from storage import db_manager  # noqa: E402


class _Upload(io.BytesIO):
    def __init__(self, data: bytes, name: str):
        super().__init__(data)
        self.name = name


class IntakeCustodyTests(TempDatabaseCase):
    def setUp(self):
        super().setUp()
        self.case = db_manager.create_investigation("Intake")["investigation_id"]

    def _events(self, sid):
        with db_manager.get_db_connection() as conn:
            return [(r[0], r[1]) for r in conn.execute("SELECT action, details FROM chain_of_custody_events "
                                                       "WHERE source_id = ? ORDER BY rowid", (sid,))]

    def test_an_upload_records_its_route(self):
        res = intake.register_upload(_Upload(b"RIFF....WAVEfake audio bytes", "note.wav"), "Audio",
                                     investigation_id=self.case)
        self.assertEqual(res.status, "registered")
        events = self._events(res.source["source_id"])
        self.assertIn("STATE:REGISTERED", [a for a, _ in events])
        intake_ev = [d for a, d in events if a == "INTAKE"]
        self.assertEqual(len(intake_ev), 1)
        self.assertIn("route=INVESTIGATE upload", intake_ev[0])
        self.assertIn("origin=note.wav", intake_ev[0])

    def test_ensure_lifecycle_never_resets_a_quarantine(self):
        db_manager.save_source_record("SRC-Q", "q.mp4", "q.mp4", "CCTV", camera_id="CAM-Q", sha256_hash="q" * 64,
                                      investigation_id=self.case)
        self.assertTrue(intake.ensure_lifecycle("SRC-Q", self.case, "q" * 64, "first"))
        register_evidence_lifecycle("SRC-Q", self.case, "q" * 64, state="QUARANTINED", reason="hash mismatch")
        self.assertFalse(intake.ensure_lifecycle("SRC-Q", self.case, "q" * 64, "re-import"))
        self.assertEqual(get_lifecycle_state("SRC-Q")["state"], "QUARANTINED")

    def test_unassigned_intake_event_says_so(self):
        intake.record_intake("", "FIND-FOOT-1", "f" * 64, "FIND upload", origin_ref="home.mp4")
        with db_manager.get_db_connection() as conn:
            details = conn.execute("SELECT details FROM chain_of_custody_events WHERE source_id = 'FIND-FOOT-1'").fetchone()[0]
        self.assertIn("case=UNASSIGNED", details)


if __name__ == "__main__":
    import unittest

    unittest.main()
