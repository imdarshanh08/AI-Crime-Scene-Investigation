"""Rejected uploads are kept unchanged in quarantine, never deleted.

Temporary databases and folders only (TempDatabaseCase).
"""

from __future__ import annotations

import hashlib
import io
import json
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from tests.helpers import TempDatabaseCase  # noqa: E402  (must come before core.config)

from core import config  # noqa: E402
from services.find import finder_engine as FE  # noqa: E402
from services.forensics import examination as FX  # noqa: E402
from services.media import intake  # noqa: E402
from services.protect import protect_engine as PE  # noqa: E402
from storage import db_manager  # noqa: E402

NOT_A_VIDEO = b"this is plain text pretending to be a video file " * 40


class _Upload(io.BytesIO):
    def __init__(self, data: bytes, name: str):
        super().__init__(data)
        self.name, self.size = name, len(data)


class QuarantineTests(TempDatabaseCase):
    def setUp(self):
        super().setUp()
        self.addCleanup(FX.drain)
        self.assertTrue(str(config.OUTPUT_DIR).startswith(str(self._saved_env["tmp_root"])))
        self.digest = hashlib.sha256(NOT_A_VIDEO).hexdigest()

    def quarantined(self):
        folder = Path(config.OUTPUT_DIR) / "quarantine"
        return [p for p in folder.rglob("*") if p.is_file() and not p.name.endswith(".rejection.json")] if folder.exists() else []

    def assert_kept(self, context_word: str):
        kept = self.quarantined()
        self.assertEqual(len(kept), 1, kept)
        self.assertEqual(hashlib.sha256(kept[0].read_bytes()).hexdigest(), self.digest, "kept byte-for-byte")
        record = json.loads(Path(f"{kept[0]}.rejection.json").read_text(encoding="utf-8"))
        self.assertEqual(record["sha256"], self.digest)
        self.assertIn(context_word, record["context"])
        self.assertTrue(record["reason"])
        logs = db_manager.get_audit_logs(limit=None)
        self.assertEqual(int((logs["action"] == "Upload rejected and quarantined").sum()), 1)
        return kept[0]

    def test_rejected_find_upload_is_kept_in_quarantine(self):
        with self.assertRaises(ValueError) as caught:
            FE.save_uploaded_find_video(_Upload(NOT_A_VIDEO, "clip.mp4"), environment="HOME")
        kept = self.assert_kept("FIND")
        self.assertIn(kept.name, str(caught.exception))
        self.assertEqual([p for p in FE.FIND_HOME_DIR.iterdir() if p.is_file()], [], "nothing left in FIND storage")
        with db_manager.get_db_connection() as conn:
            self.assertEqual(conn.execute("SELECT COUNT(*) FROM find_footage").fetchone()[0], 0)

    def test_rejected_protect_simulation_upload_is_kept_in_quarantine(self):
        with self.assertRaises(ValueError):
            PE.save_uploaded_sim_video(_Upload(NOT_A_VIDEO, "sim.mp4"))
        self.assert_kept("PROTECT")

    def test_unreadable_video_at_intake_is_kept_in_quarantine_not_left_as_evidence(self):
        case = db_manager.create_investigation("Quarantine Case")["investigation_id"]
        res = intake.register_upload(_Upload(NOT_A_VIDEO, "cam.mp4"), "CCTV", investigation_id=case)
        self.assertEqual(res.status, "invalid")
        kept = self.assert_kept("INVESTIGATE")
        self.assertIn(kept.name, res.message)
        self.assertEqual([p.name for p in intake.UPLOAD_DIR.iterdir() if p.is_file()], [])
        self.assertEqual(db_manager.get_all_sources(), [])

    def test_an_identical_file_already_stored_is_not_moved(self):
        case = db_manager.create_investigation("Existing File Case")["investigation_id"]
        existing = intake.UPLOAD_DIR / f"{self.digest[:12]}_cam.mp4"
        existing.write_bytes(NOT_A_VIDEO)
        res = intake.register_upload(_Upload(NOT_A_VIDEO, "cam.mp4"), "CCTV", investigation_id=case)
        self.assertEqual(res.status, "invalid")
        self.assertTrue(existing.is_file(), "a file this call did not write stays where it was")
        self.assertEqual(self.quarantined(), [])


if __name__ == "__main__":
    unittest.main()
