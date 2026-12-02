"""Imported PROTECT snapshots and clips cannot be given a verified recording start: their observation times count
from the sampled stream chunk, so an anchor would put chunk seconds on a wall clock (timeline / graph)."""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from tests.helpers import TempDatabaseCase  # noqa: E402  (must come before core.config)

from storage import db_manager  # noqa: E402


class ProtectStartGuardTests(TempDatabaseCase):
    def setUp(self):
        super().setUp()
        self.case = db_manager.create_investigation("Guard")["investigation_id"]
        for sid in ("PRT-SNAP-ABC123", "PRT-CLIP-ABC123", "SRC-NORMAL"):
            db_manager.save_source_record(sid, f"{sid}.jpg", f"{sid}.jpg", "Photo", camera_id=f"CAM-{sid}",
                                          sha256_hash=sid[-1] * 64, investigation_id=self.case)

    def test_protect_records_refuse_a_start_but_accept_a_location(self):
        for sid in ("PRT-SNAP-ABC123", "PRT-CLIP-ABC123"):
            with self.subTest(sid=sid):
                with self.assertRaises(ValueError):
                    db_manager.update_source_metadata(sid, recorded_start="2026-11-29 10:00:00",
                                                      investigation_id=self.case)
                db_manager.update_source_metadata(sid, location="Gate", investigation_id=self.case)
                src = db_manager.get_source_by_id(sid)
                self.assertEqual((src["location"], src.get("recorded_start") or ""), ("Gate", ""))

    def test_normal_recordings_are_unchanged(self):
        db_manager.update_source_metadata("SRC-NORMAL", recorded_start="2026-11-29 10:00:00", investigation_id=self.case)
        self.assertTrue(db_manager.get_source_by_id("SRC-NORMAL")["recorded_start"].startswith("2026-11-29 10:00:00"))


if __name__ == "__main__":
    import unittest

    unittest.main()
