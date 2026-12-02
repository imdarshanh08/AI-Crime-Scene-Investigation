"""DB-RI: read-only report of references between the four databases whose target no longer exists."""
from __future__ import annotations

import hashlib
import sqlite3
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from tests.helpers import TempDatabaseCase, obs  # noqa: E402  (must come before core.config)

from storage import db_manager  # noqa: E402
from storage.cross_db_integrity import check_all  # noqa: E402


class CrossReferenceTests(TempDatabaseCase):
    def setUp(self):
        super().setUp()
        tmp = Path(self._saved_env["tmp_root"])
        case = db_manager.create_investigation("RI Case")["investigation_id"]
        db_manager.save_source_record("SRC-OK", "ok.mp4", "ok.mp4", "CCTV", camera_id="CAM-1", sha256_hash="a" * 64,
                                      investigation_id=case)
        db_manager.save_observations_batch([obs("OBS-OK", "SRC-OK", "CAM-1", 1.0)])
        self.events, self.cross, self.rel = tmp / "ev.db", tmp / "cc.db", tmp / "rel.db"
        with sqlite3.connect(self.events) as c:
            c.execute("CREATE TABLE reconstructed_events (event_id TEXT, source_id TEXT)")
            c.execute("CREATE TABLE event_observations (event_id TEXT, observation_id TEXT)")
            c.executemany("INSERT INTO reconstructed_events VALUES (?, ?)", [("EV-1", "SRC-OK"), ("EV-2", "SRC-GONE")])
            c.executemany("INSERT INTO event_observations VALUES (?, ?)",
                          [("EV-1", "OBS-OK"), ("EV-1", "OBS-GONE"), ("EV-9", "OBS-OK")])
        with sqlite3.connect(self.cross) as c:
            c.execute("CREATE TABLE cross_camera_links (source_a TEXT, source_b TEXT)")
            c.execute("CREATE TABLE camera_time_anchors (source_id TEXT)")
            c.execute("INSERT INTO cross_camera_links VALUES ('SRC-OK', 'SRC-GONE')")
            c.execute("INSERT INTO camera_time_anchors VALUES ('SRC-OK')")
        with sqlite3.connect(self.rel) as c:
            c.execute("CREATE TABLE graph_relationships (source_observation TEXT, target_observation TEXT)")
            c.execute("INSERT INTO graph_relationships VALUES ('OBS-OK', 'OBS-GONE')")

    def _report(self):
        return {c["check"]: c for c in check_all(events=self.events, cross=self.cross, relationships=self.rel)["checks"]}

    def test_dangling_references_are_counted_with_examples(self):
        r = self._report()
        self.assertEqual((r["Event → recording"]["references"], r["Event → recording"]["dangling"]), (2, 1))
        self.assertEqual(r["Event → recording"]["examples"], ["SRC-GONE"])
        self.assertEqual(r["Event member → observation"]["dangling"], 1)
        self.assertEqual(r["Event member → event"]["examples"], ["EV-9"])
        self.assertEqual(r["Cross-camera link → recording"]["dangling"], 1)
        self.assertEqual(r["Time anchor → recording"]["dangling"], 0, "control")
        self.assertEqual(r["Relationship → observation"]["examples"], ["OBS-GONE"])

    def test_the_check_changes_nothing(self):
        before = {p: hashlib.sha256(p.read_bytes()).hexdigest() for p in (self.events, self.cross, self.rel)}
        self._report()
        self.assertEqual(before, {p: hashlib.sha256(p.read_bytes()).hexdigest() for p in before})

    def test_missing_database_is_reported_not_created(self):
        missing = Path(self._saved_env["tmp_root"]) / "nope.db"
        res = check_all(events=missing, cross=self.cross, relationships=self.rel)
        self.assertIn("events", res["databases_missing"])
        self.assertFalse(missing.exists())

    def test_settings_panel_runs_the_check(self):
        from streamlit.testing.v1 import AppTest

        at = AppTest.from_file(str(ROOT / "app.py"), default_timeout=180)
        at.run()
        at.switch_page("ui/pages/settings.py").run()
        at.button(key="btn_db_ref_check").click().run()
        self.assertEqual([e.value.splitlines()[0] for e in at.exception], [])
        self.assertTrue(any("Reference" in f.value.columns for f in at.dataframe))


if __name__ == "__main__":
    import unittest

    unittest.main()
