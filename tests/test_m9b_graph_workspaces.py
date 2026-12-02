"""GRF-WS: saved Evidence Graph workspaces (named views), per investigation, never overwritten."""
from __future__ import annotations

import json
import sys
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from tests.helpers import TempDatabaseCase  # noqa: E402  (must come before core.config)

from streamlit.testing.v1 import AppTest  # noqa: E402

from core import config  # noqa: E402
from services.evidence_graph import workspaces as WS  # noqa: E402
from storage import db_manager  # noqa: E402

VIEW = {"g_types": ["Camera", "Observation"], "g_minconf": 0.5, "g_layout": "Hierarchy (top down)",
        "g_rel_window": (1.0, 2.0), "g_abs_window": (datetime(2026, 11, 1, 9, 0), datetime(2026, 11, 1, 9, 5)),
        "g_depth": 2, "g_thumbs": False, "g_unrelated_widget": "ignored"}


class WorkspaceServiceTests(TempDatabaseCase):
    def setUp(self):
        super().setUp()
        self.a = db_manager.create_investigation("WS Case A")["investigation_id"]
        self.b = db_manager.create_investigation("WS Case B")["investigation_id"]
        db_manager.save_source_record("SRC-WS-B", "b.mp4", "b.mp4", "CCTV", camera_id="CAM-B", sha256_hash="b" * 64,
                                      investigation_id=self.b)

    def test_round_trip_restores_exactly_the_saved_view(self):
        rec = WS.save_workspace(self.a, "  Entrance   review ", WS.capture_view(VIEW), note="check 09:00",
                                focus_node="OBS-1")
        self.assertEqual((rec["name"], rec["version"], rec["investigation_id"]), ("Entrance review", 1, self.a))
        self.assertNotIn("g_unrelated_widget", rec["view"])
        loaded = WS.load_workspace(self.a, rec["workspace_id"])
        values, dropped = WS.restore_view(loaded, {})
        self.assertEqual(dropped, [])
        self.assertEqual(values, {k: v for k, v in VIEW.items() if k != "g_unrelated_widget"})
        self.assertEqual((loaded["focus_node"], loaded["note"]), ("OBS-1", "check 09:00"))

    def test_saving_a_name_again_adds_a_version_and_overwrites_nothing(self):
        first = WS.save_workspace(self.a, "Gate", {"g_minconf": 0.1})
        second = WS.save_workspace(self.a, "gate", {"g_minconf": 0.7})
        listed = WS.list_workspaces(self.a)
        self.assertEqual([(w["workspace_id"], w["version"], w["versions"]) for w in listed],
                         [(second["workspace_id"], 2, 2)])
        files = sorted(p.name for p in (Path(config.OUTPUT_DIR) / WS.DIRNAME).rglob("*.json"))
        self.assertEqual(files, sorted([f"{first['workspace_id']}.json", f"{second['workspace_id']}.json"]))
        self.assertEqual(WS.load_workspace(self.a, first["workspace_id"])["view"]["g_minconf"], 0.1, "kept")

    def test_workspaces_stay_inside_their_investigation(self):
        rec = WS.save_workspace(self.a, "Alpha view", {"g_minconf": 0.3})
        self.assertEqual(WS.list_workspaces(self.b), [])
        with self.assertRaises(ValueError):
            WS.load_workspace(self.b, rec["workspace_id"])
        # A copy of case A's file placed in case B's folder is still case A's: B ignores it.
        src = next((Path(config.OUTPUT_DIR) / WS.DIRNAME).rglob(f"{rec['workspace_id']}.json"))
        b_dir = src.parent.parent / self.b
        b_dir.mkdir(parents=True, exist_ok=True)
        (b_dir / src.name).write_text(src.read_text(encoding="utf-8"), encoding="utf-8")
        self.assertEqual(WS.list_workspaces(self.b), [])
        with self.assertRaises(ValueError):
            WS.save_workspace(self.a, "Wrong scope", {}, scope_source_id="SRC-WS-B")
        for case in ("", "INV-DOES-NOT-EXIST"):
            with self.subTest(case=case), self.assertRaises(ValueError):
                WS.save_workspace(case, "x", {})
        with self.assertRaises(ValueError):
            WS.save_workspace(self.a, "   ", {})

    def test_values_the_graph_no_longer_offers_are_dropped_and_reported(self):
        rec = WS.save_workspace(self.a, "Old", WS.capture_view({"g_cams": ["CAM-1", "CAM-GONE"], "g_layout": "Spiral"}))
        values, dropped = WS.restore_view(rec, {"g_cams": ["CAM-1", "CAM-2"], "g_layout": ["Force-directed"]})
        self.assertEqual(values, {"g_cams": ["CAM-1"]})
        self.assertEqual(len(dropped), 2)
        self.assertIn("CAM-GONE", dropped[0])


class WorkspacePageTests(TempDatabaseCase):
    def setUp(self):
        super().setUp()
        self.case = db_manager.create_investigation("Graph WS Case")["investigation_id"]
        self.other = db_manager.create_investigation("Graph WS Other")["investigation_id"]
        db_manager.save_source_record("SRC-GW1", "g1.mp4", "g1.mp4", "CCTV", camera_id="CAM-GW1",
                                      sha256_hash="ab" * 32, investigation_id=self.case)
        for oid, t in (("OBS-GW1", 1.0), ("OBS-GW2", 2.0)):
            db_manager.save_observation({"Observation ID": oid, "Modality": "CCTV", "Source": "g1.mp4",
                                         "Source ID": "SRC-GW1", "Camera ID": "CAM-GW1", "Timestamp": "00:01",
                                         "Timestamp (seconds)": t, "Object": "person", "Track ID": "T1",
                                         "Confidence": 0.9, "Bounding Box": f"[{t}, 1, 9, 9]",
                                         "Observation": "person", "Review Status": "Pending"})

    def _open(self, case):
        at = AppTest.from_file(str(ROOT / "app.py"), default_timeout=180)
        at.session_state["active_investigation_id"] = case
        at.run()
        at.switch_page("ui/pages/evidence_graph.py").run()
        self._ok(at)
        return at

    def _ok(self, at):
        self.assertEqual([e.value.split("\n")[0] for e in at.exception], [])
        self.assertEqual([w.value for w in at.warning if "Session State API" in str(w.value)], [],
                         "no Streamlit default-value warning after a restore")

    def test_save_change_and_restore_a_view_on_the_page(self):
        at = self._open(self.case)
        at.slider(key="g_minconf").set_value(0.5).run()
        at.selectbox(key="g_layout").set_value("Hierarchy (top down)").run()
        at.text_input(key=f"g_ws_name_{self.case}").input("Night shift").run()
        at.button(key=f"g_ws_save_{self.case}").click().run()
        self._ok(at)
        saved = WS.list_workspaces(self.case)
        self.assertEqual([(w["name"], w["view"]["g_minconf"], w["view"]["g_layout"]) for w in saved],
                         [("Night shift", 0.5, "Hierarchy (top down)")])
        self.assertIn('Saved "Night shift" (version 1).', [s.value for s in at.success])

        at.slider(key="g_minconf").set_value(0.0).run()
        at.selectbox(key="g_layout").set_value("Force-directed").run()
        at.button(key=f"g_ws_load_{self.case}").click().run()
        self._ok(at)
        self.assertEqual((at.slider(key="g_minconf").value, at.selectbox(key="g_layout").value),
                         (0.5, "Hierarchy (top down)"))
        stored = json.loads(next((Path(config.OUTPUT_DIR) / WS.DIRNAME).rglob("GWS-*.json")).read_text("utf-8"))
        self.assertEqual(stored["view"]["g_minconf"], 0.5, "restoring did not rewrite the saved view")

    def test_another_investigation_does_not_see_the_view(self):
        WS.save_workspace(self.case, "Private view", {"g_minconf": 0.2})
        db_manager.save_source_record("SRC-GW9", "o.mp4", "o.mp4", "CCTV", camera_id="CAM-GW9",
                                      sha256_hash="cd" * 32, investigation_id=self.other)
        db_manager.save_observation({"Observation ID": "OBS-GW9", "Modality": "CCTV", "Source": "o.mp4",
                                     "Source ID": "SRC-GW9", "Camera ID": "CAM-GW9", "Timestamp": "00:01",
                                     "Timestamp (seconds)": 1.0, "Object": "person", "Track ID": "T9",
                                     "Confidence": 0.9, "Bounding Box": "[1, 1, 9, 9]", "Observation": "person",
                                     "Review Status": "Pending"})
        at = self._open(self.other)
        labels = [e.label for e in at.expander]
        self.assertIn("💾 Saved views (0)", labels)
        self.assertNotIn("Private view", " ".join(str(s.options) for s in at.selectbox))
        mine = self._open(self.case)
        self.assertIn("💾 Saved views (1)", [e.label for e in mine.expander], "control")


if __name__ == "__main__":
    import unittest

    unittest.main()
