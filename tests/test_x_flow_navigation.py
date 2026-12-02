"""GRF-BIDI / X-FLOW: Repository evidence record <-> Evidence Graph node, both directions."""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from tests.helpers import TempDatabaseCase  # noqa: E402  (must come before core.config)

from streamlit.testing.v1 import AppTest  # noqa: E402

from storage import db_manager  # noqa: E402


class NavigationTests(TempDatabaseCase):
    def setUp(self):
        super().setUp()
        self.case = db_manager.create_investigation("Flow Case")["investigation_id"]
        db_manager.save_source_record("SRC-FL1", "fl1.mp4", "fl1.mp4", "CCTV", camera_id="CAM-FL1", sha256_hash="f" * 64,
                                      investigation_id=self.case)
        for oid, t in (("OBS-FL1", 1.0), ("OBS-FL2", 4.0)):
            db_manager.save_observation({"Observation ID": oid, "Modality": "CCTV", "Source": "fl1.mp4",
                                         "Source ID": "SRC-FL1", "Camera ID": "CAM-FL1", "Timestamp": f"00:0{int(t)}",
                                         "Timestamp (seconds)": t, "Object": "backpack", "Track ID": "T1",
                                         "Confidence": 0.9, "Bounding Box": f"[{t}, 1, 9, 9]", "Observation": "backpack",
                                         "Review Status": "Pending"})

    def _app(self, page):
        at = AppTest.from_file(str(ROOT / "app.py"), default_timeout=180)
        at.session_state["active_investigation_id"] = self.case
        at.run()
        at.switch_page(page).run()
        return at

    def _ok(self, at):
        self.assertEqual([e.value.splitlines()[0] for e in at.exception], [])

    def test_repository_record_opens_its_node_in_the_graph(self):
        at = self._app("ui/pages/repository.py")
        at.selectbox(key="rep_record_pick").set_value("OBS-FL2").run()
        at.button(key="rep_to_graph_OBS-FL2").click().run()
        self._ok(at)
        self.assertEqual(at.session_state["g_focus_override"], "obs:OBS-FL2")
        self.assertTrue(any("Shape and colour show the evidence type" in c.value for c in at.caption), "on the graph page")
        self.assertTrue(any(m.value.startswith("#### ") for m in at.markdown), "the item's details are open")

    def test_graph_item_opens_its_evidence_record(self):
        at = self._app("ui/pages/evidence_graph.py")
        at.session_state["g_focus_override"] = "obs:OBS-FL1"
        at.run()
        at.button(key="g_to_rep_obs:OBS-FL1").click().run()
        self._ok(at)
        self.assertEqual(at.selectbox(key="rep_record_pick").value, "OBS-FL1")
        self.assertTrue(any("Opened from the Evidence Graph" in c.value for c in at.caption))

    def test_original_file_opens_in_the_graph(self):
        at = self._app("ui/pages/repository.py")
        at.button(key="rep_file_to_graph_SRC-FL1").click().run()
        self._ok(at)
        self.assertEqual(at.session_state["g_focus_override"], "src:SRC-FL1")


if __name__ == "__main__":
    import unittest

    unittest.main()
