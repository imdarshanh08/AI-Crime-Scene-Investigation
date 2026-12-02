"""Graph record nodes open their source record: examination -> Forensic integrity, PROTECT alert -> PROTECT,
FIND search -> FIND. The case context is kept and each target shows the record with its provenance."""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from tests.test_grf_more_inputs import SEARCH_A, MoreGraphInputsTests  # noqa: E402  (imports tests.helpers first)

from streamlit.testing.v1 import AppTest  # noqa: E402


class RecordNavigationTests(MoreGraphInputsTests):
    def _graph_with_focus(self, node):
        at = AppTest.from_file(str(ROOT / "app.py"), default_timeout=180)
        at.session_state["active_investigation_id"] = self.case
        at.run()
        at.switch_page("ui/pages/evidence_graph.py").run()
        at.session_state["g_focus_override"] = node
        at.run()
        self.assertEqual([e.value.splitlines()[0] for e in at.exception], [])
        return at

    def _ok(self, at):
        self.assertEqual([e.value.splitlines()[0] for e in at.exception], [])
        self.assertEqual(at.session_state["active_investigation_id"], self.case, "case context kept")

    def test_examination_opens_its_record(self):
        at = self._graph_with_focus("fx:EXAM-A-NEW")
        at.button(key="g_to_fx_fx:EXAM-A-NEW").click().run()
        self._ok(at)
        self.assertEqual(at.session_state["fi_open_exam"], "EXAM-A-NEW")
        self.assertTrue(any("Opened from the Evidence Graph" in c.value for c in at.caption))

    def test_alert_opens_its_record_with_original_times(self):
        at = self._graph_with_focus("alert:ALT-A")
        at.button(key="g_to_alert_alert:ALT-A").click().run()
        self._ok(at)
        self.assertTrue(any("not a confirmed incident" in c.value and "10:00:00" in c.value for c in at.caption))

    def test_find_search_opens_in_find(self):
        at = self._graph_with_focus(f"findsearch:{SEARCH_A}")
        at.button(key=f"g_to_find_findsearch:{SEARCH_A}").click().run()
        self._ok(at)
        self.assertEqual(at.session_state["active_find_search_id_HOME"], SEARCH_A)


# The fixture's own tests are not repeated here.
for _name in [n for n in dir(MoreGraphInputsTests) if n.startswith("test_")]:
    setattr(RecordNavigationTests, _name, None)

if __name__ == "__main__":
    import unittest

    unittest.main()
