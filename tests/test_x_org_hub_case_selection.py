"""X-ORG: the Platform Hub starts with CASE SELECTION, then FIND / INVESTIGATE / PROTECT.

The hub selector and the Evidence upload selector share one source of truth (the session's
active_investigation_id), so a case chosen on the hub is the case every INVESTIGATE page shows.
"""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from tests.helpers import TempDatabaseCase  # noqa: E402  (must come before core.config)

from streamlit.testing.v1 import AppTest  # noqa: E402

from storage import db_manager  # noqa: E402


class HubCaseSelectionTests(TempDatabaseCase):
    def setUp(self):
        super().setUp()
        self.a = db_manager.create_investigation("Hub Case A")["investigation_id"]
        self.b = db_manager.create_investigation("Hub Case B")["investigation_id"]

    def _hub(self, case=None):
        at = AppTest.from_file(str(ROOT / "app.py"), default_timeout=180)
        if case:
            at.session_state["active_investigation_id"] = case
        at.run()
        self.assertEqual([e.value.splitlines()[0] for e in at.exception], [])
        return at

    def test_case_selection_comes_first_and_follows_the_session(self):
        at = self._hub(self.a)
        headings = [m.value for m in at.markdown if m.value.startswith("### ")]
        self.assertTrue(headings[0].startswith("### 1 · SELECT THE INVESTIGATION CASE"), headings)
        self.assertTrue(at.selectbox(key="hub_case_pick").value.startswith(self.a))
        self.assertTrue(any(self.a in s.value for s in at.success))

    def test_a_hub_choice_is_the_case_investigate_shows(self):
        at = self._hub()
        self.assertIsNone(at.selectbox(key="hub_case_pick").value)
        self.assertTrue(any("No case selected" in i.value for i in at.info))
        pick = at.selectbox(key="hub_case_pick")
        pick.set_value(next(o for o in pick.options if o.startswith(self.b))).run()
        self.assertEqual(at.session_state["active_investigation_id"], self.b)
        at.switch_page("ui/pages/evidence_upload.py").run()
        self.assertEqual([e.value.splitlines()[0] for e in at.exception], [])
        self.assertTrue(at.selectbox(key="ev_lib_case_pick").value.startswith(self.b))


class HubCaseCreationTests(HubCaseSelectionTests):
    def test_a_case_created_on_the_hub_becomes_active_with_its_card(self):
        at = self._hub()
        title =next(t for t in at.text_input if t.label == "Case title")
        title.set_value("Hub Created Case")
        next(b for b in at.button if b.label == "Create and open the case").click().run()
        self.assertEqual([e.value.splitlines()[0] for e in at.exception], [])
        active = at.session_state["active_investigation_id"]
        self.assertEqual(db_manager.get_investigation(active)["title"], "Hub Created Case")
        self.assertIn("(self-declared)", db_manager.get_investigation(active)["lead_investigator"])
        self.assertTrue(any(m.label == "Evidence files" for m in at.metric))

    def test_a_title_is_required(self):
        at = self._hub()
        before = len(db_manager.get_investigations())
        next(b for b in at.button if b.label == "Create and open the case").click().run()
        self.assertTrue(any("title is required" in e.value for e in at.error))
        self.assertEqual(len(db_manager.get_investigations()), before)


if __name__ == "__main__":
    import unittest

    unittest.main()
