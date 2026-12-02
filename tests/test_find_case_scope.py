"""FIND fallback is case-scoped: with no FIND footage it offers only the ACTIVE case's CCTV recordings.

Before, it listed every registered source of every investigation (all modalities) when an
environment had no dedicated footage.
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


class FindCaseScopeTests(TempDatabaseCase):
    def setUp(self):
        super().setUp()
        self.a = db_manager.create_investigation("Find A")["investigation_id"]
        self.b = db_manager.create_investigation("Find B")["investigation_id"]
        for sid, case, mod in (("SRC-FA-CCTV", self.a, "CCTV"), ("SRC-FA-AUD", self.a, "Audio"),
                               ("SRC-FB-CCTV", self.b, "CCTV")):
            db_manager.save_source_record(sid, f"{sid}.mp4", f"{sid}.mp4", mod, camera_id=f"CAM-{sid}",
                                          sha256_hash=sid[-1] * 64, investigation_id=case)

    def _options(self, case):
        at = AppTest.from_file(str(ROOT / "app.py"), default_timeout=180)
        if case:
            at.session_state["active_investigation_id"] = case
        at.session_state["find_env"] = "HOME"          # the HOME environment is open
        at.run()
        at.switch_page("ui/pages/find_workspace.py").run()
        self.assertEqual([e.value.splitlines()[0] for e in at.exception], [])
        return [o for s in at.selectbox if str(s.key).startswith("select_gen_source_") for o in s.options]

    def test_only_the_active_cases_cctv_is_offered(self):
        opts = " ".join(self._options(self.a))
        self.assertIn("SRC-FA-C", opts)
        self.assertNotIn("SRC-FB", opts, "another case's recording")
        self.assertNotIn("SRC-FA-A", opts, "not a video")

    def test_nothing_is_offered_without_a_case(self):
        self.assertEqual(self._options(None), [])


if __name__ == "__main__":
    import unittest

    unittest.main()
