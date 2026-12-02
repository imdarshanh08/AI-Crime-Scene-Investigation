"""Investigator review shows only the selected investigation; UI wording claims nothing the code lacks.

Before this fix the review page listed, edited and exported every investigation's observations
and the whole audit log, called that log "immutable", and the header said "ENCRYPTED".
"""
from __future__ import annotations

import re
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from tests.helpers import TempDatabaseCase  # noqa: E402  (must come before core.config)

from streamlit.testing.v1 import AppTest  # noqa: E402

from storage import db_manager  # noqa: E402
from tests.test_phase3c2_scoping import _screen  # noqa: E402

PAGE = "ui/pages/review.py"


class ReviewPageScopeTests(TempDatabaseCase):
    def setUp(self):
        super().setUp()
        tmp = Path(self._saved_env["tmp_root"])
        self.a = db_manager.create_investigation("Review Case A")["investigation_id"]
        self.b = db_manager.create_investigation("Review Case B")["investigation_id"]
        for x, case, word in (("A", self.a, "ALPHA"), ("B", self.b, "BETA")):
            db_manager.save_source_record(f"SRC-{x}-CAM", f"{x.lower()}_cam.mp4", str(tmp / "none.mp4"), "CCTV",
                                          camera_id=f"CAM-{x}1", sha256_hash=x * 64, investigation_id=case)
            db_manager.save_observation({
                "Observation ID": f"OBS-{word}-1", "Modality": "CCTV", "Source": f"{x.lower()}_cam.mp4",
                "Source ID": f"SRC-{x}-CAM", "Camera ID": f"CAM-{x}1", "Timestamp": "00:02",
                "Timestamp (seconds)": 2.0, "Object": "backpack", "Track ID": "T1", "Confidence": 0.9,
                "Bounding Box": "[1, 1, 9, 9]", "Observation": f"{word}-OBSERVATION-TEXT",
                "Review Status": "Pending"})
            db_manager.log_investigator_action("Integrity check", "EvidenceSource", f"SRC-{x}-CAM",
                                               f"{word}-AUDIT-ENTRY")

    def _open(self, case):
        at = AppTest.from_file(str(ROOT / "app.py"), default_timeout=180)
        if case is not None:
            at.session_state["active_investigation_id"] = case
        at.run()
        at.switch_page(PAGE).run()
        self.assertEqual([e.value.split("\n")[0] for e in at.exception], [])
        return at

    def test_review_page_lists_and_audits_only_the_selected_case(self):
        for case, mine, other in ((self.a, "ALPHA", "BETA"), (self.b, "BETA", "ALPHA")):
            with self.subTest(case=case):
                screen = _screen(self._open(case))
                self.assertIn(f"OBS-{mine}-1", screen, "control: the case's own observation is listed")
                self.assertIn(f"{mine}-AUDIT-ENTRY", screen, "control: the case's own audit entry is listed")
                self.assertNotIn(f"OBS-{other}-1", screen)
                self.assertNotIn(f"{other}-OBSERVATION-TEXT", screen)
                self.assertNotIn(f"{other}-AUDIT-ENTRY", screen)

    def test_without_a_selected_case_nothing_is_listed_or_saved(self):
        at = self._open(None)
        screen = _screen(at)
        for word in ("ALPHA", "BETA"):
            self.assertNotIn(f"OBS-{word}-1", screen)
            self.assertNotIn(f"{word}-AUDIT-ENTRY", screen)
        self.assertEqual([b for b in at.button if b.label == "Save decisions"], [])
        self.assertIn("No active investigation selected", screen)

    def test_save_works_under_the_case_keyed_controls_and_changes_nothing_else(self):
        # A smoke test of the renamed (case-keyed) controls; with no edits it also passes on the old page.
        at = self._open(self.a)
        next(b for b in at.button if b.label == "Save decisions").click().run()
        self.assertEqual([e.value.split("\n")[0] for e in at.exception], [])
        for case in (self.a, self.b):
            frame = db_manager.get_all_observations_df(investigation_id=case)
            self.assertEqual(frame["Review Status"].tolist(), ["Pending"])


class UnsupportedClaimTests(unittest.TestCase):
    # Each phrase claims something the code does not do (see TRACE_AI_SECURITY_REPORT.md).
    CLAIMS = [r"\bENCRYPTED\b", r"\bimmutable\b", r"legal admissibility", r"write-protected",
              r"verifies file authenticity"]

    def test_ui_text_makes_no_unsupported_integrity_or_security_claim(self):
        files = [ROOT / "app.py"] + sorted((ROOT / "ui").rglob("*.py"))
        found = []
        for path in files:
            for n, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
                if line.lstrip().startswith("#"):
                    continue
                for claim in self.CLAIMS:
                    if re.search(claim, line, flags=re.IGNORECASE) and "NOT ENCRYPTED" not in line:
                        found.append(f"{path.relative_to(ROOT)}:{n}: {line.strip()[:90]}")
        self.assertGreater(len(files), 20, "control: the UI files were scanned")
        self.assertEqual(found, [])


if __name__ == "__main__":
    unittest.main()
