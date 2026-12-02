"""X-EVID: the central Evidence Library lists each file of a case once with the route it came by."""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from tests.helpers import TempDatabaseCase  # noqa: E402  (must come before core.config)

from services import evidence_library as LIB  # noqa: E402
from services.gatekeeper.gatekeeper import record_custody_event  # noqa: E402
from storage import db_manager  # noqa: E402


class EvidenceLibraryTests(TempDatabaseCase):
    def setUp(self):
        super().setUp()
        self.case = db_manager.create_investigation("Library")["investigation_id"]
        self.other = db_manager.create_investigation("Library Other")["investigation_id"]
        for sid, case in (("SRC-UP", self.case), ("SRC-FIND", self.case), ("SRC-PROT", self.case),
                          ("SRC-ELSE", self.other)):
            db_manager.save_source_record(sid, f"{sid}.mp4", f"{sid}.mp4", "CCTV", camera_id=f"CAM-{sid}",
                                          sha256_hash=sid[-1] * 64, investigation_id=case)
        record_custody_event(self.case, "SRC-FIND", "Investigator (self-declared)", "IMPORTED_FROM_FIND",
                             details="FIND search SRCH-HOME-20261129100000000000-AB12 ('backpack'), footage F1")
        record_custody_event(self.case, "SRC-PROT", "Operator", "IMPORTED_FROM_PROTECT",
                             details="Snapshot of PROTECT alert ALT-CAM-01-12345678 (Zone).")

    def test_routes_and_references(self):
        rows = {r["source_id"]: r for r in LIB.case_library(self.case)}
        self.assertEqual(set(rows), {"SRC-UP", "SRC-FIND", "SRC-PROT"}, "another case's file is not listed")
        self.assertEqual(rows["SRC-UP"]["route"], "INVESTIGATE upload")
        self.assertEqual((rows["SRC-FIND"]["route"], rows["SRC-FIND"]["reference"]),
                         ("FIND import", "SRCH-HOME-20261129100000000000-AB12"))
        self.assertEqual((rows["SRC-PROT"]["route"], rows["SRC-PROT"]["reference"]),
                         ("PROTECT import", "ALT-CAM-01-12345678"))
        self.assertEqual(LIB.route_counts(list(rows.values())),
                         {"INVESTIGATE upload": 1, "FIND import": 1, "PROTECT import": 1})
        self.assertEqual(LIB.case_library(""), [], "no case: nothing, never all cases")

    def test_repository_shows_the_library(self):
        from streamlit.testing.v1 import AppTest

        at = AppTest.from_file(str(ROOT / "app.py"), default_timeout=180)
        at.session_state["active_investigation_id"] = self.case
        at.run()
        at.switch_page("ui/pages/repository.py").run()
        self.assertEqual([e.value.splitlines()[0] for e in at.exception], [])
        table = next(d.value for d in at.dataframe if "Route" in d.value.columns)
        self.assertEqual(sorted(table["Route"]), ["FIND import", "INVESTIGATE upload", "PROTECT import"])
        self.assertNotIn("SRC-ELSE", list(table["Source ID"]))


if __name__ == "__main__":
    import unittest

    unittest.main()
