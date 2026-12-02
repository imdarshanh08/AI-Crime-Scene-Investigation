"""X-EVID: one original file and everything derived from it, inside one investigation (read-only)."""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from tests.helpers import TempDatabaseCase  # noqa: E402  (must come before core.config)

from streamlit.testing.v1 import AppTest  # noqa: E402

from services.audio import whisper_transcriber as WT  # noqa: E402
from services.gatekeeper import gatekeeper as GK  # noqa: E402
from storage import db_manager  # noqa: E402
from ui import case_scope  # noqa: E402


class EvidenceIdentityTests(TempDatabaseCase):
    def setUp(self):
        super().setUp()
        tmp = Path(self._saved_env["tmp_root"])
        self.a = db_manager.create_investigation("Identity A")["investigation_id"]
        self.b = db_manager.create_investigation("Identity B")["investigation_id"]
        for x, case in (("A", self.a), ("B", self.b)):
            f = tmp / f"{x.lower()}_cam.mp4"
            f.write_bytes(b"video-bytes-" + x.encode())
            db_manager.save_source_record(f"SRC-ID-{x}", f.name, str(f), "CCTV", camera_id=f"CAM-ID{x}",
                                          sha256_hash=x * 64, investigation_id=case)
        for n, oid in enumerate(("OBS-ID-A1", "OBS-ID-A2"), 1):   # different times: identical rows are merged
            db_manager.save_observation({"Observation ID": oid, "Modality": "CCTV", "Source": "a_cam.mp4",
                                         "Source ID": "SRC-ID-A", "Camera ID": "CAM-IDA", "Timestamp": f"00:0{n}",
                                         "Timestamp (seconds)": float(n), "Object": "person", "Track ID": "T1",
                                         "Confidence": 0.9, "Bounding Box": f"[{n}, 1, 9, 9]", "Observation": "person",
                                         "Review Status": "Pending"})
        db_manager.log_investigator_action("Integrity check", "EvidenceSource", "SRC-ID-A", "ALPHA-AUDIT")
        db_manager.log_investigator_action("Integrity check", "EvidenceSource", "SRC-ID-B", "BETA-AUDIT")
        GK.create_job(self.a, "FORENSIC_EXAMINATION", source_id="SRC-ID-A")
        timings = WT.word_timings_path("SRC-ID-A")
        timings.parent.mkdir(parents=True, exist_ok=True)
        timings.write_text(json.dumps({"segments": []}), encoding="utf-8")

    def test_everything_derived_from_the_file_and_nothing_else(self):
        ident = case_scope.evidence_identity(self.a, "SRC-ID-A")
        self.assertEqual(ident["source"]["sha256_hash"], "A" * 64)
        self.assertTrue(ident["file_present"])
        self.assertEqual(sorted(ident["observations"]["Observation ID"]), ["OBS-ID-A1", "OBS-ID-A2"])
        self.assertEqual([j["operation"] for j in ident["jobs"]], ["FORENSIC_EXAMINATION"])
        self.assertEqual([label for label, _ in ident["derived_files"]], ["Word timings"])
        details = " ".join(ident["audit"]["details"].astype(str))
        self.assertIn("ALPHA-AUDIT", details, "control")
        self.assertNotIn("BETA-AUDIT", details)

    def test_a_file_of_another_investigation_is_refused(self):
        for case, source in ((self.a, "SRC-ID-B"), ("", "SRC-ID-A"), (self.a, "SRC-NOPE")):
            with self.subTest(case=case, source=source), self.assertRaises(ValueError):
                case_scope.evidence_identity(case, source)

    def test_repository_shows_the_identity_even_without_observations(self):
        at = AppTest.from_file(str(ROOT / "app.py"), default_timeout=180)
        at.session_state["active_investigation_id"] = self.b          # case B has a file but no observations
        at.run()
        at.switch_page("ui/pages/repository.py").run()
        self.assertEqual([e.value.split("\n")[0] for e in at.exception], [])
        picker = at.selectbox(key=f"rep_ident_pick_{self.b}")
        self.assertEqual(picker.options, ["CAM-IDB · b_cam.mp4 (CCTV)"])
        self.assertIn("B" * 64, " ".join(c.value for c in at.code))
        self.assertNotIn("A" * 64, " ".join(c.value for c in at.code))

    def test_an_unknown_session_case_shows_nothing(self):
        at = AppTest.from_file(str(ROOT / "app.py"), default_timeout=180)
        at.session_state["active_investigation_id"] = "INV-DOES-NOT-EXIST"
        at.run()
        at.switch_page("ui/pages/repository.py").run()
        self.assertEqual([e.value.split("\n")[0] for e in at.exception], [])
        self.assertIn("No active investigation selected", " ".join(i.value for i in at.info))


if __name__ == "__main__":
    import unittest

    unittest.main()
