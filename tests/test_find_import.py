"""FIND -> INVESTIGATE: footage and sightings move into a case with identity, hash check and custody preserved."""
from __future__ import annotations

import io
import json
import sys
import uuid
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from tests.helpers import TempDatabaseCase  # noqa: E402  (must come before core.config)

import cv2  # noqa: E402
import numpy as np  # noqa: E402

from services.find.find_import import import_find_search  # noqa: E402
from services.forensics import examination as FX  # noqa: E402
from services.gatekeeper.gatekeeper import get_chain_of_custody  # noqa: E402
from storage import db_manager  # noqa: E402


class _Upload(io.BytesIO):
    def __init__(self, name, data):
        super().__init__(data)
        self.name, self._data, self.size, self.file_id = name, data, len(data), f"{name}_{uuid.uuid4().hex[:6]}"

    def getvalue(self):
        return self._data


class FindImportTests(TempDatabaseCase):
    def setUp(self):
        super().setUp()
        self.addCleanup(FX.drain)
        tmp = Path(self._saved_env["tmp_root"])
        self.video = tmp / "home_cam.mp4"
        w = cv2.VideoWriter(str(self.video), cv2.VideoWriter_fourcc(*"mp4v"), 10.0, (64, 48))
        for i in range(20):
            w.write(np.full((48, 64, 3), (i * 9) % 255, np.uint8))
        w.release()
        self.footage = db_manager.save_find_footage("HOME", "home_cam.mp4", str(self.video), 0.01, 2.0, "CAM-HOME-01")
        sess = db_manager.create_find_session("HOME", "HOME Search: backpack")
        db_manager.record_find_search(search_id="SRCH-IMP-1", session_id=sess["session_id"], environment="HOME",
                                      target_object_query="backpack", source_video_id=self.footage["footage_id"],
                                      camera_id="CAM-HOME-01", total_appearances=2, first_seen_sec=0.5,
                                      last_seen_sec=1.5, footage_id=self.footage["footage_id"], file_path=str(self.video))
        db_manager.record_find_appearances([
            {"appearance_id": f"APP-IMP-{i}", "search_id": "SRCH-IMP-1", "source_video_id": self.footage["footage_id"],
             "camera_id": "CAM-HOME-01", "frame_idx": i * 10, "timestamp_sec": 0.5 + i, "object_class": "backpack",
             "confidence": 0.7 + i / 10, "bbox_json": json.dumps([10 + i, 5, 30 + i, 40]), "tracking_id": "TRK-1",
             "track_segment_id": "TRK-1-SEG1", "crop_path": "", "is_last_appearance": int(i == 1)} for i in range(2)])
        self.a = db_manager.create_investigation("Import A")["investigation_id"]
        self.b = db_manager.create_investigation("Import B")["investigation_id"]

    def test_import_registers_identity_sightings_custody_and_examination(self):
        res = import_find_search("SRCH-IMP-1", self.a)
        sha = __import__("hashlib").sha256(self.video.read_bytes()).hexdigest()
        self.assertEqual((res["source_id"], res["sha256"], res["created"], res["observations"]), (sha[:12], sha, True, 2))
        src = db_manager.get_source_by_id(res["source_id"])
        self.assertEqual((src["investigation_id"], src["file_path"]), (self.a, str(self.video.resolve())))
        obs = db_manager.get_all_observations_df(investigation_id=self.a)
        self.assertEqual(sorted(obs["Observation ID"]), ["FIND-APP-IMP-0", "FIND-APP-IMP-1"])
        first = obs[obs["Observation ID"] == "FIND-APP-IMP-0"].iloc[0]
        self.assertEqual((first["Review Status"], round(float(first["Confidence"]), 2), first["Track ID"]),
                         ("Pending", 0.7, "FIND-TRK-1-SEG1"))
        self.assertIn("IMPORTED_FROM_FIND", [e["action"] for e in get_chain_of_custody(source_id=sha[:12], case_id=self.a)])
        self.assertIsNotNone(res["exam_id"])

    def test_reimport_is_idempotent_and_another_case_is_refused(self):
        import_find_search("SRCH-IMP-1", self.a)
        again = import_find_search("SRCH-IMP-1", self.a)
        self.assertFalse(again["created"])
        self.assertEqual(len(db_manager.get_all_observations_df(investigation_id=self.a)), 2)
        with self.assertRaises(ValueError) as caught:
            import_find_search("SRCH-IMP-1", self.b)
        self.assertNotIn(self.a, str(caught.exception), "the other case is not named")
        self.assertTrue(db_manager.get_all_observations_df(investigation_id=self.b).empty)
        for case, search in (("", "SRCH-IMP-1"), ("INV-NOPE", "SRCH-IMP-1"), (self.a, "SRCH-NOPE")):
            with self.subTest(case=case, search=search), self.assertRaises(ValueError):
                import_find_search(search, case)

    def test_footage_changed_since_find_intake_is_refused(self):
        FX.submit_file(self.video, "FIND", self.footage["footage_id"])
        FX.drain()
        with open(self.video, "ab") as f:
            f.write(b"tampered")
        with self.assertRaises(ValueError) as caught:
            import_find_search("SRCH-IMP-1", self.a)
        self.assertIn("SHA-256", str(caught.exception))
        self.assertIsNone(db_manager.get_source_by_id(__import__("hashlib").sha256(self.video.read_bytes()).hexdigest()[:12]))

    def test_the_same_file_uploaded_later_is_recognised_as_the_same_evidence(self):
        from services.media.intake import register_upload

        res = import_find_search("SRCH-IMP-1", self.a)
        again = register_upload(_Upload("copy.mp4", self.video.read_bytes()), "CCTV", investigation_id=self.a)
        self.assertEqual(again.status, "duplicate")
        self.assertEqual(again.source["source_id"], res["source_id"])

    def test_find_page_sends_the_search_to_the_chosen_case(self):
        from streamlit.testing.v1 import AppTest

        at = AppTest.from_file(str(ROOT / "app.py"), default_timeout=180)
        at.session_state["find_env"] = "HOME"
        at.run()
        at.switch_page("ui/pages/find_workspace.py").run()
        picker = at.selectbox(key="find_import_case_SRCH-IMP-1")
        picker.set_value(next(o for o in picker.options if o.startswith(self.a))).run()
        at.button(key="btn_find_import_SRCH-IMP-1").click().run()
        self.assertEqual([e.value.split("\n")[0] for e in at.exception], [])
        self.assertTrue(any("Pending observations" in s.value for s in at.success))
        self.assertEqual(len(db_manager.get_all_observations_df(investigation_id=self.a)), 2)


if __name__ == "__main__":
    import unittest

    unittest.main()
