"""Isolated Phase 3C.1 regression tests for PROTECT notification truthfulness and tracker isolation."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path
from unittest.mock import patch

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from tests.helpers import TempDatabaseCase
from tests.test_phase3a_find_reliability import _FakeYOLO


def _write_mp4(path: Path, n_frames: int = 12) -> str:
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    w = cv2.VideoWriter(str(path), fourcc, 10.0, (320, 240))
    for i in range(n_frames):
        frame = np.zeros((240, 320, 3), dtype=np.uint8)
        cv2.rectangle(frame, (60, 60), (140, 180), (0, 200, 255), -1)
        w.write(frame)
    w.release()
    return str(path)


class Phase3C1ProtectTests(TempDatabaseCase):
    def test_01_local_notification_uses_logged_local_and_ui_never_says_delivered(self):
        from services.protect import protect_engine as PE
        from storage import db_manager

        vid = self._saved_env["tmp_root"] / "protect_live.mp4"
        _write_mp4(vid, n_frames=10)
        cam_id = "CAM-PRO-LOCAL"
        db_manager.save_protect_camera(camera_id=cam_id, name="Gate Cam", location="Gate", rtsp_url=str(vid), is_live=1)
        db_manager.save_protect_rule(
            rule_id="RULE-LOC-1",
            camera_id=cam_id,
            name="Zone Intrusion",
            rule_type="ZONE_INTRUSION",
            parameters_json='{"zone_coords": [[50, 50], [200, 50], [200, 200], [50, 200]], "target_classes": ["person"]}',
            priority="HIGH",
        )

        # Fake YOLO detects a person (cls 0) inside the zone
        class _PersonYOLO(_FakeYOLO):
            names = {0: "person"}

        det = {0: [{"cls": 0, "conf": 0.88, "xyxy": [60, 60, 140, 180], "id": 1}]}
        with patch.object(PE, "load_model", side_effect=lambda fresh=False: _PersonYOLO(det)):
            res = PE.process_protect_stream_sample(
                stream_source=str(vid),
                camera_id=cam_id,
                camera_name="Gate Cam",
                location="Gate",
                max_frames_to_sample=6,
                is_simulation_mode=False,
            )
        self.assertGreaterEqual(res["alerts_generated"], 1)
        notifs = db_manager.get_protect_notifications()
        self.assertTrue(any(n["channel"] == "IN_APP" and n["delivery_status"] == "LOGGED_LOCAL" for n in notifs))
        self.assertFalse(any(n["delivery_status"] == "DELIVERED" for n in notifs))

        # Simulation notification uses SIMULATION_SANDBOX / SIMULATED
        with patch.object(PE, "load_model", side_effect=lambda fresh=False: _PersonYOLO(det)):
            PE.process_protect_stream_sample(
                stream_source=str(vid),
                camera_id=cam_id,
                camera_name="Gate Cam",
                location="Gate",
                max_frames_to_sample=6,
                is_simulation_mode=True,
            )
        notifs_all = db_manager.get_protect_notifications()
        self.assertTrue(any(n["channel"] == "SIMULATION_SANDBOX" and n["delivery_status"] == "SIMULATED" for n in notifs_all))

        # UI never displays "In-App Delivered" or "Delivered"
        ui_src = (ROOT / "ui" / "pages" / "protect_workspace.py").read_text(encoding="utf-8")
        self.assertNotIn("In-App Delivered", ui_src)
        self.assertNotIn("Alert Dispatched", ui_src)
        self.assertIn("In-App Logged Locally", ui_src)

    def test_02_protect_runs_use_fresh_tracker_per_run_and_reuse_within_run(self):
        from services.protect import protect_engine as PE
        from services.detection import yolo_detector as YD

        vid = self._saved_env["tmp_root"] / "protect_sim.mp4"
        _write_mp4(vid, n_frames=12)

        fresh_calls = []
        created_models = []

        def spy_load_model(fresh=False):
            fresh_calls.append(fresh)
            m = _FakeYOLO({0: [{"cls": 0, "conf": 0.80, "xyxy": [60, 60, 140, 180], "id": 7}]})
            created_models.append(m)
            return m

        sentinel = object()
        YD._yolo_instance = sentinel
        try:
            with patch.object(PE, "load_model", side_effect=spy_load_model):
                PE.run_progressive_simulation(str(vid), camera_id="CAM-SIM-1", step_frames=4, max_frames=10)
                PE.run_progressive_simulation(str(vid), camera_id="CAM-SIM-2", step_frames=4, max_frames=10)
            # Two independent runs -> two fresh=True calls, NOT one per frame!
            self.assertEqual(fresh_calls, [True, True])
            self.assertGreaterEqual(created_models[0].calls, 2)
            self.assertGreaterEqual(created_models[1].calls, 2)
            # Unrelated global _yolo_instance untouched
            self.assertIs(YD._yolo_instance, sentinel)
        finally:
            YD._yolo_instance = None


if __name__ == "__main__":
    unittest.main()
