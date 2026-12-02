"""FND-LONG: motion-gated frame sampling in FIND (skip unchanged frames, keep a keyframe each second)."""
from __future__ import annotations

import sys
import unittest
from pathlib import Path
from unittest.mock import patch

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from tests.helpers import TempDatabaseCase  # noqa: E402  (must come before core.config)

import cv2  # noqa: E402
import numpy as np  # noqa: E402

from services.find import finder_engine as FE  # noqa: E402
from services.find.motion_gate import MotionGate  # noqa: E402

FPS, N = 10.0, 120
MOVING = range(60, 80)          # 6 s to 8 s: a white block crosses the picture


def _frame(i, rng):
    img = np.clip(np.full((120, 160, 3), 90.0) + rng.normal(0, 2, (120, 160, 3)), 0, 255).astype(np.uint8)
    if i in MOVING:
        x = 10 + (i - MOVING.start) * 6
        img[40:70, x:x + 30] = 255
    return img


class _CountingYOLO:
    """Records every frame that reaches the detector; returns no detections."""
    names = {24: "backpack"}

    def __init__(self):
        self.frames = []

    def track(self, frame, **kwargs):
        self.frames.append(frame)
        return [type("R", (), {"boxes": None})()]


class MotionGateTests(unittest.TestCase):
    def test_static_scene_keeps_one_frame_per_second_and_every_moving_frame(self):
        gate, rng = MotionGate(), np.random.default_rng(0)
        analysed = [i for i in range(N) if not gate.unchanged(_frame(i, rng), i / FPS)]
        self.assertTrue(set(MOVING) <= set(analysed), "every frame with the moving block is analysed")
        static = [i for i in analysed if i not in MOVING]
        self.assertLessEqual(len(static), 14, static)                         # about 1 per second + the change back
        self.assertGreaterEqual(len(static), 10, "a keyframe at least every second while static")
        self.assertEqual(gate.analysed + gate.skipped, N)

    def test_slow_drift_adds_up_and_is_analysed(self):
        gate = MotionGate(keyframe_s=1000.0)                                   # isolate the change rule
        frames = [np.full((36, 64, 3), 50 + 0.4 * i, np.float32).astype(np.uint8) for i in range(50)]
        analysed = [i for i, f in enumerate(frames) if not gate.unchanged(f, i / FPS)]
        self.assertGreater(len(analysed), 5, "slow change is compared with the last analysed frame, so it adds up")


class FindSearchGatingTests(TempDatabaseCase):
    def _video(self):
        path = Path(self._saved_env["tmp_root"]) / "static_cam.mp4"
        writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), FPS, (160, 120))
        rng = np.random.default_rng(1)
        for i in range(N):
            writer.write(_frame(i, rng))
        writer.release()
        return path

    def _search(self, video, gating, continuous=False):
        model = _CountingYOLO()
        with patch.object(FE, "load_model", return_value=model):
            res = FE.search_object_in_video(str(video), "FF-GATE", "CAM-HOME-01", "backpack", enforce_integrity=False,
                                            sample_every_n_frames=1, motion_gating=gating,
                                            track_continuous=continuous)
        return res, model

    def test_gating_cuts_detector_calls_and_keeps_the_moving_frames(self):
        video = self._video()
        off, model_off = self._search(video, gating=False)
        on, model_on = self._search(video, gating=True)
        self.assertEqual(len(model_off.frames), N, "control: without gating every sampled frame is analysed")
        self.assertLess(len(model_on.frames), 45, len(model_on.frames))
        bright = [f for f in model_on.frames if f[40:70].max() > 200]
        self.assertGreaterEqual(len(bright), 19, "the moving-block frames still reach the detector")
        self.assertTrue(on["motion_gating"])
        self.assertEqual(on["frames_skipped_unchanged"], N - len(model_on.frames))
        self.assertEqual(on["frames_analyzed"], len(model_on.frames))
        self.assertIn("Motion gating:", on["status_message"])
        self.assertEqual((off["motion_gating"], off["frames_skipped_unchanged"]), (False, 0))

    def test_gating_is_never_used_with_continuous_tracking(self):
        res, model = self._search(self._video(), gating=True, continuous=True)
        self.assertFalse(res["motion_gating"])
        self.assertEqual(len(model.frames), N)

    def test_the_option_reaches_the_background_job(self):
        captured = {}

        def fake_search(**kwargs):
            captured.update(kwargs)
            return {"analysis_status": "COMPLETED", "overall_candidate_type": FE.CANDIDATE_NO_MATCH,
                    "frames_analyzed": 1, "frames_total": 1, "total_appearances": 0, "found": False}

        with patch.object(FE, "search_object_in_video", fake_search):
            FE.submit_find_search(video_path="v.mp4", source_video_id="FF-1", camera_id="CAM-HOME-01",
                                  search_query="backpack", footage_id="FF-1", motion_gating=True)
            FE.drain()
        self.assertTrue(captured.get("motion_gating"))


if __name__ == "__main__":
    unittest.main()
