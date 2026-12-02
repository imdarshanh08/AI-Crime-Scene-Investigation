"""Phase P2.1 tests: PROTECT simulation model initialization & inference error handling.

Covers all 8 requirements using isolated TempDatabaseCase and controlled mock models.
"""

from __future__ import annotations

import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from tests.helpers import TempDatabaseCase  # noqa: E402
from services.protect import protect_engine as PE  # noqa: E402


def _make_test_video(path: Path, frames: int = 3) -> Path:
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), 10.0, (320, 240))
    for _ in range(frames):
        writer.write(np.zeros((240, 320, 3), dtype=np.uint8))
    writer.release()
    return path


class _ScalarTensor:
    def __init__(self, val):
        self._val = val

    def item(self):
        return self._val


class _BoxTensor:
    def __init__(self, vals):
        self._vals = vals

    def tolist(self):
        return list(self._vals)


def _fake_results(cls_id=0, conf=0.88, track_id=7, xyxy=(10, 10, 40, 40)):
    boxes = SimpleNamespace(
        cls=[_ScalarTensor(cls_id)],
        conf=[_ScalarTensor(conf)],
        id=[_ScalarTensor(track_id)],
        xyxy=[_BoxTensor(xyxy)],
    )
    # Give boxes __len__
    class _Boxes:
        def __init__(self, inner):
            self.cls = inner.cls
            self.conf = inner.conf
            self.id = inner.id
            self.xyxy = inner.xyxy

        def __len__(self):
            return len(self.cls)

    return [SimpleNamespace(boxes=_Boxes(boxes))]


class P21ProtectSimulationModelTests(TempDatabaseCase):
    def setUp(self):
        super().setUp()
        tmp = Path(self._saved_env["tmp_root"]).resolve()
        self.video = _make_test_video(tmp / "sim_test.mp4")

    # 1 & 5 & 7: Normal model initialization when model=None (previously triggered UnboundLocalError)
    def test_01_owned_model_init_and_detection_succeeds_without_unbound_error(self):
        fake_model = MagicMock()
        fake_model.names = {0: "person"}
        fake_model.track.return_value = _fake_results(cls_id=0, conf=0.91, track_id=42, xyxy=(10, 10, 40, 40))

        with patch.object(PE, "load_model", return_value=fake_model) as mock_load, \
             patch.object(PE, "get_optimal_device", return_value=("cpu", "CPU")):
            res = PE.extract_simulation_frame(str(self.video), target_frame_idx=0, camera_id="CAM-SIM-01")

        mock_load.assert_called_once_with(fresh=True)
        self.assertTrue(res["success"])
        self.assertEqual(len(res["detections"]), 1)
        self.assertEqual(res["detections"][0]["class"], "person")
        self.assertEqual(res["detections"][0]["track_id"], "TRK-42")
        self.assertIn("frame_rgb", res)

    # 2 & 6: Model unavailable before inference (load_model returns None)
    def test_02_model_unavailable_fails_explicitly_with_no_fabricated_detections(self):
        with patch.object(PE, "load_model", return_value=None), \
             patch.object(PE, "get_optimal_device", return_value=("cpu", "CPU")):
            res = PE.extract_simulation_frame(str(self.video), target_frame_idx=0, camera_id="CAM-SIM-01")

        self.assertFalse(res["success"])
        self.assertEqual(res["error_type"], "model_unavailable")
        self.assertEqual(res["detections"], [])
        self.assertEqual(PE.get_protect_alerts(camera_id="CAM-SIM-01", is_simulation=True), [])

    # 3 & 6: Model loading exception
    def test_03_model_load_exception_fails_explicitly(self):
        with patch.object(PE, "load_model", side_effect=RuntimeError("weights missing")), \
             patch.object(PE, "get_optimal_device", return_value=("cpu", "CPU")):
            res = PE.extract_simulation_frame(str(self.video), target_frame_idx=0, camera_id="CAM-SIM-01")

        self.assertFalse(res["success"])
        self.assertEqual(res["error_type"], "model_load_failed")
        self.assertIn("weights missing", res["error"])
        self.assertEqual(res["detections"], [])

    # 4 & 6 & 8: Inference exception does not fabricate detections or corrupt state
    def test_04_inference_exception_fails_explicitly_and_preserves_state(self):
        fake_model = MagicMock()
        fake_model.names = {0: "person"}
        fake_model.track.side_effect = RuntimeError("CUDA OOM")

        with patch.object(PE, "load_model", return_value=fake_model), \
             patch.object(PE, "get_optimal_device", return_value=("cpu", "CPU")):
            res = PE.extract_simulation_frame(str(self.video), target_frame_idx=0, camera_id="CAM-SIM-01")

        self.assertFalse(res["success"])
        self.assertEqual(res["error_type"], "inference_failed")
        self.assertIn("CUDA OOM", res["error"])
        self.assertEqual(res["detections"], [])
        self.assertEqual(PE.get_protect_alerts(camera_id="CAM-SIM-01", is_simulation=True), [])

    # 7 & 8: Caller-supplied model (run_progressive_simulation) works and handles load failure cleanly
    def test_05_progressive_simulation_model_reuse_and_load_failure(self):
        fake_model = MagicMock()
        fake_model.names = {0: "person"}
        fake_model.track.return_value = _fake_results(cls_id=0, conf=0.85, track_id=5, xyxy=(10, 10, 40, 40))

        with patch.object(PE, "load_model", return_value=fake_model) as mock_load, \
             patch.object(PE, "get_optimal_device", return_value=("cpu", "CPU")):
            prog = PE.run_progressive_simulation(str(self.video), camera_id="CAM-SIM-01", step_frames=1, max_frames=2)

        mock_load.assert_called_once_with(fresh=True)
        self.assertTrue(prog["success"])
        self.assertEqual(prog["frames_analyzed"], 2)

        with patch.object(PE, "load_model", side_effect=RuntimeError("load crash")):
            bad_prog = PE.run_progressive_simulation(str(self.video), camera_id="CAM-SIM-01", step_frames=1, max_frames=2)
        self.assertFalse(bad_prog["success"])
        self.assertEqual(bad_prog["error_type"], "model_load_failed")
