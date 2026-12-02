"""VIS-TRK: the CCTV pass can use any of the bundled trackers (ByteTrack default, BoT-SORT, OC-SORT).

Real YOLO pass on a small synthetic clip (no evidence involved); proves each tracker runs here and an unknown
name is refused before any processing.
"""
from __future__ import annotations

import io
import sys
import tempfile
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from tests.helpers import TempDatabaseCase  # noqa: E402  (must come before core.config)

from services.detection import yolo_detector  # noqa: E402
from storage import db_manager  # noqa: E402


class _MemUpload(io.BytesIO):
    def __init__(self, data: bytes, name: str):
        super().__init__(data)
        self.name = name


def _clip() -> bytes:
    with tempfile.TemporaryDirectory() as td:
        p = Path(td) / "clip.mp4"
        vw = cv2.VideoWriter(str(p), cv2.VideoWriter_fourcc(*"mp4v"), 10.0, (160, 120))
        for i in range(20):
            frame = np.full((120, 160, 3), 60, dtype=np.uint8)
            cv2.rectangle(frame, (10 + 2 * i, 30), (40 + 2 * i, 100), (230, 230, 230), -1)
            vw.write(frame)
        vw.release()
        return p.read_bytes()


class TrackerChoiceTests(TempDatabaseCase):
    def test_each_bundled_tracker_runs_and_unknown_is_refused(self):
        from services.media.intake import register_upload

        case = db_manager.create_investigation("Trackers")["investigation_id"]
        src = register_upload(_MemUpload(_clip(), "trk.mp4"), "CCTV", investigation_id=case).source
        kw = dict(video_path=src["file_path"], video_id=src["source_id"], source_name=src["source_name"],
                  camera_id=src["camera_id"])
        self.assertEqual(set(yolo_detector.TRACKERS), {"bytetrack", "botsort", "ocsort"})
        for name in yolo_detector.TRACKERS:
            with self.subTest(tracker=name):
                dets, video, _ = yolo_detector.run_cctv_detection_tracking(tracker=name, **kw)
                self.assertTrue(Path(video).is_file())
                self.assertIsInstance(dets, list)
        with self.assertRaises(ValueError):
            yolo_detector.run_cctv_detection_tracking(tracker="deepsort", **kw)


if __name__ == "__main__":
    import unittest

    unittest.main()
