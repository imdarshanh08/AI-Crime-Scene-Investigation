"""KI-05: a ground-plane calibration is applied only to recordings of the resolution it was measured on.

A homography maps pixels of one image size; applied to another resolution of the same camera ID it puts
every floor position in the wrong place without any warning.
"""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from tests.helpers import TempDatabaseCase  # noqa: E402  (must come before core.config)

from services.reconstruction import calibration as CAL  # noqa: E402
from services.reconstruction import scene_spec as SPEC  # noqa: E402
from storage import db_manager  # noqa: E402

SQUARE_PX = [[100, 100], [600, 100], [600, 400], [100, 400]]
SQUARE_M = [[0, 0], [5, 0], [5, 3], [0, 3]]


class CalibrationResolutionTests(TempDatabaseCase):
    def setUp(self):
        super().setUp()
        self.case = db_manager.create_investigation("Cal Res")["investigation_id"]

    def _source(self, sid, w, h):
        db_manager.save_source_record(sid, f"{sid}.mp4", f"{sid}.mp4", "CCTV", camera_id="CAM-RES", width=w, height=h,
                                      sha256_hash=sid[-1] * 64, investigation_id=self.case)
        return db_manager.get_source_by_id(sid)

    def test_matching_resolution_is_applied(self):
        src = self._source("SRC-R1", 1280, 720)
        CAL.save_calibration("CAM-RES", SQUARE_PX, SQUARE_M, (1280, 720), source_id="SRC-R1")
        self.assertIn("CAM-RES", SPEC.usable_calibrations([src]))
        self.assertEqual(SPEC.calibration_exclusions([src]), {})

    def test_another_resolution_is_refused_with_the_reason(self):
        self._source("SRC-R1", 1280, 720)
        CAL.save_calibration("CAM-RES", SQUARE_PX, SQUARE_M, (1280, 720), source_id="SRC-R1")
        small = self._source("SRC-R2", 640, 360)
        self.assertNotIn("CAM-RES", SPEC.usable_calibrations([small]))
        why = SPEC.calibration_exclusions([small])["CAM-RES"]
        self.assertIn("1280x720", why)
        self.assertIn("640x360", why)
        spec = SPEC.build_spec(["SRC-R2"], quality="draft")
        self.assertEqual(spec["provenance"]["calibrated_cameras"], [], "the scene treats it as uncalibrated")

    def test_unknown_source_resolution_does_not_block(self):
        src = self._source("SRC-R3", 0, 0)
        CAL.save_calibration("CAM-RES", SQUARE_PX, SQUARE_M, (1280, 720), source_id="SRC-R3")
        self.assertIn("CAM-RES", SPEC.usable_calibrations([src]))


if __name__ == "__main__":
    import unittest

    unittest.main()
