"""Isolated Phase 3B.2 regression tests for unregistered mismatch, custody failure, and FIND blocking."""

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


def _make_mp4(path: Path, n_frames: int = 8) -> str:
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    w = cv2.VideoWriter(str(path), fourcc, 10.0, (160, 120))
    for i in range(n_frames):
        frame = np.full((120, 160, 3), (i * 15) % 255, dtype=np.uint8)
        w.write(frame)
    w.release()
    return str(path)


class Phase3B2IntegrityGapTests(TempDatabaseCase):
    def test_a_unregistered_examine_now_mismatch(self):
        from services.forensics import examination as FX

        vid = self._saved_env["tmp_root"] / "unreg.mp4"
        _make_mp4(vid, n_frames=8)

        with patch.object(FX, "run_tests") as mock_run:
            res = FX.examine_now(vid, expected_sha256="0" * 64, source_id=None, classify_audio=False)
        mock_run.assert_not_called()
        self.assertEqual(res["hash_status"], "MISMATCH")
        self.assertEqual(res["assessment"], "INCONCLUSIVE")
        self.assertFalse(res["integrity_incident"]["quarantined"])
        self.assertIn("Unregistered", res["integrity_incident"]["quarantine_error"])

    def test_b_custody_logging_failure_preserves_quarantine_and_block(self):
        from services.gatekeeper import gatekeeper as GK
        from storage import db_manager

        vid = self._saved_env["tmp_root"] / "custody_fail.mp4"
        _make_mp4(vid, n_frames=6)
        orig_sha = GK.compute_sha256(vid)
        case_id = db_manager.create_investigation("Custody Fail Case")["investigation_id"]
        db_manager.save_source_record(
            source_id="SRC-CF", source_name="custody_fail.mp4", file_path=str(vid),
            modality="CCTV", camera_id="CAM-01", sha256_hash=orig_sha, investigation_id=case_id,
        )
        GK.register_evidence_lifecycle("SRC-CF", case_id, orig_sha, "REGISTERED", "Intake")

        with patch.object(GK, "record_custody_event", side_effect=RuntimeError("custody DB read-only")):
            inc = GK.escalate_hash_mismatch(
                source_id="SRC-CF",
                expected_sha256=orig_sha,
                actual_sha256="f" * 64,
                stage="PRE_EXAMINATION",
                exam_id="FX-CF1",
                case_id=case_id,
            )
        self.assertFalse(inc["custody_logged"])
        self.assertIn("RuntimeError: custody DB read-only", inc["custody_error"])
        self.assertTrue(inc["quarantined"])
        self.assertTrue(inc["blocked"])
        self.assertEqual(inc["expected_sha256"], orig_sha)
        self.assertEqual(inc["actual_sha256"], "f" * 64)

        dec = GK.authorize_operation("SRC-CF", "VIDEO_DETECTION", case_id=case_id)
        self.assertFalse(dec.allowed)
        self.assertEqual(dec.state, "QUARANTINED")

    def test_c_find_mismatch_blocks_before_yolo_and_allows_clean_footage(self):
        from services.find import finder_engine as FE
        from services.forensics import examination as FX
        from storage import db_manager, forensic_store

        vid = self._saved_env["tmp_root"] / "find_clip.mp4"
        _make_mp4(vid, n_frames=8)
        f_rec = db_manager.save_find_footage(
            environment="HOME",
            filename="find_clip.mp4",
            file_path=str(vid),
            file_size_mb=0.1,
            duration_sec=0.8,
            camera_id="CAM-HOME-01",
        )
        fid = f_rec["footage_id"]

        # Associate a forensic examination reporting MISMATCH
        eid = FX.submit_file(vid, context="FIND", context_ref=fid, expected_sha256="1" * 64, classify_audio=False)
        FX.wait_for([eid], timeout=60.0)
        self.assertEqual(forensic_store.get_examination(eid)["hash_status"], "MISMATCH")

        with patch.object(FE, "load_model") as mock_yolo:
            with self.assertRaises(FE.IntegrityBlockedError):
                FE.search_object_in_video(
                    str(vid), fid, "CAM-HOME-01", "backpack",
                    footage_id=fid, enforce_integrity=True,
                )
        mock_yolo.assert_not_called()

        # Clean footage with no mismatch runs normally
        vid_ok = self._saved_env["tmp_root"] / "find_ok.mp4"
        _make_mp4(vid_ok, n_frames=6)
        f_ok = db_manager.save_find_footage(
            environment="HOME", filename="find_ok.mp4", file_path=str(vid_ok),
            file_size_mb=0.1, duration_sec=0.6, camera_id="CAM-HOME-01",
        )
        from tests.test_phase3a_find_reliability import _FakeYOLO

        with patch.object(FE, "load_model", side_effect=lambda fresh=False: _FakeYOLO({})):
            res_ok = FE.search_object_in_video(
                str(vid_ok), f_ok["footage_id"], "CAM-HOME-01", "backpack",
                footage_id=f_ok["footage_id"], enforce_integrity=True,
            )
        self.assertEqual(res_ok["analysis_status"], "COMPLETED")
        self.assertFalse(res_ok["found"])


if __name__ == "__main__":
    unittest.main()
