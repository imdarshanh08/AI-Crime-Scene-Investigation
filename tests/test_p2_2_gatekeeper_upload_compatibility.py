"""Phase P2.2 tests: FIND/PROTECT Gatekeeper & evidence upload compatibility.

Covers all 12 requirements using isolated TempDatabaseCase and synthetic fixtures.
"""

from __future__ import annotations

import hashlib
import io
import sys
from pathlib import Path
from unittest.mock import patch

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from tests.helpers import TempDatabaseCase  # noqa: E402
from services.find import finder_engine as FE  # noqa: E402
from services.gatekeeper import gatekeeper as GK  # noqa: E402
from services.protect import protect_engine as PE  # noqa: E402
from storage import db_manager  # noqa: E402


def _make_valid_mp4(path: Path, frames: int = 5) -> bytes:
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), 10.0, (64, 48))
    for _ in range(frames):
        writer.write(np.zeros((48, 64, 3), dtype=np.uint8))
    writer.release()
    return path.read_bytes()


class P22GatekeeperUploadCompatibilityTests(TempDatabaseCase):
    def setUp(self):
        super().setUp()
        self.tmp = Path(self._saved_env["tmp_root"]).resolve()
        self.valid_mp4_path = self.tmp / "valid_sample.mp4"
        self.valid_bytes = _make_valid_mp4(self.valid_mp4_path)
        self.valid_sha = hashlib.sha256(self.valid_bytes).hexdigest()

    def tearDown(self):
        try:
            from services.forensics import examination as FX

            FX.drain(timeout=60)
        except Exception:
            pass
        super().tearDown()

    # 1, 5, 10: Valid synthetic MP4 passes Gatekeeper, FIND upload, PROTECT simulation upload, and matching camera channel
    def test_01_valid_mp4_passes_gatekeeper_and_uploads(self):
        ok, reason, details = GK.validate_evidence_file(
            self.valid_mp4_path, expected_modality="CCTV", expected_sha256=self.valid_sha
        )
        self.assertTrue(ok, reason)
        self.assertEqual(details["sha256"], self.valid_sha)
        self.assertGreater(details["frames"], 0)

        up = io.BytesIO(self.valid_bytes)
        up.name = "home_cam.mp4"
        rec_find = FE.save_uploaded_find_video(up, environment="HOME", camera_id="CAM-HOME-01")
        self.assertEqual(rec_find["camera_id"], "CAM-HOME-01")
        self.assertEqual(rec_find["sha256_hash"], self.valid_sha)

        is_ok, err, meta = FE.validate_footage_integrity(
            footage_id=rec_find["footage_id"],
            expected_camera_id="CAM-HOME-01",
            expected_filename="home_cam.mp4",
        )
        self.assertTrue(is_ok, err)
        self.assertEqual(meta["camera_id"], "CAM-HOME-01")

        sim_up = io.BytesIO(self.valid_bytes)
        sim_up.name = "sim_cam.mp4"
        rec_sim = PE.save_uploaded_sim_video(sim_up, camera_id="CAM-SIM-01")
        self.assertEqual(rec_sim["camera_id"], "CAM-SIM-01")
        self.assertEqual(rec_sim["sha256_hash"], self.valid_sha)

    # 2, 8, 9, 12: Corrupt MP4 is rejected cleanly without entering downstream analysis or corrupting hashes
    def test_02_corrupt_mp4_rejected_and_excluded(self):
        corrupt_path = self.tmp / "corrupt.mp4"
        corrupt_bytes = b"not a real mp4 container"
        corrupt_path.write_bytes(corrupt_bytes)
        before_sha = hashlib.sha256(corrupt_bytes).hexdigest()

        ok, reason, _ = GK.validate_evidence_file(corrupt_path, expected_modality="CCTV")
        self.assertFalse(ok)
        self.assertIn("Corrupt or unreadable video container", reason)
        self.assertEqual(hashlib.sha256(corrupt_path.read_bytes()).hexdigest(), before_sha)

        up = io.BytesIO(corrupt_bytes)
        up.name = "corrupt_find.mp4"
        with self.assertRaises(ValueError) as ctx:
            FE.save_uploaded_find_video(up, environment="HOME")
        self.assertIn("Gatekeeper", str(ctx.exception))
        self.assertEqual(db_manager.get_find_footage(environment="HOME"), [])

        sim_up = io.BytesIO(corrupt_bytes)
        sim_up.name = "corrupt_sim.mp4"
        with self.assertRaises(ValueError) as sim_ctx:
            PE.save_uploaded_sim_video(sim_up)
        self.assertIn("Gatekeeper", str(sim_ctx.exception))

    # 3: Unsupported / undecodable codec container reported clearly
    def test_03_unsupported_codec_or_unreadable_stream_rejected(self):
        bad_codec = self.tmp / "unsupported_codec.mp4"
        bad_codec.write_bytes(b"\x00\x00\x00\x18ftypmp42\x00\x00\x00\x00mp42isom")
        ok, reason, details = GK.validate_evidence_file(bad_codec, expected_modality="CCTV")
        self.assertFalse(ok)
        self.assertIn("Corrupt or unreadable video container", reason)
        self.assertEqual(details.get("frames"), 0)

    # 4: Incomplete / empty (0-byte) or truncated upload rejected safely
    def test_04_empty_and_truncated_uploads_rejected(self):
        empty_file = self.tmp / "empty.mp4"
        empty_file.write_bytes(b"")
        ok_empty, reason_empty, _ = GK.validate_evidence_file(empty_file, expected_modality="CCTV")
        self.assertFalse(ok_empty)
        self.assertIn("empty (0 bytes)", reason_empty)

        truncated = self.tmp / "truncated.mp4"
        truncated.write_bytes(self.valid_bytes[: max(32, len(self.valid_bytes) // 4)])
        ok_trunc, reason_trunc, _ = GK.validate_evidence_file(truncated, expected_modality="CCTV")
        self.assertFalse(ok_trunc)
        self.assertIn("Corrupt or unreadable video container", reason_trunc)

    # 6, 7, 11, 12: Genuine camera-channel mismatch & hash mismatch rejected and distinguished
    def test_05_camera_channel_and_hash_mismatch_distinguished(self):
        up = io.BytesIO(self.valid_bytes)
        up.name = "cam06.mp4"
        rec = FE.save_uploaded_find_video(up, environment="HOME", camera_id="CAM-06")

        # Exact camera matches
        ok, _, _ = FE.validate_footage_integrity(rec["footage_id"], expected_camera_id="CAM-06")
        self.assertTrue(ok)

        # Genuine camera mismatch is rejected with explicit camera-channel message
        ok_cam, err_cam, _ = FE.validate_footage_integrity(rec["footage_id"], expected_camera_id="CAM-HOME-01")
        self.assertFalse(ok_cam)
        self.assertIn("Camera channel mismatch", err_cam)

        # Downstream search refuses mismatched camera before running YOLO
        with patch.object(FE, "load_model") as mock_yolo:
            with self.assertRaises(ValueError) as ctx:
                FE.search_object_in_video(
                    video_path=rec["file_path"],
                    source_video_id=rec["footage_id"],
                    camera_id="CAM-HOME-01",
                    search_query="person",
                    environment="HOME",
                )
            self.assertIn("Mandatory Source Integrity Failure", str(ctx.exception))
            mock_yolo.assert_not_called()

        # SHA-256 mismatch is caught and distinguished from media-decoding failure
        ok_sha, reason_sha, _ = GK.validate_evidence_file(
            self.valid_mp4_path, expected_modality="CCTV", expected_sha256="0" * 64
        )
        self.assertFalse(ok_sha)
        self.assertIn("SHA-256 integrity mismatch", reason_sha)
        self.assertEqual(hashlib.sha256(self.valid_mp4_path.read_bytes()).hexdigest(), self.valid_sha)
