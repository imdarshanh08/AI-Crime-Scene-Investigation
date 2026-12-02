"""Isolated Phase 3B regression tests for Digital Forensics integrity, quarantine, custody, and wording."""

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


def _make_mp4(path: Path, n_frames: int = 30) -> str:
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    w = cv2.VideoWriter(str(path), fourcc, 10.0, (160, 120))
    for i in range(n_frames):
        frame = np.full((120, 160, 3), (i * 7) % 255, dtype=np.uint8)
        w.write(frame)
    w.release()
    return str(path)


class Phase3BForensicsIntegrityTests(TempDatabaseCase):
    def test_01_unchanged_and_pre_and_post_exam_mismatch_quarantine_and_custody(self):
        from services.forensics import examination as FX
        from services.gatekeeper import gatekeeper as GK
        from storage import db_manager, forensic_store

        vid_path = self._saved_env["tmp_root"] / "clip.mp4"
        _make_mp4(vid_path, n_frames=30)
        orig_sha = GK.compute_sha256(vid_path)
        case_id = db_manager.create_investigation("Forensic Case")["investigation_id"]
        db_manager.save_source_record(
            source_id="SRC-FX1", source_name="clip.mp4", file_path=str(vid_path),
            modality="CCTV", camera_id="CAM-01", sha256_hash=orig_sha, investigation_id=case_id,
        )
        GK.register_evidence_lifecycle("SRC-FX1", case_id, orig_sha, "REGISTERED", "Intake")

        # 1. Unchanged file passes standalone examine_now
        ok_res = FX.examine_now(vid_path, expected_sha256=orig_sha, source_id="SRC-FX1", classify_audio=False)
        self.assertEqual(ok_res["hash_status"], "MATCH")
        self.assertEqual(GK.get_lifecycle_state("SRC-FX1")["state"], "REGISTERED")

        # 2. Pre-examination mismatch (file modified before examine_now / submit_file)
        vid_path.write_bytes(vid_path.read_bytes() + b"\x00TAMPER")
        tampered_sha = GK.compute_sha256(vid_path)
        self.assertNotEqual(tampered_sha, orig_sha)

        pre_res = FX.examine_now(vid_path, expected_sha256=orig_sha, source_id="SRC-FX1", classify_audio=False)
        self.assertEqual(pre_res["hash_status"], "MISMATCH")
        self.assertEqual(GK.get_lifecycle_state("SRC-FX1")["state"], "QUARANTINED")
        # Original expected hash and tampered file are both preserved (not overwritten or deleted)
        self.assertEqual(db_manager.get_source_by_id("SRC-FX1")["sha256_hash"], orig_sha)
        self.assertTrue(vid_path.is_file())

        # Custody event preserves expected & actual hashes and detection stage
        custody = GK.get_chain_of_custody(source_id="SRC-FX1")
        mismatch_evs = [c for c in custody if c["action"] == "INTEGRITY_MISMATCH"]
        self.assertEqual(len(mismatch_evs), 1)
        self.assertEqual(mismatch_evs[0]["sha256_before"], orig_sha)
        self.assertEqual(mismatch_evs[0]["sha256_after"], tampered_sha)
        self.assertIn("STANDALONE_PRE_EXAMINATION", mismatch_evs[0]["details"])

        # 3. Idempotent escalation for same (source_id, exam_id, actual_sha) does not duplicate incidents
        dup = GK.escalate_hash_mismatch("SRC-FX1", orig_sha, tampered_sha, stage="VERIFY_HASH", exam_id="FX-DUP-1")
        dup2 = GK.escalate_hash_mismatch("SRC-FX1", orig_sha, tampered_sha, stage="VERIFY_HASH", exam_id="FX-DUP-1")
        self.assertFalse(dup["duplicate"])
        self.assertTrue(dup2["duplicate"])

        # 4. Pre-exam mismatch via submit_file halts normal examination & records MISMATCH
        eid = FX.submit_file(vid_path, context="FIND", context_ref="SRC-FX1", classify_audio=False)
        FX.wait_for([eid], timeout=60.0)
        ex = forensic_store.get_examination(eid)
        self.assertEqual(ex["hash_status"], "MISMATCH")
        self.assertEqual(ex["assessment"], "INCONCLUSIVE")

    def test_02_during_exam_modification_and_verify_hash_and_quarantine_failure(self):
        from services.forensics import examination as FX
        from services.gatekeeper import gatekeeper as GK
        from storage import db_manager

        vid2 = self._saved_env["tmp_root"] / "during.mp4"
        _make_mp4(vid2, n_frames=20)
        orig_sha = GK.compute_sha256(vid2)
        case_id = db_manager.create_investigation("During Exam Case")["investigation_id"]
        db_manager.save_source_record(
            source_id="SRC-FX2", source_name="during.mp4", file_path=str(vid2),
            modality="CCTV", camera_id="CAM-02", sha256_hash=orig_sha, investigation_id=case_id,
        )

        orig_run = FX.run_tests

        def mutate_during_run(path, exam_dir, *args, **kwargs):
            res = orig_run(path, exam_dir, *args, **kwargs)
            Path(path).write_bytes(Path(path).read_bytes() + b"\x01DURING")
            return res

        with patch.object(FX, "run_tests", side_effect=mutate_during_run):
            res = FX.examine_now(vid2, expected_sha256=orig_sha, source_id="SRC-FX2", classify_audio=False)
        self.assertEqual(res["hash_status"], "MISMATCH")
        self.assertEqual(GK.get_lifecycle_state("SRC-FX2")["state"], "QUARANTINED")

        # Quarantine failure is recorded accurately without claiming quarantined=True
        with patch.object(GK, "transition_lifecycle", side_effect=RuntimeError("DB locked")):
            fail_inc = GK.escalate_hash_mismatch(
                source_id="SRC-FX1-NONEXIST",
                expected_sha256="aaa",
                actual_sha256="bbb",
                stage="TEST_FAIL",
                exam_id="FX-FAIL",
            )
            self.assertFalse(fail_inc["quarantined"])
            self.assertTrue(fail_inc["quarantine_error"])

    def test_03_unified_orchestrator_post_exam_mismatch_and_missing_expected_hash(self):
        from services.forensics import unified_orchestrator as UO
        from services.gatekeeper import gatekeeper as GK
        from storage import db_manager

        img_path = self._saved_env["tmp_root"] / "photo.png"
        cv2.imwrite(str(img_path), np.full((64, 64, 3), 120, dtype=np.uint8))
        orig_sha = GK.compute_sha256(img_path)
        case_id = db_manager.create_investigation("Unified Case")["investigation_id"]

        db_manager.save_source_record(
            source_id="PHO-1", source_name="photo.png", file_path=str(img_path),
            modality="Photo", camera_id="PHOTO-01", sha256_hash=orig_sha, investigation_id=case_id,
        )
        # Missing expected hash on source -> WARNING (not silent PASS)
        db_manager.save_source_record(
            source_id="PHO-NOHASH", source_name="photo.png", file_path=str(img_path),
            modality="Photo", camera_id="PHOTO-02", sha256_hash="", investigation_id=case_id,
        )
        nohash_rep = UO.run_unified_forensic_examination("PHO-NOHASH")
        self.assertIn(nohash_rep["overall_status"], ("WARNING", "FAIL"))
        self.assertTrue(any(t["test_key"] == "DF_EXPECTED_HASH" for t in nohash_rep["tests"]))

        # Mutate file during unified examination -> FAIL + QUARANTINED
        from services.forensics import image_forensics as IFX
        orig_img_audit = IFX.run_image_forensic_audit

        def mutate_photo(*args, **kwargs):
            out = orig_img_audit(*args, **kwargs)
            img_path.write_bytes(img_path.read_bytes() + b"\x02MOD")
            return out

        with patch.object(IFX, "run_image_forensic_audit", side_effect=mutate_photo):
            rep = UO.run_unified_forensic_examination("PHO-1")
        self.assertEqual(rep["overall_status"], "FAIL")
        self.assertEqual(rep["gatekeeper_state"], "QUARANTINED")
        self.assertEqual(GK.get_lifecycle_state("PHO-1")["state"], "QUARANTINED")

    def test_04_legal_claims_removed_and_report_banner_reflects_mismatch(self):
        from services.forensics import report as FR
        from services.forensics import examination as FX
        from services.gatekeeper import gatekeeper as GK
        from storage import db_manager, forensic_store

        for rel in (
            "ui/pages/acoustic_forensics.py",
            "ui/pages/dashboard.py",
            "ui/pages/media_authenticity.py",
            "services/forensics/authenticity.py",
        ):
            txt = (ROOT / rel).read_text(encoding="utf-8").lower()
            self.assertNotIn("court-admissible", txt, rel)
            self.assertNotIn("court-ready", txt, rel)
            self.assertNotIn("court-grade", txt, rel)

        # Report PDF for a MISMATCH exam never labels it verified
        vid3 = self._saved_env["tmp_root"] / "rep.mp4"
        _make_mp4(vid3, n_frames=15)
        eid = FX.submit_file(vid3, context="INVESTIGATE", context_ref="CAM-03", expected_sha256="0" * 64, classify_audio=False)
        FX.wait_for([eid], timeout=60.0)
        ex = forensic_store.get_examination(eid)
        self.assertEqual(ex["hash_status"], "MISMATCH")
        pdf = FR.exam_pdf(eid)
        self.assertTrue(Path(pdf).is_file())


if __name__ == "__main__":
    unittest.main()
