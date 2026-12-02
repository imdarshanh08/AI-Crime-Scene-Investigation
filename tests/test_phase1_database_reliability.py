"""Phase 1 Isolated Tests: DB Reliability, Deduplication, Review Preservation, Backup & Integrity."""

from __future__ import annotations

import ast
import sqlite3
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from tests.helpers import TempDatabaseCase, obs  # noqa: E402
from storage import backup_and_integrity, db_manager  # noqa: E402


class Phase1DatabaseReliabilityTests(TempDatabaseCase):
    def test_01_ast_no_duplicate_functions_in_db_manager(self):
        src = (ROOT / "storage" / "db_manager.py").read_text(encoding="utf-8")
        tree = ast.parse(src)
        defs = [n.name for n in tree.body if isinstance(n, ast.FunctionDef)]
        dups = sorted({n for n in defs if defs.count(n) > 1})
        self.assertEqual(dups, [])

    def test_02_consolidated_eight_functions_work_and_return_expected_shapes(self):
        db_manager.save_protect_camera("CAM-P1", "Gate", "rtsp://example", "Entrance")
        db_manager.create_protect_alert("ALT-1", "EVT-1", "CAM-P1", "RULE-1", "HIGH", "Test", "Desc", "2026-11-27 10:00:00", 1.0)
        revs = db_manager.get_protect_review_history("ALT-1")
        self.assertIsInstance(revs, list)

        db_manager.save_source_record("SRC-1", "a.jpg", "/tmp/a.jpg", "Photo", camera_id="PHOTO-01", sha256_hash="ab" * 32)
        db_manager.save_image_forensic_report({
            "report_id": "IMG-R1",
            "investigation_id": "INV-1",
            "source_id": "SRC-1",
            "file_name": "a.jpg",
            "file_format": "JPEG",
            "width": 100,
            "height": 100,
            "sha256_hash": "ab" * 32,
            "hash_status": "MATCH",
            "summary": "ok",
        })
        img_reps = db_manager.get_image_forensic_reports(source_id="SRC-1")
        self.assertEqual(len(img_reps), 1)
        self.assertEqual(img_reps[0]["report_id"], "IMG-R1")

        case_id = db_manager.create_investigation("Hybrid Shape Case")["investigation_id"]
        db_manager.save_hybrid_reconstruction(
            {"recon_id": "REC-1", "investigation_id": case_id, "title": "T1", "mode": "CCTV", "scene_type": "Room"},
            [{"event_id": "EV-1", "timestamp_sec": 1.0, "entity_id": "E1", "action": "Walk", "epistemic_status": "ESTIMATED"}],
        )
        self.assertEqual(len(db_manager.get_hybrid_reconstructions()), 1)
        self.assertEqual(len(db_manager.get_hybrid_events("REC-1")), 1)
        db_manager.review_hybrid_event("EV-1", "REC-1", "APPROVE", "Looks plausible", reviewer="Investigator A")
        self.assertEqual(len(db_manager.get_hybrid_event_reviews("REC-1")), 1)

    def test_03_review_history_preserved_on_delete_and_reprocess(self):
        db_manager.save_source_record("src_rev_1", "cam1.mp4", "/tmp/cam1.mp4", "CCTV", camera_id="CAM-01", sha256_hash="cd" * 32)
        db_manager.save_observations_batch([
            obs("o_app", "src_rev_1", "CAM-01", 1.0),
            obs("o_rej", "src_rev_1", "CAM-01", 2.0),
            obs("o_flg", "src_rev_1", "CAM-01", 3.0),
        ])
        db_manager.update_observation_review("o_app", "Approved", "Clear frame", reviewer_name="Analyst X")
        db_manager.update_observation_review("o_rej", "Rejected", "False positive", reviewer_name="Analyst X")
        db_manager.update_observation_review("o_flg", "Flagged", "Check angle", reviewer_name="Analyst X")

        # Reprocessing with new track ID preserves review_status
        reproc = obs("o_app_new", "src_rev_1", "CAM-01", 1.0, track="CAM-01-T99-person")
        db_manager.save_observations_batch([reproc])
        df = db_manager.get_all_observations_df()
        app_row = df[df["Observation ID"] == "o_app"].iloc[0]
        self.assertEqual(app_row["Review Status"], "Approved")

        # Deleting source preserves review history in preserved_review_history
        db_manager.delete_source_record("src_rev_1")
        self.assertTrue(db_manager.get_all_observations_df().empty)
        prh = db_manager.get_preserved_review_history(source_id="src_rev_1")
        statuses = {r["new_status"] for r in prh}
        self.assertTrue({"Approved", "Rejected", "Flagged"}.issubset(statuses))
        self.assertTrue(all(r["reviewer_identity_mode"] == "SELF_DECLARED_UNAUTHENTICATED" for r in prh))

    def test_04_wal_aware_backup_restore_and_failure_cases(self):
        # Write in WAL mode and leave an active reader/uncheckpointed state
        db_manager.save_source_record("src_wal_1", "wal.mp4", "/tmp/wal.mp4", "CCTV", camera_id="CAM-01", sha256_hash="ef" * 32)
        tmp_root = self._saved_env["tmp_root"]
        bkp_dir = tmp_root / "bkp"
        rest_dir = tmp_root / "rest"

        manifest = backup_and_integrity.create_verified_backup(bkp_dir)
        self.assertEqual(manifest["databases"]["master"]["integrity_check"], "ok")
        self.assertEqual(manifest["databases"]["master"]["foreign_key_check_errors"], 0)
        self.assertEqual(manifest["databases"]["master"]["schema_version"], 19)

        rest = backup_and_integrity.verify_isolated_restoration(Path(manifest["manifest_path"]), rest_dir)
        self.assertTrue(rest["all_passed"])
        self.assertTrue(rest["databases"]["master"]["counts_match"])

        # Corrupt backup file -> restoration fails, original manifest/other files preserved
        bkp_file = Path(manifest["databases"]["master"]["backup_path"])
        bkp_file.write_bytes(b"corrupted-bytes")
        rest_fail = backup_and_integrity.verify_isolated_restoration(Path(manifest["manifest_path"]), tmp_root / "rest2")
        self.assertFalse(rest_fail["all_passed"])

    def test_05_integrity_validation_and_corrupt_db_detection(self):
        db_manager.save_source_record("src_int_1", "int.mp4", "/tmp/int.mp4", "CCTV", camera_id="CAM-01", sha256_hash="12" * 32)
        val = backup_and_integrity.validate_database_integrity(expected_min_schema=19)
        self.assertTrue(val["passed"])
        self.assertEqual(val["sqlite_integrity"], "ok")
        self.assertEqual(val["foreign_key_violations"], 0)
        self.assertEqual(val["missing_required_tables"], [])

        # Corrupt temp DB triggers integrity failure
        with tempfile.NamedTemporaryFile(suffix=".db", delete=False) as tf:
            bad_db = Path(tf.name)
            tf.write(b"not a sqlite database")
        try:
            with self.assertRaises(sqlite3.DatabaseError):
                backup_and_integrity.validate_database_integrity(bad_db)
        finally:
            bad_db.unlink(missing_ok=True)


if __name__ == "__main__":
    unittest.main()
