"""Phase P2.2.2 regression tests: immutable async worker DB isolation.

Covers Tests A-F using isolated temporary SQLite databases and canary DBs.
Never touches the real project databases.
"""

from __future__ import annotations

import hashlib
import shutil
import sqlite3
import sys
import tempfile
import threading
import unittest
from pathlib import Path
from unittest.mock import patch

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from tests.helpers import TempDatabaseCase, _apply_isolated_paths, _restore_isolated_paths, restore_real_database  # noqa: E402
from services.forensics import examination as FX  # noqa: E402
from services.forensics.findings import COMPLETED, NO_ANOMALY, TestResult  # noqa: E402
from storage import db_manager, forensic_store as store  # noqa: E402


def _make_video(path: Path) -> Path:
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), 10.0, (64, 48))
    for _ in range(3):
        writer.write(np.zeros((48, 64, 3), dtype=np.uint8))
    writer.release()
    return path


def _fake_run_tests(path, exam_dir, progress=None, classify_audio=True, recorded_start=""):
    if progress:
        progress("Metadata", 0.5)
    t = TestResult("T02_metadata", COMPLETED, "Fake ok", {"duration_s": 0.3}, [])
    return {"tests": [t], "assessment": NO_ANOMALY, "reason": "Synthetic test ok", "frames": 3}


class P222AsyncWorkerDBIsolationTests(TempDatabaseCase):
    def setUp(self):
        super().setUp()
        FX.clear_worker_errors()
        self.tmp = Path(self._saved_env["tmp_root"]).resolve()
        self.vid = _make_video(self.tmp / "worker_test.mp4")

        # Create a separate isolated canary DB representing a "real" DB that must never be touched
        self.canary_dir = Path(tempfile.mkdtemp(prefix="crime_ai_canary_"))
        self.canary_db = self.canary_dir / "canary_master.db"
        orig_master = db_manager.MASTER_DB_PATH
        try:
            db_manager.MASTER_DB_PATH = self.canary_db
            db_manager.init_database()
        finally:
            db_manager.MASTER_DB_PATH = orig_master
        self.canary_sha_before = hashlib.sha256(self.canary_db.read_bytes()).hexdigest()

    def tearDown(self):
        try:
            super().tearDown()
        finally:
            shutil.rmtree(self.canary_dir, ignore_errors=True)

    # Test A: Delayed worker writes strictly to captured temp DB even after global MASTER_DB_PATH changes
    def test_a_delayed_worker_isolated_after_global_path_restored(self):
        started = threading.Event()
        release = threading.Event()
        temp_db = Path(db_manager.MASTER_DB_PATH).resolve()

        def delayed_run_tests(*args, **kwargs):
            started.set()
            release.wait(timeout=10)
            return _fake_run_tests(*args, **kwargs)

        with patch.object(FX, "run_tests", side_effect=delayed_run_tests):
            exam_id = FX.submit_file(self.vid, "FIND", "FF-DELAY-A", classify_audio=False)
            self.assertTrue(started.wait(timeout=5))

            # Simulate premature global path restoration to canary_db while worker is mid-flight
            orig_master = db_manager.MASTER_DB_PATH
            db_manager.MASTER_DB_PATH = self.canary_db
            try:
                release.set()
                FX.drain(timeout=10)
            finally:
                db_manager.MASTER_DB_PATH = orig_master

        # Canary DB must be byte-for-byte untouched
        self.assertEqual(hashlib.sha256(self.canary_db.read_bytes()).hexdigest(), self.canary_sha_before)
        # Captured temp DB has the COMPLETED record
        with db_manager.scoped_master_db(temp_db):
            ex = store.get_examination(exam_id)
            self.assertEqual(ex["status"], "COMPLETED")

    # Test B: Worker failure & audit logging use captured temp DB, never canary_db
    def test_b_worker_failure_logging_uses_captured_db_not_restored_global(self):
        started = threading.Event()
        release = threading.Event()
        temp_db = Path(db_manager.MASTER_DB_PATH).resolve()

        def failing_run_tests(*args, **kwargs):
            started.set()
            release.wait(timeout=10)
            raise RuntimeError("forced mid-exam failure")

        with patch.object(FX, "run_tests", side_effect=failing_run_tests):
            exam_id = FX.submit_file(self.vid, "FIND", "FF-FAIL-B", classify_audio=False)
            self.assertTrue(started.wait(timeout=5))

            orig_master = db_manager.MASTER_DB_PATH
            db_manager.MASTER_DB_PATH = self.canary_db
            try:
                release.set()
                FX.drain(timeout=10)
            finally:
                db_manager.MASTER_DB_PATH = orig_master

        self.assertEqual(hashlib.sha256(self.canary_db.read_bytes()).hexdigest(), self.canary_sha_before)
        with db_manager.scoped_master_db(temp_db):
            ex = store.get_examination(exam_id)
            self.assertEqual(ex["status"], "FAILED")
            logs = db_manager.get_audit_logs(limit=20)
            self.assertTrue(
                ((logs["action"] == "Forensic examination failed") & (logs["entity_id"] == exam_id)).any()
            )

    # Test C: TempDatabaseCase.tearDown waits for delayed worker before restoring paths
    def test_c_teardown_drains_before_restore(self):
        order = []
        started = threading.Event()
        release = threading.Event()

        def delayed_run_tests(*args, **kwargs):
            started.set()
            release.wait(timeout=10)
            order.append("worker_finished")
            return _fake_run_tests(*args, **kwargs)

        sub_tmp = Path(tempfile.mkdtemp(prefix="crime_ai_sub_c_"))
        saved = _apply_isolated_paths(sub_tmp, copy_real_dbs=False)
        db_manager.init_database()

        class _DummyCase(TempDatabaseCase):
            def runTest(self):
                pass

        case = _DummyCase()
        case._saved_env = saved

        with patch.object(FX, "run_tests", side_effect=delayed_run_tests), \
             patch("tests.helpers._restore_isolated_paths", side_effect=lambda s: (order.append("restored"), _restore_isolated_paths(s))):
            FX.submit_file(self.vid, "FIND", "FF-DRAIN-C", classify_audio=False)
            self.assertTrue(started.wait(timeout=5))

            # Release worker shortly after tearDown starts
            threading.Timer(0.2, release.set).start()
            case.tearDown()

        self.assertEqual(order, ["worker_finished", "restored"])

    # Test D: Drain timeout refuses to restore real paths and surfaces error
    def test_d_drain_timeout_refuses_to_restore_paths(self):
        class _DummyCase(TempDatabaseCase):
            def runTest(self):
                pass

        case = _DummyCase()
        case._saved_env = {"tmp_root": self.tmp}

        with patch.object(FX, "drain", side_effect=TimeoutError("simulated drain timeout")), \
             patch("tests.helpers._restore_isolated_paths") as mock_restore:
            with self.assertRaises(RuntimeError) as ctx:
                case.tearDown()
            self.assertIn("drain failed", str(ctx.exception))
            mock_restore.assert_not_called()

        with patch.object(FX, "drain", side_effect=TimeoutError("simulated drain timeout")), \
             patch("tests.helpers._restore_isolated_paths") as mock_restore:
            with self.assertRaises(RuntimeError) as ctx2:
                restore_real_database()
            self.assertIn("drain failed", str(ctx2.exception))
            mock_restore.assert_not_called()

    # Test E: Sequential jobs against different isolated DBs never leak context
    def test_e_multiple_workers_keep_distinct_contexts(self):
        db_1 = self.canary_dir / "worker_1.db"
        db_2 = self.canary_dir / "worker_2.db"
        orig_master = db_manager.MASTER_DB_PATH
        try:
            for dbp in (db_1, db_2):
                db_manager.MASTER_DB_PATH = dbp
                db_manager.init_database()

            with patch.object(FX, "run_tests", side_effect=_fake_run_tests):
                db_manager.MASTER_DB_PATH = db_1
                eid_1 = FX.submit_file(self.vid, "FIND", "FF-1", classify_audio=False)
                db_manager.MASTER_DB_PATH = db_2
                eid_2 = FX.submit_file(self.vid, "FIND", "FF-2", classify_audio=False)
                FX.drain(timeout=10)
        finally:
            db_manager.MASTER_DB_PATH = orig_master

        with db_manager.scoped_master_db(db_1):
            self.assertEqual(store.get_examination(eid_1)["status"], "COMPLETED")
            self.assertIsNone(store.get_examination(eid_2))
        with db_manager.scoped_master_db(db_2):
            self.assertEqual(store.get_examination(eid_2)["status"], "COMPLETED")
            self.assertIsNone(store.get_examination(eid_1))

    # Test F: Missing captured temp DB fails safely and never falls back to canary_db
    def test_f_missing_captured_db_fails_without_fallback(self):
        disposable_db = self.canary_dir / "disposable.db"
        orig_master = db_manager.MASTER_DB_PATH
        try:
            db_manager.MASTER_DB_PATH = disposable_db
            db_manager.init_database()
            started = threading.Event()
            release = threading.Event()

            def delayed_run_tests(*args, **kwargs):
                started.set()
                release.wait(timeout=10)
                return _fake_run_tests(*args, **kwargs)

            with patch.object(FX, "run_tests", side_effect=delayed_run_tests):
                eid = FX.submit_file(self.vid, "FIND", "FF-MISSING", classify_audio=False)
                self.assertTrue(started.wait(timeout=5))

                # Delete captured DB and point global MASTER_DB_PATH at canary_db
                disposable_db.unlink()
                db_manager.MASTER_DB_PATH = self.canary_db
                release.set()
                FX.drain(timeout=10)
        finally:
            db_manager.MASTER_DB_PATH = orig_master

        self.assertEqual(hashlib.sha256(self.canary_db.read_bytes()).hexdigest(), self.canary_sha_before)
        errs = FX.get_worker_errors()
        self.assertTrue(any(e[0] == eid and "unavailable" in e[1].lower() for e in errs), errs)
