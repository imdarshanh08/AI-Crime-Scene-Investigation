"""Phase P1.3 tests: cross-camera link review ownership & transaction atomicity.

Covers Requirements A-K using isolated TempDatabaseCase SQLite databases.
"""

from __future__ import annotations

import sys
from pathlib import Path
from unittest.mock import patch

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from tests.helpers import TempDatabaseCase, obs  # noqa: E402
from services.correlation import cross_camera_linking as CCL  # noqa: E402
from services.events import event_reconstruction as ER  # noqa: E402
from storage import db_manager  # noqa: E402


class P13CrossCameraReviewAtomicityTests(TempDatabaseCase):
    def setUp(self):
        super().setUp()
        tmp = Path(self._saved_env["tmp_root"]).resolve()
        self.assertIn(tmp, Path(CCL.DATABASE).resolve().parents)
        self.assertIn(tmp, Path(ER.DATABASE_PATH).resolve().parents)

        self.case_a = db_manager.create_investigation("Case Alpha")["investigation_id"]
        self.case_b = db_manager.create_investigation("Case Beta")["investigation_id"]

        for sid, name, cam, case_id in (
            ("SRC-A1", "alpha_cam1.mp4", "CAM-A1", self.case_a),
            ("SRC-A2", "alpha_cam2.mp4", "CAM-A2", self.case_a),
            ("SRC-B1", "beta_cam1.mp4", "CAM-B1", self.case_b),
        ):
            db_manager.save_source_record(
                source_id=sid,
                source_name=name,
                file_path=str(tmp / name),
                modality="CCTV",
                camera_id=cam,
                sha256_hash=f"hash-{sid}",
                investigation_id=case_id,
            )
            db_manager.update_source_metadata(
                sid, recorded_start="2026-11-28 10:00:00", investigation_id=case_id
            )

        rows_a = [
            obs("OBS-A1", "SRC-A1", "CAM-A1", 1.0, obj="person", track="T1"),
            obs("OBS-A2", "SRC-A1", "CAM-A1", 2.0, obj="person", track="T1"),
            obs("OBS-A3", "SRC-A2", "CAM-A2", 5.0, obj="person", track="T2"),
            obs("OBS-A4", "SRC-A2", "CAM-A2", 6.0, obj="person", track="T2"),
        ]
        rows_b = [
            obs("OBS-B1", "SRC-B1", "CAM-B1", 1.0, obj="person", track="T3"),
            obs("OBS-B2", "SRC-B1", "CAM-B1", 2.0, obj="person", track="T3"),
        ]
        for r in rows_a + rows_b:
            db_manager.save_observation(r)

        ev_a = ER.reconstruct_events(
            pd.DataFrame(rows_a), authorized_source_ids=["SRC-A1", "SRC-A2"], investigation_id=self.case_a
        )
        ev_b = ER.reconstruct_events(
            pd.DataFrame(rows_b), authorized_source_ids=["SRC-B1"], investigation_id=self.case_b
        )
        self.evt_a1, self.evt_a2 = ev_a["event_id"].tolist()
        self.evt_b1 = ev_b.iloc[0]["event_id"]

        CCL.initialise_database()
        self.assertEqual(CCL.generate_cross_camera_links(max_gap_seconds=60, investigation_id=self.case_a), 1)
        self.link_a = CCL.get_links(investigation_id=self.case_a).iloc[0]["link_id"]

        # Seed cross-case, missing-endpoint, and unowned-endpoint links
        with CCL.get_connection() as conn:
            for lid, ea, eb in (
                ("LINK-CROSS", self.evt_a1, self.evt_b1),
                ("LINK-MISSING-END", self.evt_a1, "EVT-NONEXISTENT"),
                ("LINK-BLANK-END", self.evt_a1, ""),
            ):
                conn.execute("""
                    INSERT INTO cross_camera_links (
                        link_id, event_a, event_b, source_a, source_b, category,
                        event_a_time, event_b_time, time_gap_seconds, explanation,
                        review_status, reviewer_notes, created_at, updated_at
                    ) VALUES (
                        ?, ?, ?, 'src_a', 'src_b', 'person',
                        '2026-11-28 10:00:01', '2026-11-28 10:00:05', 4.0, 'Seed link',
                        'Pending', '', '2026-11-28 10:00:10', '2026-11-28 10:00:10'
                    )
                """, (lid, ea, eb))

        # Seed an event pointing to an unregistered/unowned source
        with ER.get_connection() as conn:
            conn.execute("""
                INSERT INTO reconstructed_events (
                    event_id, event_title, event_type, source, source_id, modality,
                    object_category, start_seconds, end_seconds, observation_count,
                    average_confidence, event_explanation, review_status, reviewer_notes,
                    created_at, reviewed_at, active
                ) VALUES (
                    'EVT-UNOWNED', 'Unowned', 'TRACK_CONTINUITY', 'ghost.mp4', 'SRC-UNOWNED', 'CCTV',
                    'person', 1.0, 2.0, 2, 0.9, 'Unowned event', 'Pending', '', 'now', '', 1
                )
            """)
        with CCL.get_connection() as conn:
            conn.execute("""
                INSERT INTO cross_camera_links (
                    link_id, event_a, event_b, source_a, source_b, category,
                    event_a_time, event_b_time, time_gap_seconds, explanation,
                    review_status, reviewer_notes, created_at, updated_at
                ) VALUES (
                    'LINK-UNOWNED', ?, 'EVT-UNOWNED', 'alpha_cam1.mp4', 'ghost.mp4', 'person',
                    '2026-11-28 10:00:01', '2026-11-28 10:00:02', 1.0, 'Unowned link',
                    'Pending', '', '2026-11-28 10:00:10', '2026-11-28 10:00:10'
                )
            """, (self.evt_a1,))

    def _link_row(self, link_id):
        with CCL.get_connection() as conn:
            return conn.execute("SELECT * FROM cross_camera_links WHERE link_id = ?", (link_id,)).fetchone()

    # A, I, J: Valid same-investigation link review, history, and scoped get_links
    def test_a_i_j_valid_review_history_and_scoped_get_links(self):
        CCL.review_link(self.link_a, "Approved", "Same person confirmed", investigation_id=self.case_a)

        row = self._link_row(self.link_a)
        self.assertEqual(row["review_status"], "Approved")
        self.assertEqual(row["reviewer_notes"], "Same person confirmed")

        hist = CCL.get_link_history(self.link_a)
        self.assertEqual(len(hist), 1)
        self.assertEqual(hist.iloc[0]["previous_status"], "Pending")
        self.assertEqual(hist.iloc[0]["new_status"], "Approved")
        self.assertEqual(hist.iloc[0]["reviewer_notes"], "Same person confirmed")

        scoped = CCL.get_links(investigation_id=self.case_a)
        self.assertEqual(scoped["link_id"].tolist(), [self.link_a])

    # B, C, D, E, F, G: All invalid reviews rejected; status and history unchanged
    def test_b_c_d_e_f_g_invalid_reviews_rejected_with_no_state_or_history_change(self):
        cases = (
            ("LINK-CROSS", "Approved", None),
            ("LINK-CROSS", "Rejected", self.case_a),
            ("LINK-MISSING-END", "Approved", None),
            ("LINK-BLANK-END", "Approved", None),
            ("LINK-UNOWNED", "Approved", None),
            ("LINK-NONEXISTENT", "Approved", self.case_a),
            (self.link_a, "Approved", self.case_b),
        )
        for lid, status, inv in cases:
            with self.subTest(lid=lid, status=status, inv=inv):
                before = self._link_row(lid) if lid != "LINK-NONEXISTENT" else None
                before_hist = CCL.get_link_history(lid)
                with self.assertRaises(ValueError):
                    CCL.review_link(lid, status, "Should fail", investigation_id=inv)
                if before is not None:
                    after = self._link_row(lid)
                    self.assertEqual(after["review_status"], before["review_status"])
                    self.assertEqual(after["reviewer_notes"], before["reviewer_notes"])
                    self.assertEqual(after["updated_at"], before["updated_at"])
                after_hist = CCL.get_link_history(lid)
                self.assertEqual(len(after_hist), len(before_hist))

    # H: _link_sources resolves only the requested link's 2 endpoints without global read
    def test_h_link_sources_targeted_no_global_event_read(self):
        with patch.object(CCL, "get_reconstructed_events", side_effect=AssertionError("global read forbidden")):
            ends = CCL._link_sources(self.link_a)
            self.assertEqual(set(ends), {"SRC-A1", "SRC-A2"})

            # Unrelated Case B event cannot be accessed via Case A link lookup
            self.assertNotIn("SRC-B1", ends)

    # K: Failed review transaction rolls back UPDATE if history INSERT fails
    def test_k_failed_transaction_rolls_back_all_review_changes(self):
        before = self._link_row(self.link_a)
        self.assertEqual(before["review_status"], "Pending")

        real_connect = CCL.sqlite_connect

        class _FailingHistoryConn:
            def __init__(self, inner):
                self._inner = inner

            def execute(self, sql, params=()):
                if "INSERT INTO cross_camera_review_history" in sql:
                    raise RuntimeError("simulated history insert failure")
                return self._inner.execute(sql, params)

            def __getattr__(self, name):
                return getattr(self._inner, name)

        from contextlib import contextmanager

        @contextmanager
        def _wrapped_connect(db_path, timeout=30.0):
            with real_connect(db_path, timeout=timeout) as inner:
                yield _FailingHistoryConn(inner)

        with patch.object(CCL, "sqlite_connect", _wrapped_connect):
            with self.assertRaises(RuntimeError):
                CCL.review_link(self.link_a, "Approved", "Rollback test", investigation_id=self.case_a)

        after = self._link_row(self.link_a)
        self.assertEqual(after["review_status"], "Pending")
        self.assertEqual(after["reviewer_notes"], "")
        self.assertTrue(CCL.get_link_history(self.link_a).empty)
