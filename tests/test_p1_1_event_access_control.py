"""Phase P1.1 tests: event detail, review history, and global-access boundaries.

Covers Requirements A-G using isolated TempDatabaseCase SQLite databases.
"""

from __future__ import annotations

import sys
from pathlib import Path
from unittest.mock import MagicMock, patch

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from tests.helpers import TempDatabaseCase, obs  # noqa: E402
from services.correlation import cross_camera_linking  # noqa: E402
from services.events import event_reconstruction as ER  # noqa: E402
from storage import db_manager  # noqa: E402
from ui.views import event_review_view  # noqa: E402


class P11EventAccessControlTests(TempDatabaseCase):
    def setUp(self):
        super().setUp()
        tmp = Path(self._saved_env["tmp_root"]).resolve()
        self.assertIn(tmp, Path(ER.DATABASE_PATH).resolve().parents)

        self.case_a = db_manager.create_investigation("Case Alpha")["investigation_id"]
        self.case_b = db_manager.create_investigation("Case Beta")["investigation_id"]
        self.case_empty = db_manager.create_investigation("Case Empty")["investigation_id"]

        for sid, name, cam, case_id in (
            ("SRC-A1", "alpha_cam1.mp4", "CAM-A1", self.case_a),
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

        self.obs_a = [
            obs("OBS-A1", "SRC-A1", "CAM-A1", 1.0, obj="person", track="T1"),
            obs("OBS-A2", "SRC-A1", "CAM-A1", 2.0, obj="person", track="T1"),
            obs("OBS-A3", "SRC-A1", "CAM-A1", 3.0, obj="person", track="T1"),
        ]
        self.obs_b = [
            obs("OBS-B1", "SRC-B1", "CAM-B1", 5.0, obj="car", track="T9"),
            obs("OBS-B2", "SRC-B1", "CAM-B1", 6.0, obj="car", track="T9"),
        ]

        ev_a = ER.reconstruct_events(
            pd.DataFrame(self.obs_a),
            authorized_source_ids=["SRC-A1"],
            investigation_id=self.case_a,
        )
        ev_b = ER.reconstruct_events(
            pd.DataFrame(self.obs_b),
            authorized_source_ids=["SRC-B1"],
            investigation_id=self.case_b,
        )
        self.evt_a = ev_a.iloc[0]["event_id"]
        self.evt_b = ev_b.iloc[0]["event_id"]

        # Create multi-step review history on both events
        ER.review_event(self.evt_a, "Flagged", "Initial flag A", authorized_source_ids=["SRC-A1"], investigation_id=self.case_a)
        ER.review_event(self.evt_a, "Approved", "Confirmed A", authorized_source_ids=["SRC-A1"], investigation_id=self.case_a)
        ER.review_event(self.evt_b, "Rejected", "Sensitive B note", authorized_source_ids=["SRC-B1"], investigation_id=self.case_b)

    # A: Case A cannot retrieve Case B observations
    def test_a_cross_case_event_observations_blocked(self):
        res_by_case = ER.get_event_observations(self.evt_b, investigation_id=self.case_a)
        self.assertTrue(res_by_case.empty)

        res_by_src = ER.get_event_observations(self.evt_b, authorized_source_ids=["SRC-A1"], investigation_id=self.case_a)
        self.assertTrue(res_by_src.empty)

        # Missing event returns empty
        self.assertTrue(ER.get_event_observations("EVT-NONEXISTENT", investigation_id=self.case_a).empty)

    # B, C: Case A cannot retrieve Case B review history; unauthorized access returns no sensitive data
    def test_b_c_cross_case_review_history_blocked_and_no_sensitive_data(self):
        hist_by_case = ER.get_event_review_history(self.evt_b, investigation_id=self.case_a)
        self.assertTrue(hist_by_case.empty)

        hist_by_src = ER.get_event_review_history(self.evt_b, authorized_source_ids=["SRC-A1"], investigation_id=self.case_a)
        self.assertTrue(hist_by_src.empty)

        # Missing scope fails closed
        with self.assertRaises(ValueError):
            ER.get_event_observations(self.evt_b)
        with self.assertRaises(ValueError):
            ER.get_event_review_history(self.evt_b)

    # D: Empty and invalid scopes cannot expose global data
    def test_d_empty_and_invalid_scopes_return_nothing(self):
        self.assertTrue(ER.get_event_observations(self.evt_b, authorized_source_ids=[]).empty)
        self.assertTrue(ER.get_event_review_history(self.evt_b, authorized_source_ids=[]).empty)
        self.assertTrue(ER.get_event_observations(self.evt_b, investigation_id=self.case_empty).empty)
        self.assertTrue(ER.get_event_review_history(self.evt_b, investigation_id=self.case_empty).empty)

        for bad in ([""], ["   "], [None], "SRC-A1"):
            with self.subTest(bad=bad):
                with self.assertRaises(ValueError):
                    ER.get_event_observations(self.evt_a, authorized_source_ids=bad)
                with self.assertRaises(ValueError):
                    ER.get_event_review_history(self.evt_a, authorized_source_ids=bad)

    # E, F: Valid Case A access remains functional; observation & review-history ordering preserved
    def test_e_f_valid_access_and_ordering_preserved(self):
        obs_df = ER.get_event_observations(self.evt_a, authorized_source_ids=["SRC-A1"], investigation_id=self.case_a)
        self.assertEqual(obs_df["observation_id"].tolist(), ["OBS-A1", "OBS-A2", "OBS-A3"])

        hist_df = ER.get_event_review_history(self.evt_a, authorized_source_ids=["SRC-A1"], investigation_id=self.case_a)
        self.assertEqual(len(hist_df), 2)
        # Most recent review first (history_id DESC when same-second)
        self.assertEqual(hist_df["new_status"].tolist(), ["Approved", "Flagged"])
        self.assertEqual(hist_df["reviewer_notes"].tolist(), ["Confirmed A", "Initial flag A"])

        # UI caller passes scope to both get_event_observations and get_event_review_history
        fake_st = MagicMock()
        fake_st.columns.side_effect = lambda spec: [fake_st for _ in (range(spec) if isinstance(spec, int) else spec)]
        fake_st.slider.side_effect = [30, 2]
        fake_st.selectbox.side_effect = lambda label, options, **kw: options[0] if "candidate event" in label.lower() else "Approved"
        fake_st.text_area.return_value = "UI note"
        fake_st.button.return_value = False

        with patch.object(event_review_view, "st", fake_st), \
             patch.object(event_review_view, "active_investigation_id", return_value=self.case_a), \
             patch.object(event_review_view, "get_event_observations", wraps=ER.get_event_observations) as mock_obs, \
             patch.object(event_review_view, "get_event_review_history", wraps=ER.get_event_review_history) as mock_hist:
            event_review_view.render_event_reconstruction(pd.DataFrame(self.obs_a), investigation_id=self.case_a)
            mock_obs.assert_called_once()
            self.assertEqual(mock_obs.call_args.kwargs.get("authorized_source_ids"), ["SRC-A1"])
            self.assertEqual(mock_obs.call_args.kwargs.get("investigation_id"), self.case_a)
            mock_hist.assert_called_once()
            self.assertEqual(mock_hist.call_args.kwargs.get("authorized_source_ids"), ["SRC-A1"])
            self.assertEqual(mock_hist.call_args.kwargs.get("investigation_id"), self.case_a)

    # G: Remaining production allow_global=True boundary (_link_sources) enforces cross-case rejection
    def test_g_cross_camera_link_review_boundary(self):
        cross_camera_linking.initialise_database()
        with cross_camera_linking.get_connection() as conn:
            conn.execute("""
                INSERT INTO cross_camera_links (
                    link_id, event_a, event_b, source_a, source_b, category,
                    event_a_time, event_b_time, time_gap_seconds, explanation,
                    review_status, reviewer_notes, created_at, updated_at
                ) VALUES (
                    'LINK-CROSS', ?, ?, 'alpha_cam1.mp4', 'beta_cam1.mp4', 'person',
                    '2026-11-28 10:00:01', '2026-11-28 10:00:05', 4.0, 'Cross-case test',
                    'Pending', '', '2026-11-28 10:00:10', '2026-11-28 10:00:10'
                )
            """, (self.evt_a, self.evt_b))

        # _link_sources uses allow_global=True to discover both ends so review_link can reject cross-case approval
        with self.assertRaises(ValueError):
            cross_camera_linking.review_link("LINK-CROSS", "Approved", "Attempt cross-case approval", investigation_id=self.case_a)
        with self.assertRaises(ValueError):
            cross_camera_linking.review_link("LINK-CROSS", "Flagged", "Attempt cross-case flag", investigation_id=self.case_a)

        # Scoped get_links returns nothing for Case A because evt_b is outside Case A
        links_a = cross_camera_linking.get_links(
            active_events_only=True,
            authorized_source_ids=["SRC-A1"],
            investigation_id=self.case_a,
        )
        self.assertTrue(links_a.empty)
