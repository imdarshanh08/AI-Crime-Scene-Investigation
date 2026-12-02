"""Phase P1 security tests: event service-level ownership enforcement.

Covers Requirements A-J using isolated TempDatabaseCase SQLite databases.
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
from services.evidence_graph import engine as graph_engine  # noqa: E402
from storage import db_manager  # noqa: E402
from ui import case_scope  # noqa: E402
from ui.views import event_review_view  # noqa: E402


class P1EventOwnershipTests(TempDatabaseCase):
    def setUp(self):
        super().setUp()
        tmp = Path(self._saved_env["tmp_root"]).resolve()
        self.assertIn(tmp, Path(ER.DATABASE_PATH).resolve().parents)
        self.assertIn(tmp, Path(db_manager.MASTER_DB_PATH).resolve().parents)

        self.case_a = db_manager.create_investigation("Case Alpha")["investigation_id"]
        self.case_b = db_manager.create_investigation("Case Beta")["investigation_id"]
        self.case_empty = db_manager.create_investigation("Case Empty")["investigation_id"]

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

        self.obs_a1 = [
            obs("OBS-A1", "SRC-A1", "CAM-A1", 1.0, obj="person", track="T1"),
            obs("OBS-A2", "SRC-A1", "CAM-A1", 2.0, obj="person", track="T1"),
        ]
        self.obs_a2 = [
            obs("OBS-A3", "SRC-A2", "CAM-A2", 5.0, obj="person", track="T2"),
            obs("OBS-A4", "SRC-A2", "CAM-A2", 6.0, obj="person", track="T2"),
        ]
        self.obs_b1 = [
            obs("OBS-B1", "SRC-B1", "CAM-B1", 5.0, obj="person", track="T9"),
            obs("OBS-B2", "SRC-B1", "CAM-B1", 6.0, obj="person", track="T9"),
        ]

        for r in self.obs_a1 + self.obs_a2 + self.obs_b1:
            db_manager.save_observation(r)

        ev_a = ER.reconstruct_events(
            pd.DataFrame(self.obs_a1 + self.obs_a2),
            authorized_source_ids=["SRC-A1", "SRC-A2"],
            investigation_id=self.case_a,
        )
        ev_b = ER.reconstruct_events(
            pd.DataFrame(self.obs_b1),
            authorized_source_ids=["SRC-B1"],
            investigation_id=self.case_b,
        )
        self.evt_a_list = ev_a["event_id"].tolist()
        self.evt_b = ev_b.iloc[0]["event_id"]

    # A, B, C: Cross-case review rejected, event unchanged, no review-history entry
    def test_a_b_c_cross_case_review_rejected_and_preserves_state_and_history(self):
        before_b = ER.get_reconstructed_events(
            authorized_source_ids=["SRC-B1"], investigation_id=self.case_b
        ).iloc[0]
        before_hist = ER.get_event_review_history(self.evt_b, authorized_source_ids=["SRC-B1"], investigation_id=self.case_b)
        self.assertEqual(before_b["review_status"], "Pending")
        self.assertTrue(before_hist.empty)

        with self.assertRaises(ValueError):
            ER.review_event(
                self.evt_b,
                "Approved",
                "Cross-case attempt",
                authorized_source_ids=["SRC-A1", "SRC-A2"],
                investigation_id=self.case_a,
            )

        with self.assertRaises(ValueError):
            ER.review_event(
                self.evt_b,
                "Rejected",
                "Investigation-only cross-case attempt",
                investigation_id=self.case_a,
            )

        after_b = ER.get_reconstructed_events(
            authorized_source_ids=["SRC-B1"], investigation_id=self.case_b
        ).iloc[0]
        after_hist = ER.get_event_review_history(self.evt_b, authorized_source_ids=["SRC-B1"], investigation_id=self.case_b)

        self.assertEqual(after_b["review_status"], "Pending")
        self.assertEqual(after_b["reviewer_notes"], before_b["reviewer_notes"])
        self.assertEqual(after_b["reviewed_at"], before_b["reviewed_at"])
        self.assertTrue(after_hist.empty)

    # D, E: Case A retrieval and summaries never include Case B
    def test_d_e_retrieval_and_summary_strictly_case_scoped(self):
        events_a = ER.get_reconstructed_events(investigation_id=self.case_a)
        self.assertEqual(set(events_a["event_id"].tolist()), set(self.evt_a_list))
        self.assertNotIn(self.evt_b, set(events_a["event_id"].tolist()))

        # Review Case B event legitimately as Approved
        ER.review_event(self.evt_b, "Approved", "Valid Case B review", investigation_id=self.case_b)

        summary_a = ER.get_event_summary(investigation_id=self.case_a)
        summary_b = ER.get_event_summary(investigation_id=self.case_b)
        self.assertEqual(summary_a, {
            "total_events": 2,
            "pending_events": 2,
            "approved_events": 0,
            "rejected_events": 0,
            "flagged_events": 0,
        })
        self.assertEqual(summary_b, {
            "total_events": 1,
            "pending_events": 0,
            "approved_events": 1,
            "rejected_events": 0,
            "flagged_events": 0,
        })

        # case_scope.events also strictly isolated
        self.assertEqual(set(case_scope.events(self.case_a)["event_id"].tolist()), set(self.evt_a_list))
        self.assertTrue(case_scope.events(self.case_empty).empty)

    # F: Evidence graph memberships remain scoped
    def test_f_evidence_graph_memberships_scoped(self):
        members_a = ER.get_all_event_memberships(investigation_id=self.case_a)
        self.assertEqual(set(members_a["event_id"].tolist()), set(self.evt_a_list))
        self.assertEqual(set(members_a["observation_id"].tolist()), {"OBS-A1", "OBS-A2", "OBS-A3", "OBS-A4"})
        self.assertNotIn(self.evt_b, set(members_a["event_id"].tolist()))

        case_data_a = graph_engine.load_case_data(investigation_id=self.case_a)
        self.assertEqual(set(case_data_a.events["event_id"].tolist()), set(self.evt_a_list))
        self.assertEqual(set(case_data_a.event_members["event_id"].tolist()), set(self.evt_a_list))
        self.assertNotIn(self.evt_b, set(case_data_a.event_members["event_id"].tolist()))

    # G: Cross-camera callers receive only authorized events
    def test_g_cross_camera_linking_receives_only_authorized_events(self):
        cross_camera_linking.initialise_database()
        count = cross_camera_linking.generate_cross_camera_links(max_gap_seconds=60, investigation_id=self.case_a)
        self.assertEqual(count, 1)
        links = cross_camera_linking.get_links(active_events_only=True, investigation_id=self.case_a)
        self.assertEqual(len(links), 1)
        link = links.iloc[0]
        self.assertIn(link["event_a"], self.evt_a_list)
        self.assertIn(link["event_b"], self.evt_a_list)
        self.assertNotEqual(link["event_a"], self.evt_b)
        self.assertNotEqual(link["event_b"], self.evt_b)

    # H, I: Missing ownership fails closed; empty and invalid scopes never expose global data
    def test_h_i_missing_empty_and_invalid_scopes_fail_closed(self):
        for fn in (ER.get_reconstructed_events, ER.get_all_event_memberships, ER.get_event_summary):
            with self.subTest(fn=fn.__name__):
                with self.assertRaises(ValueError):
                    fn()

        with self.assertRaises(ValueError):
            ER.review_event(self.evt_b, "Approved", "No scope")

        for bad_scope in ([""], ["   "], [None], "SRC-A1"):
            with self.subTest(bad_scope=bad_scope):
                with self.assertRaises(ValueError):
                    ER.get_reconstructed_events(authorized_source_ids=bad_scope)
                with self.assertRaises(ValueError):
                    ER.get_all_event_memberships(authorized_source_ids=bad_scope)
                with self.assertRaises(ValueError):
                    ER.get_event_summary(authorized_source_ids=bad_scope)
                with self.assertRaises(ValueError):
                    ER.review_event(self.evt_b, "Approved", "Bad scope", authorized_source_ids=bad_scope)

        # Empty authorized_source_ids returns empty results on reads, raises on review
        self.assertTrue(ER.get_reconstructed_events(authorized_source_ids=[]).empty)
        self.assertTrue(ER.get_all_event_memberships(authorized_source_ids=[]).empty)
        self.assertEqual(ER.get_event_summary(authorized_source_ids=[])["total_events"], 0)
        with self.assertRaises(ValueError):
            ER.review_event(self.evt_b, "Approved", "Empty scope", authorized_source_ids=[])

        # Source-less valid investigation returns empty results on reads, raises on review
        self.assertTrue(ER.get_reconstructed_events(investigation_id=self.case_empty).empty)
        self.assertTrue(ER.get_all_event_memberships(investigation_id=self.case_empty).empty)
        self.assertEqual(ER.get_event_summary(investigation_id=self.case_empty)["total_events"], 0)
        with self.assertRaises(ValueError):
            ER.review_event(self.evt_b, "Approved", "Empty case", investigation_id=self.case_empty)

    # J: Legitimate review operations preserve workflows and audit history
    def test_j_legitimate_review_workflow_and_ui_caller(self):
        eid = self.evt_a_list[0]
        for status, note in (("Flagged", "Needs closer check"), ("Approved", "Confirmed track"), ("Rejected", "False positive")):
            ER.review_event(
                eid,
                status,
                note,
                authorized_source_ids=["SRC-A1", "SRC-A2"],
                investigation_id=self.case_a,
            )

        row = ER.get_reconstructed_events(investigation_id=self.case_a)
        target = row[row["event_id"] == eid].iloc[0]
        self.assertEqual(target["review_status"], "Rejected")
        self.assertEqual(target["reviewer_notes"], "False positive")

        hist = ER.get_event_review_history(eid, authorized_source_ids=["SRC-A1", "SRC-A2"], investigation_id=self.case_a)
        self.assertEqual(len(hist), 3)
        self.assertEqual(set(hist["new_status"].tolist()), {"Flagged", "Approved", "Rejected"})

        # Verify event_review_view passes scope to review_event on UI save
        scoped_events = ER.get_reconstructed_events(investigation_id=self.case_a)
        ui_eid = scoped_events.iloc[0]["event_id"]
        fake_st = MagicMock()
        fake_st.columns.side_effect = lambda spec: [fake_st for _ in (range(spec) if isinstance(spec, int) else spec)]
        fake_st.slider.side_effect = [30, 2]
        fake_st.selectbox.side_effect = lambda label, options, **kw: options[0] if "candidate event" in label.lower() else "Approved"
        fake_st.text_area.return_value = "UI verified"
        fake_st.button.side_effect = lambda *a, **k: k.get("key") == f"save_event_review_{ui_eid}"

        with patch.object(event_review_view, "st", fake_st), \
             patch.object(event_review_view, "active_investigation_id", return_value=self.case_a), \
             patch.object(event_review_view, "review_event") as mock_review:
            event_review_view.render_event_reconstruction(pd.DataFrame(self.obs_a1), investigation_id=self.case_a)
            mock_review.assert_called_once()
            args, kwargs = mock_review.call_args
            self.assertEqual(args[0], ui_eid)
            self.assertEqual(args[1], "Approved")
            self.assertEqual(kwargs.get("authorized_source_ids"), ["SRC-A1", "SRC-A2"])
            self.assertEqual(kwargs.get("investigation_id"), self.case_a)
