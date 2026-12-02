"""Phase P0 regression tests: source-scoped event reconstruction.

Covers Tests A-G from the P0 remediation directive using isolated
TempDatabaseCase temporary SQLite databases.
"""

from __future__ import annotations

import ast
import sys
from pathlib import Path
from unittest.mock import MagicMock, patch

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from tests.helpers import TempDatabaseCase, obs  # noqa: E402
from services.events import event_reconstruction as ER  # noqa: E402
from storage import db_manager  # noqa: E402
from ui.pages import event_timeline  # noqa: E402
from ui.views import event_review_view  # noqa: E402


class P0EventReconstructionScopingTests(TempDatabaseCase):
    def setUp(self):
        super().setUp()
        tmp = Path(self._saved_env["tmp_root"]).resolve()
        self.assertIn(tmp, Path(ER.DATABASE_PATH).resolve().parents)
        self.assertIn(tmp, Path(db_manager.MASTER_DB_PATH).resolve().parents)

        self.case_a = db_manager.create_investigation("Case Alpha")["investigation_id"]
        self.case_b = db_manager.create_investigation("Case Beta")["investigation_id"]

        db_manager.save_source_record(
            source_id="SRC-A1",
            source_name="alpha_cam1.mp4",
            file_path=str(tmp / "alpha_cam1.mp4"),
            modality="CCTV",
            camera_id="CAM-A1",
            sha256_hash="hash-a1",
            investigation_id=self.case_a,
        )
        db_manager.save_source_record(
            source_id="SRC-B1",
            source_name="beta_cam1.mp4",
            file_path=str(tmp / "beta_cam1.mp4"),
            modality="CCTV",
            camera_id="CAM-B1",
            sha256_hash="hash-b1",
            investigation_id=self.case_b,
        )

        self.obs_a_v1 = pd.DataFrame([
            obs("OBS-A1", "SRC-A1", "CAM-A1", 1.0, obj="person", track="T1"),
            obs("OBS-A2", "SRC-A1", "CAM-A1", 2.0, obj="person", track="T1"),
        ])
        self.obs_a_v2 = pd.DataFrame([
            obs("OBS-A1", "SRC-A1", "CAM-A1", 1.0, obj="person", track="T1"),
            obs("OBS-A2", "SRC-A1", "CAM-A1", 2.0, obj="person", track="T1"),
            obs("OBS-A3", "SRC-A1", "CAM-A1", 3.0, obj="person", track="T1"),
        ])
        self.obs_b = pd.DataFrame([
            obs("OBS-B1", "SRC-B1", "CAM-B1", 5.0, obj="car", track="T9"),
            obs("OBS-B2", "SRC-B1", "CAM-B1", 6.0, obj="car", track="T9"),
        ])

    # Test A — Cross-case preservation
    def test_a_cross_case_preservation(self):
        ev_a1 = ER.reconstruct_events(
            self.obs_a_v1, authorized_source_ids=["SRC-A1"], investigation_id=self.case_a
        )
        ev_b1 = ER.reconstruct_events(
            self.obs_b, authorized_source_ids=["SRC-B1"], investigation_id=self.case_b
        )
        self.assertEqual(len(ev_a1), 1)
        self.assertEqual(len(ev_b1), 1)
        old_a_id = ev_a1.iloc[0]["event_id"]
        b_id = ev_b1.iloc[0]["event_id"]

        # Reconstruct Case A with updated observations
        ev_a2 = ER.reconstruct_events(
            self.obs_a_v2, authorized_source_ids=["SRC-A1"], investigation_id=self.case_a
        )
        self.assertEqual(len(ev_a2), 1)
        new_a_id = ev_a2.iloc[0]["event_id"]
        self.assertNotEqual(old_a_id, new_a_id)

        active = ER.get_reconstructed_events(active_only=True, allow_global=True)
        active_ids = set(active["event_id"].tolist())
        self.assertIn(new_a_id, active_ids)
        self.assertNotIn(old_a_id, active_ids)
        self.assertIn(b_id, active_ids)

        b_row = active[active["event_id"] == b_id].iloc[0]
        self.assertEqual(b_row["source_id"], "SRC-B1")
        self.assertEqual(int(b_row["observation_count"]), 2)

    # Test B — Empty source scope
    def test_b_empty_source_scope_never_deactivates(self):
        ER.reconstruct_events(self.obs_a_v1, authorized_source_ids=["SRC-A1"], investigation_id=self.case_a)
        ER.reconstruct_events(self.obs_b, authorized_source_ids=["SRC-B1"], investigation_id=self.case_b)
        before_ids = set(ER.get_reconstructed_events(active_only=True, allow_global=True)["event_id"].tolist())
        self.assertEqual(len(before_ids), 2)

        for bad_scope in ([], None):
            with self.subTest(scope=bad_scope):
                with self.assertRaises(ValueError):
                    ER.reconstruct_events(self.obs_a_v1, authorized_source_ids=bad_scope)
                after_ids = set(ER.get_reconstructed_events(active_only=True, allow_global=True)["event_id"].tolist())
                self.assertEqual(after_ids, before_ids)

    # Test C — Invalid source scope (and empty observation batch)
    def test_c_invalid_source_scope_and_empty_obs(self):
        ER.reconstruct_events(self.obs_a_v1, authorized_source_ids=["SRC-A1"], investigation_id=self.case_a)
        ER.reconstruct_events(self.obs_b, authorized_source_ids=["SRC-B1"], investigation_id=self.case_b)
        before_ids = set(ER.get_reconstructed_events(active_only=True, allow_global=True)["event_id"].tolist())

        for bad_scope in ([""], ["   "], [None], ["None"], "SRC-A1"):
            with self.subTest(scope=bad_scope):
                with self.assertRaises(ValueError):
                    ER.reconstruct_events(self.obs_a_v1, authorized_source_ids=bad_scope)
                self.assertEqual(set(ER.get_reconstructed_events(active_only=True, allow_global=True)["event_id"].tolist()), before_ids)

        # Cross-case source ID rejected by DB ownership guard
        with self.assertRaises(ValueError):
            ER.reconstruct_events(self.obs_b, authorized_source_ids=["SRC-B1"], investigation_id=self.case_a)
        self.assertEqual(set(ER.get_reconstructed_events(active_only=True, allow_global=True)["event_id"].tolist()), before_ids)

        # Empty observation batch must not deactivate existing events
        empty_res = ER.reconstruct_events(pd.DataFrame(), authorized_source_ids=["SRC-A1"], investigation_id=self.case_a)
        self.assertTrue(empty_res.empty)
        self.assertEqual(set(ER.get_reconstructed_events(active_only=True, allow_global=True)["event_id"].tolist()), before_ids)

    # Test D — Foreign source rejection
    def test_d_foreign_source_rejection(self):
        ER.reconstruct_events(self.obs_a_v1, authorized_source_ids=["SRC-A1"], investigation_id=self.case_a)
        ER.reconstruct_events(self.obs_b, authorized_source_ids=["SRC-B1"], investigation_id=self.case_b)
        before = ER.get_reconstructed_events(active_only=True, allow_global=True).sort_values("event_id").reset_index(drop=True)

        mixed_obs = pd.concat([self.obs_a_v2, self.obs_b], ignore_index=True)
        with self.assertRaises(ValueError):
            ER.reconstruct_events(mixed_obs, authorized_source_ids=["SRC-A1"], investigation_id=self.case_a)

        after = ER.get_reconstructed_events(active_only=True, allow_global=True).sort_values("event_id").reset_index(drop=True)
        pd.testing.assert_frame_equal(before, after)

    # Test E — Transaction rollback
    def test_e_transaction_rollback_preserves_state(self):
        ev_a1 = ER.reconstruct_events(
            self.obs_a_v1, authorized_source_ids=["SRC-A1"], investigation_id=self.case_a
        )
        old_id = ev_a1.iloc[0]["event_id"]

        with patch.object(ER, "describe_event", side_effect=RuntimeError("simulated mid-transaction failure")):
            with self.assertRaises(RuntimeError):
                ER.reconstruct_events(
                    self.obs_a_v2, authorized_source_ids=["SRC-A1"], investigation_id=self.case_a
                )

        active = ER.get_reconstructed_events(active_only=True, allow_global=True)
        self.assertEqual(active["event_id"].tolist(), [old_id])
        members = ER.get_event_observations(old_id, authorized_source_ids=["SRC-A1"], investigation_id=self.case_a)
        self.assertEqual(sorted(members["observation_id"].tolist()), ["OBS-A1", "OBS-A2"])

    # Test F — Review preservation
    def test_f_review_preservation(self):
        ev_a1 = ER.reconstruct_events(
            self.obs_a_v1, authorized_source_ids=["SRC-A1"], investigation_id=self.case_a
        )
        eid = ev_a1.iloc[0]["event_id"]
        ER.review_event(
            eid,
            "Approved",
            "Verified subject movement",
            authorized_source_ids=["SRC-A1"],
            investigation_id=self.case_a,
        )

        before_row = ER.get_reconstructed_events(active_only=True, allow_global=True).iloc[0]
        before_hist = ER.get_event_review_history(eid, authorized_source_ids=["SRC-A1"], investigation_id=self.case_a)

        # Re-run reconstruction with identical observations
        ER.reconstruct_events(
            self.obs_a_v1, authorized_source_ids=["SRC-A1"], investigation_id=self.case_a
        )

        after_row = ER.get_reconstructed_events(active_only=True, allow_global=True).iloc[0]
        after_hist = ER.get_event_review_history(eid, authorized_source_ids=["SRC-A1"], investigation_id=self.case_a)

        self.assertEqual(after_row["event_id"], eid)
        self.assertEqual(after_row["review_status"], "Approved")
        self.assertEqual(after_row["reviewer_notes"], "Verified subject movement")
        self.assertEqual(after_row["created_at"], before_row["created_at"])
        self.assertEqual(after_row["reviewed_at"], before_row["reviewed_at"])
        self.assertEqual(len(after_hist), len(before_hist))

    # Test G — Legacy caller compatibility & fail-closed UI checks
    def test_g_production_callers_pass_scope_and_fail_closed(self):
        # 1. Static check: every production call to reconstruct_events passes authorized_source_ids
        for rel_path in ("ui/views/event_review_view.py",):
            tree = ast.parse((ROOT / rel_path).read_text(encoding="utf-8"))
            calls = [
                n for n in ast.walk(tree)
                if isinstance(n, ast.Call)
                and isinstance(n.func, ast.Name)
                and n.func.id == "reconstruct_events"
            ]
            self.assertTrue(calls)
            for call in calls:
                kw_names = {kw.arg for kw in call.keywords}
                self.assertIn("authorized_source_ids", kw_names)
                self.assertIn("investigation_id", kw_names)

        # 2. event_timeline.render() fails closed with no active investigation
        fake_st = MagicMock()
        fake_st.columns.side_effect = lambda spec: [fake_st for _ in (range(spec) if isinstance(spec, int) else spec)]
        with patch.object(event_timeline, "st", fake_st), \
             patch.object(event_timeline, "page_header"), \
             patch.object(event_timeline, "active_investigation_id", return_value=None), \
             patch.object(event_timeline, "render_event_reconstruction") as mock_rec:
            event_timeline.render()
            mock_rec.assert_not_called()
            fake_st.info.assert_called()

        # 3. event_review_view.render_event_reconstruction() fails closed with no active investigation
        fake_st2 = MagicMock()
        fake_st2.columns.side_effect = lambda spec: [fake_st2 for _ in (range(spec) if isinstance(spec, int) else spec)]
        with patch.object(event_review_view, "st", fake_st2), \
             patch.object(event_review_view, "active_investigation_id", return_value=None):
            event_review_view.render_event_reconstruction(self.obs_a_v1, investigation_id=None)
            fake_st2.warning.assert_called()

        # 4. event_review_view passes authorized_source_ids and investigation_id when triggered
        fake_st3 = MagicMock()
        fake_st3.columns.side_effect = lambda spec: [fake_st3 for _ in (range(spec) if isinstance(spec, int) else spec)]
        fake_st3.slider.side_effect = [30, 2]
        fake_st3.button.side_effect = lambda *a, **k: k.get("key") == f"btn_generate_candidate_events_{self.case_a}"
        with patch.object(event_review_view, "st", fake_st3), \
             patch.object(event_review_view, "active_investigation_id", return_value=self.case_a), \
             patch.object(event_review_view, "reconstruct_events", return_value=pd.DataFrame()) as mock_reconstruct:
            event_review_view.render_event_reconstruction(self.obs_a_v1, investigation_id=self.case_a)
            mock_reconstruct.assert_called_once()
            _, kwargs = mock_reconstruct.call_args
            self.assertEqual(kwargs.get("authorized_source_ids"), ["SRC-A1"])
            self.assertEqual(kwargs.get("investigation_id"), self.case_a)
