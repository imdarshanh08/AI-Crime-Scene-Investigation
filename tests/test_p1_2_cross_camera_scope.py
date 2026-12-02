"""Phase P1.2 regression tests: fail-closed cross-camera link retrieval.

Covers Requirements A-H using isolated TempDatabaseCase SQLite databases.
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
from services.correlation import cross_camera_linking as CCL  # noqa: E402
from services.events import event_reconstruction as ER  # noqa: E402
from services.evidence_graph import engine as graph_engine  # noqa: E402
from storage import db_manager  # noqa: E402
from ui.views import cross_camera_view  # noqa: E402


class P12CrossCameraScopeTests(TempDatabaseCase):
    def setUp(self):
        super().setUp()
        tmp = Path(self._saved_env["tmp_root"]).resolve()
        self.assertIn(tmp, Path(CCL.DATABASE).resolve().parents)
        self.assertIn(tmp, Path(ER.DATABASE_PATH).resolve().parents)

        self.case_a = db_manager.create_investigation("Case Alpha")["investigation_id"]
        self.case_b = db_manager.create_investigation("Case Beta")["investigation_id"]
        self.case_empty = db_manager.create_investigation("Case Empty")["investigation_id"]

        for sid, name, cam, case_id in (
            ("SRC-A1", "alpha_cam1.mp4", "CAM-A1", self.case_a),
            ("SRC-A2", "alpha_cam2.mp4", "CAM-A2", self.case_a),
            ("SRC-B1", "beta_cam1.mp4", "CAM-B1", self.case_b),
            ("SRC-B2", "beta_cam2.mp4", "CAM-B2", self.case_b),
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
            obs("OBS-B3", "SRC-B2", "CAM-B2", 5.0, obj="person", track="T4"),
            obs("OBS-B4", "SRC-B2", "CAM-B2", 6.0, obj="person", track="T4"),
        ]
        for r in rows_a + rows_b:
            db_manager.save_observation(r)

        ev_a = ER.reconstruct_events(
            pd.DataFrame(rows_a), authorized_source_ids=["SRC-A1", "SRC-A2"], investigation_id=self.case_a
        )
        ev_b = ER.reconstruct_events(
            pd.DataFrame(rows_b), authorized_source_ids=["SRC-B1", "SRC-B2"], investigation_id=self.case_b
        )
        self.evts_a = set(ev_a["event_id"].tolist())
        self.evts_b = set(ev_b["event_id"].tolist())

        CCL.initialise_database()
        self.assertEqual(CCL.generate_cross_camera_links(max_gap_seconds=60, investigation_id=self.case_a), 1)
        self.assertEqual(CCL.generate_cross_camera_links(max_gap_seconds=60, investigation_id=self.case_b), 1)

        # Also seed a cross-case link row that neither case owns
        with CCL.get_connection() as conn:
            conn.execute("""
                INSERT INTO cross_camera_links (
                    link_id, event_a, event_b, source_a, source_b, category,
                    event_a_time, event_b_time, time_gap_seconds, explanation,
                    review_status, reviewer_notes, created_at, updated_at
                ) VALUES (
                    'LINK-CROSS', ?, ?, 'alpha_cam1.mp4', 'beta_cam1.mp4', 'person',
                    '2026-11-28 10:00:01', '2026-11-28 10:00:01', 0.0, 'Cross-case seed',
                    'Pending', '', '2026-11-28 10:00:10', '2026-11-28 10:00:10'
                )
            """, (next(iter(self.evts_a)), next(iter(self.evts_b))))

    # A: Unscoped get_links() fails closed and never triggers global event retrieval
    def test_a_unscoped_get_links_fails_closed_without_global_read(self):
        with patch.object(CCL, "get_reconstructed_events", wraps=CCL.get_reconstructed_events) as spy:
            for active_only in (True, False):
                with self.assertRaises(ValueError):
                    CCL.get_links(active_events_only=active_only)
            spy.assert_not_called()

    # B: Empty / malformed source list fails closed
    def test_b_empty_and_malformed_source_scope_fails_closed(self):
        for bad_scope in ([], [""], ["   "], [None], "SRC-A1"):
            with self.subTest(bad_scope=bad_scope):
                with self.assertRaises(ValueError):
                    CCL.get_links(authorized_source_ids=bad_scope)

    # C: Valid investigation_id returns only that investigation's links
    def test_c_valid_investigation_returns_only_own_links(self):
        links_a = CCL.get_links(active_events_only=False, investigation_id=self.case_a)
        self.assertEqual(len(links_a), 1)
        row_a = links_a.iloc[0]
        self.assertIn(row_a["event_a"], self.evts_a)
        self.assertIn(row_a["event_b"], self.evts_a)
        self.assertNotEqual(row_a["link_id"], "LINK-CROSS")

        links_b = CCL.get_links(active_events_only=False, investigation_id=self.case_b)
        self.assertEqual(len(links_b), 1)
        row_b = links_b.iloc[0]
        self.assertIn(row_b["event_a"], self.evts_b)
        self.assertIn(row_b["event_b"], self.evts_b)
        self.assertNotEqual(row_b["link_id"], "LINK-CROSS")

        # Valid empty investigation returns empty DataFrame
        self.assertTrue(CCL.get_links(investigation_id=self.case_empty).empty)

    # D: Foreign source IDs supplied with investigation_id are rejected
    def test_d_foreign_source_ids_rejected(self):
        with self.assertRaises(ValueError):
            CCL.get_links(authorized_source_ids=["SRC-B1"], investigation_id=self.case_a)
        with self.assertRaises(ValueError):
            CCL.get_links(authorized_source_ids=["SRC-A1", "SRC-B1"], investigation_id=self.case_a)

    # E: Nonexistent investigation_id is rejected
    def test_e_invalid_investigation_id_rejected(self):
        with self.assertRaises(ValueError):
            CCL.get_links(investigation_id="INV-DOES-NOT-EXIST")

    # F: Cross-case link-review rejection remains effective
    def test_f_cross_case_link_review_rejected(self):
        with self.assertRaises(ValueError):
            CCL.review_link("LINK-CROSS", "Approved", "Attempt cross-case approve")
        with self.assertRaises(ValueError):
            CCL.review_link("LINK-CROSS", "Rejected", "Attempt cross-case reject", investigation_id=self.case_a)

        with CCL.get_connection() as conn:
            row = conn.execute("SELECT review_status FROM cross_camera_links WHERE link_id = 'LINK-CROSS'").fetchone()
        self.assertEqual(row["review_status"], "Pending")

    # G: Scoped service & UI retrieval works and stays isolated
    def test_g_scoped_service_and_ui_retrieval_works(self):
        case_data = graph_engine.load_case_data(investigation_id=self.case_a)
        self.assertEqual(len(case_data.cross_camera_links), 1)
        link_row = case_data.cross_camera_links.iloc[0]
        self.assertIn(link_row["event_a"], self.evts_a)
        self.assertIn(link_row["event_b"], self.evts_a)

        fake_st = MagicMock()
        fake_st.columns.side_effect = lambda spec: [fake_st for _ in (range(spec) if isinstance(spec, int) else spec)]
        fake_st.selectbox.side_effect = lambda label, options, **kw: options[0]
        fake_st.button.return_value = False
        with patch.object(cross_camera_view, "st", fake_st), \
             patch.object(cross_camera_view, "get_links", wraps=CCL.get_links) as spy_links:
            cross_camera_view.render_cross_camera_linking(self.case_a)
            spy_links.assert_called_once()
            self.assertEqual(spy_links.call_args.kwargs.get("investigation_id"), self.case_a)
            self.assertEqual(spy_links.call_args.kwargs.get("authorized_source_ids"), ["SRC-A1", "SRC-A2"])

    # H: No production caller omits scope when calling get_links(), and get_links() never uses allow_global=True
    def test_h_no_production_caller_uses_implicit_global_get_links(self):
        for rel_path in ("ui/views/cross_camera_view.py", "ui/case_scope.py", "services/evidence_graph/engine.py"):
            src = (ROOT / rel_path).read_text(encoding="utf-8")
            tree = ast.parse(src)
            for node in ast.walk(tree):
                if isinstance(node, ast.Call):
                    fn_name = (
                        node.func.id if isinstance(node.func, ast.Name)
                        else (node.func.attr if isinstance(node.func, ast.Attribute) else None)
                    )
                    if fn_name == "get_links":
                        kw_names = {kw.arg for kw in node.keywords}
                        self.assertTrue(
                            "investigation_id" in kw_names or "authorized_source_ids" in kw_names,
                            f"Unscoped get_links call in {rel_path}:{node.lineno}",
                        )
                    if (
                        fn_name == "get_links"
                        or (isinstance(node.func, ast.Name) and node.func.id == "get_links")
                    ):
                        pass

        # Verify get_links() itself does not pass allow_global=True to get_reconstructed_events
        ccl_tree = ast.parse((ROOT / "services/correlation/cross_camera_linking.py").read_text(encoding="utf-8"))
        get_links_fn = next(
            n for n in ast.walk(ccl_tree) if isinstance(n, ast.FunctionDef) and n.name == "get_links"
        )
        for node in ast.walk(get_links_fn):
            if isinstance(node, ast.keyword) and node.arg == "allow_global":
                self.assertIsInstance(node.value, ast.Constant)
                self.assertFalse(node.value.value)
