"""Regression tests for the 2026-12-01 integration / security review fixes.

- Evidence Upload Options A, B and C honour the Gatekeeper: no workstation or comparison runs on a file whose
  SHA-256 no longer matches acquisition (the Gatekeeper escalates the mismatch and quarantines the source).
- Supervisor escalation notifications are stored LOGGED_LOCAL / SIMULATED, never DELIVERED (decision C2).
- PyVis node titles are HTML-escaped (the PyVis popup sets innerHTML from the title).
"""
from __future__ import annotations

from datetime import datetime, timedelta
from pathlib import Path

from tests.helpers import TempDatabaseCase
from tests.test_evidence_upload_cctv_integrity import _moving_frames, _NamedUpload, _write_synthetic_video


class UploadOptionsGatekeeperTests(TempDatabaseCase):
    def setUp(self):
        super().setUp()
        from storage import db_manager

        self.case_id = db_manager.create_investigation(
            title="Review fix case", case_number="CR-TEST-RF-01", lead_investigator="Test Examiner",
            investigation_id="INV-TEST-RF-01",
        )["investigation_id"]

    def _tampered_source(self) -> dict:
        from services.media.intake import register_upload

        vpath = Path(self._saved_env["tmp_root"]) / "rf_cam.mp4"
        _write_synthetic_video(vpath, _moving_frames(20), fps=24)
        res = register_upload(_NamedUpload(vpath.name, vpath.read_bytes()), "CCTV", investigation_id=self.case_id)
        self.assertEqual(res.status, "registered")
        stored = Path(res.source["file_path"])
        with open(stored, "ab") as fh:          # the stored copy changes after acquisition (temp DB copy only)
            fh.write(b"\x00tampered")
        return res.source

    def test_option_a_stops_after_gatekeeper_refusal(self):
        from services.gatekeeper.gatekeeper import get_lifecycle_state
        from services.upload_integrity import run_digital_forensics_workflow

        src = self._tampered_source()
        res = run_digital_forensics_workflow(src["source_id"], self.case_id, reexamine=True)
        codes = [s["protocol_id"] for s in res["stages"]]
        self.assertEqual(codes, ["P1_ACQUISITION_VALIDATION", "P2_INTEGRITY_WORKSTATION"])
        p2 = res["stages"][1]
        self.assertEqual(p2["status"], "FAILED")
        self.assertIn("Not run", p2["summary"])
        self.assertEqual(res["overall_status"], "FAILED_MANDATORY_PROTOCOL")
        self.assertTrue(res.get("report_path"), "a record of the refused examination is still saved")
        self.assertEqual((get_lifecycle_state(src["source_id"]) or {}).get("state"), "QUARANTINED")

    def test_options_b_and_c_refuse_a_tampered_source(self):
        from services.upload_integrity import run_advanced_source_integrity, run_standard_export_integrity_check

        src = self._tampered_source()
        with self.assertRaisesRegex(ValueError, "Gatekeeper refused"):
            run_standard_export_integrity_check(src["source_id"], self.case_id)
        with self.assertRaisesRegex(ValueError, "Gatekeeper refused"):
            run_advanced_source_integrity(src["source_id"], self.case_id, mode="submitted_only")


class EscalationNotificationTests(TempDatabaseCase):
    def test_escalation_notification_is_logged_local_not_delivered(self):
        from storage import db_manager

        aid = f"ALT-RF-{datetime.now().strftime('%H%M%S%f')}"
        db_manager.create_protect_alert(
            alert_id=aid, event_id=f"EVT-{aid}", camera_id="CAM-LIVE-01", rule_id="RULE-CRIT", priority="CRITICAL",
            title="[TEST] escalation status", description="escalation status test",
            timestamp_str=datetime.now().strftime("%Y-%m-%d %H:%M:%S"), timestamp_sec=5.0, escalation_deadline_sec=30,
        )
        past = (datetime.now() - timedelta(seconds=10)).strftime("%Y-%m-%d %H:%M:%S")
        with db_manager.get_db_connection() as conn:
            conn.execute("UPDATE protect_escalations SET deadline_timestamp = ? WHERE alert_id = ?", (past, aid))
            conn.execute("UPDATE protect_alerts SET escalation_deadline = ? WHERE alert_id = ?", (past, aid))
        self.assertGreaterEqual(db_manager.check_and_process_escalation_deadlines(), 1)
        with db_manager.get_db_connection() as conn:
            rows = conn.execute("SELECT notification_id, delivery_status FROM protect_notifications WHERE alert_id = ?",
                                (aid,)).fetchall()
        statuses = {r[0]: r[1] for r in rows}
        self.assertIn(f"NOTIF-ESC-{aid}", statuses)
        self.assertNotIn("DELIVERED", statuses.values())
        self.assertEqual(statuses[f"NOTIF-ESC-{aid}"], "LOGGED_LOCAL")


class PyvisTitleEscapingTests(TempDatabaseCase):
    def test_node_title_is_html_escaped(self):
        import networkx as nx

        from services.evidence_graph import schema as S
        from services.evidence_graph.visualization import render_graph_html

        payload = "<img src=x onerror=alert(1)>href"
        G = nx.MultiDiGraph()
        G.add_node("n1", type=next(iter(S.NODE_STYLE)), label=payload, status="", epistemic="OBSERVED")

        class _EG:
            graph = G
            contradictions = []

        html_out = render_graph_html(_EG(), ["n1"], show_thumbnails=False)
        # PyVis JSON-encodes '&' as &, so the escaped title appears as &lt;img ... in the page.
        self.assertTrue("&lt;img src=x onerror" in html_out or "\\u0026lt;img src=x onerror" in html_out)
        self.assertNotIn(f": {payload}", html_out)   # never the raw markup in the vis title ("<type>: <label>")


if __name__ == "__main__":
    import unittest

    unittest.main()
