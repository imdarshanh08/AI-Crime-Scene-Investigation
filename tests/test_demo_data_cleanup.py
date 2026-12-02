"""Phase 1 demo-data cleanup (owner decisions 2026-12-01).

- A new installation (no TRACE_AI_SEED_DEMO_FIXTURES) starts with no case, no demo camera or rule and no alert; only
  the CAM-SIM-01 simulation channel and its rule that RECORDED mode needs are created.
- The demo loaders (3D 9-step demonstration, Settings archived samples) are hidden unless TRACE_AI_DEV_TOOLS=1.
- scripts/cleanup_demo_data.py removes only the listed demo/test records, keeps other cases, FIND history and audit
  records, leaves no foreign-key violation, records itself in audit_logs and writes a JSON record; a dry run changes
  nothing.
"""
from __future__ import annotations

import json
import os
import sqlite3
import subprocess
import sys
from pathlib import Path

from tests.helpers import TempDatabaseCase
from tests.test_phase3c22_isolation import RECON, _Cases

from streamlit.testing.v1 import AppTest  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent

_FRESH = r"""
import json, os, sqlite3
from storage import db_manager
db_manager.init_database()
con = sqlite3.connect(os.environ["TRACE_AI_MASTER_DB"])
q = lambda s: [r[0] for r in con.execute(s)]
print(json.dumps({"cases": q("SELECT investigation_id FROM investigations"),
                  "cameras": q("SELECT camera_id FROM protect_cameras"), "rules": q("SELECT rule_id FROM protect_rules"),
                  "alerts": q("SELECT alert_id FROM protect_alerts"), "sources": q("SELECT source_id FROM evidence_sources")}))
"""


class FreshInstallTests(TempDatabaseCase):
    def test_new_installation_starts_without_demo_records(self):
        tmp = Path(self._saved_env["tmp_root"]) / "fresh"
        (tmp / "database").mkdir(parents=True)
        (tmp / "outputs").mkdir()
        (tmp / "uploads").mkdir()
        env = {k: v for k, v in os.environ.items() if k not in ("TRACE_AI_SEED_DEMO_FIXTURES", "TRACE_AI_DEV_TOOLS")}
        env.update({"TRACE_AI_MASTER_DB": str(tmp / "database" / "investigation_master.db"),
                    "TRACE_AI_DATABASE_DIR": str(tmp / "database"), "TRACE_AI_OUTPUT_DIR": str(tmp / "outputs"),
                    "TRACE_AI_UPLOAD_DIR": str(tmp / "uploads"),
                    "TRACE_AI_EVENTS_DB": str(tmp / "outputs" / "event_reconstruction.db"),
                    "TRACE_AI_CROSS_CAMERA_DB": str(tmp / "outputs" / "cross_camera_links.db"),
                    "TRACE_AI_CROSS_MODAL_DB": str(tmp / "outputs" / "evidence_graph_relationships.db")})
        out = subprocess.run([sys.executable, "-c", _FRESH], cwd=str(ROOT), env=env, capture_output=True, text=True,
                             timeout=300)
        self.assertEqual(out.returncode, 0, out.stderr[-2000:])
        state = json.loads(out.stdout.strip().splitlines()[-1])
        self.assertEqual(state["cases"], [])
        self.assertEqual(state["sources"], [])
        self.assertEqual(state["alerts"], [])
        self.assertEqual(state["cameras"], ["CAM-SIM-01"])
        self.assertEqual(state["rules"], ["RULE-SIM-01"])

    def test_test_environment_still_gets_the_fixtures(self):
        from storage import db_manager

        self.assertEqual(os.environ.get("TRACE_AI_SEED_DEMO_FIXTURES"), "1")
        with db_manager.get_db_connection() as conn:
            cams = {r[0] for r in conn.execute("SELECT camera_id FROM protect_cameras")}
            cases = {r[0] for r in conn.execute("SELECT investigation_id FROM investigations")}
        self.assertTrue({"CAM-LIVE-01", "CAM-SIM-01"} <= cams)
        self.assertIn("INV-2026-HQ-0941", cases)


class _Flag:
    def __init__(self, value):
        self.value, self.old = value, None

    def __enter__(self):
        self.old = os.environ.get("TRACE_AI_DEV_TOOLS")
        if self.value is None:
            os.environ.pop("TRACE_AI_DEV_TOOLS", None)
        else:
            os.environ["TRACE_AI_DEV_TOOLS"] = self.value

    def __exit__(self, *exc):
        if self.old is None:
            os.environ.pop("TRACE_AI_DEV_TOOLS", None)
        else:
            os.environ["TRACE_AI_DEV_TOOLS"] = self.old


class DevToolsHiddenTests(_Cases):
    def test_3d_demo_loader_only_with_the_developer_flag(self):
        with _Flag(None):
            at = self.open(RECON, self.b)
            self.assertEqual([e.value for e in at.exception], [])
            self.assertFalse([b for b in at.button if b.key == "h3d_btn_load_demo"])
        with _Flag("1"):
            at = self.open(RECON, self.b)
            self.assertTrue([b for b in at.button if b.key == "h3d_btn_load_demo"])

    def test_settings_sample_loader_only_with_the_developer_flag(self):
        archive = Path(self._saved_env["tmp_root"]) / "archived_videos"
        archive.mkdir()
        (archive / "sample.mp4").write_bytes(b"\x00" * 64)

        def page(path, case):
            import ui.pages.settings as S

            S.ARCHIVE_DIR = __import__("pathlib").Path(path)
            S._sample_loader(case)

        for flag, expected in ((None, False), ("1", True)):
            with _Flag(flag):
                at = AppTest.from_function(page, args=(str(archive), self.b), default_timeout=60).run()
                self.assertEqual([e.value for e in at.exception], [])
                self.assertEqual(any("Archived sample footage" in h.value for h in at.subheader), expected, flag)


class CleanupScriptTests(TempDatabaseCase):
    def _seed(self):
        from storage import db_manager

        keep = db_manager.create_investigation(title="Real case", investigation_id="INV-KEEP-01")["investigation_id"]
        db_manager.save_source_record("SRC-KEEP", "keep.mp4", "C:/x/keep.mp4", "CCTV", investigation_id=keep)
        db_manager.save_source_record("SRC-DEMO", "demo.mp4", "C:/x/demo.mp4", "CCTV", investigation_id="INV-2026-HQ-0941")
        db_manager.create_protect_alert(alert_id="ALT-X", event_id="EVT-X", camera_id="CAM-SIM-01", rule_id="RULE-SIM-01",
                                        priority="HIGH", title="[SIMULATION] x", description="x",
                                        timestamp_str="2026-12-01 10:00:00", timestamp_sec=1.0)
        root = Path(self._saved_env["tmp_root"])
        for name in ("event_reconstruction.db", "cross_camera_links.db", "evidence_graph_relationships.db"):
            sqlite3.connect(root / "outputs" / name).close()   # make sure the auxiliary files exist
        return root

    def _counts(self, root):
        con = sqlite3.connect(root / "database" / "investigation_master.db")
        q = lambda s: sorted(r[0] for r in con.execute(s))
        out = {"cases": q("SELECT investigation_id FROM investigations"), "sources": q("SELECT source_id FROM evidence_sources"),
               "cameras": q("SELECT camera_id FROM protect_cameras"), "rules": q("SELECT rule_id FROM protect_rules"),
               "alerts": q("SELECT alert_id FROM protect_alerts"), "fk": len(con.execute("PRAGMA foreign_key_check").fetchall()),
               "cleanup_logs": len(q("SELECT log_id FROM audit_logs WHERE action = 'DEMO_DATA_CLEANUP'"))}
        con.close()
        return out

    def test_dry_run_changes_nothing_and_apply_removes_only_the_targets(self):
        sys.path.insert(0, str(ROOT / "scripts"))
        import cleanup_demo_data as C

        root = self._seed()
        before = self._counts(root)
        self.assertIn("INV-2026-HQ-0941", before["cases"])
        C.main(["--root", str(root)])
        self.assertEqual(self._counts(root), before, "a dry run must not change anything")
        with self.assertRaises(SystemExit):
            C.main(["--root", str(root), "--apply"])          # no backup folder -> refused
        backup = root / "cleanup_backup"
        backup.mkdir()
        C.main(["--root", str(root), "--apply", "--backup-dir", str(backup)])
        after = self._counts(root)
        self.assertEqual(after["cases"], ["INV-KEEP-01"])
        self.assertEqual(after["sources"], ["SRC-KEEP"])
        self.assertEqual(after["cameras"], ["CAM-SIM-01"])
        self.assertEqual(after["rules"], ["RULE-SIM-01"])
        self.assertEqual(after["alerts"], [])
        self.assertEqual(after["fk"], 0)
        self.assertEqual(after["cleanup_logs"], 1)
        record = json.loads((backup / "cleanup_record.json").read_text(encoding="utf-8"))
        self.assertIn("SRC-DEMO", record["ids"]["sources"])
        self.assertNotIn("SRC-KEEP", record["ids"]["sources"])


if __name__ == "__main__":
    import unittest

    unittest.main()
