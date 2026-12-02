"""Phase 0 Import-Safety and Complete 4-DB + Upload/Output Isolation Tests."""

from __future__ import annotations

import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from core import config
from tests.helpers import TempDatabaseCase


class Phase0ImportSafetyTests(unittest.TestCase):
    def test_import_db_manager_and_helpers_has_no_db_side_effect(self):
        with tempfile.TemporaryDirectory(prefix="phase0_no_side_effect_") as td:
            td_path = Path(td)
            sentinel_master = td_path / "never_created_master.db"
            sentinel_up = td_path / "never_created_up"
            sentinel_out = td_path / "never_created_out"
            env = dict(os.environ)
            env["TRACE_AI_UPLOAD_DIR"] = str(sentinel_up)
            env["TRACE_AI_OUTPUT_DIR"] = str(sentinel_out)
            env["TRACE_AI_DATABASE_DIR"] = str(td_path / "never_created_db")
            env["TRACE_AI_MASTER_DB"] = str(sentinel_master)
            proc = subprocess.run(
                [
                    sys.executable,
                    "-c",
                    "import tests.helpers, storage.db_manager; print('IMPORT_OK')",
                ],
                cwd=str(ROOT),
                env=env,
                capture_output=True,
                text=True,
                check=True,
            )
            self.assertIn("IMPORT_OK", proc.stdout)
            self.assertFalse(sentinel_master.exists())
            self.assertFalse(sentinel_up.exists())
            self.assertFalse(sentinel_out.exists())

    def test_import_report_generator_has_no_dir_side_effect_and_respects_env(self):
        with tempfile.TemporaryDirectory(prefix="phase0_rpt_no_side_effect_") as td:
            td_path = Path(td)
            sentinel_out = td_path / "never_created_out"
            env = dict(os.environ)
            env["TRACE_AI_OUTPUT_DIR"] = str(sentinel_out)
            proc = subprocess.run(
                [
                    sys.executable,
                    "-c",
                    "from services.reports import report_generator; print(report_generator.REPORTS_DIR)",
                ],
                cwd=str(ROOT),
                env=env,
                capture_output=True,
                text=True,
                check=True,
            )
            expected_reports = str((sentinel_out / "reports").resolve())
            self.assertEqual(str(Path(proc.stdout.strip()).resolve()), expected_reports)
            self.assertFalse(sentinel_out.exists())


class Phase0FullIsolationTests(TempDatabaseCase):
    def test_all_four_dbs_and_dirs_isolated(self):
        from services.correlation import cross_camera_linking, cross_modal_correlation
        from services.events import event_reconstruction
        from storage import db_manager

        tmp_root = self._saved_env["tmp_root"]
        self.assertTrue(str(db_manager.MASTER_DB_PATH).startswith(str(tmp_root)))
        self.assertTrue(str(event_reconstruction.DATABASE_PATH).startswith(str(tmp_root)))
        self.assertTrue(str(cross_camera_linking.DATABASE).startswith(str(tmp_root)))
        self.assertTrue(str(cross_modal_correlation.GRAPH_DB_PATH).startswith(str(tmp_root)))
        self.assertTrue(str(config.UPLOAD_DIR).startswith(str(tmp_root)))
        self.assertTrue(str(config.OUTPUT_DIR).startswith(str(tmp_root)))

        # Write to all 4 temporary DBs and temp dirs
        db_manager.create_investigation(title="Temp Phase0 Case", investigation_id="INV-TMP-P0")
        event_reconstruction.initialise_database()
        cross_camera_linking.initialise_database()
        cross_modal_correlation.initialise_correlation_database()
        (config.UPLOAD_DIR / "tmp_upload.txt").write_text("temp", encoding="utf-8")
        (config.OUTPUT_DIR / "tmp_output.txt").write_text("temp", encoding="utf-8")

        self.assertIsNotNone(db_manager.get_investigation("INV-TMP-P0"))
        self.assertTrue(event_reconstruction.DATABASE_PATH.is_file())
        self.assertTrue(cross_camera_linking.DATABASE.is_file())
        self.assertTrue(cross_modal_correlation.GRAPH_DB_PATH.is_file())

    def test_service_output_dirs_never_point_to_real_project_paths(self):
        from services.audio import acoustic_forensics
        from services.forensics import authenticity, document_forensics, enhancement_studio, image_forensics
        from services.protect import protect_engine
        from services.reconstruction import blender_scene_compiler
        from services.reports import report_generator

        real_uploads = str((ROOT / "uploads").resolve())
        real_outputs = str((ROOT / "outputs").resolve())
        tmp_root = str(self._saved_env["tmp_root"].resolve())
        for p in (
            config.UPLOAD_DIR,
            config.OUTPUT_DIR,
            authenticity.AUTHENTICITY_DIR,
            image_forensics.AUTHENTICITY_DIR,
            acoustic_forensics.ACOUSTIC_DIR,
            document_forensics.DOCUMENTS_DIR,
            enhancement_studio.ENHANCED_MEDIA_DIR,
            protect_engine.PROTECT_DIR,
            blender_scene_compiler.SCENES_DIR,
            report_generator.REPORTS_DIR,
        ):
            rp = str(Path(p).resolve())
            self.assertTrue(rp.startswith(tmp_root), f"Path escaped tmp_root: {rp}")
            self.assertFalse(rp.startswith(real_uploads), f"Path points to real uploads: {rp}")
            self.assertFalse(rp.startswith(real_outputs), f"Path points to real outputs: {rp}")


if __name__ == "__main__":
    unittest.main()
