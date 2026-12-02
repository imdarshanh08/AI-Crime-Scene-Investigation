"""The Evaluation page survives non-result JSON files next to stored results.

Found by the page-timing measurement on a copy of the case data: a glTF validator report saved
under outputs/evaluation/reconstruction_3d_captures/ was read as a benchmark result and the page
crashed with KeyError: 'suite' for everyone with that data.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path
from unittest.mock import patch

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from tests.helpers import TempDatabaseCase  # noqa: E402  (must come before core.config)

from streamlit.testing.v1 import AppTest  # noqa: E402

from evaluation import results as R  # noqa: E402
from storage import db_manager  # noqa: E402


class EvaluationResultsTests(TempDatabaseCase):
    def setUp(self):
        super().setUp()
        self.dir = Path(self._saved_env["tmp_root"]) / "evaluation_results"
        (self.dir / "example_suite").mkdir(parents=True)
        (self.dir / "reconstruction_3d_captures").mkdir(parents=True)
        # A suite the page lists only in its run history (the detection tab needs full detection metrics).
        (self.dir / "example_suite" / "run1.json").write_text(json.dumps(
            {"suite": "example_suite", "measured_at": "2026-11-18T10:00:00", "dataset": {"name": "coco128"},
             "metrics": {}}), encoding="utf-8")
        self.validator = self.dir / "reconstruction_3d_captures" / "gltf_validator_RECON3D-X.json"
        self.validator.write_text(json.dumps({"file": "scene.glb", "errors": 0, "warnings": 16}), encoding="utf-8")
        (self.dir / "example_suite" / "broken.json").write_text("{not json", encoding="utf-8")

    def test_only_benchmark_results_are_listed_and_other_files_are_kept(self):
        with patch.object(R, "RESULTS_DIR", self.dir):
            listed = R.list_results()
        self.assertEqual([r["suite"] for r in listed], ["example_suite"], "control: the real result is listed")
        self.assertTrue(self.validator.is_file(), "the validator report is left in place")

    def test_evaluation_page_renders_with_the_validator_report_present(self):
        case = db_manager.create_investigation("Eval Case")["investigation_id"]
        with patch.object(R, "RESULTS_DIR", self.dir):
            at = AppTest.from_file(str(ROOT / "app.py"), default_timeout=180)
            at.session_state["active_investigation_id"] = case
            at.run()
            at.switch_page("ui/pages/evaluation.py").run()
            self.assertEqual([e.value.split("\n")[0] for e in at.exception], [])
            self.assertIn("run1.json", " ".join(f.value.to_csv(index=False) for f in at.dataframe), "control")


if __name__ == "__main__":
    import unittest

    unittest.main()
