"""Every page renders for every investigation in a COPY of the real databases and stored results.

Most tests use empty temporary databases, so a crash that only real data triggers went unnoticed:
DEF-EVAL-01 (the Evaluation page failed on a glTF validator report stored under
outputs/evaluation/). This test works on copies only: the four databases are copied by
isolate_real_database(), and outputs/evaluation is copied into the isolated output folder.
"""
from __future__ import annotations

import re
import shutil
import sys
import unittest
from pathlib import Path
from unittest.mock import patch

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from tests.helpers import isolate_real_database, restore_real_database  # noqa: E402

from core import config  # noqa: E402

_REAL_EVALUATION = Path(config.OUTPUT_DIR) / "evaluation"


def setUpModule():
    isolate_real_database()


def tearDownModule():
    restore_real_database()


class AllPagesWithRealDataTests(unittest.TestCase):
    def test_every_page_renders_for_every_investigation(self):
        from streamlit.testing.v1 import AppTest

        from evaluation import results as R
        from storage import db_manager

        self.assertNotEqual(Path(config.OUTPUT_DIR).resolve(), _REAL_EVALUATION.parent.resolve(), "isolated")
        copy = Path(config.OUTPUT_DIR) / "evaluation"
        if _REAL_EVALUATION.is_dir():
            shutil.copytree(_REAL_EVALUATION, copy, dirs_exist_ok=True,
                            ignore=shutil.ignore_patterns("*.mp4", "*.glb", "*.png", "*.jpg"))
        pages = re.findall(r'page\("(ui/pages/[a-z_0-9]+\.py)"', (ROOT / "app.py").read_text(encoding="utf-8"))
        self.assertGreater(len(pages), 20, "control: the navigation was read")
        cases = [c["investigation_id"] for c in db_manager.get_investigations()] + [None]
        failures = []
        with patch.object(R, "RESULTS_DIR", copy):
            for case in cases:
                at = AppTest.from_file(str(ROOT / "app.py"), default_timeout=600)
                if case:
                    at.session_state["active_investigation_id"] = case
                at.run()
                for page in pages:
                    at.switch_page(page).run()
                    for e in at.exception:
                        failures.append(f"{case or '(none)'} {page}: {e.value.splitlines()[0][:120]}")
        self.assertEqual(failures, [])


if __name__ == "__main__":
    unittest.main()
