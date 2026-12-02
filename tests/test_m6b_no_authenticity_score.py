"""The authenticity audit reports the assessment, never an invented "authenticity score".

Before: run_authenticity_audit returned 100/70/40 depending on the assessment, and the unified
forensic report said "Authenticity score=100" for a recording with no anomaly, which reads as
proof of authenticity.
"""
from __future__ import annotations

import io
import sys
import tempfile
import uuid
from pathlib import Path
from unittest.mock import patch

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from tests.helpers import TempDatabaseCase  # noqa: E402  (must come before core.config)

import cv2  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from services.forensics import authenticity  # noqa: E402
from services.forensics.unified_orchestrator import run_unified_forensic_examination  # noqa: E402
from services.media.intake import register_upload  # noqa: E402
from storage import db_manager  # noqa: E402


class _Upload(io.BytesIO):
    def __init__(self, name: str, data: bytes):
        super().__init__(data)
        self.name, self._data, self.size = name, data, len(data)
        self.file_id = f"{name}_{uuid.uuid4().hex[:6]}"

    def getvalue(self) -> bytes:
        return self._data


def _mp4(frames: int = 12) -> bytes:
    with tempfile.NamedTemporaryFile(suffix=".mp4", delete=False) as tf:
        p = Path(tf.name)
    try:
        vw = cv2.VideoWriter(str(p), cv2.VideoWriter_fourcc(*"mp4v"), 5.0, (160, 120))
        for i in range(frames):
            img = np.full((120, 160, 3), (40, 80, 150), dtype=np.uint8)
            cv2.putText(img, f"{uuid.uuid4().hex[:4]}-{i}", (10, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 2)
            vw.write(img)
        vw.release()
        return p.read_bytes()
    finally:
        p.unlink(missing_ok=True)


class AuthenticityScoreTests(TempDatabaseCase):
    def setUp(self):
        super().setUp()
        self.case = db_manager.create_investigation("Auth Score Case")["investigation_id"]
        res = register_upload(_Upload("auth_cam.mp4", _mp4()), "CCTV", investigation_id=self.case)
        self.assertEqual(res.status, "registered")
        self.source = res.source

    def test_no_numeric_score_for_any_assessment(self):
        for assessment in ("NO_ANOMALY", "POTENTIAL_TAMPERING", "HIGH_CONCERN", "INCONCLUSIVE"):
            exam = {"sha256_at_intake": self.source["sha256_hash"], "assessment": assessment,
                    "assessment_reason": "test", "hash_status": "MATCH", "summary": {}}
            with self.subTest(assessment=assessment), \
                    patch("services.forensics.examination.submit_file", return_value="FX-TEST"), \
                    patch("services.forensics.examination.wait_for"), \
                    patch("storage.forensic_store.get_examination", return_value=exam), \
                    patch("storage.forensic_store.get_findings", return_value=pd.DataFrame()):
                rep = authenticity.run_authenticity_audit(self.source["file_path"], self.source["source_id"],
                                                          investigation_id=self.case)
                self.assertEqual(rep["status"], assessment, "control: the assessment is still reported")
                self.assertIsNone(rep["authenticity_score"])

    def test_unified_report_does_not_present_a_score(self):
        rep = run_unified_forensic_examination(self.source["source_id"], force_reexamine=True)
        auth = next(t for t in rep["tests"] if t["test_key"] == "DF_AUTH_SCREEN")
        self.assertNotIn("score", auth["summary"].lower())
        self.assertIn("does not prove", auth["summary"])


if __name__ == "__main__":
    import unittest

    unittest.main()
