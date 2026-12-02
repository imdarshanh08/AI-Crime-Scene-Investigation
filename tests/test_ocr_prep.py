"""OCR preparation: without the engine nothing changes and the record says no OCR ran; with an engine (stubbed here,
nothing is installed) every string keeps its method, version and region box."""
from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path
from unittest import mock

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from tests.helpers import TempDatabaseCase  # noqa: E402  (must come before core.config)

from services.forensics import document_forensics as DOC  # noqa: E402
from services.forensics import ocr_engine  # noqa: E402
from storage import db_manager  # noqa: E402


class OcrPrepTests(TempDatabaseCase):
    def setUp(self):
        super().setUp()
        self.case = db_manager.create_investigation("OCR prep")["investigation_id"]
        self.img = Path(self._saved_env["tmp_root"]) / "pass.png"
        frame = np.full((120, 240, 3), 255, dtype=np.uint8)
        cv2.putText(frame, "VISITOR", (10, 60), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 0, 0), 2)
        cv2.imwrite(str(self.img), frame)
        db_manager.save_source_record("SRC-OCR", self.img.name, str(self.img), "Photo", camera_id="PHOTO-OCR",
                                      sha256_hash=hashlib.sha256(self.img.read_bytes()).hexdigest(),
                                      investigation_id=self.case)

    def _meta(self, artifact_id):
        with db_manager.get_db_connection() as conn:
            return json.loads(conn.execute("SELECT metadata_json FROM document_artifacts WHERE artifact_id = ?",
                                           (artifact_id,)).fetchone()[0])

    def test_without_the_engine_the_record_says_no_ocr_ran(self):
        with mock.patch.object(ocr_engine, "available", return_value=False):
            res = DOC.process_document_artifact(str(self.img), "SRC-OCR", None, investigation_id=self.case)
            meta = self._meta(res["artifact_id"])
        self.assertEqual(meta["text_origin"], "segmentation_summary")
        self.assertEqual(meta["ocr_status"]["available"], "no")
        self.assertIn("approval", meta["ocr_status"]["reason"])

    def test_with_an_engine_text_keeps_method_and_regions(self):
        fake = {"text": "VISITOR", "lines": [{"text": "VISITOR", "box": [[10, 40], [150, 40], [150, 70], [10, 70]],
                                              "model_confidence": 0.93}],
                "method": ocr_engine.ENGINE, "version": "stub", "note": ocr_engine.NOTE}
        with mock.patch.object(ocr_engine, "available", return_value=True), \
                mock.patch.object(ocr_engine, "recognise", return_value=fake), \
                mock.patch.object(ocr_engine, "_version", return_value="stub"):
            res = DOC.process_document_artifact(str(self.img), "SRC-OCR", None, investigation_id=self.case)
            meta = self._meta(res["artifact_id"])
        self.assertEqual(res["extracted_text"], "VISITOR")
        self.assertTrue(meta["text_origin"].startswith("ocr:RapidOCR"))
        self.assertEqual(meta["ocr_lines"][0]["box"][0], [10, 40])
        self.assertEqual(meta["confidence_status"], "MODEL_SCORE")

    def test_investigator_text_still_wins(self):
        with mock.patch.object(ocr_engine, "available", return_value=True), \
                mock.patch.object(ocr_engine, "recognise", side_effect=AssertionError("must not run")):
            res = DOC.process_document_artifact(str(self.img), "SRC-OCR", "TYPED TEXT", investigation_id=self.case)
        self.assertEqual(self._meta(res["artifact_id"])["text_origin"], "investigator_transcription")


if __name__ == "__main__":
    import unittest

    unittest.main()
