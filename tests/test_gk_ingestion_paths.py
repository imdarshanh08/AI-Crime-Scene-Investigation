"""Gatekeeper on the remaining ingestion paths: speech transcription and document examination.

Registered evidence whose file no longer matches its intake SHA-256 is refused before any processing;
a matching file is processed; an unregistered path (voice dictation, test audio) is not evidence and
is not gated, as for video detection.
"""
from __future__ import annotations

import hashlib
import sys
import wave
from pathlib import Path
from unittest import mock

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from tests.helpers import TempDatabaseCase  # noqa: E402  (must come before core.config)

from services.audio import whisper_transcriber as WT  # noqa: E402
from services.forensics import document_forensics as DOC  # noqa: E402
from storage import db_manager  # noqa: E402


class _StopBeforeModel(Exception):
    pass


class IngestionGateTests(TempDatabaseCase):
    def setUp(self):
        super().setUp()
        self.tmp = Path(self._saved_env["tmp_root"])
        self.case = db_manager.create_investigation("Gate Paths")["investigation_id"]

    def _register(self, sid, path, modality, good=True):
        sha = hashlib.sha256(path.read_bytes()).hexdigest() if good else "0" * 64
        db_manager.save_source_record(sid, path.name, str(path), modality, camera_id=f"CAM-{sid}", sha256_hash=sha,
                                      investigation_id=self.case)

    def _wav(self, name):
        p = self.tmp / name
        with wave.open(str(p), "wb") as w:
            w.setnchannels(1)
            w.setsampwidth(2)
            w.setframerate(16000)
            w.writeframes((np.sin(np.arange(16000) / 8) * 3000).astype(np.int16).tobytes())
        return p

    def _transcribe(self, path, sid):
        # Stop where the model would load: the gate decision has been made by then.
        with mock.patch.object(WT, "load_whisper_engine", side_effect=_StopBeforeModel()):
            WT.transcribe_and_translate_audio(str(path), sid, path.name, model_size="tiny")

    def test_transcription_refuses_registered_audio_that_no_longer_matches(self):
        wav = self._wav("changed.wav")
        self._register("SRC-GA1", wav, "Audio", good=False)
        with self.assertRaises(PermissionError):
            self._transcribe(wav, "SRC-GA1")

    def test_transcription_of_matching_or_unregistered_audio_goes_ahead(self):
        wav = self._wav("ok.wav")
        self._register("SRC-GA2", wav, "Audio")
        for sid in ("SRC-GA2", "VOICE-NOT-REGISTERED"):
            with self.subTest(source=sid):
                with self.assertRaises(_StopBeforeModel):
                    self._transcribe(wav, sid)

    def test_document_examination_refuses_mismatched_evidence(self):
        img = self.tmp / "pass.png"
        frame = np.full((120, 200, 3), 255, dtype=np.uint8)
        cv2.putText(frame, "VISITOR", (10, 60), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 0, 0), 2)
        cv2.imwrite(str(img), frame)
        self._register("SRC-GD1", img, "Photo", good=False)
        with self.assertRaises(PermissionError):
            DOC.process_document_artifact(str(img), "SRC-GD1", "VISITOR", investigation_id=self.case)
        img2 = self.tmp / "pass2.png"
        cv2.imwrite(str(img2), frame)
        self._register("SRC-GD2", img2, "Photo")
        res = DOC.process_document_artifact(str(img2), "SRC-GD2", "VISITOR", investigation_id=self.case)
        self.assertTrue(res, "a matching document is examined")


if __name__ == "__main__":
    import unittest

    unittest.main()
