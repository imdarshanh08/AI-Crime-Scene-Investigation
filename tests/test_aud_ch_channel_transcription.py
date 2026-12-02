"""AUD-CH part 2: each channel of a dual-channel recording is extracted as a derivative and transcribed on its own,
with channel-specific segment IDs and word-timing files (channels never overwrite each other)."""
from __future__ import annotations

import hashlib
import json
import sys
import wave
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from tests.helpers import TempDatabaseCase  # noqa: E402  (must come before core.config)

from services.audio import channel_analysis as CH  # noqa: E402
from services.audio import whisper_transcriber as WT  # noqa: E402

SR = 16000


class _Whisper:
    """Stands in for faster-whisper: one English segment at 0.5-1.5 s."""

    def transcribe(self, path, **kw):
        seg = SimpleNamespace(start=0.5, end=1.5, text=" hello", avg_logprob=-0.2,
                              words=[SimpleNamespace(word=" hello", start=0.5, end=1.0, probability=0.9)])
        return iter([seg]), SimpleNamespace(language="en", language_probability=0.99)


class ChannelTranscriptionTests(TempDatabaseCase):
    def setUp(self):
        super().setUp()
        tmp = Path(self._saved_env["tmp_root"])
        t = np.arange(SR * 2) / SR
        left, right = 0.3 * np.sin(2 * np.pi * 220 * t), 0.2 * np.sin(2 * np.pi * 440 * t)
        self.orig = tmp / "call.wav"
        with wave.open(str(self.orig), "wb") as w:
            w.setnchannels(2)
            w.setsampwidth(2)
            w.setframerate(SR)
            w.writeframes((np.stack([left, right]).T * 32000).astype(np.int16).tobytes())
        self.out = tmp / "channels"

    def test_extraction_is_a_traceable_derivative(self):
        before = hashlib.sha256(self.orig.read_bytes()).hexdigest()
        d1 = CH.extract_channel_wav(str(self.orig), 1, self.out, "SRC-CALL")
        d2 = CH.extract_channel_wav(str(self.orig), 2, self.out, "SRC-CALL")
        self.assertEqual(hashlib.sha256(self.orig.read_bytes()).hexdigest(), before, "original unchanged")
        self.assertNotEqual(d1["path"], d2["path"])
        prov = json.loads(Path(d1["path"]).with_suffix(".provenance.json").read_text(encoding="utf-8"))
        self.assertEqual((prov["original_sha256"], prov["channel"]), (before, 1))
        self.assertEqual(prov["derivative_sha256"], hashlib.sha256(Path(d1["path"]).read_bytes()).hexdigest())
        with wave.open(d1["path"]) as w:
            self.assertEqual(w.getnchannels(), 1)
        with self.assertRaises(ValueError):
            CH.extract_channel_wav(str(self.orig), 3, self.out, "SRC-CALL")

    def test_channels_get_their_own_ids_and_timing_files(self):
        with mock.patch.object(WT, "load_whisper_engine", return_value=_Whisper()):
            rows = {}
            for ch in (1, 2):
                der = CH.extract_channel_wav(str(self.orig), ch, self.out, "SRC-CALL")
                rows[ch] = WT.transcribe_and_translate_audio(der["path"], "SRC-CALL", "call", model_size="tiny",
                                                             channel=ch)
            mono = WT.transcribe_and_translate_audio(str(self.orig), "SRC-CALL", "call", model_size="tiny")
        ids = {ch: r[0]["Observation ID"] for ch, r in rows.items()}
        self.assertNotEqual(ids[1], ids[2], "same time and index on two channels: different records")
        self.assertNotIn(mono[0]["Observation ID"], ids.values())
        self.assertTrue(rows[2][0]["Observation"].startswith("[Channel 2]"))
        self.assertFalse(mono[0]["Observation"].startswith("[Channel"), "without a channel nothing changes")
        for ch in (1, 2):
            self.assertEqual(json.loads(WT.word_timings_path(f"SRC-CALL_ch{ch}").read_text(encoding="utf-8"))["channel"], ch)
        self.assertIsNone(WT.read_word_timings("SRC-CALL")["channel"], "the mono file is separate")


if __name__ == "__main__":
    import unittest

    unittest.main()
