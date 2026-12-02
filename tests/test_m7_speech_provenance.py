"""Milestone 7 (first batch): which Whisper model ran, word timings, investigator vocabulary.

Temporary databases and folders only (TempDatabaseCase). The speech test synthesises a sentence
with the local Windows text-to-speech voice (labelled synthetic) and transcribes it with the
installed Faster-Whisper tiny model on the CPU. It is skipped when either is unavailable, and it
never downloads a model.
"""

from __future__ import annotations

import hashlib
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from tests.helpers import TempDatabaseCase  # noqa: E402  (must come before core.config)

from streamlit.testing.v1 import AppTest  # noqa: E402

from services.audio import whisper_transcriber as WT  # noqa: E402
from storage import db_manager  # noqa: E402

SENTENCE = "Officer Zygmunt Kowalczyk reached Wexford quay at nine in the evening."
VOCABULARY = ["Zygmunt", "Kowalczyk", "Wexford"]


def synthesise(path: Path, text: str) -> bool:
    """Write text-to-speech audio with the Windows voice; False if unavailable."""
    quote = lambda value: str(value).replace("'", "''")   # PowerShell single-quoted string
    script = ("Add-Type -AssemblyName System.Speech; $s = New-Object System.Speech.Synthesis.SpeechSynthesizer; "
              f"$s.Rate = -1; $s.SetOutputToWaveFile('{quote(path)}'); $s.Speak('{quote(text)}'); $s.Dispose()")
    try:
        subprocess.run(["powershell", "-NoProfile", "-Command", script], check=True, capture_output=True, timeout=60)
    except (OSError, subprocess.SubprocessError):
        return False
    return path.is_file() and path.stat().st_size > 10_000


class ModelResolutionTests(unittest.TestCase):
    def _root(self, *installed):
        tmp = Path(tempfile.mkdtemp(prefix="whisper_root_"))
        for size in installed:
            (tmp / "models" / f"whisper_{size}").mkdir(parents=True)
        return patch.object(WT, "ROOT", tmp), tmp

    def test_an_uninstalled_size_runs_tiny_and_says_so(self):
        p, tmp = self._root("tiny")
        with p:
            self.assertEqual(WT.resolve_whisper_model("base"), ("tiny", str(tmp / "models" / "whisper_tiny")))
            self.assertEqual(WT.model_in_use("base"), "tiny (requested base; only tiny is installed)")
            self.assertEqual(WT.model_in_use("tiny"), "tiny")

    def test_an_installed_size_runs_as_requested(self):
        p, tmp = self._root("tiny", "base")
        with p:
            self.assertEqual(WT.resolve_whisper_model("base"), ("base", str(tmp / "models" / "whisper_base")))
            self.assertEqual(WT.model_in_use("base"), "base")

    def test_vocabulary_is_cleaned(self):
        self.assertEqual(WT.clean_vocabulary([" Wexford ", "wexford", "", "Kowalczyk  quay"]),
                         ["Wexford", "Kowalczyk quay"])


@unittest.skipUnless((ROOT / "models" / "whisper_tiny").is_dir(), "the local Faster-Whisper tiny model is not installed")
class SyntheticSpeechTests(TempDatabaseCase):
    @classmethod
    def setUpClass(cls):
        cls.audio_dir = Path(tempfile.mkdtemp(prefix="tts_"))
        cls.wav = cls.audio_dir / "synthetic_statement.wav"
        if not synthesise(cls.wav, SENTENCE):
            raise unittest.SkipTest("Windows text-to-speech is not available")

    def setUp(self):
        super().setUp()
        self.assertTrue(str(WT.AUDIO_EVIDENCE_DIR).startswith(str(self._saved_env["tmp_root"])))

    def _run(self, vocabulary=None):
        seen = {}
        real = WT.WhisperModel.transcribe

        def spy(model, *args, **kwargs):
            if kwargs.get("task") == "transcribe":
                seen.update(kwargs)
            return real(model, *args, **kwargs)

        with patch.object(WT.WhisperModel, "transcribe", spy):
            rows = WT.transcribe_and_translate_audio(str(self.wav), "SRC-TTS-1", self.wav.name, model_size="tiny",
                                                     vocabulary=vocabulary)
        return rows, seen

    def test_word_timings_are_saved_and_tied_to_the_audio(self):
        rows, seen = self._run()
        self.assertTrue(rows, "control: the synthetic sentence was transcribed")
        self.assertTrue(seen.get("word_timestamps"))
        timings = WT.read_word_timings("SRC-TTS-1")
        self.assertEqual(timings["audio_sha256"], hashlib.sha256(self.wav.read_bytes()).hexdigest())
        self.assertEqual(timings["model"], "tiny")
        words = [w for seg in timings["segments"] for w in seg["words"]]
        self.assertGreater(len(words), 5)
        for seg in timings["segments"]:
            for w in seg["words"]:
                self.assertLessEqual(w["start"], w["end"])
                self.assertTrue(0.0 <= w["probability"] <= 1.0)
        by_id = {seg["observation_id"]: seg for seg in timings["segments"]}
        for row in rows:
            seg_words = by_id[row["Observation ID"]]["words"]
            expected = round(sum(w["probability"] for w in seg_words) / len(seg_words), 3)
            self.assertAlmostEqual(row["Confidence"], expected, places=2)   # mean word probability
        self.assertEqual(list(WT.AUDIO_EVIDENCE_DIR.glob("*.tracepart")), [])

    def test_vocabulary_is_passed_to_whisper_and_recorded(self):
        _, without = self._run()
        self.assertIsNone(without.get("hotwords"))
        rows, seen = self._run(VOCABULARY)
        self.assertEqual(seen.get("hotwords"), ", ".join(VOCABULARY))
        self.assertEqual(WT.read_word_timings("SRC-TTS-1")["vocabulary"], VOCABULARY)
        text = " ".join(r["Original Transcript"] for r in rows)
        print(f"\n[synthetic speech, tiny model] with vocabulary: {text!r}")


class AudioPageProvenanceTests(TempDatabaseCase):
    def test_the_audit_trail_names_the_model_that_actually_ran(self):
        case = db_manager.create_investigation("Audio Case")["investigation_id"]
        wav = Path(self._saved_env["tmp_root"]) / "a.wav"
        wav.write_bytes(b"RIFF0000WAVEfmt ")
        db_manager.save_source_record("SRC-AUD-1", "a.wav", str(wav), "Audio", camera_id="MIC-1",
                                      sha256_hash="ab" * 32, investigation_id=case)
        with patch.object(WT, "transcribe_and_translate_audio", lambda **kw: []), \
                patch.object(WT, "resolve_whisper_model", lambda size: ("tiny", None)):
            at = AppTest.from_file(str(ROOT / "app.py"), default_timeout=180)
            at.session_state["active_investigation_id"] = case
            at.run()
            at.switch_page("ui/pages/audio_analysis.py").run()
            self.assertIn("Model that will run: Whisper tiny (requested base; only tiny is installed).",
                          [c.value for c in at.caption])
            next(t for t in at.text_input if t.label.startswith("Investigator vocabulary")).set_value("Wexford, Kowalczyk")
            at.run()
            next(b for b in at.button if b.label == "Transcribe").click().run()
        logs = db_manager.get_audit_logs(limit=None)
        details = list(logs[logs["action"] == "Ran speech transcription"]["details"])
        self.assertEqual(len(details), 1)
        self.assertIn("model tiny (requested base; only tiny is installed)", details[0])
        self.assertIn("vocabulary: Wexford, Kowalczyk", details[0])


if __name__ == "__main__":
    unittest.main()
