"""AUD-VAD / AUD-LID: speech regions and per-region language, with the installed models only.

Known answer: two synthetic English sentences (Windows text-to-speech) placed after 2 s, between
3 s and before 2 s of silence. Skipped where the Windows voice or the tiny Whisper model is missing.
"""
from __future__ import annotations

import sys
import tempfile
import unittest
import wave
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from tests.helpers import TempDatabaseCase  # noqa: E402  (must come before core.config)

import numpy as np  # noqa: E402
from streamlit.testing.v1 import AppTest  # noqa: E402

from services.audio import speech_regions as SR  # noqa: E402
from storage import db_manager  # noqa: E402
from tests.test_m7_speech_provenance import synthesise  # noqa: E402

TINY = ROOT / "models" / "whisper_tiny"


def _write_wav(path: Path, samples: np.ndarray) -> None:
    pcm = (np.clip(samples, -1, 1) * 32767).astype(np.int16)
    with wave.open(str(path), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(SR.SAMPLE_RATE)
        w.writeframes(pcm.tobytes())


def _build(folder: Path):
    """Silence 2 s, sentence A, silence 3 s, sentence B, silence 2 s. Returns (path, [(start, end) of A and B])."""
    from faster_whisper.audio import decode_audio

    parts, spans, t = [], [], 0.0
    silence = lambda s: np.zeros(int(s * SR.SAMPLE_RATE), dtype=np.float32)
    for n, (pause, text) in enumerate(((2.0, "The blue van stopped near the north gate at ten thirty."),
                                       (3.0, "Two people walked towards the market and did not come back."))):
        tts = folder / f"s{n}.wav"
        if not synthesise(tts, text):
            return None, None
        speech = decode_audio(str(tts), sampling_rate=SR.SAMPLE_RATE)
        parts += [silence(pause), speech]
        spans.append((t + pause, t + pause + len(speech) / SR.SAMPLE_RATE))
        t += pause + len(speech) / SR.SAMPLE_RATE
    parts.append(silence(2.0))
    out = folder / "two_sentences.wav"
    _write_wav(out, np.concatenate(parts))
    return out, spans


@unittest.skipUnless(TINY.is_dir(), "the tiny Whisper model is not installed")
class SpeechRegionTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = Path(tempfile.mkdtemp(prefix="speech_regions_"))
        cls.path, cls.spans = _build(cls.tmp)
        if cls.path is None:
            raise unittest.SkipTest("the Windows text-to-speech voice is not available")

    def test_two_sentences_give_two_regions_at_the_right_times(self):
        res = SR.find_speech_regions(self.path)
        regions = res["regions"]
        self.assertEqual(len(regions), 2, regions)
        # The text-to-speech file ends with about 0.7 s of its own silence, so a region ends inside its
        # sentence window rather than at the window's end.
        for region, (start, end) in zip(regions, self.spans):
            self.assertAlmostEqual(region["start_s"], start, delta=0.5)
            self.assertLessEqual(region["end_s"], end + 0.5)
            self.assertGreaterEqual(region["end_s"] - region["start_s"], 0.5 * (end - start), "covers the sentence")
        self.assertGreaterEqual(len(res["silences"]), 3, "leading, middle and trailing silence")
        self.assertLess(res["speech_s"], res["duration_s"] - 6.0, "the 7 s of silence are not counted as speech")

    def test_each_region_gets_whispers_language_and_probability(self):
        res = SR.add_region_languages(SR.find_speech_regions(self.path))
        self.assertEqual([r["language"] for r in res["regions"]], ["en", "en"])
        self.assertTrue(all(0.5 < r["language_probability"] <= 1.0 for r in res["regions"]))
        self.assertIn("tiny", res["language_model"])

    def test_silence_has_no_speech_region(self):
        quiet = self.tmp / "quiet.wav"
        _write_wav(quiet, np.random.default_rng(1).normal(0, 0.002, SR.SAMPLE_RATE * 5).astype(np.float32))
        res = SR.find_speech_regions(quiet)
        self.assertEqual(res["regions"], [])
        self.assertEqual(SR.languages_heard(res), [])

    def test_a_short_region_gets_no_language_guess(self):
        res = {"regions": [{"start_s": 0.0, "end_s": 0.6, "duration_s": 0.6}],
               "_audio": np.zeros(SR.SAMPLE_RATE, dtype=np.float32)}
        SR.add_region_languages(res)
        self.assertEqual((res["regions"][0]["language"], res["regions"][0]["language_note"]),
                         (None, "too short to tell"))


@unittest.skipUnless(TINY.is_dir(), "the tiny Whisper model is not installed")
class SpeechRegionPageTests(TempDatabaseCase):
    def test_find_speech_regions_on_the_audio_page(self):
        tmp = Path(self._saved_env["tmp_root"])
        path, _ = _build(tmp)
        if path is None:
            self.skipTest("the Windows text-to-speech voice is not available")
        case = db_manager.create_investigation("VAD Case")["investigation_id"]
        db_manager.save_source_record("SRC-VAD-1", path.name, str(path), "Audio", camera_id="AUD-V1",
                                      sha256_hash=SR._sha256(path), investigation_id=case)
        at = AppTest.from_file(str(ROOT / "app.py"), default_timeout=300)
        at.session_state["active_investigation_id"] = case
        at.run()
        at.switch_page("ui/pages/audio_analysis.py").run()
        at.selectbox(key=f"select_whisper_size_{case}").set_value("tiny").run()
        at.button(key=f"btn_speech_regions_{case}").click().run()
        self.assertEqual([e.value.split("\n")[0] for e in at.exception], [])
        saved = SR.read_speech_regions("SRC-VAD-1")
        self.assertEqual(len(saved["regions"]), 2)
        self.assertIn("Speech regions: two_sentences.wav (2 found)", [e.label for e in at.expander])
        logs = db_manager.get_audit_logs(limit=None)
        self.assertIn("Found speech regions", logs[logs["entity_id"] == "SRC-VAD-1"]["action"].tolist())


if __name__ == "__main__":
    unittest.main()
