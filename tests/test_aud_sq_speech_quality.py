"""AUD-SQ: speech quality per speech region (SNR against the recording's silences, clipped share)."""
from __future__ import annotations

import math
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402

from services.audio import speech_regions as SR  # noqa: E402

RATE = SR.SAMPLE_RATE


def _signal(amplitude=0.3, noise=0.003, seed=0):
    rng = np.random.default_rng(seed)
    t = np.arange(4 * RATE) / RATE
    x = rng.normal(0, noise, len(t))
    x[RATE:3 * RATE] += amplitude * np.sin(2 * np.pi * 440 * t[RATE:3 * RATE])
    return np.clip(x, -1.0, 1.0).astype(np.float32)


REGIONS = lambda: [{"start_s": 1.0, "end_s": 3.0, "duration_s": 2.0}]  # noqa: E731
SILENCES = [{"start_s": 0.0, "end_s": 1.0}, {"start_s": 3.0, "end_s": 4.0}]


class SpeechQualityTests(unittest.TestCase):
    def test_snr_matches_the_known_signal_and_noise(self):
        regions = REGIONS()
        floor = SR.add_speech_quality(_signal(), regions, SILENCES)
        expected = 10 * math.log10((0.3 ** 2 / 2) / 0.003 ** 2)            # 37.0 dB
        self.assertAlmostEqual(regions[0]["snr_db"], expected, delta=0.5)
        self.assertEqual(regions[0]["clipped_pct"], 0.0)
        self.assertAlmostEqual(floor, 20 * math.log10(0.003), delta=0.5)   # about -50.5 dBFS

    def test_clipping_is_reported(self):
        regions = REGIONS()
        SR.add_speech_quality(_signal(amplitude=1.5), regions, SILENCES)
        self.assertGreater(regions[0]["clipped_pct"], 30.0)

    def test_no_measurable_noise_gives_no_number(self):
        for case, audio, silences in (("digital silence", _signal(noise=0.0), SILENCES),
                                      ("silence too short", _signal(), [{"start_s": 0.0, "end_s": 0.2}])):
            with self.subTest(case=case):
                regions = REGIONS()
                SR.add_speech_quality(audio, regions, silences)
                self.assertIsNone(regions[0]["snr_db"])

    @unittest.skipUnless((ROOT / "models" / "whisper_tiny").is_dir(), "the tiny Whisper model is not installed")
    def test_find_speech_regions_reports_quality_for_each_region(self):
        from tests.test_m7b_speech_regions import _build

        path, _ = _build(Path(tempfile.mkdtemp(prefix="aud_sq_")))
        if path is None:
            self.skipTest("the Windows text-to-speech voice is not available")
        res = SR.find_speech_regions(path)
        self.assertEqual(len(res["regions"]), 2, "control")
        self.assertTrue(all("snr_db" in r and "clipped_pct" in r for r in res["regions"]))
        self.assertIn("noise_floor_dbfs", res)


if __name__ == "__main__":
    unittest.main()
