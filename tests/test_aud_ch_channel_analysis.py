"""AUD-CH: stereo / multichannel layout measured per channel (no downmix), on synthetic recordings."""
from __future__ import annotations

import hashlib
import sys
import wave
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from tests.helpers import TempDatabaseCase  # noqa: E402  (must come before core.config)

from services.audio import channel_analysis as CH  # noqa: E402
from storage import db_manager  # noqa: E402

SR = 16000


def _wav(path: Path, channels: np.ndarray) -> Path:
    data = (np.clip(channels, -1, 1) * 32000).astype(np.int16)
    with wave.open(str(path), "wb") as w:
        w.setnchannels(data.shape[0])
        w.setsampwidth(2)
        w.setframerate(SR)
        w.writeframes(data.T.copy().tobytes())
    return path


class ChannelAnalysisTests(TempDatabaseCase):
    def setUp(self):
        super().setUp()
        self.tmp = Path(self._saved_env["tmp_root"])
        t = np.arange(SR * 4) / SR
        self.tone = 0.3 * np.sin(2 * np.pi * 220 * t)
        self.t = t

    def _obs(self, name, chans):
        return {p["channels"]: p["observation"] for p in CH.analyse_channels(str(_wav(self.tmp / name, chans)))["pairs"]}

    def test_layouts_are_recognised(self):
        call = np.stack([self.tone * (self.t < 2), 0.3 * np.sin(2 * np.pi * 330 * self.t) * (self.t >= 2)])
        self.assertIn("one source per channel", self._obs("call.wav", call)["1-2"])
        self.assertIn("dual mono", self._obs("dual.wav", np.stack([self.tone, self.tone]))["1-2"])
        self.assertIn("phase-inverted", self._obs("inv.wav", np.stack([self.tone, -self.tone]))["1-2"])
        res = CH.analyse_channels(str(_wav(self.tmp / "dead.wav", np.stack([self.tone, np.zeros_like(self.tone)]))))
        self.assertIn("Channel 2 is silent throughout.", res["layout_observations"])
        self.assertNotIn("speaker", " ".join(p["observation"] for p in res["pairs"]).lower())

    def test_the_original_is_unchanged(self):
        p = _wav(self.tmp / "orig.wav", np.stack([self.tone, self.tone]))
        before = hashlib.sha256(p.read_bytes()).hexdigest()
        CH.analyse_channels(str(p))
        self.assertEqual(hashlib.sha256(p.read_bytes()).hexdigest(), before)

    def test_audio_page_panel(self):
        from streamlit.testing.v1 import AppTest

        case = db_manager.create_investigation("Channels")["investigation_id"]
        p = _wav(self.tmp / "callrec.wav", np.stack([self.tone * (self.t < 2), self.tone * (self.t >= 2)]))
        db_manager.save_source_record("SRC-CH1", p.name, str(p), "Audio", camera_id="MIC-CH1",
                                      sha256_hash=hashlib.sha256(p.read_bytes()).hexdigest(), investigation_id=case)
        at = AppTest.from_file(str(ROOT / "app.py"), default_timeout=180)
        at.session_state["active_investigation_id"] = case
        at.run()
        at.switch_page("ui/pages/audio_analysis.py").run()
        at.button(key="btn_audio_channels_SRC-CH1").click().run()
        self.assertEqual([e.value.splitlines()[0] for e in at.exception], [])
        self.assertEqual([e.value for e in at.error], [])
        self.assertTrue(any("observation" in d.value.columns for d in at.dataframe))


if __name__ == "__main__":
    import unittest

    unittest.main()
