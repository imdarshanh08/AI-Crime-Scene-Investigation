"""X-TIME / AV-SYNC: clock offset between two recordings from shared sounds (proposed, never automatic)."""
from __future__ import annotations

import sys
import unittest
import wave
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from tests.helpers import TempDatabaseCase  # noqa: E402  (must come before core.config)

import numpy as np  # noqa: E402

from services.audio import av_alignment as AV  # noqa: E402
from storage import db_manager  # noqa: E402

RATE = AV.RATE


def _scene(seconds, seed):
    """Background noise with sound bursts at random times (a door, steps, a shout...)."""
    rng = np.random.default_rng(seed)
    x = rng.normal(0, 0.01, int(seconds * RATE))
    for t in np.cumsum(rng.exponential(0.5, int(seconds * 3))):
        i = int(t * RATE)
        if i + 480 >= len(x):
            break
        x[i:i + 480] += rng.normal(0, 0.4, 480) * np.exp(-np.arange(480) / 120)
    return x.astype(np.float32)


def _shifted(scene, start_s, end_s, seed, gain=0.5):
    rng = np.random.default_rng(seed)
    part = scene[int(start_s * RATE):int(end_s * RATE)] * gain
    return (part + rng.normal(0, 0.01, len(part))).astype(np.float32)


def _wav(path, x):
    with wave.open(str(path), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(RATE)
        w.writeframes((np.clip(x, -1, 1) * 32767).astype(np.int16).tobytes())


class OffsetTests(unittest.TestCase):
    def test_known_offset_is_found_with_a_small_uncertainty(self):
        scene = _scene(60, 1)
        res = AV.estimate_offset(scene, _shifted(scene, 12.34, 50, 2))
        self.assertEqual(res["verdict"], "CLEAR")
        self.assertAlmostEqual(res["offset_s"], 12.34, delta=0.03)
        self.assertLessEqual(res["uncertainty_s"], 0.05)

    def test_a_recording_that_started_earlier_gives_a_negative_offset(self):
        scene = _scene(40, 3)
        other = np.concatenate([np.random.default_rng(4).normal(0, 0.01, 5 * RATE).astype(np.float32),
                                _shifted(scene, 0, 30, 5)])
        res = AV.estimate_offset(scene, other)
        self.assertEqual(res["verdict"], "CLEAR")
        self.assertAlmostEqual(res["offset_s"], -5.0, delta=0.03)

    def test_unrelated_or_too_short_recordings_give_no_proposal(self):
        res = AV.estimate_offset(_scene(40, 6), _scene(40, 7))
        self.assertEqual(res["verdict"], "WEAK")
        self.assertEqual(AV.estimate_offset(_scene(1, 8), _scene(40, 9))["verdict"], "TOO_SHORT")

    def test_proposed_start_on_the_reference_clock(self):
        self.assertEqual(AV.proposed_start("2026-11-28 10:00:00", 12.34), "2026-11-28 10:00:12.340")
        self.assertEqual(AV.proposed_start("2026-11-28 10:00:00", -5.0), "2026-11-28 09:59:55.000")
        self.assertIsNone(AV.proposed_start("", 3.0))
        self.assertIsNone(AV.proposed_start("not a time", 3.0))


class SettingsAlignmentTests(TempDatabaseCase):
    def test_estimate_then_accept_sets_the_start_and_audits_it(self):
        from streamlit.testing.v1 import AppTest

        tmp = Path(self._saved_env["tmp_root"])
        scene = _scene(60, 10)
        _wav(tmp / "ref.wav", scene)
        _wav(tmp / "phone.wav", _shifted(scene, 8.5, 50, 11))
        case = db_manager.create_investigation("Align Case")["investigation_id"]
        other_case = db_manager.create_investigation("Other Case")["investigation_id"]
        for sid, name, cam, c in (("SRC-REF", "ref.wav", "AUD-REF", case), ("SRC-PHONE", "phone.wav", "AUD-PHONE", case),
                                  ("SRC-ELSE", "ref.wav", "AUD-ELSE", other_case)):
            db_manager.save_source_record(sid, name, str(tmp / name), "Audio", camera_id=cam, sha256_hash=sid[-1] * 64,
                                          investigation_id=c)
        db_manager.update_source_metadata("SRC-REF", recorded_start="2026-11-28 10:00:00", investigation_id=case)

        at = AppTest.from_file(str(ROOT / "app.py"), default_timeout=300)
        at.session_state["active_investigation_id"] = case
        at.run()
        at.switch_page("ui/pages/settings.py").run()
        ref = at.selectbox(key=f"av_ref_{case}")
        self.assertFalse(any("AUD-ELSE" in o for o in ref.options), "another case's recording is never offered")
        ref.set_value(next(o for o in ref.options if "AUD-REF" in o)).run()
        at.selectbox(key=f"av_other_{case}").set_value(
            next(o for o in at.selectbox(key=f"av_other_{case}").options if "AUD-PHONE" in o)).run()
        at.button(key=f"btn_av_estimate_{case}").click().run()
        self.assertEqual([e.value.split("\n")[0] for e in at.exception], [])
        self.assertIsNone(db_manager.get_source_by_id("SRC-PHONE").get("recorded_start") or None, "not applied yet")
        at.button(key=f"btn_av_apply_{case}").click().run()
        self.assertEqual([e.value.split("\n")[0] for e in at.exception], [])
        start = db_manager.get_source_by_id("SRC-PHONE")["recorded_start"]
        self.assertTrue(start.startswith("2026-11-28 10:00:08.") or start.startswith("2026-11-28 10:00:09.0"), start)
        logs = db_manager.get_audit_logs(limit=None)
        self.assertIn("Recording aligned by sound", logs[logs["entity_id"] == "SRC-PHONE"]["action"].tolist())


if __name__ == "__main__":
    unittest.main()
