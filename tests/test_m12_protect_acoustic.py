"""PROTECT simulation acoustic alerts (PRO-AC) and rule-based sound labels without invented confidence.

Temporary databases and folders only (TempDatabaseCase). The detector and the audio track are
stand-ins (a fake YOLO model and a synthetic waveform with one impulse); the sound-event rules,
the risk scorer and alert creation are the real code.
"""

from __future__ import annotations

import json
import sys
import unittest
from pathlib import Path
from unittest.mock import patch

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from tests.helpers import TempDatabaseCase  # noqa: E402  (must come before core.config)

import cv2  # noqa: E402
import numpy as np  # noqa: E402

from services.audio import acoustic_forensics as AF  # noqa: E402
from services.protect import protect_engine as PE  # noqa: E402
from services.protect import threat_engine as TE  # noqa: E402
from storage import db_manager  # noqa: E402

SR = 16000


def impulse_wave() -> np.ndarray:
    wave = (0.05 * np.sin(2 * np.pi * 440 * np.linspace(0, 2.0, 2 * SR))).astype(np.float32)
    wave[SR // 2: SR // 2 + 80] += 0.85      # one sharp, fast-rising transient at 0.5 s
    return wave


class _NoDetections:
    names = {0: "person"}

    def track(self, *args, **kwargs):
        class _R:
            boxes = None

            def plot(self_inner):
                return np.zeros((48, 64, 3), np.uint8)
        return [_R()]


class RuleBasedSoundLabelTests(unittest.TestCase):
    def test_rule_based_labels_carry_no_invented_confidence(self):
        events = AF.detect_sound_events(impulse_wave(), SR, "SRC-1", "INV-1")
        rule_events = [e for e in events if e["event_label"] != "AMBIENT_NOISE_FLOOR"]
        self.assertTrue(any(e["is_impulse"] for e in rule_events), "control: the impulse is still detected")
        for e in rule_events:
            self.assertIsNone(e["confidence"], e["event_label"])
            self.assertEqual(e["confidence_status"], "NOT_MEASURED_RULE_BASED_LABEL")
            self.assertIn("Rise:", e["spectral_summary"], "the measured values are kept")

    def test_risk_score_without_model_confidence_applies_no_adjustment(self):
        args = dict(event_category="ACOUSTIC_IMPULSE", is_off_hours=False, dwell_sec=0.0, breach_count=1,
                    is_in_restricted_zone=False)
        score, severity, factors = TE.compute_incident_risk_score(ai_confidence=None, **args)
        neutral, _, _ = TE.compute_incident_risk_score(ai_confidence=0.5, **args)   # 0.5 adds nothing
        self.assertEqual(score, neutral)
        self.assertIsNone(factors["ai_detection_confidence"])
        self.assertEqual(factors["modifiers"]["model_confidence_adjustment"], "not applied: no model confidence")
        self.assertEqual(factors["assigned_severity"], severity)


class SimulationAcousticAlertTests(TempDatabaseCase):
    def test_an_impulse_in_the_simulation_audio_raises_an_honest_alert(self):
        video = Path(self._saved_env["tmp_root"]) / "sim.mp4"
        writer = cv2.VideoWriter(str(video), cv2.VideoWriter_fourcc(*"mp4v"), 10.0, (64, 48))
        for _ in range(10):
            writer.write(np.zeros((48, 64, 3), np.uint8))
        writer.release()
        with patch.object(PE, "load_model", lambda fresh=False: _NoDetections()), \
                patch.object(PE, "extract_audio_waveform", lambda path, *a, **k: (impulse_wave(), SR)):
            res = PE.run_progressive_simulation(str(video), camera_id="CAM-SIM-AC", step_frames=5, max_frames=10)
        self.assertTrue(res["success"], res)
        acoustic = [a for a in res["alerts"] if a.get("category") == "ACOUSTIC_IMPULSE"]
        self.assertEqual(len(acoustic), 1, res["alerts"])
        alert = db_manager.get_protect_alert_by_id(acoustic[0]["alert_id"]) if hasattr(db_manager, "get_protect_alert_by_id") \
            else acoustic[0]
        self.assertIn("no model confidence", alert["description"])
        self.assertIn("[SIMULATION]", alert["title"])
        factors = json.loads(alert.get("risk_factors_json") or "{}")
        self.assertEqual(factors.get("event_category"), "ACOUSTIC_IMPULSE")
        self.assertNotIn(float(alert["incident_risk_score"]), (92.0, 78.0), "no fixed risk score")
        self.assertEqual(float(alert["incident_risk_score"]), factors["final_incident_risk_score"])


if __name__ == "__main__":
    unittest.main()
