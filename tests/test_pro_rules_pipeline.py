"""PROTECT: the stream pass applies the configured rules with measured values.

Before: the pass used only its own zone check and an off-hours check; the threat engine's other rules
were imported but never called; one track in a zone raised an alert on every sampled frame (up to the
cap); a rule's dwell_sec was ignored; and the risk score was fed dwell 2.0 s and breach count 1 as
constants. Synthetic frames and a stub detector; no camera, no model.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path
from unittest import mock

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from tests.helpers import TempDatabaseCase  # noqa: E402  (must come before core.config)
from tests.test_phase3a_find_reliability import _FakeYOLO  # noqa: E402

from services.protect import protect_engine as PE  # noqa: E402
from storage import db_manager  # noqa: E402

ZONE = [[50, 50], [250, 50], [250, 220], [50, 220]]
IN, OUT = [100, 80, 160, 200], [270, 10, 310, 60]          # feet inside / outside the zone


class _Model(_FakeYOLO):
    names = {0: "person", 24: "backpack", 43: "knife"}


class _Capture:
    def __init__(self, frames, frame):
        self.left, self.frame = frames, frame

    def isOpened(self):
        return True

    def read(self):
        if self.left <= 0:
            return False, None
        self.left -= 1
        return True, self.frame.copy()

    def get(self, prop):
        return 10.0                                       # 10 fps: sampled every 5th frame = every 0.5 s

    def release(self):
        pass


def _textured():
    rng = np.random.default_rng(0)
    return rng.integers(60, 200, size=(240, 320, 3), dtype=np.uint8)


def person(box, tid=1, cls=0, conf=0.8):
    return {"cls": cls, "conf": conf, "xyxy": box, "id": tid}


class RulePipelineTests(TempDatabaseCase):
    def _rule(self, cam, rtype, params, rid=None):
        db_manager.save_protect_camera(camera_id=cam, name="Gate", location="Gate", rtsp_url="file", is_live=1)
        db_manager.save_protect_rule(rule_id=rid or f"R-{cam}-{rtype}", camera_id=cam, name=rtype, rule_type=rtype,
                                     parameters_json=json.dumps(params), priority="HIGH")

    def _run(self, cam, schedule, n_samples=6, frame=None, sim=False):
        """schedule: list per sampled frame of detections (or one list used for every sample)."""
        per_call = {i: (schedule[i] if isinstance(schedule[0], list) else schedule) for i in range(n_samples)} \
            if schedule and isinstance(schedule[0], list) else {i: schedule for i in range(n_samples)}
        cap = _Capture(n_samples * 5, _textured() if frame is None else frame)
        with mock.patch.object(PE, "load_model", side_effect=lambda fresh=False: _Model(per_call)), \
                mock.patch.object(PE, "open_stream", side_effect=lambda *a, **k: cap):
            return PE.process_protect_stream_sample(stream_source="C:/fake/cam.mp4", camera_id=cam, camera_name="Gate",
                                                    location="Gate", max_frames_to_sample=n_samples * 5,
                                                    is_simulation_mode=sim)

    def _alerts(self, cam):
        with db_manager.get_db_connection() as conn:
            rows = conn.execute("SELECT title, description, ai_confidence, risk_factors_json FROM protect_alerts "
                                "WHERE camera_id = ? ORDER BY rowid", (cam,)).fetchall()
        return [{"title": r[0], "desc": r[1], "conf": r[2], "factors": json.loads(r[3] or "{}")} for r in rows]

    def test_one_alert_per_track_not_one_per_frame(self):
        self._rule("CAM-P1", "ZONE_INTRUSION", {"zone_coords": ZONE, "target_classes": ["person"]})
        res = self._run("CAM-P1", [person(IN)])
        self.assertEqual(res["alerts_generated"], 1, "six sampled frames of the same track: one alert")
        (a,) = self._alerts("CAM-P1")
        self.assertEqual(a["factors"]["dwell_duration_sec"], 0.0)
        self.assertIn("not measured", a["factors"]["dwell_basis"])

    def test_the_rule_dwell_is_enforced_and_measured(self):
        self._rule("CAM-P2", "ZONE_INTRUSION", {"zone_coords": ZONE, "target_classes": ["person"], "dwell_sec": 1.0})
        self._run("CAM-P2", [person(IN)])
        (a,) = self._alerts("CAM-P2")
        self.assertEqual(a["factors"]["dwell_duration_sec"], 1.0, "fires when 1.0 s inside was measured")
        self.assertIn("measured", a["factors"]["dwell_basis"])
        self._rule("CAM-P3", "ZONE_INTRUSION", {"zone_coords": ZONE, "target_classes": ["person"], "dwell_sec": 5.0})
        self._run("CAM-P3", [person(IN)])
        self.assertEqual(self._alerts("CAM-P3"), [], "3 s of samples never reach a 5 s dwell")

    def test_an_untracked_box_cannot_satisfy_a_dwell(self):
        self._rule("CAM-P4", "ZONE_INTRUSION", {"zone_coords": ZONE, "target_classes": ["person"], "dwell_sec": 1.0})
        from tests.test_phase3a_find_reliability import _FakeBoxes, _FakeResult

        class Untracked(_Model):
            def track(self, *a, **k):
                boxes = _FakeBoxes([person(IN)])
                boxes.id = None                     # what YOLO returns when the tracker assigns no IDs
                return [_FakeResult(boxes)]

        cap = _Capture(30, _textured())
        with mock.patch.object(PE, "load_model", side_effect=lambda fresh=False: Untracked()),                 mock.patch.object(PE, "open_stream", side_effect=lambda *a, **k: cap):
            PE.process_protect_stream_sample(stream_source="C:/fake/cam.mp4", camera_id="CAM-P4", camera_name="Gate",
                                             location="Gate", max_frames_to_sample=30, is_simulation_mode=False)
        self.assertEqual(self._alerts("CAM-P4"), [])

    def test_a_re_entry_is_counted_as_a_breach(self):
        self._rule("CAM-P5", "ZONE_INTRUSION", {"zone_coords": ZONE, "target_classes": ["person"], "dwell_sec": 1.0})
        sched = [[person(IN)], [person(OUT)], [person(IN)], [person(IN)], [person(IN)], [person(IN)]]
        self._run("CAM-P5", sched)
        (a,) = self._alerts("CAM-P5")
        self.assertEqual(a["factors"]["breach_attempts_count"], 2)

    def test_frame_level_rules_fire_once_with_honest_labels(self):
        cases = [
            ("CAM-F1", "CROWD_SURGE", {"threshold": 3}, [person([10, 10, 40, 80], 1), person([100, 10, 130, 80], 2),
                                                         person([200, 10, 230, 80], 3)], None, "Crowd Formation"),
            ("CAM-F2", "CONFRONTATION", {}, [person([100, 100, 140, 200], 1), person([110, 100, 150, 200], 2)], None,
             "Possible Confrontation (proximity rule)"),
            ("CAM-F3", "WEAPON_LIKE", {}, [person([100, 100, 140, 200], 1), person([150, 150, 170, 170], 7, cls=43,
                                                                                     conf=0.66)],
             None, "Weapon-like Object Candidate"),
            ("CAM-F4", "CAMERA_TAMPERING", {}, [], np.zeros((240, 320, 3), dtype=np.uint8), "Possible Camera Tampering"),
            ("CAM-F5", "ABANDONED_OBJECT", {"threshold_sec": 1.0}, [person([150, 150, 190, 200], 9, cls=24)], None,
             "Unattended Object Candidate"),
        ]
        for cam, rtype, params, dets, frame, expected in cases:
            with self.subTest(rule=rtype):
                self._rule(cam, rtype, params)
                self._run(cam, dets if dets else [], frame=frame)
                alerts = self._alerts(cam)
                self.assertEqual(len(alerts), 1, alerts)
                self.assertIn(expected, alerts[0]["title"])
                if rtype == "WEAPON_LIKE":
                    self.assertIn("not a weapon detection", alerts[0]["desc"])
                    self.assertAlmostEqual(alerts[0]["conf"], 0.66, places=2)
                else:
                    self.assertEqual(alerts[0]["conf"], 0.0, "column convention: no model confidence")
                    self.assertEqual(alerts[0]["factors"]["confidence_tier"], "NO_MODEL_CONFIDENCE")

    def test_a_rule_type_not_configured_never_fires(self):
        self._rule("CAM-P6", "ZONE_INTRUSION", {"zone_coords": [[0, 0], [5, 0], [5, 5], [0, 5]], "target_classes": ["person"]})
        self._run("CAM-P6", [person([100, 100, 140, 200], 1), person([110, 100, 150, 200], 2)],
                  frame=np.zeros((240, 320, 3), dtype=np.uint8))
        self.assertEqual(self._alerts("CAM-P6"), [], "close people and a black frame, but no such rule configured")

    def test_the_per_pass_cap_is_reported(self):
        self._rule("CAM-P7", "ZONE_INTRUSION", {"zone_coords": ZONE, "target_classes": ["person"]})
        res = self._run("CAM-P7", [person(IN, tid=i) for i in range(1, 6)])
        self.assertEqual((res["alerts_generated"], res["alerts_suppressed"]), (3, 2))

    def test_a_malformed_rule_is_skipped_not_fatal(self):
        self._rule("CAM-P9", "ZONE_INTRUSION", {"zone_coords": ZONE, "target_classes": ["person"]})
        with db_manager.get_db_connection() as conn:
            conn.execute("INSERT INTO protect_rules (rule_id, camera_id, name, rule_type, parameters_json, priority, "
                         "created_at) VALUES ('R-BAD', 'CAM-P9', 'bad', 'CROWD_SURGE', '{not json', 'HIGH', '2026-11-29')")
        res = self._run("CAM-P9", [person(IN)])
        self.assertEqual(res["alerts_generated"], 1, "the valid rule still runs")

    def test_rule_editor_offers_only_applied_types_and_validates_json(self):
        from streamlit.testing.v1 import AppTest

        db_manager.save_protect_camera(camera_id="CAM-ED", name="Gate", location="Gate", rtsp_url="file", is_live=1)
        at = AppTest.from_file(str(ROOT / "app.py"), default_timeout=180)
        at.run()
        at.switch_page("ui/pages/protect_workspace.py").run()
        kind = next(s for s in at.selectbox if s.label == "Rule Trigger Type")
        self.assertEqual(list(kind.options), list(PE.RULE_TYPE_HELP))
        self.assertNotIn("LINE_CROSS", kind.options)
        params = next(t for t in at.text_area if t.label == "Parameters JSON")
        params.set_value("{not json")
        rid = next(t for t in at.text_input if t.label == "Rule ID")
        rid.set_value("RULE-ED-BAD")
        next(b for b in at.button if b.label == "Save Rule").click().run()
        self.assertEqual([e.value.splitlines()[0] for e in at.exception], [])
        self.assertTrue(any("invalid parameters JSON" in e.value for e in at.error))
        with db_manager.get_db_connection() as conn:
            self.assertIsNone(conn.execute("SELECT 1 FROM protect_rules WHERE rule_id = 'RULE-ED-BAD'").fetchone())

    def test_rule_editor_builds_parameters_from_fields(self):
        from streamlit.testing.v1 import AppTest

        db_manager.save_protect_camera(camera_id="CAM-ED2", name="Gate", location="Gate", rtsp_url="file", is_live=1)
        at = AppTest.from_file(str(ROOT / "app.py"), default_timeout=180)
        at.run()
        at.switch_page("ui/pages/protect_workspace.py").run()
        next(t for t in at.text_input if t.label == "Rule ID").set_value("RULE-ED-FIELDS")
        next(s for s in at.selectbox if s.label == "Target Camera").set_value("CAM-ED2")
        at.text_area(key="rule_zone_text").set_value("10,10; 200,10; 200,150")
        at.number_input(key="rule_dwell").set_value(2.0)
        next(b for b in at.button if b.label == "Save Rule").click().run()
        self.assertEqual([e.value.splitlines()[0] for e in at.exception], [])
        rule = next(r for r in db_manager.get_protect_rules() if r["rule_id"] == "RULE-ED-FIELDS")
        self.assertEqual(json.loads(rule["parameters_json"]),
                         {"zone_coords": [[10, 10], [200, 10], [200, 150]], "target_classes": ["person"], "dwell_sec": 2.0})
        with self.assertRaises(ValueError):
            PE.build_rule_params("ZONE_INTRUSION", {"zone_text": "1,1; 2,2", "target_classes": ["person"]})

    def test_simulation_default_rule_keeps_its_sandbox_labels(self):
        res = self._run("CAM-SIM-P8", [person([100, 100, 160, 300])], sim=True)
        self.assertEqual(res["alerts_generated"], 1, "the default rule's dwell of 1.0 s is reached and fires once")
        (a,) = self._alerts("CAM-SIM-P8")
        self.assertTrue(a["title"].startswith("[SIMULATION]"))
        notes = [n for n in db_manager.get_protect_notifications() if n.get("alert_id", "").startswith("ALT-CAM-SI")]
        self.assertTrue(notes and all(n["channel"] == "SIMULATION_SANDBOX" and n["delivery_status"] == "SIMULATED"
                                      for n in notes))


if __name__ == "__main__":
    import unittest

    unittest.main()
