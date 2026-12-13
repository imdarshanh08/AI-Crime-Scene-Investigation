"""Tests for Workstream C: PROTECT NLP-Powered Alert Configuration + Manual Convergence."""
from __future__ import annotations

import json
import py_compile
import sys
from datetime import datetime
from pathlib import Path
from unittest import mock

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from tests.helpers import TempDatabaseCase  # noqa: E402  (must come before core.config)
from tests.test_phase3a_find_reliability import _FakeYOLO  # noqa: E402

from services.protect import nlp_rule_parser as NLP  # noqa: E402
from services.protect import protect_engine as PE  # noqa: E402
from services.protect import threat_engine as TE  # noqa: E402
from storage import db_manager  # noqa: E402


class _StubModel(_FakeYOLO):
    names = {0: "person", 2: "car", 7: "truck", 24: "backpack", 43: "knife"}


class _StubCapture:
    def __init__(self, frames: int, frame: np.ndarray):
        self.left = frames
        self.frame = frame

    def isOpened(self) -> bool:
        return True

    def read(self):
        if self.left <= 0:
            return False, None
        self.left -= 1
        return True, self.frame.copy()

    def get(self, prop):
        return 10.0

    def release(self):
        pass


def _textured_frame() -> np.ndarray:
    rng = np.random.default_rng(42)
    return rng.integers(60, 200, size=(240, 320, 3), dtype=np.uint8)


def _det(box, tid=1, cls=0, conf=0.85):
    return {"cls": cls, "conf": conf, "xyxy": box, "id": tid}


class ProtectNlpAndConvergenceTests(TempDatabaseCase):
    def _seed_cameras_and_zones(self):
        db_manager.save_protect_camera(
            camera_id="CAM-LAB",
            name="Restricted Lab Cam",
            location="Restricted Laboratory",
            rtsp_url="rtsp://127.0.0.1:554/lab",
            is_live=1,
        )
        db_manager.save_protect_camera(
            camera_id="CAM-PARK",
            name="Parking Lot Cam",
            location="Parking Area",
            rtsp_url="rtsp://127.0.0.1:554/park",
            is_live=1,
        )
        db_manager.save_protect_camera(
            camera_id="CAM-ENT",
            name="Entrance Cam",
            location="Main Entrance",
            rtsp_url="rtsp://127.0.0.1:554/ent",
            is_live=1,
        )
        db_manager.save_protect_rule(
            rule_id="RULE-LAB-ZONE",
            camera_id="CAM-LAB",
            name="Restricted Laboratory",
            rule_type="ZONE_INTRUSION",
            parameters_json=json.dumps({
                "zone_coords": [[50, 50], [250, 50], [250, 220], [50, 220]],
                "target_classes": ["person"],
                "dwell_sec": 0.0,
            }),
            priority="HIGH",
        )
        db_manager.save_protect_rule(
            rule_id="RULE-PARK-ZONE",
            camera_id="CAM-PARK",
            name="Parking Area",
            rule_type="ZONE_INTRUSION",
            parameters_json=json.dumps({
                "zone_coords": [[20, 20], [300, 20], [300, 220], [20, 220]],
                "target_classes": ["car", "truck", "motorcycle", "bus"],
                "dwell_sec": 0.0,
            }),
            priority="MEDIUM",
        )

    def test_capabilities_and_rule_type_help_only_list_supported_types(self):
        self._seed_cameras_and_zones()
        self.assertEqual(
            list(PE.RULE_TYPE_HELP.keys()),
            [
                "ZONE_INTRUSION",
                "SCHEDULE_ENTRY",
                "CROWD_SURGE",
                "CAMERA_TAMPERING",
                "CONFRONTATION",
                "WEAPON_LIKE",
                "ABANDONED_OBJECT",
                "VIRTUAL_TRIPWIRE",
                "DWELL_ZONE",
            ],
        )
        caps = PE.list_supported_monitoring_capabilities()
        self.assertEqual(set(caps["supported_events"].keys()), set(PE.RULE_TYPE_HELP.keys()))
        self.assertNotIn("OBJECT_REMOVED", caps["supported_events"])
        self.assertNotIn("LINE_CROSS", caps["supported_events"])
        zones = PE.list_configured_zones()
        self.assertTrue(any(z["zone_name"] == "Restricted Laboratory" and z["camera_id"] == "CAM-LAB" for z in zones))
        self.assertTrue(any(z["zone_name"] == "Parking Area" and z["camera_id"] == "CAM-PARK" for z in zones))

    def test_manual_and_nlp_converge_to_same_parameters_format(self):
        self._seed_cameras_and_zones()
        cams = db_manager.get_protect_cameras()
        rules = db_manager.get_protect_rules()

        manual_spec = PE.build_structured_rule(
            rule_id="RULE-MAN-01",
            camera_id="CAM-LAB",
            name="Manual Lab Rule",
            rule_type="ZONE_INTRUSION",
            priority="HIGH",
            fields={
                "zone_text": "50,50; 250,50; 250,220; 50,220",
                "target_classes": ["person"],
                "dwell_sec": 2.0,
            },
            source_mode="manual",
            operator_approved=True,
        )
        saved_manual = PE.activate_structured_rule(manual_spec, operator_approved=True, approved_by="Tester")
        self.assertEqual(
            json.loads(saved_manual["parameters_json"]),
            {
                "zone_coords": [[50, 50], [250, 50], [250, 220], [50, 220]],
                "target_classes": ["person"],
                "dwell_sec": 2.0,
            },
        )
        self.assertNotIn("_rule_meta", json.loads(saved_manual["parameters_json"]))

        # Manual SCHEDULE_ENTRY must NOT inherit default zone_text unless use_zone=True
        manual_sched = PE.build_structured_rule(
            rule_id="RULE-MAN-SCHED",
            camera_id="CAM-LAB",
            name="Manual Sched",
            rule_type="SCHEDULE_ENTRY",
            fields={
                "zone_text": "50,50; 400,50; 400,300; 50,300",
                "target_classes": ["person"],
                "dwell_sec": 0.0,
                "start_hour": 22,
                "end_hour": 6,
            },
            source_mode="manual",
        )
        self.assertNotIn("zone_coords", manual_sched["parameters"])

        # NLP rule produces the exact same clean functional parameters keys + _rule_meta on persistence
        nlp_spec = NLP.parse_protect_instruction(
            "Alert me whenever a person stays in the restricted laboratory for 2 seconds.",
            cameras=cams,
            existing_rules=rules,
        )
        self.assertTrue(nlp_spec["is_valid"], nlp_spec)
        self.assertEqual(nlp_spec["parameters"], json.loads(saved_manual["parameters_json"]))
        saved_nlp = PE.activate_structured_rule(nlp_spec, operator_approved=True, approved_by="Tester")
        persisted = json.loads(saved_nlp["parameters_json"])
        for k in ("zone_coords", "target_classes", "dwell_sec"):
            self.assertEqual(persisted[k], json.loads(saved_manual["parameters_json"])[k])
        self.assertEqual(persisted["_rule_meta"]["source_mode"], "nlp")
        self.assertTrue(persisted["_rule_meta"]["operator_approved"])

    def test_prompt_example_1_restricted_laboratory_after_6pm(self):
        self._seed_cameras_and_zones()
        parsed = NLP.parse_protect_instruction(
            "Alert me whenever a person enters the restricted laboratory after 6 PM.",
            cameras=db_manager.get_protect_cameras(),
            existing_rules=db_manager.get_protect_rules(),
        )
        self.assertTrue(parsed["is_valid"], parsed)
        self.assertEqual(parsed["rule_type"], "SCHEDULE_ENTRY")
        self.assertEqual(parsed["camera_id"], "CAM-LAB")
        self.assertEqual(parsed["target_classes"], ["person"])
        self.assertEqual(parsed["start_hour"], 18)
        self.assertEqual(parsed["end_hour"], 6)
        self.assertEqual(parsed["parameters"]["start_hour"], 18)
        self.assertEqual(parsed["parameters"]["end_hour"], 6)
        self.assertEqual(parsed["parameters"]["target_classes"], ["person"])
        self.assertEqual(parsed["parameters"]["zone_coords"], [[50, 50], [250, 50], [250, 220], [50, 220]])
        self.assertFalse(parsed["operator_approved"])

    def test_prompt_example_2_vehicle_parking_area_ten_minutes(self):
        self._seed_cameras_and_zones()
        parsed = NLP.parse_protect_instruction(
            "Notify me if a vehicle remains in the parking area for more than ten minutes.",
            cameras=db_manager.get_protect_cameras(),
            existing_rules=db_manager.get_protect_rules(),
        )
        self.assertTrue(parsed["is_valid"], parsed)
        self.assertEqual(parsed["rule_type"], "ZONE_INTRUSION")
        self.assertEqual(parsed["camera_id"], "CAM-PARK")
        self.assertEqual(parsed["target_classes"], ["car", "truck", "motorcycle", "bus"])
        self.assertEqual(parsed["dwell_sec"], 600.0)
        self.assertEqual(parsed["parameters"]["dwell_sec"], 600.0)
        self.assertEqual(parsed["parameters"]["zone_coords"], [[20, 20], [300, 20], [300, 220], [20, 220]])
        self.assertEqual(parsed["desired_action"], "notify")
        self.assertFalse(parsed["operator_approved"])

    def test_additional_supported_events_and_schedules(self):
        self._seed_cameras_and_zones()
        cams = db_manager.get_protect_cameras()
        rules = db_manager.get_protect_rules()

        p_crowd = NLP.parse_protect_instruction(
            "Alert me if more than 6 people gather at the main entrance.",
            cameras=cams, existing_rules=rules,
        )
        self.assertTrue(p_crowd["is_valid"], p_crowd)
        self.assertEqual(p_crowd["rule_type"], "CROWD_SURGE")
        self.assertEqual(p_crowd["camera_id"], "CAM-ENT")
        self.assertEqual(p_crowd["parameters"]["threshold"], 6)

        p_tamper = NLP.parse_protect_instruction(
            "Alert me if the main entrance camera lens is blocked or obscured.",
            cameras=cams, existing_rules=rules,
        )
        self.assertTrue(p_tamper["is_valid"], p_tamper)
        self.assertEqual(p_tamper["rule_type"], "CAMERA_TAMPERING")
        self.assertEqual(p_tamper["camera_id"], "CAM-ENT")

        p_fight = NLP.parse_protect_instruction(
            "Alert me if a fight occurs at the main entrance.",
            cameras=cams, existing_rules=rules,
        )
        self.assertTrue(p_fight["is_valid"], p_fight)
        self.assertEqual(p_fight["rule_type"], "CONFRONTATION")

        p_knife = NLP.parse_protect_instruction(
            "Alert me if a knife is seen at the main entrance.",
            cameras=cams, existing_rules=rules,
        )
        self.assertTrue(p_knife["is_valid"], p_knife)
        self.assertEqual(p_knife["rule_type"], "WEAPON_LIKE")

        p_bag = NLP.parse_protect_instruction(
            "Notify me if an unattended bag is left behind at the main entrance for 30 seconds.",
            cameras=cams, existing_rules=rules,
        )
        self.assertTrue(p_bag["is_valid"], p_bag)
        self.assertEqual(p_bag["rule_type"], "ABANDONED_OBJECT")
        self.assertEqual(p_bag["parameters"]["threshold_sec"], 30.0)

        p_before = NLP.parse_protect_instruction(
            "Alert me if a person enters the main entrance before 6 AM.",
            cameras=cams, existing_rules=rules,
        )
        self.assertTrue(p_before["is_valid"], p_before)
        self.assertEqual(p_before["rule_type"], "SCHEDULE_ENTRY")
        self.assertEqual((p_before["start_hour"], p_before["end_hour"]), (0, 6))

        p_day = NLP.parse_protect_instruction(
            "Alert me if a person enters the main entrance between 09:00 and 17:00.",
            cameras=cams, existing_rules=rules,
        )
        self.assertTrue(p_day["is_valid"], p_day)
        self.assertEqual((p_day["start_hour"], p_day["end_hour"]), (9, 17))

        p_all = NLP.parse_protect_instruction(
            "Alert me if a person enters the restricted laboratory all day.",
            cameras=cams, existing_rules=rules,
        )
        self.assertTrue(p_all["is_valid"], p_all)
        self.assertEqual(p_all["rule_type"], "ZONE_INTRUSION")

    def test_unsupported_invalid_ambiguous_and_missing_conditions_rejected(self):
        self._seed_cameras_and_zones()
        cams = db_manager.get_protect_cameras()
        rules = db_manager.get_protect_rules()

        unsupported_prompts = [
            ("Alert me if an object is removed from the restricted laboratory.", "ABANDONED_OBJECT"),
            ("Use face recognition to identify any person entering the main entrance.", "D8"),
            ("Read license plate numbers in the parking area using OCR.", "OCR"),
            ("Alert me whenever a gunshot or scream is heard at the main entrance.", "simulation replay"),
            ("Alert me if a speeding vehicle drives over 50 km/h in the parking area.", "speed"),
            ("Alert me if a drone enters the restricted laboratory.", "not supported"),
        ]
        for text, expected_hint in unsupported_prompts:
            with self.subTest(prompt=text):
                res = NLP.parse_protect_instruction(text, cameras=cams, existing_rules=rules)
                self.assertFalse(res["is_valid"])
                self.assertTrue(res["unsupported_reasons"], res)
                self.assertIn(expected_hint.lower(), " ".join(res["unsupported_reasons"]).lower())
                with self.assertRaises(ValueError):
                    PE.activate_structured_rule(res, operator_approved=True, approved_by="Tester")

        # Nonexistent zone
        bad_zone = NLP.parse_protect_instruction(
            "Alert me whenever a person enters the secret vault after 6 PM.",
            cameras=cams, existing_rules=rules,
        )
        self.assertFalse(bad_zone["is_valid"])
        self.assertTrue(bad_zone["invalid_zone"])

        # Invalid hours
        bad_hour = NLP.parse_protect_instruction(
            "Alert me if a person enters the restricted laboratory after 25:00.",
            cameras=cams, existing_rules=rules,
        )
        self.assertFalse(bad_hour["is_valid"])

        same_hour = NLP.parse_protect_instruction(
            "Alert me if a person enters the restricted laboratory from 10:00 to 10:00.",
            cameras=cams, existing_rules=rules,
        )
        self.assertFalse(same_hour["is_valid"])

        # Missing condition
        missing = NLP.parse_protect_instruction(
            "Monitor the restricted laboratory.",
            cameras=cams, existing_rules=rules,
        )
        self.assertFalse(missing["is_valid"])
        self.assertTrue(missing["missing_fields"])

        # Ambiguous zone across two cameras
        db_manager.save_protect_camera("CAM-N", "North Parking", "North Parking", "rtsp://127.0.0.1/n")
        db_manager.save_protect_camera("CAM-S", "South Parking", "South Parking", "rtsp://127.0.0.1/s")
        amb = NLP.parse_protect_instruction(
            "Alert me if a car stays in the parking for 5 mins.",
            cameras=db_manager.get_protect_cameras(),
            existing_rules=db_manager.get_protect_rules(),
        )
        # Note: RULE-PARK-ZONE exact/partial match on Parking Area vs CAM-N/CAM-S -> test pure ambiguity without RULE-PARK-ZONE:
        two_cams = [
            {"camera_id": "CAM-N", "name": "North Gate", "location": "North Gate", "is_active": 1},
            {"camera_id": "CAM-S", "name": "South Gate", "location": "South Gate", "is_active": 1},
        ]
        amb2 = NLP.parse_protect_instruction(
            "Alert me if a person enters the gate.",
            cameras=two_cams,
            existing_rules=[],
        )
        self.assertFalse(amb2["is_valid"])
        self.assertTrue(amb2["ambiguities"])
        # Disambiguates when selected_camera_id is given
        disamb = NLP.parse_protect_instruction(
            "Alert me if a person enters the gate.",
            cameras=two_cams,
            existing_rules=[],
            selected_camera_id="CAM-N",
        )
        self.assertTrue(disamb["is_valid"], disamb)
        self.assertEqual(disamb["camera_id"], "CAM-N")

    def test_operator_approval_gate_mandatory(self):
        self._seed_cameras_and_zones()
        parsed = NLP.parse_protect_instruction(
            "Alert me whenever a person enters the restricted laboratory after 6 PM.",
            cameras=db_manager.get_protect_cameras(),
            existing_rules=db_manager.get_protect_rules(),
        )
        before_count = len(db_manager.get_protect_rules())
        with self.assertRaises(ValueError):
            PE.activate_structured_rule(parsed, operator_approved=False)
        self.assertEqual(len(db_manager.get_protect_rules()), before_count)

    def test_schedule_entry_custom_hours_and_zone_coords_execution(self):
        db_manager.save_protect_camera("CAM-S1", "Lab", "Lab", "file", is_live=1)
        zone = [[50, 50], [200, 50], [200, 200], [50, 200]]
        inside_box = [90, 80, 150, 180]
        outside_box = [240, 20, 300, 120]

        # Daytime schedule 09:00 - 17:00 restricted to zone polygon
        db_manager.save_protect_rule(
            rule_id="RULE-DAY-ZONE",
            camera_id="CAM-S1",
            name="Day Lab Schedule",
            rule_type="SCHEDULE_ENTRY",
            parameters_json=json.dumps({
                "start_hour": 9,
                "end_hour": 17,
                "target_classes": ["person"],
                "dwell_sec": 0.0,
                "zone_coords": zone,
            }),
            priority="HIGH",
        )

        class _FixedDT(datetime):
            fixed_hour = 12

            @classmethod
            def now(cls, tz=None):
                return datetime(2026, 12, 10, cls.fixed_hour, 0, 0)

        def _run_stream(dets, hour):
            _FixedDT.fixed_hour = hour
            cap = _StubCapture(20, _textured_frame())
            per_call = {i: dets for i in range(4)}
            with mock.patch.object(PE, "datetime", _FixedDT), \
                    mock.patch.object(PE, "load_model", side_effect=lambda fresh=False: _StubModel(per_call)), \
                    mock.patch.object(PE, "open_stream", side_effect=lambda *a, **k: cap):
                return PE.process_protect_stream_sample(
                    stream_source="C:/fake/lab.mp4",
                    camera_id="CAM-S1",
                    camera_name="Lab",
                    location="Lab",
                    max_frames_to_sample=20,
                    is_simulation_mode=False,
                )

        # 1) Active daytime hour (12:00), person OUTSIDE zone -> 0 alerts
        res_out = _run_stream([_det(outside_box, tid=1)], hour=12)
        self.assertEqual(res_out["alerts_generated"], 0)

        # 2) Inactive hour (20:00), person INSIDE zone -> 0 alerts
        res_off = _run_stream([_det(inside_box, tid=2)], hour=20)
        self.assertEqual(res_off["alerts_generated"], 0)

        # 3) Active daytime hour (12:00), person INSIDE zone -> 1 alert with in_restricted_zone=True
        res_in = _run_stream([_det(inside_box, tid=3)], hour=12)
        self.assertEqual(res_in["alerts_generated"], 1)
        alerts = db_manager.get_protect_alerts(camera_id="CAM-S1", exclude_test=False)
        self.assertEqual(len(alerts), 1)
        rf = json.loads(alerts[0]["risk_factors_json"])
        self.assertTrue(rf["in_restricted_zone"])

        # Mirror check in threat_engine.evaluate_security_event_multi_stage
        tracker = TE.TemporalTracker(persistence_frames_required=1, cooldown_sec=0.0)
        frame = _textured_frame()
        sched_rule = db_manager.get_protect_rules(camera_id="CAM-S1")
        out_ev = TE.evaluate_security_event_multi_stage(
            "CAM-S1", "Lab", frame,
            [{"class": "person", "confidence": 0.9, "bbox": outside_box, "track_id": "T-OUT"}],
            sched_rule, ts_sec=1.0, current_hour=12, tracker=tracker,
        )
        self.assertFalse(any(e["category"] == "SCHEDULE_ENTRY" for e in out_ev))
        in_ev = TE.evaluate_security_event_multi_stage(
            "CAM-S1", "Lab", frame,
            [{"class": "person", "confidence": 0.9, "bbox": inside_box, "track_id": "T-IN"}],
            sched_rule, ts_sec=2.0, current_hour=12, tracker=tracker,
        )
        self.assertTrue(any(e["category"] == "SCHEDULE_ENTRY" for e in in_ev))

    def test_end_to_end_nlp_activation_to_alert_centre(self):
        self._seed_cameras_and_zones()
        # Disable the static ZONE_INTRUSION rule so only the NLP-created rule fires
        PE.set_protect_rule_enabled("RULE-LAB-ZONE", False)

        parsed = NLP.parse_protect_instruction(
            "Alert me whenever a person enters the restricted laboratory after 6 PM.",
            cameras=db_manager.get_protect_cameras(),
            existing_rules=db_manager.get_protect_rules(),
        )
        self.assertTrue(parsed["is_valid"])
        activated = PE.activate_structured_rule(parsed, operator_approved=True, approved_by="Operator A")
        self.assertTrue(activated["saved"])

        class _NightDT(datetime):
            @classmethod
            def now(cls, tz=None):
                return datetime(2026, 12, 10, 20, 0, 0)

        cap = _StubCapture(20, _textured_frame())
        per_call = {i: [_det([90, 80, 150, 180], tid=11)] for i in range(4)}
        with mock.patch.object(PE, "datetime", _NightDT), \
                mock.patch.object(PE, "load_model", side_effect=lambda fresh=False: _StubModel(per_call)), \
                mock.patch.object(PE, "open_stream", side_effect=lambda *a, **k: cap):
            res = PE.process_protect_stream_sample(
                stream_source="C:/fake/lab.mp4",
                camera_id="CAM-LAB",
                camera_name="Restricted Lab Cam",
                location="Restricted Laboratory",
                max_frames_to_sample=20,
                is_simulation_mode=False,
            )
        self.assertEqual(res["alerts_generated"], 1)
        alerts = db_manager.get_protect_alerts(camera_id="CAM-LAB", exclude_test=False)
        self.assertEqual(len(alerts), 1)
        self.assertEqual(alerts[0]["rule_id"], activated["rule_id"])
        self.assertEqual(alerts[0]["category"], "SCHEDULE_ENTRY")

    def test_configure_view_preserves_manual_form_and_nlp_gate(self):
        from ui.views.protect import configure as CFG

        self._seed_cameras_and_zones()

        class _Ctx:
            def __enter__(self):
                return self

            def __exit__(self, *args):
                return False

        class _Col(_Ctx):
            def __init__(self, parent):
                self._p = parent

            def __getattr__(self, name):
                return getattr(self._p, name)

        class _DummySt:
            def __init__(self, overrides=None, clicks=None):
                self.session_state = {}
                self.overrides = overrides or {}
                self.clicks = set(clicks or ())
                self.tabs_seen = []
                self.selectboxes = {}
                self.text_inputs = {}
                self.text_areas = {}
                self.errors = []
                self.successes = []
                self.reruns = 0

            def caption(self, *a, **k): pass
            def subheader(self, *a, **k): pass
            def markdown(self, *a, **k): pass
            def info(self, *a, **k): pass
            def warning(self, *a, **k): pass
            def json(self, *a, **k): pass
            def image(self, *a, **k): pass
            def dataframe(self, *a, **k): pass
            def error(self, msg, *a, **k): self.errors.append(str(msg))
            def success(self, msg, *a, **k): self.successes.append(str(msg))
            def rerun(self): self.reruns += 1

            def tabs(self, labels, **k):
                self.tabs_seen.append(list(labels))
                return [_Ctx() for _ in labels]

            def expander(self, *a, **k): return _Ctx()
            def form(self, *a, **k): return _Ctx()

            def columns(self, spec, **k):
                n = spec if isinstance(spec, int) else len(spec)
                return [_Col(self) for _ in range(n)]

            def selectbox(self, label, options, index=0, key=None, **k):
                opts = list(options)
                self.selectboxes[label] = opts
                if key in self.overrides:
                    return self.overrides[key]
                if label in self.overrides:
                    return self.overrides[label]
                return opts[index] if opts else None

            def multiselect(self, label, options, default=None, key=None, **k):
                if key in self.overrides:
                    return self.overrides[key]
                return list(default or [])

            def text_input(self, label, value="", key=None, **k):
                val = self.overrides.get(key, self.overrides.get(label, value))
                self.text_inputs[label] = val
                return val

            def text_area(self, label, value="", key=None, **k):
                val = self.overrides.get(key, self.overrides.get(label, self.session_state.get(key, value)))
                self.text_areas[label] = val
                return val

            def number_input(self, label, min_value=None, max_value=None, value=0, step=None, key=None, **k):
                return self.overrides.get(key, self.overrides.get(label, value))

            def checkbox(self, label, value=False, key=None, **k):
                return bool(self.overrides.get(key, self.overrides.get(label, value)))

            def button(self, label, key=None, **k):
                return (key in self.clicks) or (label in self.clicks)

            def form_submit_button(self, label, **k):
                return label in self.clicks

        # 1) Manual Save Rule keeps clean parameters_json without _rule_meta
        st_manual = _DummySt(
            overrides={
                "Rule ID": "RULE-UI-MAN",
                "Target Camera": "CAM-LAB",
                "rule_zone_text": "10,10; 200,10; 200,150",
                "rule_dwell": 2.0,
            },
            clicks={"Save Rule"},
        )
        with mock.patch.object(CFG, "st", st_manual):
            CFG.render_configure(db_manager.get_protect_cameras(), {})
        self.assertIn(
            ["Cameras", "Detection rules", "Monitoring Zones", "Monitoring schedules", "Camera groups", "Alert preferences"],
            st_manual.tabs_seen,
        )
        self.assertEqual(st_manual.selectboxes["Rule Trigger Type"], list(PE.RULE_TYPE_HELP))
        self.assertEqual(st_manual.errors, [])
        saved_man = next(r for r in db_manager.get_protect_rules() if r["rule_id"] == "RULE-UI-MAN")
        self.assertEqual(
            json.loads(saved_man["parameters_json"]),
            {"zone_coords": [[10, 10], [200, 10], [200, 150]], "target_classes": ["person"], "dwell_sec": 2.0},
        )

        # 2a) Interpret ONLY must NOT auto-activate
        st_interpret_only = _DummySt(
            overrides={
                "nlp_rule_input": "Notify me if a vehicle remains in the parking area for more than ten minutes.",
            },
            clicks={"btn_nlp_interpret"},
        )
        with mock.patch.object(CFG, "st", st_interpret_only):
            CFG.render_configure(db_manager.get_protect_cameras(), {})
        self.assertEqual([r for r in db_manager.get_protect_rules() if r["rule_id"].startswith("NLP-")], [])

        # 2b) NLP Interpret + Approve & Activate persists when confirmed
        st_nlp = _DummySt(
            overrides={
                "nlp_rule_input": "Notify me if a vehicle remains in the parking area for more than ten minutes.",
                "nlp_approve_chk": True,
            },
            clicks={"btn_nlp_interpret", "btn_nlp_activate"},
        )
        with mock.patch.object(CFG, "st", st_nlp):
            CFG.render_configure(db_manager.get_protect_cameras(), {})
        self.assertEqual(st_nlp.errors, [])
        nlp_rules = [r for r in db_manager.get_protect_rules() if r["rule_id"].startswith("NLP-")]
        self.assertEqual(len(nlp_rules), 1)
        self.assertEqual(json.loads(nlp_rules[0]["parameters_json"])["_rule_meta"]["source_mode"], "nlp")

    def test_py_compile_all_workstream_c_modules(self):
        for rel in (
            "services/protect/nlp_rule_parser.py",
            "services/protect/protect_engine.py",
            "services/protect/threat_engine.py",
            "ui/views/protect/configure.py",
            "tests/test_protect_nlp_rules.py",
        ):
            py_compile.compile(str(ROOT / rel), doraise=True)


if __name__ == "__main__":
    import unittest

    unittest.main()
