"""R3D calibration-aware hybrid path, old-session compatibility, R3D-TC02 and R3D-TC04.

The calibration used here is a SYNTHETIC TEST FIXTURE (four image points mapped to a 10 m x 10 m floor),
recorded only in the temporary test database; it is not a real site calibration. Every test runs on a
temporary database (tests.helpers.TempDatabaseCase); modules importing storage.db_manager are imported
inside the tests, after the paths are redirected.
"""

from __future__ import annotations

import json
import unittest

from tests.helpers import TempDatabaseCase, obs
from tests.test_r3d_semantic_scene import N1, crosswalk_fixture
from services.reconstruction.narrative_parser import parse_narrative_to_events
from services.reconstruction.scene_builder import NO_LAYOUT, build_scene_config, narrative_setting_cues

IMG = [[0, 720], [1280, 720], [1280, 360], [0, 360]]
FLOOR = [[0, 0], [10, 0], [10, 10], [0, 10]]


class CalibratedExtractionTests(TempDatabaseCase):
    def setUp(self):
        super().setUp()
        from storage import db_manager

        self.db = db_manager
        db_manager.create_investigation("Calibration test case", investigation_id="CASE-CAL")
        for sid, cam, w, h in (("SRC-A", "CAM-A", 1280, 720), ("SRC-B", "CAM-B", 1280, 720),
                               ("SRC-C", "CAM-C", 1280, 720)):
            db_manager.save_source_record(sid, f"{sid}.mp4", f"/tmp/{sid}.mp4", "CCTV", camera_id=cam, width=w, height=h,
                                          investigation_id="CASE-CAL")
        rows = []
        for sid, cam in (("SRC-A", "CAM-A"), ("SRC-B", "CAM-B"), ("SRC-C", "CAM-C")):
            for i, t in enumerate((0.0, 1.0, 2.0)):
                for cls, box in (("person", f"[{600 + 40 * i}, 400, {660 + 40 * i}, 600]"),
                                 ("car", f"[{100 + 60 * i}, 450, {400 + 60 * i}, 650]")):
                    r = obs(f"{sid}-{cls}-{i}", sid, cam, t, obj=cls, track=f"{cam}-T{1 if cls == 'person' else 2}-{cls}")
                    r["Bounding Box"] = box
                    r["Investigation ID"] = "CASE-CAL"
                    rows.append(r)
        db_manager.save_observations_batch(rows)
        from services.reconstruction import calibration as CAL

        self.CAL = CAL
        CAL.save_calibration("CAM-A", IMG, FLOOR, (1280, 720), source_id="SRC-A", notes="synthetic test fixture")
        CAL.save_calibration("CAM-C", IMG, FLOOR, (640, 360), source_id="SRC-C", notes="synthetic, other resolution")

    def test_calibrated_positions_stay_estimated_and_carry_provenance(self):
        from services.reconstruction.cctv_spatial_extractor import extract_cctv_3d_events, extract_cctv_3d_events_calibrated

        cfg = build_scene_config(NO_LAYOUT)
        res = extract_cctv_3d_events_calibrated(["SRC-A", "SRC-B", "SRC-C"], cfg)
        cal = res["calibration"]
        self.assertEqual(cal["SRC-A"]["status"], "calibrated")
        self.assertTrue(cal["SRC-A"]["metric"])
        self.assertIsNotNone(cal["SRC-A"]["reprojection_rms_m"])
        self.assertEqual(cal["SRC-B"]["status"], "uncalibrated")
        self.assertEqual(cal["SRC-C"]["status"], "excluded")            # 640x360 calibration on a 1280x720 video
        self.assertIn("recalibrate", cal["SRC-C"]["reason"])
        self.assertNotIn("H", cal["SRC-A"])                            # matrix is not stored in the session
        evs = res["events"]
        self.assertEqual({e["epistemic_status"] for e in evs}, {"ESTIMATED"})
        a = [e for e in evs if e["camera_id"] == "CAM-A"]
        self.assertTrue(a and all(e["calibration_status"] == "calibrated" for e in a))
        self.assertTrue(all("calibration" in e["uncertainty_reason"] and "ESTIMATED" in e["uncertainty_reason"] for e in a))
        p = next(e for e in a if e["object_class"] == "person" and e["timestamp_sec"] == 0.0)
        fx, fy = self.CAL.project(self.CAL.get_calibrations()["CAM-A"]["H"], 630.0, 600.0)
        off = cal["SRC-A"]["frame_offset_m"]
        self.assertAlmostEqual(p["pos_x"], round(fx + off[0], 3), places=2)
        self.assertAlmostEqual(p["pos_z"], round(-(fy + off[1]), 3), places=2)
        self.assertGreater(p["position_uncertainty_m"], 0.0)
        # uncalibrated and excluded cameras: exactly the legacy schematic projection, labelled not metric
        legacy = {(e["entity_id"], e["timestamp_sec"]): (e["pos_x"], e["pos_z"])
                  for e in extract_cctv_3d_events(["SRC-A", "SRC-B", "SRC-C"], cfg)}
        for e in evs:
            if e["camera_id"] in ("CAM-B", "CAM-C"):
                self.assertEqual(legacy[(e["entity_id"], e["timestamp_sec"])], (e["pos_x"], e["pos_z"]))
                self.assertIn("not metric", e["uncertainty_reason"])
                self.assertIsNone(e["position_uncertainty_m"])

    def test_spec_records_calibration_per_source_and_old_sessions_are_unchanged(self):
        from services.reconstruction.cctv_spatial_extractor import extract_cctv_3d_events_calibrated
        from services.reconstruction.scene_spec import spec_from_events, spec_hash
        from services.reconstruction.spec_validation import validate_spec

        res = extract_cctv_3d_events_calibrated(["SRC-A", "SRC-B"], build_scene_config(NO_LAYOUT))
        sp = spec_from_events(res["events"], scene_type=NO_LAYOUT, calibration=res["calibration"])
        self.assertEqual(set(sp["provenance"]["calibration_by_source"]), {"SRC-A", "SRC-B"})
        self.assertEqual(sp["provenance"]["calibrated_cameras"], ["CAM-A"])
        for e in sp["entities"]:
            self.assertEqual(e["position"], "ESTIMATED")
            if e["camera_id"] == "CAM-A":
                self.assertEqual(e["calibration"]["status"], "calibrated")
                self.assertIn("calibrated homography", e["position_basis"])
                if e["kind"] == "vehicle":
                    self.assertEqual(e["render_scale"], 1.0)
            else:
                self.assertEqual(e["calibration"]["status"], "uncalibrated")
                self.assertIn("schematic", e["position_basis"])
        self.assertTrue(validate_spec(sp)["ok"])
        # A session saved before this change has no calibration record: identical spec to the old call.
        old = crosswalk_fixture()
        a = spec_from_events(old, scene_type="Outdoor Area")
        b = spec_from_events(old, scene_type="Outdoor Area", calibration=None)
        self.assertEqual(spec_hash(a), spec_hash(b))
        self.assertNotIn("calibration_by_source", b["provenance"])
        self.assertNotIn("unplaced_entities", b)

    def test_calibrated_copy_is_a_new_session_and_never_edits_the_original(self):
        from services.reconstruction.cctv_spatial_extractor import extract_cctv_3d_events
        from services.reconstruction.hybrid_correlator import (merge_and_detect_conflicts, recalibrated_session,
                                                               save_reconstruction_session, session_cctv_source_ids)

        cfg = build_scene_config("Outdoor Area")
        old_cctv = extract_cctv_3d_events(["SRC-A"], cfg)                  # legacy (schematic) extraction
        narr = parse_narrative_to_events(N1, cfg)["events"]
        merged, conf = merge_and_detect_conflicts(old_cctv, narr, [], scene_config=cfg)
        rid = save_reconstruction_session("old", "HYBRID", "Outdoor Area", cfg, merged, conf, investigation_id="CASE-CAL")
        before = json.dumps(self.db.get_hybrid_events(rid), sort_keys=True, default=str)
        saved = self.db.get_hybrid_events(rid)
        self.assertEqual(session_cctv_source_ids(saved, cfg), ["SRC-A"])
        res = recalibrated_session(saved, cfg)
        self.assertEqual(res["calibrated_sources"], ["SRC-A"])
        old_ids = {e["event_id"] for e in saved}
        self.assertFalse(old_ids & {e["event_id"] for e in res["events"]})
        self.assertTrue(all(e["epistemic_status"] == "HYPOTHETICAL" for e in res["events"]
                            if e["source_type"] == "TEXT_NARRATIVE"))
        nid = save_reconstruction_session("new", "HYBRID", "Outdoor Area",
                                          dict(cfg, cctv_calibration=res["calibration"]), res["events"],
                                          res["conflicts"], investigation_id="CASE-CAL")
        self.assertNotEqual(nid, rid)
        self.assertEqual(before, json.dumps(self.db.get_hybrid_events(rid), sort_keys=True, default=str))


class NarrativeTargetAndSettingTests(unittest.TestCase):
    def test_tc02_victim_is_an_unplaced_hypothetical_person(self):
        from services.reconstruction.scene_spec import spec_from_events
        from services.reconstruction.spec_validation import validate_spec

        sp = spec_from_events(parse_narrative_to_events(N1, build_scene_config("Room"))["events"], scene_type="Room")
        drawn = [e for e in sp["entities"] if e["kind"] == "person"]
        unplaced = sp.get("unplaced_entities") or []
        self.assertEqual(len(drawn), 1)
        self.assertEqual([u["label"] for u in unplaced], ["Victim"])
        u = unplaced[0]
        self.assertEqual((u["kind"], u["presence"], u["placement"]), ("person", "HYPOTHETICAL", "unplaced"))
        self.assertEqual(u["samples"], [])
        self.assertFalse(u["floor_position_valid"])
        self.assertTrue(all(i["animated"] is False and i.get("target_id") == u["entity_id"] for i in sp["interactions"]))
        self.assertNotIn(u["entity_id"], {e["entity_id"] for e in sp["entities"]})
        self.assertTrue(validate_spec(sp)["ok"])
        self.assertEqual(len(drawn) + len(unplaced), 2)

    def test_tc04_indoor_narrative_vs_outdoor_cctv_is_a_scene_setting_conflict_for_any_preset(self):
        from services.reconstruction.hybrid_correlator import merge_and_detect_conflicts

        for preset in ("Outdoor Area", NO_LAYOUT, "Parking Area", "Room"):
            cfg = build_scene_config(preset)
            narr = parse_narrative_to_events(N1, cfg)["events"]
            merged, conf = merge_and_detect_conflicts(crosswalk_fixture(), narr, [], scene_config=cfg)
            nv = [c for c in conf if c["conflict_type"] == "SCENE_SETTING" and c.get("basis") == "narrative_vs_cctv"]
            self.assertEqual(len(nv), 1, preset)
            self.assertEqual(nv[0]["cctv_setting"], "outdoor")
            self.assertIn("house", nv[0]["narrative_setting"]["indoor"])
            self.assertTrue({"TIME_BASIS_UNSYNCHRONISED"} <= {c["conflict_type"] for c in conf})
            self.assertTrue(all(e["epistemic_status"] == "HYPOTHETICAL" for e in merged
                                if e["source_type"] == "TEXT_NARRATIVE"))
            self.assertNotIn("collision", " ".join(e["action"] for e in merged))

    def test_tc04_no_false_setting_conflict(self):
        from services.reconstruction.hybrid_correlator import merge_and_detect_conflicts

        cfg = build_scene_config("Outdoor Area")
        outdoor_narr = parse_narrative_to_events("A man walked along the street and stopped at the crossing.", cfg)["events"]
        _, conf = merge_and_detect_conflicts(crosswalk_fixture(), outdoor_narr, [], scene_config=cfg)
        self.assertFalse([c for c in conf if c.get("basis") == "narrative_vs_cctv"])
        _, conf = merge_and_detect_conflicts([], parse_narrative_to_events(N1, cfg)["events"], [], scene_config=cfg)
        self.assertFalse([c for c in conf if c.get("basis") == "narrative_vs_cctv"])     # no CCTV: nothing to compare
        self.assertEqual(narrative_setting_cues(["The carhouse"])["setting"], "unspecified")   # whole words only

    def test_tc04_bare_indoor_mentions_do_not_place_the_scene_indoors(self):
        from services.reconstruction.hybrid_correlator import merge_and_detect_conflicts

        cfg = build_scene_config("Outdoor Area")
        for text in ("He went home.", "The man walked to the car parked outside the house.",
                     "He came home by car and stood near the gate."):
            cues = narrative_setting_cues([text])
            self.assertEqual(cues["indoor"], [], text)
            _, conf = merge_and_detect_conflicts(crosswalk_fixture(), parse_narrative_to_events(text, cfg)["events"], [],
                                                 scene_config=cfg)
            self.assertFalse([c for c in conf if c.get("basis") == "narrative_vs_cctv"], text)
        for text in ("A man entered the house.", "They argued inside the room.", "He waited in the kitchen."):
            self.assertTrue(narrative_setting_cues([text])["indoor"], text)


class CalibrationOwnershipTests(TempDatabaseCase):
    def test_calibration_without_a_recorded_owner_is_excluded_with_reason(self):
        from storage import db_manager
        from services.reconstruction import calibration as CAL
        from services.reconstruction.scene_spec import calibration_exclusions, usable_calibrations

        db_manager.create_investigation("Owner test", investigation_id="CASE-OWN")
        db_manager.save_source_record("SRC-O", "o.mp4", "/tmp/o.mp4", "CCTV", camera_id="CAM-O", width=1280, height=720,
                                      investigation_id="CASE-OWN")
        src = [s for s in db_manager.get_all_sources("CCTV") if s["source_id"] == "SRC-O"]
        for sid in ("", "SRC-GONE"):                     # no source recorded / source no longer stored
            CAL.save_calibration("CAM-O", IMG, FLOOR, (1280, 720), source_id=sid)
            self.assertNotIn("CAM-O", usable_calibrations(src))
            self.assertIn("no recorded source", calibration_exclusions(src)["CAM-O"])
        CAL.save_calibration("CAM-O", IMG, FLOOR, (1280, 720), source_id="SRC-O")
        self.assertIn("CAM-O", usable_calibrations(src))


class TimeAlignedFlagTests(unittest.TestCase):
    def test_recalibrated_copy_keeps_the_clock_basis(self):
        from unittest import mock
        from services.reconstruction import hybrid_correlator as HC

        cfg = build_scene_config("Outdoor Area")
        evs = crosswalk_fixture() + parse_narrative_to_events(N1, cfg)["events"]
        fake = {"events": crosswalk_fixture(), "calibration": {}}
        with mock.patch("services.reconstruction.cctv_spatial_extractor.extract_cctv_3d_events_calibrated",
                        return_value=fake):
            aligned = HC.recalibrated_session(evs, dict(cfg, time_aligned=True), source_ids=["S"], time_aligned=True)
            legacy = HC.recalibrated_session(evs, cfg, source_ids=["S"])
        self.assertNotIn("TIME_BASIS_UNSYNCHRONISED", {c["conflict_type"] for c in aligned["conflicts"]})
        self.assertIn("TIME_BASIS_UNSYNCHRONISED", {c["conflict_type"] for c in legacy["conflicts"]})
        src = open("ui/views/hybrid_3d_view.py", encoding="utf-8").read()
        self.assertIn('scene_config["time_aligned"] = bool(time_aligned)', src)
        self.assertIn('(cur_scene or {}).get("time_aligned", False)', src)


if __name__ == "__main__":
    unittest.main()
