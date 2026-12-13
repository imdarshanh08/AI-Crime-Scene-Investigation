"""R3D semantic scene tests: what the 3D scene MEANS, not whether a GLB exists.

Regression for the reported failure (2026-12-05): an outdoor crosswalk recording compiled into the
default indoor 'Room' preset, a traffic light drawn as the only human avatar, and every car driven by
one shared Blender action, so a car appeared to rush into and hit a person inside a home.

Each test uses a temporary case database (tests.helpers.TempDatabaseCase). Modules that import
storage.db_manager are imported inside the tests, after the paths are redirected. The Blender test is
skipped when Blender is not installed.
"""

from __future__ import annotations

import json
import shutil
import struct
import tempfile
import unittest
from pathlib import Path

from tests.helpers import TempDatabaseCase
from services.reconstruction.narrative_parser import parse_narrative_to_events, reresolve_edited_events
from services.reconstruction.scene_builder import NO_LAYOUT, build_scene_config, suggest_setting
from services.reconstruction.spec_validation import validate_spec

BLENDER = Path(r"C:\Program Files\Blender Foundation\Blender 5.3\blender.exe")
N1 = "A man entered the house, argued with the victim and hit him. He then left in a car parked outside."
N2 = "He came home by car and walked into the living room. He hit the victim with a bottle."
N3 = "There was no car. The man entered through the front door and attacked the woman."
N4 = "The suspect carried the bag to the table. The victim was scared and stood near the door."


def _cctv(eid, cls, etype, t0, t1, p, d, obs_id, status="OBSERVED"):
    """A legacy CCTV Event3D as stored in hybrid_events (anonymised from the crosswalk case)."""
    return {"event_id": eid, "timestamp_sec": t0, "end_sec": t1, "time_label": f"{t0:.1f}s",
            "entity_id": f"CAM-X:CAM-X-{eid}-{cls.replace(' ', '-')}", "entity_label": f"{cls.title()} [{eid}]",
            "entity_type": etype, "action": "appears", "location": "CAM-X Field of View",
            "target_object": "" if etype == "person" else cls, "pos_x": p[0], "pos_y": 0.0, "pos_z": p[1],
            "dest_x": d[0], "dest_y": 0.0, "dest_z": d[1], "source_type": "CCTV", "source_ref": "frame.jpg",
            "evidence_id": obs_id, "camera_id": "CAM-X", "confidence": 0.8, "epistemic_status": status,
            "uncertainty_reason": "", "conflict_group": "", "review_status": "Pending", "reviewer_notes": ""}


def crosswalk_fixture():
    """Shape of RECON-EAB61187F6: cars, a truck, one person and a traffic light, all on one camera."""
    evs = [_cctv("T9", "traffic light", "object", 0.0, 1.0, (2.75, 1.05), (2.75, 1.01), "o9")]
    for i, (x, z) in enumerate([(1.47, -0.18), (-4.0, -0.65), (2.01, -0.48), (2.54, -0.43)]):
        evs.append(_cctv(f"T{i + 1}", "car", "vehicle", 0.0, 1.0, (x, z), (x + 0.6, z - 0.2), f"oc{i}"))
    evs.append(_cctv("T6", "truck", "vehicle", 0.0, 1.0, (-3.35, -0.55), (-3.32, -0.49), "ot6"))
    evs.append(_cctv("T5", "person", "person", 0.0, 2.0, (-0.72, -0.9), (-0.69, -0.93), "op5"))
    return evs


class NarrativeSemanticsTests(unittest.TestCase):
    """Acceptance tests 1-3: narrative words never create vehicles, motions or collisions they do not state."""

    def setUp(self):
        self.room = build_scene_config("Room")

    def test_01_n1_vehicle_mention_is_not_placed_and_hit_is_a_hypothetical_interaction(self):
        r = parse_narrative_to_events(N1, self.room)
        self.assertFalse([e for e in r["events"] if e["entity_type"] == "vehicle"], "no vehicle entity")
        self.assertEqual([v["role"] for v in r["vehicle_mentions"]], ["location"])
        self.assertFalse(r["vehicle_mentions"][0]["animated"])
        hit = [i for i in r["interactions"] if i["verb"] == "hits"]
        self.assertEqual(len(hit), 1)
        self.assertEqual((hit[0]["actor"], hit[0]["target"], hit[0]["epistemic"], hit[0]["animated"]),
                         ("Person 1", "Victim", "HYPOTHETICAL", False))
        self.assertTrue(any(i["verb"] == "argues_with" for i in r["interactions"]))
        # interactions never move anyone
        for e in r["events"]:
            if e["action"] in ("hits", "argues_with"):
                self.assertEqual((e["pos_x"], e["pos_z"]), (e["dest_x"], e["dest_z"]))
        self.assertTrue(any("outside" in a for a in r["ambiguities"]))
        for e in r["events"]:
            self.assertEqual(e["epistemic_status"], "HYPOTHETICAL")

    def test_02_negation_and_whole_word_matching(self):
        r3 = parse_narrative_to_events(N3, self.room)
        self.assertFalse([e for e in r3["events"] if e["entity_type"] == "vehicle"])
        self.assertEqual([n["word"] for n in r3["negated_mentions"]], ["car"])
        self.assertEqual(r3["interactions"][0]["target"], "Person 2 (woman)")
        r4 = parse_narrative_to_events(N4, self.room)
        self.assertEqual({e["entity_type"] for e in r4["events"]}, {"person"})        # "carried" is not "car"
        self.assertEqual({e["entity_label"] for e in r4["events"]}, {"Person 1", "Victim"})

    def test_03_n2_actor_stays_a_person_after_a_vehicle_mention(self):
        r = parse_narrative_to_events(N2, self.room)
        self.assertEqual({e["entity_type"] for e in r["events"]}, {"person"})
        self.assertEqual({e["entity_id"] for e in r["events"]}, {"ENT-NAR-01"})
        self.assertEqual(r["vehicle_mentions"][0]["role"], "instrument")
        self.assertEqual(r["interactions"][0]["instrument"], "bottle")

    def test_03b_vehicle_is_actor_only_as_subject_and_unknown_verbs_do_not_move(self):
        r = parse_narrative_to_events("The car sped away.", build_scene_config("Outdoor Area"))
        self.assertEqual([e["entity_type"] for e in r["events"]], ["vehicle"])
        r2 = parse_narrative_to_events("A person entered through the rear door. He waved.", self.room)
        last = r2["events"][-1]
        self.assertEqual(last["action"], "unspecified")
        self.assertEqual((last["pos_x"], last["pos_z"]), (last["dest_x"], last["dest_z"]))

    def test_03c_edits_keep_each_entity_on_its_own_position_and_allow_class_correction(self):
        rows = [{"event_id": "a", "entity_id": "ENT-NAR-01", "entity_type": "person", "action": "enters",
                 "location": "Rear Door"},
                {"event_id": "b", "entity_id": "ENT-VEH-01", "entity_type": "person", "action": "stops",
                 "location": "Table"},
                {"event_id": "c", "entity_id": "ENT-NAR-01", "entity_type": "person", "action": "hits",
                 "location": "Table"}]
        out = reresolve_edited_events(rows, self.room)
        self.assertEqual(out[1]["entity_type"], "person")            # corrected to a person ...
        self.assertTrue(out[1]["entity_id"].startswith("ENT-NAR-"))
        self.assertNotEqual(out[1]["entity_id"], "ENT-NAR-01")       # ... with its own id (review item 3)
        self.assertEqual((out[2]["pos_x"], out[2]["pos_z"]), (out[2]["dest_x"], out[2]["dest_z"]))

    def test_12_retype_never_merges_into_another_entitys_id(self):
        """Review item 3: vehicle->person and person->vehicle retypes allocate new, unused ids."""
        rows = [{"event_id": "a", "entity_id": "ENT-NAR-01", "entity_type": "person", "action": "enters"},
                {"event_id": "b", "entity_id": "ENT-VEH-01", "entity_type": "person", "action": "stops"},
                {"event_id": "c", "entity_id": "ENT-VEH-01", "entity_type": "person", "action": "waits"},
                {"event_id": "d", "entity_id": "ENT-NAR-02", "entity_type": "vehicle", "action": "stops"},
                {"event_id": "e", "entity_id": "ENT-VEH-02", "entity_type": "vehicle", "action": "stops"}]
        out = reresolve_edited_events(rows, self.room)
        ids = [o["entity_id"] for o in out]
        self.assertEqual(ids[0], "ENT-NAR-01")
        self.assertEqual(ids[1], ids[2])                              # one retyped entity stays one track
        self.assertNotIn(ids[1], {"ENT-NAR-01", "ENT-NAR-02", "ENT-VEH-01", "ENT-VEH-02"})
        self.assertTrue(ids[3].startswith("ENT-VEH-"))
        self.assertNotIn(ids[3], {"ENT-VEH-01", "ENT-VEH-02"})       # never Vehicle 2's id
        self.assertEqual(ids[4], "ENT-VEH-02")
        self.assertEqual(len({ids[0], ids[1], ids[3], ids[4]}), 4)    # four entities in, four out

    def test_13_non_actor_vehicle_before_the_verb_is_not_the_subject(self):
        """Review item 1: instrument / place / parked vehicle mentions never become the actor."""
        r = parse_narrative_to_events("In the car, he hit her.", self.room)
        self.assertEqual([i["actor_type"] for i in r["interactions"]], ["person"])
        self.assertFalse(any(e["entity_type"] == "vehicle" for e in r["events"]))
        r = parse_narrative_to_events("The car was parked outside and the man entered.", self.room)
        self.assertEqual([(e["entity_id"], e["action"], e["entity_type"]) for e in r["events"]],
                         [("ENT-NAR-01", "enters", "person")])        # the man enters, not the car
        self.assertEqual([v["role"] for v in r["vehicle_mentions"]], ["parked"])
        r = parse_narrative_to_events("A car drove into the street.", self.room)
        self.assertEqual([e["entity_type"] for e in r["events"]], ["vehicle"])   # true vehicle subject kept

    def test_14_negation_is_scoped_to_the_word_it_governs(self):
        """Review item 7: 'without hesitation' does not negate the following verb."""
        r = parse_narrative_to_events("The man, without hesitation, hit the victim.", self.room)
        self.assertEqual([(i["verb"], i["target_id"]) for i in r["interactions"]], [("hits", "ENT-NAR-V1")])
        r = parse_narrative_to_events("The man without a weapon hit her.", self.room)
        self.assertEqual([i["verb"] for i in r["interactions"]], ["hits"])
        self.assertEqual(parse_narrative_to_events("The man did not hit the victim.", self.room)["interactions"], [])
        r = parse_narrative_to_events("There was no car. The man walked to the door.", self.room)
        self.assertFalse(any(e["entity_type"] == "vehicle" for e in r["events"]))

    def test_15_blender_script_never_defaults_an_entity_to_observed(self):
        """Review item 10 (static half; test_08 checks the compiled GLB)."""
        import ast

        src = (Path(__file__).resolve().parents[1] / "scripts" / "blender_compile_scene.py").read_text(encoding="utf-8")
        for node in ast.walk(ast.parse(src)):
            if isinstance(node, ast.Call) and getattr(node.func, "attr", "") == "get" and node.args \
                    and isinstance(node.args[0], ast.Constant) and node.args[0].value == "presence":
                self.assertFalse(len(node.args) > 1 and getattr(node.args[1], "value", None) == "OBSERVED")
        self.assertNotIn('COLORS["OBSERVED"])', src)

    def test_suggested_setting_is_inferred_only(self):
        s = suggest_setting({"car": 18, "truck": 1, "traffic light": 1, "person": 1})
        self.assertEqual((s["setting"], s["epistemic"]), ("outdoor", "INFERRED"))
        self.assertIn("SUGGESTED", s["label"])


class SpecSemanticsTests(TempDatabaseCase):
    """Acceptance tests 4-7, 9-11."""

    def test_04_object_kind_and_class_preserved_never_an_avatar(self):
        from services.reconstruction.scene_spec import spec_from_events

        evs = [_cctv("B1", "backpack", "object", 0.0, 1.0, (0, 0), (0, 0), "ob1"),
               _cctv("T9", "traffic light", "object", 0.0, 1.0, (2.75, 1.05), (2.75, 1.0), "o9")]
        spec = spec_from_events(evs, scene_type="Room")
        ents = {e["object_class"]: e for e in spec["entities"]}
        self.assertEqual(set(ents), {"backpack"})
        self.assertEqual((ents["backpack"]["kind"], ents["backpack"]["render"]), ("object", "proxy"))
        self.assertEqual([n["object_class"] for n in spec["provenance"]["entities_not_drawn"]], ["traffic light"])

    def test_05_rig_budget_counts_persons_only(self):
        from services.reconstruction.scene_spec import spec_from_events

        evs = [_cctv(f"V{i}", "car", "vehicle", 0, 1, (i, 0), (i, 0), f"v{i}") for i in range(8)]
        evs.append(_cctv("P1", "person", "person", 0, 1, (0, 3), (0, 3), "p1"))
        spec = spec_from_events(evs, scene_type="Outdoor Area")
        person = next(e for e in spec["entities"] if e["kind"] == "person")
        self.assertEqual(person["render"], "rigged")
        self.assertFalse([e for e in spec["entities"] if e["render"] == "rigged" and e["kind"] != "person"])

    def test_06_indoor_vehicle_blocks_unless_labelled_override(self):
        from services.reconstruction.scene_spec import spec_from_events

        evs = crosswalk_fixture()
        rep = validate_spec(spec_from_events(evs, scene_type="Room"))
        self.assertFalse(rep["ok"])
        self.assertEqual([e["code"] for e in rep["errors"]], ["SCENE_SETTING"])
        for st in ("Outdoor Area", "Parking Area", NO_LAYOUT):
            self.assertTrue(validate_spec(spec_from_events(evs, scene_type=st))["ok"], st)
        half = {"confirmed": True, "reason": "", "reviewer": "A. Investigator"}
        self.assertFalse(validate_spec(spec_from_events(evs, scene_type="Room"), half)["ok"])
        ovr = {"confirmed": True, "reason": "vehicle drove into the showroom", "reviewer": "A. Investigator"}
        rep2 = validate_spec(spec_from_events(evs, scene_type="Room", setting_override=ovr), ovr)
        self.assertTrue(rep2["ok"] and rep2["override_applied"])
        self.assertIn("INVESTIGATOR OVERRIDE", rep2["warnings"][0]["message"])

    def test_06b_compile_refuses_before_any_file_is_written(self):
        from services.reconstruction import blender_scene_compiler as BSC
        from services.reconstruction.spec_validation import SpecValidationError

        with self.assertRaises(SpecValidationError):
            BSC.compile_reconstruction_to_glb("SEM-ROOM", "Room", crosswalk_fixture(), force=True)
        self.assertFalse(BSC.get_compiled_scene_path("SEM-ROOM").is_file())
        self.assertFalse((BSC.SCENES_DIR / "SEM-ROOM.spec.json").is_file())

    def test_06c_cached_glb_is_not_returned_for_a_refused_scene(self):
        """Review item 9: force=False validates before the cache short-circuit."""
        from services.reconstruction import blender_scene_compiler as BSC
        from services.reconstruction.spec_validation import SpecValidationError

        orig, tmp = BSC.SCENES_DIR, Path(tempfile.mkdtemp(prefix="trace3d_cache_"))
        try:
            BSC.SCENES_DIR = tmp
            (tmp / "SEM-CACHED.glb").write_bytes(b"glTF-stale")
            with self.assertRaises(SpecValidationError):
                BSC.compile_reconstruction_to_glb("SEM-CACHED", "Room", crosswalk_fixture(), force=False)
        finally:
            BSC.SCENES_DIR = orig
            shutil.rmtree(tmp, ignore_errors=True)

    def test_07_hybrid_conflicts_are_typed_and_clock_checks_need_alignment(self):
        from services.reconstruction.hybrid_correlator import merge_and_detect_conflicts

        nar = parse_narrative_to_events(N1, build_scene_config("Room"))["events"]
        merged, conflicts = merge_and_detect_conflicts(crosswalk_fixture(), nar, [], scene_config=build_scene_config("Room"))
        types = {c["conflict_type"] for c in conflicts}
        self.assertTrue({"SCENE_SETTING", "TIME_BASIS_UNSYNCHRONISED"} <= types)
        self.assertNotIn("ACTION_CONFLICT", types)                      # no comparison across unaligned clocks
        self.assertEqual(len(merged), len(nar) + len(crosswalk_fixture()))   # nothing dropped
        self.assertTrue(all(e["conflict_group"] for e in merged if e["source_type"] == "TEXT_NARRATIVE"))
        cctv_exit = dict(_cctv("P9", "person", "person", 0.0, 3.0, (4, 4), (4.2, 4), "o99"), action="exits")
        enters = parse_narrative_to_events("At 10:30 PM a person entered through the rear entrance.",
                                           build_scene_config("Room"))["events"]
        _, aligned = merge_and_detect_conflicts([cctv_exit], enters, [], time_aligned=True)
        self.assertIn("ACTION_CONFLICT", {c["conflict_type"] for c in aligned})

    def test_09_proximity_is_a_warning_never_an_event(self):
        from services.reconstruction.hybrid_correlator import merge_and_detect_conflicts
        from services.reconstruction.scene_spec import spec_from_events

        car = _cctv("C1", "car", "vehicle", 0.0, 2.0, (-3, 0), (0, 0), "c1")
        ped = _cctv("P1", "person", "person", 0.0, 2.0, (0.3, 0), (0.3, 0), "p1")
        spec = spec_from_events([car, ped], scene_type="Outdoor Area")
        rep = validate_spec(spec)
        self.assertTrue(rep["ok"])
        self.assertEqual([w["code"] for w in rep["warnings"]], ["PROXIMITY_NOT_INTERACTION"])
        self.assertFalse([e for e in spec["events"] if e["kind"] in ("interaction", "collision", "hits")])
        _, conflicts = merge_and_detect_conflicts([car, ped], [], [], scene_config=build_scene_config("Outdoor Area"))
        prox = [c for c in conflicts if c["conflict_type"] == "PROXIMITY_NOT_INTERACTION"]
        self.assertEqual([c["severity"] for c in prox], ["warning"])

    def test_10_crosswalk_regression(self):
        from services.reconstruction.scene_spec import spec_from_events

        spec = spec_from_events(crosswalk_fixture(), scene_type="Outdoor Area")
        rigged = [e for e in spec["entities"] if e["render"] == "rigged"]
        self.assertEqual([(e["kind"], e["object_class"]) for e in rigged], [("person", "person")])
        self.assertNotIn("traffic light", {e["object_class"] for e in spec["entities"]})
        self.assertEqual(sum(e["kind"] == "vehicle" for e in spec["entities"]), 5)
        for e in spec["entities"]:
            self.assertEqual(e["presence"], "ESTIMATED")
            self.assertNotIn("narrative-explicit", e["actions"])
            if e["kind"] == "vehicle":
                self.assertLess(e["render_scale"], 1.0)
                self.assertIn("NOT to scale", e["size_basis"])
        self.assertEqual(spec["environment"]["setting"], "outdoor")
        self.assertFalse(validate_spec(spec_from_events(crosswalk_fixture(), scene_type="Room"))["ok"])

    def test_11_hud_class_equals_spec_class_and_extractor_positions_are_estimated(self):
        from services.reconstruction.cctv_spatial_extractor import extract_cctv_3d_events
        from services.reconstruction.scene_spec import legacy_event_epistemic, spec_from_events
        from storage import db_manager
        from tests.helpers import obs

        evs = crosswalk_fixture() + parse_narrative_to_events(N1, build_scene_config("Outdoor Area"))["events"]
        spec = spec_from_events(evs, scene_type="Outdoor Area")
        by_id = {e["event_id"]: e["epistemic"] for e in spec["events"]}
        for ev in evs:
            self.assertEqual(legacy_event_epistemic(ev), by_id[ev["event_id"]])
        self.assertNotIn("OBSERVED", by_id.values())

        db_manager.save_source_record("SRC-S", "s.mp4", "/tmp/s.mp4", "CCTV", camera_id="CAM-S", width=1280, height=720)
        rows = []
        for i, (t, cls) in enumerate([(0.0, "car"), (1.0, "car"), (0.0, "traffic light"), (1.0, "traffic light")]):
            r = obs(f"s{i}", "SRC-S", "CAM-S", t, obj=cls, track=f"CAM-S-T{1 if cls == 'car' else 2}-{cls.replace(' ', '-')}")
            r["Bounding Box"] = "[100, 300, 300, 420]"
            rows.append(r)
        db_manager.save_observations_batch(rows)
        out = extract_cctv_3d_events(["SRC-S"], build_scene_config(NO_LAYOUT))
        self.assertTrue(out)
        self.assertEqual({e["epistemic_status"] for e in out}, {"ESTIMATED"})
        self.assertEqual({e["media_epistemic"] for e in out}, {"OBSERVED"})
        tl = [e for e in out if e["object_class"] == "traffic light"]
        self.assertTrue(tl and not any(e["floor_position_valid"] for e in tl))


@unittest.skipUnless(BLENDER.is_file(), "Blender not installed")
class VehicleCompileTests(TempDatabaseCase):
    """Acceptance test 8: every vehicle is its own object with its own animation and mesh."""

    def setUp(self):
        super().setUp()
        from services.reconstruction import blender_scene_compiler as BSC

        self.BSC = BSC
        self._orig = BSC.SCENES_DIR
        self._out = Path(tempfile.mkdtemp(prefix="trace3d_sem_"))
        BSC.SCENES_DIR = self._out

    def tearDown(self):
        self.BSC.SCENES_DIR = self._orig
        shutil.rmtree(self._out, ignore_errors=True)
        super().tearDown()

    def test_08_each_vehicle_has_its_own_action_and_meshes(self):
        from services.reconstruction.scene_spec import spec_from_events

        tracks = {"A": ((-6, 0), (-2, 0)), "B": ((0, 4), (0, 8)), "C": ((6, -3), (9, -3))}
        evs = [dict(_cctv(k, "car", "vehicle", 0.0, 2.0, p, d, f"o{k}"), entity_id=f"CAM-X:{k}")
               for k, (p, d) in tracks.items()]
        evs.append(_cctv("P", "person", "person", 0.0, 2.0, (0, -6), (1, -6), "oP"))
        spec = spec_from_events(evs, scene_type=NO_LAYOUT)
        spec["recon_id"] = "SEM-VEH"
        for e in spec["entities"]:                       # review item 10: a missing presence is HYPOTHETICAL
            if e["entity_id"] == "CAM-X:C":
                e.pop("presence", None)
        res = self.BSC.compile_spec(spec, force=True)
        b = Path(res["glb"]).read_bytes()
        n = struct.unpack("<I", b[12:16])[0]
        g = json.loads(b[20:20 + n])
        nodes = g["nodes"]
        chan = {ch["target"]["node"]: g["animations"][0]["samplers"][ch["sampler"]]["output"]
                for ch in g["animations"][0]["channels"] if ch["target"]["path"] == "translation"}
        import numpy as np

        def read(i):
            a = g["accessors"][i]
            bv = g["bufferViews"][a["bufferView"]]
            off = 20 + n + 8 + bv.get("byteOffset", 0) + a.get("byteOffset", 0)
            return np.frombuffer(b, dtype=np.float32, count=a["count"] * 3, offset=off).reshape(-1, 3)

        def meshes(i):
            return ("mesh" in nodes[i]) + sum(meshes(c) for c in nodes[i].get("children", []))

        veh = {(nodes[i].get("extras") or {}).get("trace_id"): i for i in range(len(nodes))
               if (nodes[i].get("extras") or {}).get("trace_type") == "entity"
               and (nodes[i].get("extras") or {}).get("kind") == "vehicle"}
        self.assertEqual(set(veh), {"CAM-X:A", "CAM-X:B", "CAM-X:C"})
        self.assertEqual(len({chan[i] for i in veh.values()}), 3)              # three independent actions
        self.assertEqual(nodes[veh["CAM-X:C"]]["extras"]["epistemic"], "HYPOTHETICAL")
        self.assertEqual(nodes[veh["CAM-X:A"]]["extras"]["epistemic"], "ESTIMATED")
        for k, i in veh.items():
            self.assertGreaterEqual(meshes(i), 3, k)                           # chassis, cabin, wheels
            (px, pz), (dx, dz) = tracks[k.split(":")[1]]
            v = read(chan[i])
            # glTF is Y-up: x stays, glTF z = Three.js z of the event; positions stay on this vehicle's own path
            self.assertTrue(np.all(v[:, 0] >= min(px, dx) - 1e-3) and np.all(v[:, 0] <= max(px, dx) + 1e-3), k)
            self.assertTrue(np.all(v[:, 2] >= min(pz, dz) - 1e-3) and np.all(v[:, 2] <= max(pz, dz) + 1e-3), k)
        rig = [n_ for n_ in nodes if (n_.get("extras") or {}).get("render") == "rigged"]
        self.assertEqual([(r["extras"]["kind"]) for r in rig], ["person"])


if __name__ == "__main__":
    unittest.main()
