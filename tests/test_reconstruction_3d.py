"""3D reconstruction engine: calibration, spec building, legacy extractor, Blender compile, viewer.

Each test uses a temporary case database (tests.helpers.TempDatabaseCase); the Blender
compile tests are skipped when Blender is not installed.
"""

from __future__ import annotations

import json
import shutil
import struct
import tempfile
import unittest
from pathlib import Path

import numpy as np

from tests.helpers import TempDatabaseCase, obs
from services.reconstruction import calibration as CAL
from services.reconstruction import scene_spec as SPEC
from services.reconstruction import trajectory as TRJ
from storage import db_manager

H_TRUE = np.array([[0.01, 0.002, -1.0], [0.0005, 0.02, -2.0], [0.0001, 0.001, 1.0]])


def _project(H, x, y):
    v = H @ np.array([x, y, 1.0])
    return [float(v[0] / v[2]), float(v[1] / v[2])]


def _box(cx, foot_y, w=40, h=120):
    return f"[{cx - w / 2}, {foot_y - h}, {cx + w / 2}, {foot_y}]"


def _det(oid, sid, cam, t, track, cx, fy, status="Pending", conf=0.8, cls="person"):
    r = obs(oid, sid, cam, t, obj=cls, track=track, conf=conf, status=status)
    r["Bounding Box"] = _box(cx, fy)
    return r


def _glb_json(path):
    b = Path(path).read_bytes()
    assert b[:4] == b"glTF"
    n = struct.unpack("<I", b[12:16])[0]
    return json.loads(b[20:20 + n]), b


class CalibrationTests(TempDatabaseCase):
    def test_homography_round_trip_and_uncertainty(self):
        img = [[100, 600], [1100, 620], [900, 250], [300, 240], [640, 400]]
        flr = [_project(H_TRUE, *p) for p in img]
        res = CAL.compute_homography(img, flr)
        self.assertLess(res["rms_m"], 1e-6)
        x, y = CAL.project(res["H"], 500, 500)
        ex, ey = _project(H_TRUE, 500, 500)
        self.assertAlmostEqual(x, ex, places=5)
        self.assertAlmostEqual(y, ey, places=5)
        # farther from the camera (higher in the image) one pixel covers more floor
        self.assertGreater(CAL.uncertainty_m(res["H"], 640, 250), CAL.uncertainty_m(res["H"], 640, 600))

    def test_rejects_too_few_and_collinear_points(self):
        with self.assertRaises(ValueError):
            CAL.compute_homography([[0, 0], [1, 1], [2, 2]], [[0, 0], [1, 1], [2, 2]])
        with self.assertRaises(ValueError):
            CAL.compute_homography([[0, 0], [10, 10], [20, 20], [30, 30]], [[0, 0], [1, 0], [2, 1], [3, 3]])

    def test_save_get_delete_with_method(self):
        img = [[100, 600], [1100, 620], [900, 250], [300, 240]]
        flr = [_project(H_TRUE, *p) for p in img]
        CAL.save_calibration("CAM-09", img, flr, (1280, 720), method="assumed_reference", notes="door width assumed")
        got = CAL.get_calibrations()["CAM-09"]
        self.assertEqual(got["method"], "assumed_reference")
        with self.assertRaises(ValueError):
            CAL.save_calibration("CAM-09", img, flr, (1280, 720), method="guess")
        CAL.delete_calibration("CAM-09")
        self.assertNotIn("CAM-09", CAL.get_calibrations())


class SpecTests(TempDatabaseCase):
    def setUp(self):
        super().setUp()
        for sid, cam in (("SRC-A", "CAM-A"), ("SRC-B", "CAM-B")):
            db_manager.save_source_record(sid, f"{sid}.mp4", f"/tmp/{sid}.mp4", "CCTV", camera_id=cam,
                                          sha256_hash=sid * 16, width=1280, height=720, fps=25.0)
        rows = []
        # track 1 on camera A: seen 0-2 s, gap (not visible 2-8 s), seen again 8-9 s
        for i, t in enumerate([0.0, 1.0, 2.0, 8.0, 9.0]):
            rows.append(_det(f"a{i}", "SRC-A", "CAM-A", t, "CAM-A-T1-person", 200 + 100 * i, 600))
        # track 2 on camera A: every record rejected by the investigator
        rows.append(_det("r1", "SRC-A", "CAM-A", 3.0, "CAM-A-T2-person", 600, 500, status="Rejected"))
        # track 1 on camera B
        for i, t in enumerate([1.0, 2.0]):
            rows.append(_det(f"b{i}", "SRC-B", "CAM-B", t, "CAM-B-T1-person", 400 + 50 * i, 650))
        db_manager.save_observations_batch(rows)

    def test_gaps_kept_rejected_dropped_and_categories(self):
        spec = SPEC.build_spec(quality="draft")
        ents = {e["entity_id"]: e for e in spec["entities"]}
        self.assertIn("SRC-A:CAM-A-T1-person", ents)
        self.assertNotIn("SRC-A:CAM-A-T2-person", ents)          # all records rejected
        e = ents["SRC-A:CAM-A-T1-person"]
        self.assertEqual(len(e["samples"]), 5)                     # every record kept
        self.assertEqual(e["segments"], [[0, 2], [3, 4]])          # 6 s gap splits the track
        self.assertEqual(e["presence"], "ESTIMATED")
        self.assertEqual(e["position"], "ESTIMATED")
        self.assertTrue(all(p["obs_id"] for p in e["samples"]))
        self.assertIn("NOT SYNCHRONISED", spec["time_basis"])     # no verified start times
        self.assertTrue(all(e["render"] == "proxy" for e in spec["entities"]))   # draft quality
        kinds = [ev["kind"] for ev in spec["events"] if ev["entity_id"] == e["entity_id"]]
        self.assertEqual(kinds, ["appears", "gap_start", "reappears", "last_seen"])
        self.assertTrue(all(z["calibrated"] is False for z in spec["zones"]))

    def test_links_are_inferred_without_path_and_orphans_ignored(self):
        now = db_manager._now()
        with db_manager.get_db_connection() as conn:
            for aid, sa, ta, sb, tb in (("AS-1", "SRC-A", "CAM-A-T1-person", "SRC-B", "CAM-B-T1-person"),
                                        ("AS-2", "GONE-1", "X", "GONE-2", "Y")):
                conn.execute("INSERT INTO track_associations (association_id, source_a, track_a, camera_a, source_b, "
                             "track_b, camera_b, object_class, appearance_similarity, band, reasoning, created_at, "
                             "updated_at) VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?)",
                             (aid, sa, ta, "CAM-A", sb, tb, "CAM-B", "person", 0.81, "Needs review", "test", now, now))
        spec = SPEC.build_spec(quality="draft")
        self.assertEqual(len(spec["links"]), 1)
        ln = spec["links"][0]
        self.assertEqual((ln["epistemic"], ln["path"]), ("INFERRED", "unknown"))
        self.assertEqual(spec["provenance"]["orphan_associations_ignored"], 1)

    def test_calibrated_camera_gives_metric_positions_with_uncertainty(self):
        img = [[100, 700], [1200, 700], [1000, 300], [250, 300]]
        flr = [[0, 0], [6, 0], [5, 8], [1, 8]]
        CAL.save_calibration("CAM-A", img, flr, (1280, 720), source_id="SRC-A")   # owned by this case's source
        spec = SPEC.build_spec(["SRC-A"], quality="draft")
        e = spec["entities"][0]
        self.assertTrue(all(p["r"] is not None and p["r"] > 0 for p in e["samples"]))
        self.assertIn("measured", e["position_basis"])
        z = spec["zones"][0]
        self.assertTrue(z["calibrated"])

    def test_dense_run_used_only_when_it_reproduces_evidence(self):
        def add_run(rate):
            with db_manager.get_db_connection() as conn:
                conn.execute("DELETE FROM trajectory_runs")
                conn.execute("DELETE FROM track_points")
                conn.execute("INSERT INTO trajectory_runs VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
                             ("TRJ-T", "SRC-B", "SRC-B" * 16, "m.pt", "bytetrack.yaml", 0.35, 25.0, 5, 50, 10, rate, 2, 1.0, db_manager._now()))
                for f in range(25, 55, 5):
                    conn.execute("INSERT INTO track_points VALUES (?,?,?,?,?,?,?,?,?,?,?)",
                                 ("TRJ-T", "SRC-B", f, f / 25.0, "CAM-B-T1-person", "person", 0.8, 380, 530, 420, 650))
        add_run(1.0)
        e = next(e for e in SPEC.build_spec(["SRC-B"], quality="draft")["entities"])
        self.assertGreater(len(e["samples"]), 2)
        self.assertIn("dense tracker run", e["sample_source"])
        self.assertEqual(sum(1 for p in e["samples"] if p["obs_id"]), 2)    # evidence records still marked
        add_run(0.5)                                                          # does not reproduce the evidence
        e = next(e for e in SPEC.build_spec(["SRC-B"], quality="draft")["entities"])
        self.assertEqual(len(e["samples"]), 2)
        self.assertIn("evidence records only", e["sample_source"])

    def test_spec_hash_ignores_generation_time(self):
        a = SPEC.build_spec(quality="draft")
        b = SPEC.build_spec(quality="draft")
        b["provenance"]["generated_at"] = "1999-01-01T00:00:00"
        self.assertEqual(SPEC.spec_hash(a), SPEC.spec_hash(b))
        self.assertEqual(a["recon_id"], b["recon_id"])

    def test_static_objects_merged(self):
        objs = [{"object_id": "s:1", "object_class": "chair", "zone_id": "Z", "x": 1.0, "y": 1.0, "frames_seen": 10,
                 "first_t": 0, "last_t": 5},
                {"object_id": "s:2", "object_class": "chair", "zone_id": "Z", "x": 1.2, "y": 1.1, "frames_seen": 4,
                 "first_t": 6, "last_t": 9},
                {"object_id": "s:3", "object_class": "chair", "zone_id": "Z", "x": 4.0, "y": 1.0, "frames_seen": 4,
                 "first_t": 0, "last_t": 9}]
        out = SPEC._merge_duplicate_objects(objs)
        self.assertEqual(len(out), 2)
        self.assertEqual(out[0]["merged_track_ids"], ["s:2"])
        self.assertEqual(out[0]["frames_seen"], 14)


class TrajectoryHelpers(unittest.TestCase):
    def test_iou(self):
        self.assertAlmostEqual(TRJ._iou([0, 0, 10, 10], [0, 0, 10, 10]), 1.0)
        self.assertAlmostEqual(TRJ._iou([0, 0, 10, 10], [5, 0, 15, 10]), 1 / 3)
        self.assertEqual(TRJ._iou([0, 0, 1, 1], [2, 2, 3, 3]), 0.0)


class LegacyExtractorTests(TempDatabaseCase):
    def test_no_invented_entries_exits_or_walks_across_cameras(self):
        from services.reconstruction.cctv_spatial_extractor import extract_cctv_3d_events
        from services.reconstruction.scene_builder import build_scene_config

        db_manager.save_source_record("SRC-A", "a.mp4", "/tmp/a.mp4", "CCTV", camera_id="CAM-A", width=1280, height=720)
        db_manager.save_source_record("SRC-B", "b.mp4", "/tmp/b.mp4", "CCTV", camera_id="CAM-B", width=1280, height=720)
        db_manager.save_observations_batch(
            [_det(f"a{i}", "SRC-A", "CAM-A", t, "CAM-A-T1-person", 300 + 40 * i, 600) for i, t in enumerate([0, 1, 2, 9])]
            + [_det("b0", "SRC-B", "CAM-B", 30.0, "CAM-B-T4-person", 500, 600)])
        now = db_manager._now()
        with db_manager.get_db_connection() as conn:
            conn.execute("INSERT INTO track_associations (association_id, source_a, track_a, camera_a, source_b, track_b, "
                         "camera_b, object_class, appearance_similarity, time_gap_seconds, band, reasoning, created_at, "
                         "updated_at) VALUES ('AS-9','SRC-A','CAM-A-T1-person','CAM-A','SRC-B','CAM-B-T4-person','CAM-B',"
                         "'person',0.8,-21.0,'Needs review','t',?,?)", (now, now))
        evs = extract_cctv_3d_events(None, build_scene_config("Room"))
        actions = {e["action"] for e in evs}
        self.assertFalse(actions & {"enters", "exits"})
        link = [e for e in evs if e["action"] == "possible_same_object"]
        self.assertEqual(len(link), 1)
        self.assertEqual((link[0]["pos_x"], link[0]["pos_z"]), (link[0]["dest_x"], link[0]["dest_z"]))  # no walk
        self.assertEqual(link[0]["timestamp_sec"], 30.0)                  # the later sighting, not the gap
        self.assertEqual(link[0]["epistemic_status"], "INFERRED")
        # the 7 s gap between t=2 and t=9 is not crossed by a movement
        gap = [e for e in evs if e["entity_id"].endswith("CAM-A-T1-person") and abs(e["timestamp_sec"] - 2.0) < 1e-6]
        self.assertTrue(all(e["pos_x"] == e["dest_x"] and e["pos_z"] == e["dest_z"] for e in gap))


@unittest.skipUnless(Path(r"C:\Program Files\Blender Foundation\Blender 5.3\blender.exe").is_file(), "Blender not installed")
class BlenderCompileTests(TempDatabaseCase):
    def setUp(self):
        super().setUp()
        from services.reconstruction import blender_scene_compiler as BSC

        self.BSC = BSC
        self._orig_dir = BSC.SCENES_DIR
        self._out = Path(tempfile.mkdtemp(prefix="trace3d_"))
        BSC.SCENES_DIR = self._out
        db_manager.save_source_record("SRC-A", "a.mp4", "/tmp/a.mp4", "CCTV", camera_id="CAM-A", width=1280, height=720, fps=25.0)
        db_manager.save_observations_batch(
            [_det(f"a{i}", "SRC-A", "CAM-A", t, "CAM-A-T1-person", 200 + 120 * i, 640 - 30 * i)
             for i, t in enumerate([1.0, 2.0, 3.0, 9.0, 10.0])])

    def tearDown(self):
        self.BSC.SCENES_DIR = self._orig_dir
        shutil.rmtree(self._out, ignore_errors=True)
        super().tearDown()

    def test_compile_visibility_extras_and_cache(self):
        spec = SPEC.build_spec(quality="standard", title="unit")
        res = self.BSC.compile_spec(spec)
        self.assertFalse(res["cached"])
        g, raw = _glb_json(res["glb"])
        self.assertEqual(len(g["animations"]), 1)                        # one scene timeline
        nodes = g["nodes"]
        ent = [i for i, n in enumerate(nodes) if (n.get("extras") or {}).get("trace_type") == "entity"]
        self.assertEqual(len(ent), 1)
        ex = nodes[ent[0]]["extras"]
        self.assertEqual(ex["epistemic"], "ESTIMATED")
        self.assertIn("NOT the person", ex["appearance"])
        ev_nodes = [n for n in nodes if (n.get("extras") or {}).get("trace_type") == "evidence"]
        self.assertEqual(len(ev_nodes), 5)
        # visibility: each 1 s-spaced sample is shown for its own interval (t +/- 0.5 s): visible 0.5-3.5 s and
        # 8.5-10.5 s, hidden (scale 0.001) before, during the 3-9 s gap and after. SCENE-mode export samples per
        # frame, so a switch takes at most one frame (1/24 s).
        anim = g["animations"][0]
        ch = next(c for c in anim["channels"] if c["target"]["node"] == ent[0] and c["target"]["path"] == "scale")
        smp = anim["samplers"][ch["sampler"]]

        def read(acc_i):
            acc = g["accessors"][acc_i]
            bv = g["bufferViews"][acc["bufferView"]]
            ncomp = {"SCALAR": 1, "VEC3": 3}[acc["type"]]
            off = 20 + struct.unpack("<I", raw[12:16])[0] + 8 + bv.get("byteOffset", 0) + acc.get("byteOffset", 0)
            return np.frombuffer(raw, dtype=np.float32, count=acc["count"] * ncomp, offset=off).reshape(-1, ncomp)

        times, vals = read(smp["input"])[:, 0], read(smp["output"])[:, 0]

        def scale_at(t):
            i = np.searchsorted(times, t, side="right") - 1
            return vals[max(i, 0)]

        self.assertLess(scale_at(0.40), 0.01)
        self.assertGreater(scale_at(0.55), 0.99)
        self.assertGreater(scale_at(3.40), 0.99)
        self.assertLess(scale_at(3.60), 0.01)
        self.assertLess(scale_at(6.0), 0.01)                             # gap: not shown
        self.assertGreater(scale_at(9.5), 0.99)
        self.assertLess(scale_at(10.65), 0.01)
        again = self.BSC.compile_spec(spec)
        self.assertTrue(again["cached"])

    def test_legacy_entry_point_still_compiles(self):
        glb = self.BSC.compile_reconstruction_to_glb("LEGACY-T", "Room", [
            {"event_id": "E1", "timestamp_sec": 0.0, "end_sec": 3.0, "entity_id": "P1", "entity_label": "Narrated person",
             "entity_type": "person", "action": "enters", "pos_x": -2, "pos_z": 0, "dest_x": 1, "dest_z": 0,
             "epistemic_status": "HYPOTHETICAL"}], force=True)
        self.assertTrue(glb.is_file())
        g, _ = _glb_json(glb)
        ent = [n for n in g["nodes"] if (n.get("extras") or {}).get("trace_type") == "entity"]
        self.assertEqual(ent[0]["extras"]["epistemic"], "HYPOTHETICAL")
        self.assertTrue(any((n.get("extras") or {}).get("trace_type") == "environment" for n in g["nodes"]))

    def test_narrative_continuity_floor_contact_and_props_compile(self):
        from services.reconstruction.narrative_parser import parse_narrative_to_events
        from services.reconstruction.scene_builder import build_scene_config

        scene_cfg = build_scene_config("Room")
        parsed = parse_narrative_to_events(
            "A person entered through the rear door, walked to the table, picked up a bag and left through the main door.",
            scene_cfg,
        )
        evs = parsed["events"]
        self.assertEqual(len(evs), 4)
        self.assertEqual(evs[0]["location"], "Rear Door")
        self.assertEqual((evs[0]["dest_x"], evs[0]["dest_z"]), (-4.0, -4.0))
        self.assertEqual(evs[2]["action"], "picks_up")
        self.assertEqual(evs[2]["location"], "Table")
        self.assertEqual((evs[2]["dest_x"], evs[2]["dest_z"]), (0.0, 0.85))
        self.assertEqual(evs[3]["location"], "Main Door")

        spec = SPEC.spec_from_events(evs, scene_type="Room", quality="standard")
        spec["recon_id"] = "PHASE2-NARR-T"
        self.assertTrue(spec.get("props"))
        res = self.BSC.compile_spec(spec, force=True)
        g, _ = _glb_json(res["glb"])
        self.assertEqual(len(g["animations"]), 1)
        meta = next(n for n in g["nodes"] if (n.get("extras") or {}).get("trace_type") == "meta")
        self.assertIsNotNone(meta["extras"].get("walk_speed_mps"))
        self.assertTrue(any(n["name"].startswith("VIEW_Overview") for n in g["nodes"]))


class ViewerTests(unittest.TestCase):
    def test_viewer_html_contains_data_and_glb(self):
        from ui.components_3d.forensic_viewer import build_viewer_html

        with tempfile.TemporaryDirectory() as td:
            glb = Path(td) / "x.glb"
            glb.write_bytes(b"glTF" + b"\0" * 16)
            spec = {"recon_id": "R", "title": "T</script>", "duration_s": 5, "time_basis": "single recording",
                    "environment": {"note": "n"}, "events": [{"t": 1.0, "label": "a", "epistemic": "OBSERVED", "entity_id": "e"}],
                    "entities": [], "cameras": [], "provenance": {}}
            html = build_viewer_html(spec, glb)
        self.assertIn("AnimationMixer", html)
        self.assertIn('"recon_id": "R"', html)
        self.assertNotIn("T</script>", html)                            # payload cannot close the script tag
        self.assertIn("Z2xURgAAAAAAAAAAAAAAAAAAAAA=", html)                 # base64 of the GLB bytes


if __name__ == "__main__":
    unittest.main()
