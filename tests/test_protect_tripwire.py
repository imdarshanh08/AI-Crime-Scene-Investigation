"""Unit tests for TRACE-AI PROTECT Virtual Tripwire evaluation."""
from __future__ import annotations

import unittest

from services.protect.boundary_geometry import IMAGE_PLANE_CAVEAT, TrackContinuityBridge
from services.protect.tripwire_eval import TripwireEvaluator, validate_tripwire


def _person_box_from_foot(
    cx: float,
    foot_y: float,
    w: float = 40.0,
    h: float = 90.0,
) -> list[float]:
    return [cx - w * 0.5, foot_y - h, cx + w * 0.5, foot_y]


def _det(
    cx: float,
    foot_y: float,
    *,
    track: str = "1",
    cls: str = "person",
    conf: float = 0.9,
    box_w: float = 40.0,
    box_h: float = 90.0,
    **extra,
) -> dict:
    item = {
        "cls": cls,
        "conf": conf,
        "box": _person_box_from_foot(cx, foot_y, w=box_w, h=box_h),
        "track": track,
    }
    item.update(extra)
    return item


class TestTripwireValidation(unittest.TestCase):
    def test_valid_normalized_and_pixel_tripwires(self):
        meta_norm = validate_tripwire(
            {
                "boundary_id": "WIRE-NORM-1",
                "name": "Lobby Line",
                "geometry": [[0.1, 0.5], [0.9, 0.5]],
                "direction_mode": "A_TO_B",
            }
        )
        self.assertEqual(meta_norm["wire_key"], "WIRE-NORM-1")
        self.assertEqual(meta_norm["coord_space"], "normalized")
        self.assertEqual(meta_norm["direction_mode"], "A_TO_B")
        self.assertEqual(len(meta_norm["geometry"]), 2)

        meta_px = TripwireEvaluator.validate_tripwire(
            {
                "rule_id": "RULE-WIRE-PX",
                "geometry": [[50, 180], [590, 180]],
                "direction_mode": "BOTH",
            }
        )
        self.assertEqual(meta_px["wire_key"], "RULE-WIRE-PX")
        self.assertEqual(meta_px["coord_space"], "pixel")
        self.assertEqual(meta_px["direction_mode"], "BOTH")

    def test_invalid_tripwires_rejected(self):
        # Identical endpoints (normalized & pixel)
        with self.assertRaises(ValueError):
            validate_tripwire({"geometry": [[0.5, 0.5], [0.5, 0.5]]})
        with self.assertRaises(ValueError):
            validate_tripwire({"geometry": [[200, 200], [200, 200]], "coord_space": "pixel"})

        # Fewer than 2 endpoints
        with self.assertRaises(ValueError):
            validate_tripwire({"geometry": [[0.1, 0.5]]})
        with self.assertRaises(ValueError):
            validate_tripwire({"geometry": []})

        # More than 2 endpoints (e.g. polygon passed as tripwire)
        with self.assertRaises(ValueError):
            validate_tripwire({"geometry": [[0.1, 0.2], [0.9, 0.2], [0.5, 0.8]]})

        # Invalid direction mode
        with self.assertRaises(ValueError):
            validate_tripwire({"geometry": [[0.1, 0.5], [0.9, 0.5]], "direction_mode": "ENTER"})

        # Out-of-range normalized coordinate
        with self.assertRaises(ValueError):
            validate_tripwire(
                {"geometry": [[-0.1, 0.5], [0.9, 0.5]], "coord_space": "normalized"}
            )


class TestTripwireDirectionAndModes(unittest.TestCase):
    def setUp(self):
        # Horizontal line A=(0.0, 0.5) -> B=(1.0, 0.5) at 640x360 (y=180).
        # signed_side(A, B, pt) > 0 when pt.y > 180 (below line), < 0 when pt.y < 180 (above line).
        # Therefore:
        #   below (y=210) -> above (y=150) is + -> - => A_TO_B
        #   above (y=150) -> below (y=210) is - -> + => B_TO_A
        self.base_wire = {
            "boundary_id": "WIRE-GATE",
            "rule_id": "RULE-GATE",
            "name": "Main Gate",
            "geometry": [[0.0, 0.5], [1.0, 0.5]],
            "priority": "HIGH",
        }

    def test_both_directions_detected_accurately(self):
        ev = TripwireEvaluator(cooldown_sec=5.0)
        wire = {**self.base_wire, "direction_mode": "BOTH"}

        # Track 1 crosses below -> above (A_TO_B)
        # Track 2 crosses above -> below (B_TO_A)
        self.assertEqual(
            ev.evaluate([_det(200, 210, track="1"), _det(440, 150, track="2")], [wire], 0.0, 640, 360),
            [],
        )
        events = ev.evaluate(
            [_det(200, 150, track="1"), _det(440, 210, track="2")],
            [wire],
            0.5,
            640,
            360,
        )
        self.assertEqual(len(events), 2)
        by_tid = {e["logical_track_id"]: e for e in events}
        self.assertEqual(by_tid["1"]["observed_direction"], "A_TO_B")
        self.assertEqual(by_tid["2"]["observed_direction"], "B_TO_A")
        for evt in events:
            self.assertEqual(evt["wire_key"], "WIRE-GATE")
            self.assertEqual(evt["boundary_id"], "WIRE-GATE")
            self.assertEqual(evt["rule_id"], "RULE-GATE")
            self.assertEqual(evt["wire_name"], "Main Gate")
            self.assertEqual(evt["configured_direction"], "BOTH")
            self.assertEqual(evt["priority"], "HIGH")
            self.assertEqual(evt["caveat"], IMAGE_PLANE_CAVEAT)
            self.assertEqual(evt["crossing_count"], 1)
            self.assertAlmostEqual(evt["crossing_point_px"][1], 180.0, places=1)

    def test_direction_restrictions_enforced(self):
        # A_TO_B ignores B_TO_A traffic
        ev_ab = TripwireEvaluator(cooldown_sec=5.0)
        wire_ab = {**self.base_wire, "direction_mode": "A_TO_B"}
        ev_ab.evaluate([_det(320, 150, track="1")], [wire_ab], 0.0, 640, 360)
        # Move above -> below (B_TO_A): ignored
        self.assertEqual(ev_ab.evaluate([_det(320, 210, track="1")], [wire_ab], 0.5, 640, 360), [])
        # Move below -> above (A_TO_B): detected immediately (ignored crossing didn't start cooldown)
        events = ev_ab.evaluate([_det(320, 150, track="1")], [wire_ab], 1.0, 640, 360)
        self.assertEqual(len(events), 1)
        self.assertEqual(events[0]["observed_direction"], "A_TO_B")
        self.assertEqual(events[0]["configured_direction"], "A_TO_B")

        # B_TO_A ignores A_TO_B traffic
        ev_ba = TripwireEvaluator(cooldown_sec=5.0)
        wire_ba = {**self.base_wire, "direction_mode": "B_TO_A"}
        ev_ba.evaluate([_det(320, 210, track="1")], [wire_ba], 0.0, 640, 360)
        # Move below -> above (A_TO_B): ignored
        self.assertEqual(ev_ba.evaluate([_det(320, 150, track="1")], [wire_ba], 0.5, 640, 360), [])
        # Move above -> below (B_TO_A): detected
        events_ba = ev_ba.evaluate([_det(320, 210, track="1")], [wire_ba], 1.0, 640, 360)
        self.assertEqual(len(events_ba), 1)
        self.assertEqual(events_ba[0]["observed_direction"], "B_TO_A")


class TestTripwireCooldownJitterAndEdgeCases(unittest.TestCase):
    def setUp(self):
        self.wire = {
            "boundary_id": "WIRE-DB",
            "name": "Hallway",
            "geometry": [[0.2, 0.5], [0.8, 0.5]],  # x in [128, 511.2], y = 180 on 640x360
            "direction_mode": "BOTH",
        }

    def test_jitter_on_line_suppressed_by_deadband(self):
        ev = TripwireEvaluator(cooldown_sec=5.0, deadband_norm=0.005)
        # Seed well on one side (y=160)
        self.assertEqual(ev.evaluate([_det(320, 160, track="1")], [self.wire], 0.0, 640, 360), [])

        # Jitter +/- 1 px right on top of y=180 (deadband is 0.005 * 360 = 1.8 px)
        for idx, fy in enumerate((179.0, 181.0, 179.5, 180.8, 179.2, 180.5), start=1):
            res = ev.evaluate([_det(320, fy, track="1")], [self.wire], idx * 0.2, 640, 360)
            self.assertEqual(res, [], f"Jitter at foot_y={fy} should stay inside deadband")

        # True crossing past deadband on opposite side (y=200)
        events = ev.evaluate([_det(320, 200, track="1")], [self.wire], 1.5, 640, 360)
        self.assertEqual(len(events), 1)
        self.assertEqual(events[0]["observed_direction"], "B_TO_A")

    def test_cooldown_suppresses_duplicates_and_allows_re_crossing_after_expiry(self):
        ev = TripwireEvaluator(cooldown_sec=5.0)
        # Cross at t=1.0 (above y=160 -> below y=200)
        ev.evaluate([_det(320, 160, track="1")], [self.wire], 0.0, 640, 360)
        first = ev.evaluate([_det(320, 200, track="1")], [self.wire], 1.0, 640, 360)
        self.assertEqual(len(first), 1)
        self.assertEqual(first[0]["crossing_count"], 1)

        # Repeated frames on same side + bounce back within cooldown (<5s) -> suppressed
        self.assertEqual(ev.evaluate([_det(320, 205, track="1")], [self.wire], 1.5, 640, 360), [])
        self.assertEqual(ev.evaluate([_det(320, 160, track="1")], [self.wire], 2.5, 640, 360), [])
        self.assertEqual(ev.evaluate([_det(320, 200, track="1")], [self.wire], 4.5, 640, 360), [])

        # Legitimate crossing after cooldown expires (t=7.0, delta=6.0 >= 5.0)
        second = ev.evaluate([_det(320, 160, track="1")], [self.wire], 7.0, 640, 360)
        self.assertEqual(len(second), 1)
        self.assertEqual(second[0]["observed_direction"], "A_TO_B")
        self.assertEqual(second[0]["crossing_count"], 2)

    def test_walking_around_endpoint_does_not_fire_and_untracked_ignored(self):
        ev = TripwireEvaluator(cooldown_sec=5.0)
        # Wire spans x in [128, 511] at y=180. Walk at x=60 (outside wire segment).
        ev.evaluate([_det(60, 150, track="1")], [self.wire], 0.0, 640, 360)
        self.assertEqual(ev.evaluate([_det(60, 210, track="1")], [self.wire], 0.5, 640, 360), [])

        # Single-frame Untracked detections across frames far apart get distinct UNTRK-* IDs -> never fire
        self.assertEqual(ev.evaluate([_det(320, 150, track="Untracked")], [self.wire], 1.0, 640, 360), [])
        self.assertEqual(ev.evaluate([_det(320, 210, track="Untracked")], [self.wire], 1.5, 640, 360), [])

        # Manually supplied UNTRK-* without continuity_bridged=True is ignored
        self.assertEqual(
            ev.evaluate(
                [_det(320, 150, track="Untracked", logical_track_id="UNTRK-9-1", continuity_bridged=False)],
                [self.wire],
                2.0,
                640,
                360,
            ),
            [],
        )
        self.assertEqual(
            ev.evaluate(
                [_det(320, 210, track="Untracked", logical_track_id="UNTRK-9-1", continuity_bridged=False)],
                [self.wire],
                2.5,
                640,
                360,
            ),
            [],
        )


class TestTripwireMultiSubjectMultiWireAndContinuity(unittest.TestCase):
    def test_multiple_subjects_and_multiple_tripwires_same_pass(self):
        ev = TripwireEvaluator(cooldown_sec=5.0)
        wires = [
            {
                "boundary_id": "WIRE-HORIZ",
                "name": "Entrance",
                "geometry": [[0.0, 0.5], [1.0, 0.5]],
                "direction_mode": "BOTH",
            },
            {
                "boundary_id": "WIRE-VERT",
                "name": "Hall Split",
                "geometry": [[0.5, 0.0], [0.5, 1.0]],
                "direction_mode": "A_TO_B",  # left -> right (+ -> -)
            },
        ]

        # Frame 0: Track 1 top-left (200, 150), Track 2 bottom-left (280, 210), Track 3 mid-left (290, 220)
        ev.evaluate(
            [
                _det(200, 150, track="1"),
                _det(280, 210, track="2"),
                _det(290, 220, track="3"),
            ],
            wires,
            0.0,
            640,
            360,
        )

        # Frame 1:
        # - Track 1 crosses WIRE-HORIZ (B_TO_A) to (200, 210)
        # - Track 2 crosses BOTH WIRE-HORIZ (A_TO_B) and WIRE-VERT (A_TO_B) to (360, 150)
        # - Track 3 crosses WIRE-VERT (A_TO_B) to (350, 220)
        events = ev.evaluate(
            [
                _det(200, 210, track="1"),
                _det(360, 150, track="2"),
                _det(350, 220, track="3"),
            ],
            wires,
            0.4,
            640,
            360,
        )

        pairs = {(e["wire_key"], e["logical_track_id"]): e["observed_direction"] for e in events}
        self.assertEqual(
            pairs,
            {
                ("WIRE-HORIZ", "1"): "B_TO_A",
                ("WIRE-HORIZ", "2"): "A_TO_B",
                ("WIRE-VERT", "2"): "A_TO_B",
                ("WIRE-VERT", "3"): "A_TO_B",
            },
        )

    def test_track_interruption_and_id_switch_bridged_by_continuity(self):
        bridge = TrackContinuityBridge(max_gap_sec=1.5, max_anchor_dist_norm=0.10, min_iou=0.2)
        ev = TripwireEvaluator(cooldown_sec=5.0, bridge=bridge)
        wire = {
            "boundary_id": "WIRE-DOOR",
            "name": "Doorway",
            "geometry": [[0.0, 0.5], [1.0, 0.5]],
            "direction_mode": "A_TO_B",
        }

        # Frame 0 (t=0.0): raw track "1" just below line (y=192 on 640x360 -> 0.533)
        ev.evaluate([_det(320, 192, track="1")], [wire], 0.0, 640, 360)

        # Frame 1 (t=0.4): brief tracker dropout
        self.assertEqual(ev.evaluate([], [wire], 0.4, 640, 360), [])

        # Frame 2 (t=0.8): reacquired across the line (y=168 -> 0.467, delta_norm=0.066 <= 0.10) with new ID "7"
        events = ev.evaluate([_det(322, 168, track="7")], [wire], 0.8, 640, 360)
        self.assertEqual(len(events), 1)
        self.assertEqual(events[0]["logical_track_id"], "1")
        self.assertEqual(events[0]["observed_direction"], "A_TO_B")
        self.assertTrue(events[0]["det"]["continuity_bridged"])
        self.assertEqual(events[0]["det"]["track"], "7")

    def test_pre_bridged_detections_and_filters(self):
        ext_bridge = TrackContinuityBridge(max_gap_sec=1.5, max_anchor_dist_norm=0.10, min_iou=0.2)
        ev = TripwireEvaluator(cooldown_sec=5.0)
        disabled_wire = {
            "boundary_id": "WIRE-OFF",
            "geometry": [[0.0, 0.5], [1.0, 0.5]],
            "direction_mode": "BOTH",
            "is_enabled": 0,
        }
        polygon_zone = {
            "boundary_id": "POLY-1",
            "boundary_type": "POLYGON_ZONE",
            "geometry": [[0.1, 0.1], [0.9, 0.1], [0.9, 0.9], [0.1, 0.9]],
        }
        filtered_wire = {
            "boundary_id": "WIRE-PERSON",
            "geometry": [[0.0, 0.5], [1.0, 0.5]],
            "direction_mode": "BOTH",
            "target_classes": ["person"],
            "min_confidence": 0.5,
        }

        # Frame 0: external bridge resolves Untracked -> UNTRK-1-1, plus a car (filtered out by target_classes)
        f0 = ext_bridge.update_frame(
            [_det(320, 192, track="Untracked", conf=0.85), _det(120, 192, track="9", cls="car", conf=0.95)],
            0.0,
            640,
            360,
        )
        self.assertEqual(ev.evaluate(f0, [disabled_wire, polygon_zone, filtered_wire], 0.0, 640, 360), [])

        # Frame 1: Untracked detection bridged across line to UNTRK-1-1; car also crosses but is filtered out
        f1 = ext_bridge.update_frame(
            [_det(320, 168, track="Untracked", conf=0.85), _det(120, 168, track="9", cls="car", conf=0.95)],
            0.5,
            640,
            360,
        )
        events = ev.evaluate(f1, [disabled_wire, polygon_zone, filtered_wire], 0.5, 640, 360)
        self.assertEqual(len(events), 1)
        self.assertEqual(events[0]["wire_key"], "WIRE-PERSON")
        self.assertTrue(events[0]["logical_track_id"].startswith("UNTRK-"))
        self.assertTrue(events[0]["det"]["continuity_bridged"])
        self.assertEqual(events[0]["observed_direction"], "A_TO_B")

        # Strict evaluator rejects invalid wire inside evaluate()
        strict_ev = TripwireEvaluator(strict=True)
        with self.assertRaises(ValueError):
            strict_ev.evaluate(f1, [{"geometry": [[0.5, 0.5], [0.5, 0.5]]}], 1.0, 640, 360)


class TestTripwireResolutionIndependence(unittest.TestCase):
    def test_normalized_tripwire_consistent_across_360p_and_1080p(self):
        wire = {
            "boundary_id": "WIRE-RES",
            "name": "Corridor",
            "geometry": [[0.15, 0.5], [0.85, 0.5]],
            "direction_mode": "BOTH",
        }
        norm_trajectory = [
            (0.5, 0.44),
            (0.5, 0.499),  # inside deadband near 0.5
            (0.5, 0.56),   # crosses B_TO_A
        ]

        results = {}
        for label, (fw, fh) in (("360p", (640, 360)), ("1080p", (1920, 1080))):
            ev = TripwireEvaluator(cooldown_sec=5.0)
            emitted = []
            for idx, (nx, ny) in enumerate(norm_trajectory):
                det = _det(
                    nx * fw,
                    ny * fh,
                    track="1",
                    box_w=0.06 * fw,
                    box_h=0.25 * fh,
                )
                emitted.extend(ev.evaluate([det], [wire], idx * 0.5, fw, fh))
            results[label] = emitted

        self.assertEqual(len(results["360p"]), 1)
        self.assertEqual(len(results["1080p"]), 1)
        e360 = results["360p"][0]
        e1080 = results["1080p"][0]
        self.assertEqual(e360["observed_direction"], e1080["observed_direction"])
        self.assertEqual(e360["observed_direction"], "B_TO_A")
        self.assertAlmostEqual(e360["crossing_point_px"][0] / 640.0, e1080["crossing_point_px"][0] / 1920.0, places=2)
        self.assertAlmostEqual(e360["crossing_point_px"][1] / 360.0, e1080["crossing_point_px"][1] / 1080.0, places=2)


if __name__ == "__main__":
    unittest.main()
