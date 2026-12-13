"""Unit tests for PROTECT stateful Polygon Monitoring Zone evaluator."""
from __future__ import annotations

import json
import sys
import unittest
from pathlib import Path
from typing import Dict, List

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from services.protect.boundary_geometry import (  # noqa: E402
    IMAGE_PLANE_CAVEAT,
    validate_boundary_geometry,
)
from services.protect.polygon_zone_eval import PolygonZoneEvaluator  # noqa: E402


def _det(
    box: List[float],
    *,
    cls_name: str = "person",
    track: str = "1",
    conf: float = 0.9,
) -> Dict:
    return {
        "cls": cls_name,
        "conf": conf,
        "box": list(box),
        "track": track,
    }


def _box_from_footpoint(fx: float, fy: float, half_w: float = 20.0, height: float = 100.0) -> List[float]:
    """Construct [x1, y1, x2, y2] whose bottom-center footpoint is exactly (fx, fy)."""
    return [fx - half_w, fy - height, fx + half_w, fy]


NORM_CENTER_ZONE = [[0.25, 0.25], [0.75, 0.25], [0.75, 0.75], [0.25, 0.75]]


class TestPolygonBoundaryValidation(unittest.TestCase):
    def test_valid_and_invalid_polygons(self) -> None:
        # Valid normalized triangle and rectangle
        tri = validate_boundary_geometry("POLYGON_ZONE", [[0.1, 0.1], [0.5, 0.1], [0.3, 0.6]], direction_mode="enter")
        self.assertEqual(len(tri), 3)
        rect = validate_boundary_geometry("POLYGON_ZONE", NORM_CENTER_ZONE, direction_mode="BOTH")
        self.assertEqual(len(rect), 4)

        # Valid legacy pixel polygon when require_normalized=False
        px_poly = validate_boundary_geometry(
            "POLYGON_ZONE",
            [[100, 100], [400, 100], [400, 300], [100, 300]],
            direction_mode="exit",
            require_normalized=False,
        )
        self.assertEqual(len(px_poly), 4)

        # Too few vertices
        with self.assertRaises(ValueError):
            validate_boundary_geometry("POLYGON_ZONE", [[0.1, 0.1], [0.5, 0.5]])

        # Collinear / zero-area vertices
        with self.assertRaises(ValueError):
            validate_boundary_geometry("POLYGON_ZONE", [[0.1, 0.1], [0.3, 0.3], [0.6, 0.6]])

        # Out-of-bounds normalized coordinates
        with self.assertRaises(ValueError):
            validate_boundary_geometry(
                "POLYGON_ZONE",
                [[0.1, 0.1], [1.2, 0.1], [0.5, 0.5]],
                require_normalized=True,
            )

        # Non-finite coordinates
        with self.assertRaises(ValueError):
            validate_boundary_geometry(
                "POLYGON_ZONE",
                [[0.1, 0.1], [float("nan"), 0.2], [0.5, 0.5]],
            )

        # Invalid direction mode for polygon
        with self.assertRaises(ValueError):
            validate_boundary_geometry("POLYGON_ZONE", NORM_CENTER_ZONE, direction_mode="A_TO_B")

    def test_evaluator_handles_invalid_zones(self) -> None:
        bad_zone = {
            "boundary_id": "BAD-1",
            "name": "Degenerate",
            "geometry": [[0.1, 0.1], [0.2, 0.2], [0.3, 0.3]],
            "coord_space": "normalized",
            "direction_mode": "ENTER",
        }
        good_zone = {
            "boundary_id": "GOOD-1",
            "name": "Valid",
            "geometry": NORM_CENTER_ZONE,
            "coord_space": "normalized",
            "direction_mode": "ENTER",
        }
        det_inside = _det(_box_from_footpoint(320.0, 180.0), track="1")

        # Non-strict skips invalid zone and still evaluates valid zone
        ev_lenient = PolygonZoneEvaluator(strict_validation=False)
        events = ev_lenient.evaluate([det_inside], [bad_zone, good_zone], ts_sec=0.0, frame_w=640, frame_h=360)
        self.assertEqual(len(events), 1)
        self.assertEqual(events[0]["boundary_id"], "GOOD-1")

        # Strict raises ValueError on invalid zone
        ev_strict = PolygonZoneEvaluator(strict_validation=True)
        with self.assertRaises(ValueError):
            ev_strict.evaluate([det_inside], [bad_zone], ts_sec=0.0, frame_w=640, frame_h=360)


class TestFootpointAndEdgeContainment(unittest.TestCase):
    def test_exact_boundary_edge_and_footpoint_anchor(self) -> None:
        # Frame 640x360 -> NORM_CENTER_ZONE projects to x=[160..480], y=[90..270]
        zone = {
            "boundary_id": "Z-EDGE",
            "name": "Edge Zone",
            "geometry": NORM_CENTER_ZONE,
            "coord_space": "normalized",
            "trigger_on": "enter",
        }

        # 1) Box center is inside (y_center=250 <= 270), but bottom footpoint is OUTSIDE (y2=300 > 270).
        ev = PolygonZoneEvaluator()
        outside_foot = _det([300.0, 200.0, 340.0, 300.0], track="1")
        self.assertEqual(ev.evaluate([outside_foot], [zone], ts_sec=0.0, frame_w=640, frame_h=360), [])

        # 2) Top of box is above polygon (y1=10 < 90), footpoint sits EXACTLY on left boundary edge (160.0, 90.0)
        on_vertex_edge = _det(_box_from_footpoint(160.0, 90.0, half_w=20.0, height=80.0), track="2")
        events_v = ev.evaluate([on_vertex_edge], [zone], ts_sec=0.5, frame_w=640, frame_h=360)
        self.assertEqual(len(events_v), 1)
        self.assertEqual(events_v[0]["logical_track_id"], "2")
        self.assertEqual(events_v[0]["anchor_px"], (160.0, 90.0))

        # 3) Footpoint on right edge midpoint (480.0, 180.0)
        on_right_edge = _det(_box_from_footpoint(480.0, 180.0), track="3")
        events_r = ev.evaluate([on_right_edge], [zone], ts_sec=1.0, frame_w=640, frame_h=360)
        self.assertEqual(len(events_r), 1)
        self.assertEqual(events_r[0]["anchor_px"], (480.0, 180.0))


class TestTransitionsAndDwell(unittest.TestCase):
    def _zone(self, mode: str, *, dwell_sec: float = 0.0, cooldown_sec: float = 5.0) -> Dict:
        return {
            "boundary_id": f"Z-{mode.upper()}",
            "rule_id": f"R-{mode.upper()}",
            "name": f"Zone {mode}",
            "geometry_json": json.dumps(NORM_CENTER_ZONE),
            "coord_space": "normalized",
            "trigger_on": mode,
            "target_classes": ["person"],
            "dwell_sec": dwell_sec,
            "cooldown_sec": cooldown_sec,
            "priority": "HIGH",
            "is_enabled": 1,
        }

    def test_enter_mode_and_payload_fields(self) -> None:
        ev = PolygonZoneEvaluator()
        z = self._zone("enter", cooldown_sec=5.0)
        out_det = _det(_box_from_footpoint(60.0, 60.0), track="T1")
        in_det = _det(_box_from_footpoint(320.0, 180.0), track="T1")

        self.assertEqual(ev.evaluate([out_det], [z], ts_sec=0.0, frame_w=640, frame_h=360), [])

        e1 = ev.evaluate([in_det], [z], ts_sec=1.0, frame_w=640, frame_h=360)
        self.assertEqual(len(e1), 1)
        evt = e1[0]
        for key in (
            "zone_key",
            "boundary_id",
            "rule_id",
            "zone_name",
            "transition",
            "direction_mode",
            "det",
            "logical_track_id",
            "anchor_px",
            "anchor_norm",
            "dwell_sec",
            "breach_count",
            "ts_sec",
            "priority",
            "caveat",
        ):
            self.assertIn(key, evt)
        self.assertEqual(evt["zone_key"], "Z-ENTER")
        self.assertEqual(evt["boundary_id"], "Z-ENTER")
        self.assertEqual(evt["rule_id"], "R-ENTER")
        self.assertEqual(evt["transition"], "ENTER")
        self.assertEqual(evt["direction_mode"], "ENTER")
        self.assertEqual(evt["logical_track_id"], "T1")
        self.assertEqual(evt["breach_count"], 1)
        self.assertEqual(evt["dwell_sec"], 0.0)
        self.assertEqual(evt["priority"], "HIGH")
        self.assertEqual(evt["caveat"], IMAGE_PLANE_CAVEAT)

        # Staying inside must not emit another ENTER; exiting must not emit EXIT in ENTER mode
        self.assertEqual(ev.evaluate([in_det], [z], ts_sec=2.0, frame_w=640, frame_h=360), [])
        self.assertEqual(ev.evaluate([out_det], [z], ts_sec=3.0, frame_w=640, frame_h=360), [])

        # Re-entering after cooldown resets cleanly and fires ENTER again
        e2 = ev.evaluate([in_det], [z], ts_sec=7.0, frame_w=640, frame_h=360)
        self.assertEqual(len(e2), 1)
        self.assertEqual(e2[0]["transition"], "ENTER")
        self.assertEqual(e2[0]["breach_count"], 2)

    def test_exit_mode_and_untracked_rejection(self) -> None:
        ev = PolygonZoneEvaluator()
        z = self._zone("ExIt", cooldown_sec=4.0)
        in_det = _det(_box_from_footpoint(320.0, 180.0), track="T1")
        out_det = _det(_box_from_footpoint(60.0, 60.0), track="T1")

        # Entering does not emit in EXIT mode
        self.assertEqual(ev.evaluate([in_det], [z], ts_sec=0.0, frame_w=640, frame_h=360), [])
        # Exiting emits EXIT
        e_exit = ev.evaluate([out_det], [z], ts_sec=1.0, frame_w=640, frame_h=360)
        self.assertEqual(len(e_exit), 1)
        self.assertEqual(e_exit[0]["transition"], "EXIT")
        self.assertEqual(e_exit[0]["direction_mode"], "EXIT")
        self.assertEqual(e_exit[0]["breach_count"], 1)

        # Remaining outside emits nothing
        self.assertEqual(ev.evaluate([out_det], [z], ts_sec=2.0, frame_w=640, frame_h=360), [])

        # Re-enter then exit after cooldown emits second EXIT
        self.assertEqual(ev.evaluate([in_det], [z], ts_sec=4.0, frame_w=640, frame_h=360), [])
        e_exit2 = ev.evaluate([out_det], [z], ts_sec=5.5, frame_w=640, frame_h=360)
        self.assertEqual(len(e_exit2), 1)
        self.assertEqual(e_exit2[0]["breach_count"], 2)

        # Untracked detection cannot trigger EXIT
        untrk_in = _det(_box_from_footpoint(320.0, 180.0), track="Untracked")
        untrk_out = _det(_box_from_footpoint(60.0, 60.0), track="Untracked")
        self.assertEqual(ev.evaluate([untrk_in], [z], ts_sec=6.0, frame_w=640, frame_h=360), [])
        self.assertEqual(ev.evaluate([untrk_out], [z], ts_sec=6.5, frame_w=640, frame_h=360), [])

    def test_both_mode_and_continuous_dwell(self) -> None:
        ev = PolygonZoneEvaluator()
        z_both = self._zone("both", dwell_sec=2.0, cooldown_sec=5.0)
        in_det = _det(_box_from_footpoint(320.0, 180.0), track="T1")
        out_det = _det(_box_from_footpoint(60.0, 60.0), track="T1")

        # Continuous presence interrupted at t=1.5 before 2.0s dwell
        self.assertEqual(ev.evaluate([in_det], [z_both], ts_sec=0.0, frame_w=640, frame_h=360), [])
        self.assertEqual(ev.evaluate([in_det], [z_both], ts_sec=1.0, frame_w=640, frame_h=360), [])
        self.assertEqual(ev.evaluate([out_det], [z_both], ts_sec=1.5, frame_w=640, frame_h=360), [])

        # Fresh entry at t=2.0 -> reaches 2.0s continuous dwell at t=4.0 -> fires ENTER
        self.assertEqual(ev.evaluate([in_det], [z_both], ts_sec=2.0, frame_w=640, frame_h=360), [])
        self.assertEqual(ev.evaluate([in_det], [z_both], ts_sec=3.0, frame_w=640, frame_h=360), [])
        e_enter = ev.evaluate([in_det], [z_both], ts_sec=4.0, frame_w=640, frame_h=360)
        self.assertEqual(len(e_enter), 1)
        self.assertEqual(e_enter[0]["transition"], "ENTER")
        self.assertEqual(e_enter[0]["dwell_sec"], 2.0)

        # Exiting at t=4.5 fires EXIT immediately (per-transition cooldown is independent of ENTER)
        e_exit = ev.evaluate([out_det], [z_both], ts_sec=4.5, frame_w=640, frame_h=360)
        self.assertEqual(len(e_exit), 1)
        self.assertEqual(e_exit[0]["transition"], "EXIT")
        self.assertEqual(e_exit[0]["dwell_sec"], 2.0)

        # Untracked subject cannot satisfy dwell_sec > 0
        untrk_in = _det(_box_from_footpoint(330.0, 180.0), track="Untracked")
        for t in (10.0, 11.0, 12.5, 14.0):
            self.assertEqual(ev.evaluate([untrk_in], [z_both], ts_sec=t, frame_w=640, frame_h=360), [])


class TestMultiZoneAndMultiSubject(unittest.TestCase):
    def test_multiple_zones_and_multiple_subjects(self) -> None:
        ev = PolygonZoneEvaluator()
        zones = [
            {
                "boundary_id": "Z-LEFT",
                "name": "Left Bay",
                "geometry": [[0.05, 0.1], [0.45, 0.1], [0.45, 0.9], [0.05, 0.9]],
                "coord_space": "normalized",
                "direction_mode": "ENTER",
                "target_classes": ["person"],
                "priority": "HIGH",
                "is_enabled": 1,
            },
            {
                "boundary_id": "Z-RIGHT",
                "name": "Right Dock",
                "geometry": [[0.55, 0.1], [0.95, 0.1], [0.95, 0.9], [0.55, 0.9]],
                "coord_space": "normalized",
                "direction_mode": "BOTH",
                "target_classes": ["person", "car"],
                "priority": "MEDIUM",
                "is_enabled": 1,
            },
            {
                "boundary_id": "Z-OFF",
                "name": "Disabled Zone",
                "geometry": NORM_CENTER_ZONE,
                "coord_space": "normalized",
                "direction_mode": "BOTH",
                "is_enabled": 0,
            },
        ]

        # Frame 0: person P1 in Z-LEFT, car C1 in Z-RIGHT, person P2 outside both
        dets_0 = [
            _det(_box_from_footpoint(160.0, 180.0), cls_name="person", track="P1"),
            _det(_box_from_footpoint(480.0, 180.0), cls_name="car", track="C1"),
            _det(_box_from_footpoint(320.0, 180.0), cls_name="person", track="P2"),
        ]
        e0 = ev.evaluate(dets_0, zones, ts_sec=0.0, frame_w=640, frame_h=360)
        self.assertEqual(
            {(e["zone_key"], e["logical_track_id"], e["transition"]) for e in e0},
            {("Z-LEFT", "P1", "ENTER"), ("Z-RIGHT", "C1", "ENTER")},
        )

        # Frame 1: P1 stays in Z-LEFT, P2 enters Z-RIGHT, C1 exits Z-RIGHT
        dets_1 = [
            _det(_box_from_footpoint(170.0, 180.0), cls_name="person", track="P1"),
            _det(_box_from_footpoint(470.0, 180.0), cls_name="person", track="P2"),
            _det(_box_from_footpoint(320.0, 180.0), cls_name="car", track="C1"),
        ]
        e1 = ev.evaluate(dets_1, zones, ts_sec=1.0, frame_w=640, frame_h=360)
        self.assertEqual(
            {(e["zone_key"], e["logical_track_id"], e["transition"]) for e in e1},
            {("Z-RIGHT", "P2", "ENTER"), ("Z-RIGHT", "C1", "EXIT")},
        )


class TestResolutionScaling(unittest.TestCase):
    def test_normalized_coords_stay_aligned_across_resolutions(self) -> None:
        zone = {
            "boundary_id": "Z-RES",
            "name": "Normalized Zone",
            "geometry": NORM_CENTER_ZONE,
            "coord_space": "normalized",
            "direction_mode": "BOTH",
        }
        # Test exact normalized footpoint positions on both 640x360 and 1920x1080
        resolutions = [(640, 360), (1920, 1080)]
        outputs = []
        for w, h in resolutions:
            ev = PolygonZoneEvaluator()
            # (0.10, 0.50) outside -> (0.25, 0.50) on exact left edge -> (0.50, 0.50) inside -> (0.85, 0.50) outside
            e_out1 = ev.evaluate([_det(_box_from_footpoint(0.10 * w, 0.50 * h), track="1")], [zone], 0.0, w, h)
            e_edge = ev.evaluate([_det(_box_from_footpoint(0.25 * w, 0.50 * h), track="1")], [zone], 1.0, w, h)
            e_in = ev.evaluate([_det(_box_from_footpoint(0.50 * w, 0.50 * h), track="1")], [zone], 2.0, w, h)
            e_exit = ev.evaluate([_det(_box_from_footpoint(0.85 * w, 0.50 * h), track="1")], [zone], 3.0, w, h)
            outputs.append((e_out1, e_edge, e_in, e_exit))

        for e_out1, e_edge, e_in, e_exit in outputs:
            self.assertEqual(e_out1, [])
            self.assertEqual(len(e_edge), 1)
            self.assertEqual(e_edge[0]["transition"], "ENTER")
            self.assertEqual(e_edge[0]["anchor_norm"], (0.25, 0.5))
            self.assertEqual(e_in, [])
            self.assertEqual(len(e_exit), 1)
            self.assertEqual(e_exit[0]["transition"], "EXIT")
            self.assertEqual(e_exit[0]["anchor_norm"], (0.85, 0.5))

    def test_legacy_pixel_coords_supported(self) -> None:
        ev = PolygonZoneEvaluator()
        legacy_zone = {
            "rule_id": "RULE-LEGACY-1",
            "name": "Legacy Pixel Zone",
            "zone_coords": [[100, 100], [300, 100], [300, 260], [100, 260]],
            "coord_space": "pixel",
            "direction_mode": "ENTER",
        }
        e1 = ev.evaluate([_det(_box_from_footpoint(200.0, 200.0), track="1")], [legacy_zone], 0.0, 640, 360)
        self.assertEqual(len(e1), 1)
        self.assertEqual(e1[0]["rule_id"], "RULE-LEGACY-1")
        self.assertEqual(e1[0]["transition"], "ENTER")


class TestTrackContinuityAndCooldown(unittest.TestCase):
    def test_temporary_tracking_loss_and_id_switch_no_double_enter(self) -> None:
        ev = PolygonZoneEvaluator(missing_grace_sec=1.5, default_cooldown_sec=5.0)
        zone = {
            "boundary_id": "Z-CONT",
            "name": "Continuity Zone",
            "geometry": NORM_CENTER_ZONE,
            "coord_space": "normalized",
            "direction_mode": "BOTH",
        }

        # t=0.0: track "1" enters inside zone -> ENTER
        e0 = ev.evaluate([_det(_box_from_footpoint(320.0, 180.0), track="1")], [zone], 0.0, 640, 360)
        self.assertEqual(len(e0), 1)
        self.assertEqual(e0[0]["transition"], "ENTER")
        self.assertEqual(e0[0]["logical_track_id"], "1")

        # t=0.5: brief detector drop (within 1.5s grace) -> no false EXIT
        e1 = ev.evaluate([], [zone], 0.5, 640, 360)
        self.assertEqual(e1, [])

        # t=1.0: subject reappears inside with switched raw ID "7" near previous box
        # TrackContinuityBridge bridges "7" -> logical_track_id "1", so NO false double ENTER
        e2 = ev.evaluate([_det(_box_from_footpoint(324.0, 182.0), track="7")], [zone], 1.0, 640, 360)
        self.assertEqual(e2, [])

        # t=1.5: bridged track "7" walks outside -> emits EXIT for logical_track_id "1"
        e3 = ev.evaluate([_det(_box_from_footpoint(100.0, 180.0), track="7")], [zone], 1.5, 640, 360)
        self.assertEqual(len(e3), 1)
        self.assertEqual(e3[0]["transition"], "EXIT")
        self.assertEqual(e3[0]["logical_track_id"], "1")

    def test_missing_beyond_grace_expires_without_fabricating_exit(self) -> None:
        ev = PolygonZoneEvaluator(missing_grace_sec=1.5, default_cooldown_sec=0.0)
        zone = {
            "boundary_id": "Z-GRACE",
            "name": "Grace Zone",
            "geometry": NORM_CENTER_ZONE,
            "coord_space": "normalized",
            "direction_mode": "BOTH",
        }
        e0 = ev.evaluate([_det(_box_from_footpoint(320.0, 180.0), track="1")], [zone], 0.0, 640, 360)
        self.assertEqual(len(e0), 1)
        self.assertEqual(e0[0]["transition"], "ENTER")

        # Missing for 2.0s (> 1.5s grace): expires inside state without fabricating EXIT
        self.assertEqual(ev.evaluate([], [zone], 2.0, 640, 360), [])

        # Reappearing inside at t=2.5 (with cooldown=0) triggers a fresh ENTER
        e2 = ev.evaluate([_det(_box_from_footpoint(320.0, 180.0), track="1")], [zone], 2.5, 640, 360)
        self.assertEqual(len(e2), 1)
        self.assertEqual(e2[0]["transition"], "ENTER")

    def test_duplicate_alert_suppression_via_cooldown(self) -> None:
        ev = PolygonZoneEvaluator(default_cooldown_sec=5.0)
        zone = {
            "boundary_id": "Z-CD",
            "name": "Cooldown Zone",
            "geometry": NORM_CENTER_ZONE,
            "coord_space": "normalized",
            "direction_mode": "ENTER",
            "cooldown_sec": 5.0,
        }
        in_det = _det(_box_from_footpoint(320.0, 180.0), track="T1")
        out_det = _det(_box_from_footpoint(60.0, 60.0), track="T1")

        # t=0.0: first ENTER fires
        e0 = ev.evaluate([in_det], [zone], 0.0, 640, 360)
        self.assertEqual(len(e0), 1)

        # t=1.0 exit, t=2.0 re-enter (within 5.0s cooldown) -> suppressed
        self.assertEqual(ev.evaluate([out_det], [zone], 1.0, 640, 360), [])
        self.assertEqual(ev.evaluate([in_det], [zone], 2.0, 640, 360), [])

        # Staying inside past t=5.0 does not fire delayed ENTER mid-stay
        self.assertEqual(ev.evaluate([in_det], [zone], 5.5, 640, 360), [])

        # Exiting at t=6.0 and re-entering at t=6.5 (6.5 - 0.0 >= 5.0) -> fires again
        self.assertEqual(ev.evaluate([out_det], [zone], 6.0, 640, 360), [])
        e_re = ev.evaluate([in_det], [zone], 6.5, 640, 360)
        self.assertEqual(len(e_re), 1)
        self.assertEqual(e_re[0]["transition"], "ENTER")
        self.assertEqual(e_re[0]["breach_count"], 2)

        # Other track T2 at another spot inside the zone is NOT suppressed by T1's cooldown
        e_t2 = ev.evaluate(
            [in_det, _det(_box_from_footpoint(420.0, 220.0), track="T2")],
            [zone],
            6.6,
            640,
            360,
        )
        self.assertEqual(len(e_t2), 1)
        self.assertEqual(e_t2[0]["logical_track_id"], "T2")


if __name__ == "__main__":
    unittest.main()
