"""Unit tests for PROTECT Dwell-Time Monitoring Zone evaluation."""
from __future__ import annotations

import unittest

from services.protect.boundary_geometry import IMAGE_PLANE_CAVEAT, TrackContinuityBridge
from services.protect.dwell_zone_eval import DwellZoneEvaluator, parse_dwell_zone


def _make_zone(
    zone_key: str = "Z-1",
    *,
    boundary_id: str = "BND-1",
    rule_id: str = "R-1",
    zone_name: str = "Lobby Loiter Zone",
    geometry=None,
    dwell_threshold_sec: float = 3.0,
    cooldown_sec: float = 0.0,
    target_classes=None,
    priority: str = "HIGH",
    is_enabled: int = 1,
):
    return {
        "zone_key": zone_key,
        "boundary_id": boundary_id,
        "rule_id": rule_id,
        "zone_name": zone_name,
        "boundary_type": "DWELL_ZONE",
        "geometry": geometry
        if geometry is not None
        else [[0.25, 0.25], [0.75, 0.25], [0.75, 0.75], [0.25, 0.75]],
        "dwell_threshold_sec": dwell_threshold_sec,
        "cooldown_sec": cooldown_sec,
        "target_classes": target_classes if target_classes is not None else ["person"],
        "priority": priority,
        "is_enabled": is_enabled,
    }


def _det_norm_footpoint(
    fx: float,
    fy: float,
    w: int,
    h: int,
    *,
    track: str = "TRK-1",
    cls: str = "person",
    conf: float = 0.91,
    box_w_norm: float = 0.08,
    box_h_norm: float = 0.20,
):
    bw = box_w_norm * w
    bh = box_h_norm * h
    cx = fx * w
    y2 = fy * h
    return {
        "cls": cls,
        "conf": conf,
        "track": track,
        "box": [cx - bw * 0.5, max(0.0, y2 - bh), cx + bw * 0.5, y2],
    }


class TestDwellZoneEvaluator(unittest.TestCase):
    def test_below_threshold_never_alerts(self) -> None:
        ev = DwellZoneEvaluator()
        zones = [_make_zone(dwell_threshold_sec=3.0)]
        for ts in (0.0, 0.5, 1.0, 2.0, 2.95):
            det = _det_norm_footpoint(0.5, 0.5, 640, 480, track="TRK-1")
            hits = ev.evaluate([det], zones, ts_sec=ts, frame_w=640, frame_h=480)
            self.assertEqual(hits, [], f"Expected no dwell alert before threshold at t={ts}")

        active = ev.get_active_dwells(ts_sec=2.95)
        self.assertEqual(len(active), 1)
        self.assertAlmostEqual(active[0]["dwell_sec"], 2.95, places=4)
        self.assertFalse(active[0]["alert_fired_for_visit"])

    def test_exact_threshold_with_float_rounding_tolerance_fires_once(self) -> None:
        # In IEEE-754 float: 2.3 - 0.3 == 1.9999999999999998 (< 2.0 without tolerance)
        ev = DwellZoneEvaluator()
        zones = [_make_zone(dwell_threshold_sec=2.0)]
        det = _det_norm_footpoint(0.5, 0.5, 640, 480, track="TRK-7")

        self.assertEqual(ev.evaluate([det], zones, ts_sec=0.3, frame_w=640, frame_h=480), [])
        hits = ev.evaluate([det], zones, ts_sec=2.3, frame_w=640, frame_h=480)
        self.assertEqual(len(hits), 1)
        evt = hits[0]
        self.assertEqual(evt["zone_key"], "Z-1")
        self.assertEqual(evt["boundary_id"], "BND-1")
        self.assertEqual(evt["rule_id"], "R-1")
        self.assertEqual(evt["zone_name"], "Lobby Loiter Zone")
        self.assertEqual(evt["logical_track_id"], "TRK-7")
        self.assertEqual(evt["dwell_sec"], 2.0)
        self.assertEqual(evt["threshold_sec"], 2.0)
        self.assertEqual(evt["entry_ts"], 0.3)
        self.assertEqual(evt["ts_sec"], 2.3)
        self.assertEqual(evt["breach_count"], 1)
        self.assertEqual(evt["priority"], "HIGH")
        self.assertEqual(evt["caveat"], IMAGE_PLANE_CAVEAT)
        self.assertEqual(evt["det"]["logical_track_id"], "TRK-7")

        # Subsequent frame must not duplicate
        self.assertEqual(ev.evaluate([det], zones, ts_sec=2.8, frame_w=640, frame_h=480), [])

    def test_above_threshold_fires_once_no_duplicates_across_50_frames(self) -> None:
        ev = DwellZoneEvaluator()
        zones = [_make_zone(dwell_threshold_sec=2.5)]
        fired_total = []
        for idx in range(60):
            ts = idx * 0.25  # 0.00s -> 14.75s
            det = _det_norm_footpoint(0.5, 0.6, 800, 600, track="TRK-2")
            fired_total.extend(ev.evaluate([det], zones, ts_sec=ts, frame_w=800, frame_h=600))

        self.assertEqual(len(fired_total), 1)
        self.assertEqual(fired_total[0]["ts_sec"], 2.5)
        self.assertEqual(fired_total[0]["dwell_sec"], 2.5)
        self.assertEqual(fired_total[0]["breach_count"], 1)

    def test_exit_resets_timer_and_reentry_fires_fresh_alert(self) -> None:
        ev = DwellZoneEvaluator()
        zones = [_make_zone(dwell_threshold_sec=2.0, cooldown_sec=0.0)]

        # First visit: t=0.0..2.5 -> fires at t=2.0
        for ts in (0.0, 1.0, 2.0, 2.5):
            det = _det_norm_footpoint(0.5, 0.5, 640, 480, track="TRK-3")
            hits = ev.evaluate([det], zones, ts_sec=ts, frame_w=640, frame_h=480)
            if ts == 2.0:
                self.assertEqual(len(hits), 1)
                self.assertEqual(hits[0]["breach_count"], 1)
            else:
                self.assertEqual(hits, [])

        # Leave zone at t=3.0 -> resets visit timer
        outside_det = _det_norm_footpoint(0.1, 0.1, 640, 480, track="TRK-3")
        self.assertEqual(ev.evaluate([outside_det], zones, ts_sec=3.0, frame_w=640, frame_h=480), [])
        self.assertEqual(ev.get_active_dwells(), [])

        # Re-enter at t=4.0: must wait full 2.0s again (no alert at t=5.0, fires at t=6.0)
        inside_det = _det_norm_footpoint(0.5, 0.5, 640, 480, track="TRK-3")
        self.assertEqual(ev.evaluate([inside_det], zones, ts_sec=4.0, frame_w=640, frame_h=480), [])
        self.assertEqual(ev.evaluate([inside_det], zones, ts_sec=5.0, frame_w=640, frame_h=480), [])
        hits2 = ev.evaluate([inside_det], zones, ts_sec=6.0, frame_w=640, frame_h=480)
        self.assertEqual(len(hits2), 1)
        self.assertEqual(hits2[0]["entry_ts"], 4.0)
        self.assertEqual(hits2[0]["dwell_sec"], 2.0)
        self.assertEqual(hits2[0]["breach_count"], 2)

    def test_cooldown_suppresses_rapid_reentry_until_elapsed(self) -> None:
        ev = DwellZoneEvaluator()
        zones = [_make_zone(dwell_threshold_sec=2.0, cooldown_sec=6.0)]
        in_det = _det_norm_footpoint(0.5, 0.5, 640, 480, track="TRK-10")
        out_det = _det_norm_footpoint(0.1, 0.1, 640, 480, track="TRK-10")

        # Visit 1: enter 0.0, alert fires at 2.0
        self.assertEqual(ev.evaluate([in_det], zones, ts_sec=0.0, frame_w=640, frame_h=480), [])
        hits1 = ev.evaluate([in_det], zones, ts_sec=2.0, frame_w=640, frame_h=480)
        self.assertEqual(len(hits1), 1)

        # Exit at 2.5, re-enter immediately at 3.0
        self.assertEqual(ev.evaluate([out_det], zones, ts_sec=2.5, frame_w=640, frame_h=480), [])
        self.assertEqual(ev.evaluate([in_det], zones, ts_sec=3.0, frame_w=640, frame_h=480), [])
        # At 5.0 (dwell=2.0 >= 2.0), cooldown 5.0 - 2.0 = 3.0 < 6.0 -> suppressed
        self.assertEqual(ev.evaluate([in_det], zones, ts_sec=5.0, frame_w=640, frame_h=480), [])
        # At 7.5 (5.5s since last alert) -> still suppressed
        self.assertEqual(ev.evaluate([in_det], zones, ts_sec=7.5, frame_w=640, frame_h=480), [])
        # At 8.0 (8.0 - 2.0 = 6.0 >= cooldown_sec) -> fires once for second visit
        hits2 = ev.evaluate([in_det], zones, ts_sec=8.0, frame_w=640, frame_h=480)
        self.assertEqual(len(hits2), 1)
        self.assertEqual(hits2[0]["entry_ts"], 3.0)
        self.assertEqual(hits2[0]["dwell_sec"], 5.0)
        self.assertEqual(hits2[0]["breach_count"], 2)
        # No duplicate at 9.0
        self.assertEqual(ev.evaluate([in_det], zones, ts_sec=9.0, frame_w=640, frame_h=480), [])

    def test_multiple_subjects_and_multiple_zones_independent_timers(self) -> None:
        ev = DwellZoneEvaluator()
        zones = [
            _make_zone(
                "Z-LEFT",
                boundary_id="BND-L",
                zone_name="Left Counter",
                geometry=[[0.0, 0.0], [0.55, 0.0], [0.55, 1.0], [0.0, 1.0]],
                dwell_threshold_sec=2.0,
                target_classes=["person"],
                priority="MEDIUM",
            ),
            _make_zone(
                "Z-CENTER",
                boundary_id="BND-C",
                zone_name="Center Safe",
                geometry=[[0.4, 0.2], [0.9, 0.2], [0.9, 0.9], [0.4, 0.9]],
                dwell_threshold_sec=4.0,
                target_classes=["person"],
                priority="CRITICAL",
            ),
        ]

        # t=0.0: TRK-A in overlap (0.48, 0.5); TRK-B in Z-LEFT only (0.2, 0.5)
        dets_t0 = [
            _det_norm_footpoint(0.48, 0.5, 1000, 1000, track="TRK-A"),
            _det_norm_footpoint(0.20, 0.5, 1000, 1000, track="TRK-B"),
        ]
        self.assertEqual(ev.evaluate(dets_t0, zones, ts_sec=0.0, frame_w=1000, frame_h=1000), [])

        # t=1.0: TRK-B leaves Z-LEFT; TRK-A stays in overlap; TRK-C (car) enters overlap (ignored)
        dets_t1 = [
            _det_norm_footpoint(0.48, 0.5, 1000, 1000, track="TRK-A"),
            _det_norm_footpoint(0.95, 0.5, 1000, 1000, track="TRK-B"),
            _det_norm_footpoint(0.48, 0.5, 1000, 1000, track="TRK-C", cls="car"),
        ]
        self.assertEqual(ev.evaluate(dets_t1, zones, ts_sec=1.0, frame_w=1000, frame_h=1000), [])

        # t=2.0: TRK-A hits Z-LEFT (2.0s) but not yet Z-CENTER (needs 4.0s); TRK-B re-enters Z-LEFT
        dets_t2 = [
            _det_norm_footpoint(0.48, 0.5, 1000, 1000, track="TRK-A"),
            _det_norm_footpoint(0.20, 0.5, 1000, 1000, track="TRK-B"),
        ]
        hits_t2 = ev.evaluate(dets_t2, zones, ts_sec=2.0, frame_w=1000, frame_h=1000)
        self.assertEqual(len(hits_t2), 1)
        self.assertEqual(hits_t2[0]["zone_key"], "Z-LEFT")
        self.assertEqual(hits_t2[0]["logical_track_id"], "TRK-A")

        # t=4.0: TRK-A hits Z-CENTER (4.0s) AND TRK-B hits Z-LEFT (entered at 2.0s -> 2.0s)
        hits_t4 = ev.evaluate(dets_t2, zones, ts_sec=4.0, frame_w=1000, frame_h=1000)
        pairs = {(h["zone_key"], h["logical_track_id"]): h for h in hits_t4}
        self.assertEqual(set(pairs.keys()), {("Z-CENTER", "TRK-A"), ("Z-LEFT", "TRK-B")})
        self.assertEqual(pairs[("Z-CENTER", "TRK-A")]["priority"], "CRITICAL")
        self.assertEqual(pairs[("Z-LEFT", "TRK-B")]["priority"], "MEDIUM")

    def test_tracking_interruption_bridged_and_untracked_rejected(self) -> None:
        bridge = TrackContinuityBridge(max_gap_sec=1.5)
        ev = DwellZoneEvaluator(missing_grace_sec=1.5, bridge=bridge)
        zones = [_make_zone(dwell_threshold_sec=3.0)]

        # Untracked single-frame boxes at same spot must NEVER accumulate dwell time
        untracked = _det_norm_footpoint(0.5, 0.5, 640, 480, track="Untracked")
        for ts in (0.0, 1.0, 2.0, 3.5, 5.0):
            self.assertEqual(ev.evaluate([untracked], zones, ts_sec=ts, frame_w=640, frame_h=480), [])
        self.assertEqual(ev.get_active_dwells(), [])

        # Direct pre-tagged UNTRK-* box must also be rejected
        untrk_direct = _det_norm_footpoint(0.5, 0.5, 640, 480, track="Untracked")
        untrk_direct["logical_track_id"] = "UNTRK-99-1"
        self.assertEqual(ev.evaluate([untrk_direct], zones, ts_sec=6.0, frame_w=640, frame_h=480), [])
        self.assertEqual(ev.get_active_dwells(), [])

        # Real track enters at t=10.0, observed at t=11.0
        d1 = _det_norm_footpoint(0.5, 0.5, 640, 480, track="TRK-5")
        self.assertEqual(ev.evaluate([d1], zones, ts_sec=10.0, frame_w=640, frame_h=480), [])
        self.assertEqual(ev.evaluate([d1], zones, ts_sec=11.0, frame_w=640, frame_h=480), [])

        # Temporary drop for 1.0s (<= 1.5s grace) at t=11.8
        self.assertEqual(ev.evaluate([], zones, ts_sec=11.8, frame_w=640, frame_h=480), [])

        # Re-observed at t=12.0 with a new raw tracker ID "TRK-88" -> bridged to "TRK-5"!
        d2 = _det_norm_footpoint(0.505, 0.505, 640, 480, track="TRK-88")
        self.assertEqual(ev.evaluate([d2], zones, ts_sec=12.0, frame_w=640, frame_h=480), [])

        # At t=13.0, continuous dwell from 10.0 hits 3.0s -> fires with logical_track_id == "TRK-5"
        hits = ev.evaluate([d2], zones, ts_sec=13.0, frame_w=640, frame_h=480)
        self.assertEqual(len(hits), 1)
        self.assertEqual(hits[0]["logical_track_id"], "TRK-5")
        self.assertEqual(hits[0]["entry_ts"], 10.0)
        self.assertEqual(hits[0]["dwell_sec"], 3.0)

        # Now test absence > missing_grace_sec resets timer:
        # Leave/drop at t=13.0 -> absent at t=15.0 (2.0s > 1.5s) -> reset!
        self.assertEqual(ev.evaluate([], zones, ts_sec=15.0, frame_w=640, frame_h=480), [])
        self.assertEqual(ev.get_active_dwells(), [])

        # Reappears at t=15.5 -> starts fresh timer at 15.5 (requires full 3.0s until 18.5)
        d3 = _det_norm_footpoint(0.5, 0.5, 640, 480, track="TRK-5")
        self.assertEqual(ev.evaluate([d3], zones, ts_sec=15.5, frame_w=640, frame_h=480), [])
        self.assertEqual(ev.evaluate([d3], zones, ts_sec=17.5, frame_w=640, frame_h=480), [])
        hits_re = ev.evaluate([d3], zones, ts_sec=18.5, frame_w=640, frame_h=480)
        self.assertEqual(len(hits_re), 1)
        self.assertEqual(hits_re[0]["entry_ts"], 15.5)
        self.assertEqual(hits_re[0]["breach_count"], 2)

    def test_resolution_independent_normalized_polygon_and_footpoint(self) -> None:
        zone = _make_zone(
            geometry=[[0.25, 0.40], [0.75, 0.40], [0.75, 0.80], [0.25, 0.80]],
            dwell_threshold_sec=2.0,
        )

        # Same normalized footpoint (0.50, 0.70) evaluated across 640x480 and 1920x1080
        ev_sd = DwellZoneEvaluator()
        ev_hd = DwellZoneEvaluator()
        for ts in (0.0, 1.0, 2.0):
            det_sd = _det_norm_footpoint(0.50, 0.70, 640, 480, track="TRK-R")
            det_hd = _det_norm_footpoint(0.50, 0.70, 1920, 1080, track="TRK-R")
            hits_sd = ev_sd.evaluate([det_sd], [zone], ts_sec=ts, frame_w=640, frame_h=480)
            hits_hd = ev_hd.evaluate([det_hd], [zone], ts_sec=ts, frame_w=1920, frame_h=1080)
            self.assertEqual(len(hits_sd), len(hits_hd))
            if ts == 2.0:
                self.assertEqual(hits_sd[0]["dwell_sec"], 2.0)
                self.assertEqual(hits_hd[0]["dwell_sec"], 2.0)

        # Footpoint check: head/top of box inside zone (y1=0.50), but footpoint BELOW zone (y2=0.85) -> OUTSIDE!
        ev_foot = DwellZoneEvaluator()
        box_feet_outside = {
            "cls": "person",
            "conf": 0.9,
            "track": "TRK-F",
            "box": [0.45 * 1920, 0.50 * 1080, 0.55 * 1920, 0.85 * 1080],
        }
        for ts in (0.0, 2.5):
            self.assertEqual(
                ev_foot.evaluate([box_feet_outside], [zone], ts_sec=ts, frame_w=1920, frame_h=1080),
                [],
            )

    def test_disabled_non_dwell_and_invalid_threshold_handling(self) -> None:
        with self.assertRaises(ValueError):
            parse_dwell_zone(_make_zone(dwell_threshold_sec=0.0))

        ev = DwellZoneEvaluator()
        zones = [
            _make_zone("Z-OFF", is_enabled=0, dwell_threshold_sec=1.0),
            {
                "zone_key": "TRIP-1",
                "boundary_type": "VIRTUAL_TRIPWIRE",
                "geometry": [[0.1, 0.5], [0.9, 0.5]],
            },
            _make_zone("Z-BAD", dwell_threshold_sec=-1.0),
        ]
        det = _det_norm_footpoint(0.5, 0.5, 640, 480, track="TRK-1")
        for ts in (0.0, 2.0, 5.0):
            self.assertEqual(ev.evaluate([det], zones, ts_sec=ts, frame_w=640, frame_h=480), [])


if __name__ == "__main__":
    unittest.main()
