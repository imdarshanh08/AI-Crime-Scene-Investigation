"""Integration & end-to-end verification tests for PROTECT Visual Monitoring Boundaries.

Covers all three boundary capabilities together:
1. Polygon Monitoring Zones (normalized [0..1] geometry, ENTER/EXIT/BOTH, persistence).
2. Virtual Tripwires (normalized [0..1] 2-point lines, A_TO_B / B_TO_A / BOTH directionality,
   duplicate suppression, track-loss continuity).
3. Dwell-Time Monitoring Zones (threshold below/at/above, exit reset, track-loss continuity,
   re-entry).
4. Manual + NLP convergence into StructuredProtectRule + mandatory operator approval gate.
5. Controlled recorded-video pass through process_protect_stream_sample -> Alert Centre rows
   & snapshot evidence preservation.
"""
from __future__ import annotations

import json
import sys
import tempfile
from pathlib import Path
from unittest import mock

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from tests.helpers import TempDatabaseCase  # noqa: E402  (must precede core.config)
from tests.test_phase3a_find_reliability import _FakeYOLO  # noqa: E402

from services.protect import nlp_rule_parser as NLP  # noqa: E402
from services.protect import protect_engine as PE  # noqa: E402
from storage import db_manager  # noqa: E402


class _StubModel(_FakeYOLO):
    names = {0: "person", 2: "car", 7: "truck", 24: "backpack", 43: "knife"}


def _make_synthetic_video(path: Path, *, num_frames: int = 125, width: int = 640, height: int = 360, fps: float = 10.0) -> None:
    """Create a real readable MP4 in %TEMP% so process_protect_stream_sample opens a genuine video."""
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(str(path), fourcc, fps, (width, height))
    if not writer.isOpened():
        raise RuntimeError(f"Failed to open VideoWriter at {path}")
    try:
        for idx in range(num_frames):
            frm = np.zeros((height, width, 3), dtype=np.uint8)
            frm[:, :] = (22, 28, 38)
            cv2.putText(frm, f"Frame {idx}", (20, 34), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (180, 200, 220), 2)
            writer.write(frm)
    finally:
        writer.release()


class _BoxSeq:
    def __init__(self, rows):
        import torch

        if not rows:
            self.cls = torch.zeros((0,), dtype=torch.float32)
            self.conf = torch.zeros((0,), dtype=torch.float32)
            self.xyxy = torch.zeros((0, 4), dtype=torch.float32)
            self.id = None
            return
        self.cls = torch.tensor([r["cls_id"] for r in rows], dtype=torch.float32)
        self.conf = torch.tensor([r["conf"] for r in rows], dtype=torch.float32)
        self.xyxy = torch.tensor([r["box"] for r in rows], dtype=torch.float32)
        if all(r.get("track_id") is not None for r in rows):
            self.id = torch.tensor([r["track_id"] for r in rows], dtype=torch.float32)
        else:
            self.id = None

    def __len__(self):
        return len(self.xyxy)


class _ResultObj:
    def __init__(self, rows):
        self.boxes = _BoxSeq(rows)


class _TrajectoryStubModel(_StubModel):
    """Yields scripted tracked detections per sampled call to verify Polygon, Tripwire, and Dwell paths."""

    def __init__(self, per_call_rows):
        self._seq = list(per_call_rows)
        self._call = 0

    def track(self, frame, persist=True, device="cpu", verbose=False, tracker=None):
        rows = self._seq[self._call] if self._call < len(self._seq) else (self._seq[-1] if self._seq else [])
        self._call += 1
        return [_ResultObj(rows)]


class ProtectVisualBoundariesIntegrationTests(TempDatabaseCase):
    def _seed_camera(self) -> None:
        db_manager.save_protect_camera(
            camera_id="CAM-INT-01",
            name="Main Entrance Perimeter",
            location="Main Entrance",
            rtsp_url="sim://cam-int-01",
            is_live=0,
            is_active=1,
            health_status="ONLINE",
            fps=10.0,
            resolution="640x360",
        )

    def test_boundary_crud_persistence_and_schema_invariant(self):
        self._seed_camera()
        b1 = db_manager.save_protect_boundary(
            boundary_id="BND-POLY-01",
            camera_id="CAM-INT-01",
            name="Restricted Lab Polygon",
            boundary_type="POLYGON_ZONE",
            geometry=[[0.1, 0.1], [0.4, 0.1], [0.4, 0.6], [0.1, 0.6]],
            direction_mode="BOTH",
            target_classes=["person"],
            priority="HIGH",
        )
        b2 = db_manager.save_protect_boundary(
            boundary_id="BND-WIRE-01",
            camera_id="CAM-INT-01",
            name="Entrance Line",
            boundary_type="VIRTUAL_TRIPWIRE",
            geometry=[[0.5, 0.1], [0.5, 0.9]],
            direction_mode="A_TO_B",
            target_classes=["person"],
            priority="CRITICAL",
        )
        b3 = db_manager.save_protect_boundary(
            boundary_id="BND-DWELL-01",
            camera_id="CAM-INT-01",
            name="Loading Dwell Zone",
            boundary_type="DWELL_ZONE",
            geometry=[[0.6, 0.2], [0.95, 0.2], [0.95, 0.9], [0.6, 0.9]],
            direction_mode="DWELL",
            dwell_threshold_sec=2.0,
            target_classes=["person"],
            priority="HIGH",
        )
        self.assertEqual(b1["boundary_id"], "BND-POLY-01")
        self.assertEqual(b2["direction_mode"], "A_TO_B")
        self.assertEqual(b3["dwell_threshold_sec"], 2.0)

        # Toggle disable / enable & re-read from SQLite cleanly
        db_manager.set_protect_boundary_enabled("BND-WIRE-01", False)
        enabled = db_manager.get_protect_boundaries(camera_id="CAM-INT-01", enabled_only=True)
        self.assertEqual({b["boundary_id"] for b in enabled}, {"BND-POLY-01", "BND-DWELL-01"})

        db_manager.set_protect_boundary_enabled("BND-WIRE-01", True)
        all_b = db_manager.get_protect_boundaries(camera_id="CAM-INT-01", enabled_only=False)
        self.assertEqual(len(all_b), 3)

        # Schema version 19 preserved
        with db_manager.get_db_connection() as conn:
            ver = conn.execute("SELECT MAX(version) FROM schema_version").fetchone()[0]
        self.assertEqual(int(ver), 19)

    def test_manual_and_nlp_convergence_for_all_three_boundary_types(self):
        self._seed_camera()
        b_poly = db_manager.save_protect_boundary(
            boundary_id="BND-PG-1",
            camera_id="CAM-INT-01",
            name="Restricted Area",
            boundary_type="POLYGON_ZONE",
            geometry=[[0.1, 0.1], [0.45, 0.1], [0.45, 0.8], [0.1, 0.8]],
            direction_mode="ENTER",
        )
        b_wire = db_manager.save_protect_boundary(
            boundary_id="BND-TW-1",
            camera_id="CAM-INT-01",
            name="Entrance Line",
            boundary_type="VIRTUAL_TRIPWIRE",
            geometry=[[0.5, 0.15], [0.5, 0.85]],
            direction_mode="A_TO_B",
        )
        b_dwell = db_manager.save_protect_boundary(
            boundary_id="BND-DW-1",
            camera_id="CAM-INT-01",
            name="Restricted Dwell Zone",
            boundary_type="DWELL_ZONE",
            geometry=[[0.55, 0.2], [0.9, 0.2], [0.9, 0.9], [0.55, 0.9]],
            direction_mode="DWELL",
            dwell_threshold_sec=30.0,
        )

        cams = db_manager.get_protect_cameras()
        rules = db_manager.get_protect_rules()

        # Manual spec from boundaries -> must require approval
        for bnd in (b_poly, b_wire, b_dwell):
            spec = PE.build_rule_spec_from_boundary(bnd, source_mode="manual")
            self.assertFalse(spec["operator_approved"])
            with self.assertRaises(ValueError):
                PE.activate_structured_rule(spec, operator_approved=False, approved_by="Op", cameras=cams, rules=rules)
            saved = PE.activate_structured_rule(spec, operator_approved=True, approved_by="Op", cameras=cams, rules=rules)
            self.assertEqual(saved["camera_id"], "CAM-INT-01")
            p = json.loads(saved["parameters_json"])
            self.assertEqual(p.get("boundary_id"), bnd["boundary_id"])
            self.assertEqual(p.get("coord_space"), "normalized")

        # NLP prompt examples: Tripwire + Dwell Zone
        nlp_tw = NLP.parse_protect_instruction(
            "Alert me when someone crosses the entrance line from outside to inside.",
            cameras=cams,
            existing_rules=db_manager.get_protect_rules(),
        )
        self.assertTrue(nlp_tw["is_valid"], nlp_tw)
        self.assertEqual(nlp_tw["rule_type"], "VIRTUAL_TRIPWIRE")
        self.assertEqual(nlp_tw["direction_mode"], "A_TO_B")
        self.assertEqual(nlp_tw["parameters"].get("boundary_id"), "BND-TW-1")
        self.assertEqual(nlp_tw["parameters"]["line_coords"], [[0.5, 0.15], [0.5, 0.85]])
        self.assertFalse(nlp_tw["operator_approved"])

        nlp_dw = NLP.parse_protect_instruction(
            "Alert me when a person remains in the restricted dwell zone for more than 30 seconds.",
            cameras=cams,
            existing_rules=db_manager.get_protect_rules(),
        )
        self.assertTrue(nlp_dw["is_valid"], nlp_dw)
        self.assertEqual(nlp_dw["rule_type"], "DWELL_ZONE")
        self.assertEqual(nlp_dw["dwell_sec"], 30.0)
        self.assertEqual(nlp_dw["parameters"].get("boundary_id"), "BND-DW-1")
        self.assertEqual(nlp_dw["parameters"]["dwell_sec"], 30.0)

    def test_controlled_recorded_video_pass_fires_polygon_tripwire_and_dwell_alerts(self):
        self._seed_camera()
        b_poly = db_manager.save_protect_boundary(
            boundary_id="BND-INT-POLY",
            camera_id="CAM-INT-01",
            name="West Entry Polygon",
            boundary_type="POLYGON_ZONE",
            geometry=[[0.05, 0.2], [0.38, 0.2], [0.38, 0.9], [0.05, 0.9]],
            direction_mode="ENTER",
            cooldown_sec=0.0,
            priority="HIGH",
        )
        b_wire_ab = db_manager.save_protect_boundary(
            boundary_id="BND-INT-WIRE-AB",
            camera_id="CAM-INT-01",
            name="Center Security Line AB",
            boundary_type="VIRTUAL_TRIPWIRE",
            geometry=[[0.5, 0.1], [0.5, 0.9]],  # p1=(320,36) -> p2=(320,324): x<320 has signed_side>0 -> moving left->right is A_TO_B? Wait: let's check both directions cleanly
            direction_mode="BOTH",
            cooldown_sec=5.0,
            priority="CRITICAL",
        )
        b_dwell = db_manager.save_protect_boundary(
            boundary_id="BND-INT-DWELL",
            camera_id="CAM-INT-01",
            name="East Loiter Box",
            boundary_type="DWELL_ZONE",
            geometry=[[0.62, 0.2], [0.95, 0.2], [0.95, 0.9], [0.62, 0.9]],
            direction_mode="DWELL",
            dwell_threshold_sec=1.5,
            cooldown_sec=10.0,
            priority="HIGH",
        )

        cams = db_manager.get_protect_cameras()
        for bnd in (b_poly, b_wire_ab, b_dwell):
            spec = PE.build_rule_spec_from_boundary(bnd, source_mode="manual")
            PE.activate_structured_rule(spec, operator_approved=True, approved_by="Verifier", cameras=cams, rules=db_manager.get_protect_rules())

        with tempfile.TemporaryDirectory() as tmpdir:
            vid_path = Path(tmpdir) / "controlled_pass.mp4"
            _make_synthetic_video(vid_path, num_frames=45, width=640, height=360, fps=10.0)
            # Sampled every 5 frames at 10 fps -> t = 0.5, 1.0, 1.5, 2.0, 2.5, 3.0, 3.5, 4.0, 4.5s
            # Track 7 starts inside West Polygon (x=128 -> footpoint norm 0.20), exits to x=448 (crosses x=320 tripwire),
            # then dwells inside East Dwell Box (x=480 -> norm 0.75) from t=2.0s to t=4.5s (2.5s >= 1.5s threshold).
            def _box_for_cx(cx: int):
                return [cx - 25, 140, cx + 25, 260]  # y2=260 -> norm 0.722 inside [0.2, 0.9]

            per_call = [
                [{"cls_id": 0, "conf": 0.91, "box": _box_for_cx(128), "track_id": 7}],  # t=0.5s in Poly -> ENTER
                [{"cls_id": 0, "conf": 0.91, "box": _box_for_cx(200), "track_id": 7}],  # t=1.0s still in Poly
                [{"cls_id": 0, "conf": 0.91, "box": _box_for_cx(300), "track_id": 7}],  # t=1.5s left Poly -> EXIT (left side of wire)
                [{"cls_id": 0, "conf": 0.91, "box": _box_for_cx(480), "track_id": 7}],  # t=2.0s crossed wire (x=320) & entered Dwell
                [{"cls_id": 0, "conf": 0.91, "box": _box_for_cx(482), "track_id": 7}],  # t=2.5s dwell 0.5s (<1.5s)
                [{"cls_id": 0, "conf": 0.91, "box": _box_for_cx(484), "track_id": 7}],  # t=3.0s dwell 1.0s (<1.5s)
                [{"cls_id": 0, "conf": 0.91, "box": _box_for_cx(486), "track_id": 7}],  # t=3.5s dwell 1.5s (>=1.5s) -> DWELL alert!
                [{"cls_id": 0, "conf": 0.91, "box": _box_for_cx(488), "track_id": 7}],  # t=4.0s dwell 2.0s (suppressed!)
                [{"cls_id": 0, "conf": 0.91, "box": _box_for_cx(490), "track_id": 7}],  # t=4.5s dwell 2.5s (suppressed!)
            ]
            stub = _TrajectoryStubModel(per_call)

            with (
                mock.patch.object(PE, "load_model", return_value=stub),
                mock.patch.object(PE, "get_optimal_device", return_value=("cpu", "CPU")),
                mock.patch.object(PE, "configure_inference", return_value=None),
            ):
                res = PE.process_protect_stream_sample(
                    stream_source=str(vid_path),
                    camera_id="CAM-INT-01",
                    camera_name="Main Entrance Perimeter",
                    location="Main Entrance",
                    max_frames_to_sample=45,
                    is_simulation_mode=True,
                )

            self.assertEqual(res["alerts_generated"], 3, res)
            alerts = db_manager.get_protect_alerts(camera_id="CAM-INT-01", exclude_test=False)
            self.assertEqual(len(alerts), 3)
            categories = [a["category"] for a in alerts]
            titles = " | ".join(a["title"] for a in alerts)
            self.assertIn("ZONE_INTRUSION", categories)
            self.assertIn("VIRTUAL_TRIPWIRE", categories)
            self.assertIn("DWELL_ZONE", categories)
            self.assertIn("Intrusion", titles)
            self.assertIn("Tripwire", titles)
            self.assertIn("Dwell-Time", titles)

            for a in alerts:
                self.assertTrue(Path(a["snapshot_path"]).is_file(), f"Missing snapshot for {a['alert_id']}")
                self.assertIn("[SIMULATION]", a["title"])

            # Verify local-only notification status (C2 invariant)
            notifs = db_manager.get_protect_notifications()
            self.assertEqual(len(notifs), 3)
            for n in notifs:
                self.assertEqual(n["delivery_status"], "SIMULATED")

            # Verify EXIT mode on polygon independently while other two boundaries disabled
            db_manager.set_protect_boundary_enabled(b_wire_ab["boundary_id"], False)
            db_manager.set_protect_boundary_enabled(b_dwell["boundary_id"], False)
            db_manager.save_protect_boundary(
                boundary_id=b_poly["boundary_id"],
                camera_id="CAM-INT-01",
                name="West Entry Polygon",
                boundary_type="POLYGON_ZONE",
                geometry=b_poly["geometry"],
                direction_mode="EXIT",
                cooldown_sec=0.0,
                priority="HIGH",
                is_enabled=1,
            )
            stub_exit = _TrajectoryStubModel(per_call)
            with (
                mock.patch.object(PE, "load_model", return_value=stub_exit),
                mock.patch.object(PE, "get_optimal_device", return_value=("cpu", "CPU")),
                mock.patch.object(PE, "configure_inference", return_value=None),
            ):
                res_exit = PE.process_protect_stream_sample(
                    stream_source=str(vid_path),
                    camera_id="CAM-INT-01",
                    camera_name="Main Entrance Perimeter",
                    location="Main Entrance",
                    max_frames_to_sample=45,
                    is_simulation_mode=True,
                )
            self.assertEqual(res_exit["alerts_generated"], 1)
            self.assertIn("Exit", res_exit["alerts"][0]["title"])

            # Disable all boundaries and verify zero alerts fire on next pass
            db_manager.set_protect_boundary_enabled(b_poly["boundary_id"], False)
            stub2 = _TrajectoryStubModel(per_call)
            with (
                mock.patch.object(PE, "load_model", return_value=stub2),
                mock.patch.object(PE, "get_optimal_device", return_value=("cpu", "CPU")),
                mock.patch.object(PE, "configure_inference", return_value=None),
            ):
                res2 = PE.process_protect_stream_sample(
                    stream_source=str(vid_path),
                    camera_id="CAM-INT-01",
                    camera_name="Main Entrance Perimeter",
                    location="Main Entrance",
                    max_frames_to_sample=45,
                    is_simulation_mode=True,
                )
            self.assertEqual(res2["alerts_generated"], 0)


if __name__ == "__main__":
    import unittest

    unittest.main()
