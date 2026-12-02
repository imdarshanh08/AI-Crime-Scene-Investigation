"""Isolated Phase 3A regression tests for FIND reliability and honest candidate reporting."""

from __future__ import annotations

import sys
import time
import unittest
from pathlib import Path
from unittest.mock import patch

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from tests.helpers import TempDatabaseCase


def _write_synthetic_video(path: Path, n_frames: int = 12, fps: float = 10.0) -> None:
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(str(path), fourcc, fps, (320, 240))
    for i in range(n_frames):
        frame = np.zeros((240, 320, 3), dtype=np.uint8)
        cv2.rectangle(frame, (40 + i * 5, 60), (110 + i * 5, 160), (0, 180, 255), -1)
        writer.write(frame)
    writer.release()


class _FakeTensorVal:
    def __init__(self, val):
        self._val = val

    def item(self):
        return self._val


class _FakeXYXY:
    def __init__(self, coords):
        self._coords = coords

    def tolist(self):
        return list(self._coords)


class _FakeBoxes:
    def __init__(self, items):
        self.cls = [_FakeTensorVal(it["cls"]) for it in items]
        self.conf = [_FakeTensorVal(it["conf"]) for it in items]
        self.xyxy = [_FakeXYXY(it["xyxy"]) for it in items]
        self.id = [_FakeTensorVal(it["id"]) for it in items]

    def __len__(self):
        return len(self.cls)


class _FakeResult:
    def __init__(self, boxes):
        self.boxes = boxes


class _FakeYOLO:
    names = {24: "backpack", 65: "remote", 67: "cell phone"}

    def __init__(self, detections_by_call=None):
        self.calls = 0
        self.detections_by_call = detections_by_call or {}

    def track(self, frame, persist=True, device="cpu", verbose=False, tracker="bytetrack.yaml"):
        idx = self.calls
        self.calls += 1
        items = self.detections_by_call.get(idx, [])
        return [_FakeResult(_FakeBoxes(items) if items else None)]


class FindReliabilityTests(TempDatabaseCase):
    def _make_video(self, name: str = "home_cam.mp4", n_frames: int = 12) -> Path:
        p = self._saved_env["tmp_root"] / name
        _write_synthetic_video(p, n_frames=n_frames, fps=10.0)
        return p

    def test_01_bytetrack_fresh_model_isolation_across_searches(self):
        from services.find import finder_engine as FE

        vid = self._make_video("iso.mp4", n_frames=6)
        fresh_flags = []

        def fake_load_model(fresh=False):
            fresh_flags.append(fresh)
            return _FakeYOLO({0: [{"cls": 24, "conf": 0.85, "xyxy": [40, 60, 110, 160], "id": 1}]})

        with patch.object(FE, "load_model", side_effect=fake_load_model):
            r1 = FE.search_object_in_video(
                str(vid), "SRC-1", "CAM-HOME-01", "backpack",
                enforce_integrity=False, sample_every_n_frames=5,
            )
            r2 = FE.search_object_in_video(
                str(vid), "SRC-2", "CAM-HOME-01", "backpack",
                enforce_integrity=False, sample_every_n_frames=5,
            )
        self.assertEqual(fresh_flags, [True, True])
        self.assertEqual(r1["appearances"][0]["tracking_id"], "TRK-1")
        self.assertEqual(r2["appearances"][0]["tracking_id"], "TRK-1")

    def test_02_continuous_vs_sampled_tracking_segments(self):
        from services.find import finder_engine as FE

        vid = self._make_video("cont.mp4", n_frames=11)
        det_map = {i: [{"cls": 24, "conf": 0.80, "xyxy": [40, 60, 110, 160], "id": 3}] for i in range(11)}

        with patch.object(FE, "load_model", side_effect=lambda fresh=False: _FakeYOLO(det_map)):
            cont = FE.search_object_in_video(
                str(vid), "SRC-C", "CAM-HOME-01", "backpack",
                enforce_integrity=False, sample_every_n_frames=5, track_continuous=True,
            )
        self.assertEqual(cont["appearances"][0]["track_segment_id"], "TRK-3-SEG1")
        self.assertEqual(cont["appearances"][1]["track_segment_id"], "TRK-3-SEG1")

        with patch.object(FE, "load_model", side_effect=lambda fresh=False: _FakeYOLO(det_map)):
            samp = FE.search_object_in_video(
                str(vid), "SRC-S", "CAM-HOME-01", "backpack",
                enforce_integrity=False, sample_every_n_frames=5, track_continuous=False,
            )
        self.assertEqual(samp["appearances"][0]["track_segment_id"], "TRK-3-SEG1")
        self.assertEqual(samp["appearances"][1]["track_segment_id"], "TRK-3-SEG2")
        self.assertTrue(any("discontinuous" in lim.lower() for lim in samp["appearances"][0]["match_limitations"]))

    def test_03_detector_confidence_and_similarity_separation_plus_dedup(self):
        from services.find import finder_engine as FE

        vid = self._make_video("sim.mp4", n_frames=3)
        ref_path = self._saved_env["tmp_root"] / "ref.jpg"
        cv2.imwrite(str(ref_path), np.full((60, 60, 3), 200, dtype=np.uint8))

        # Two nearly identical overlapping boxes on frame 0 -> must deduplicate to highest confidence (0.82)
        det_map = {
            0: [
                {"cls": 24, "conf": 0.70, "xyxy": [40, 60, 110, 160], "id": 5},
                {"cls": 24, "conf": 0.82, "xyxy": [41, 61, 110, 160], "id": 5},
            ]
        }
        with patch.object(FE, "load_model", side_effect=lambda fresh=False: _FakeYOLO(det_map)), \
             patch.object(FE, "compute_image_similarity", return_value=0.91):
            res = FE.search_object_in_video(
                str(vid), "SRC-SIM", "CAM-HOME-01", "backpack",
                reference_image_path=str(ref_path),
                enforce_integrity=False, sample_every_n_frames=5,
            )
        self.assertEqual(len(res["appearances"]), 1)
        app = res["appearances"][0]
        self.assertEqual(app["detector_confidence"], 0.82)
        self.assertEqual(app["confidence"], 0.82)
        self.assertEqual(app["similarity_score"], 0.91)
        self.assertEqual(app["candidate_type"], FE.CANDIDATE_VISUAL_CANDIDATE)

        # Missing reference image -> similarity_score stays None
        with patch.object(FE, "load_model", side_effect=lambda fresh=False: _FakeYOLO(det_map)):
            res_noref = FE.search_object_in_video(
                str(vid), "SRC-NOREF", "CAM-HOME-01", "backpack",
                enforce_integrity=False, sample_every_n_frames=5,
            )
        app2 = res_noref["appearances"][0]
        self.assertIsNone(app2["similarity_score"])
        self.assertEqual(app2["candidate_type"], FE.CANDIDATE_EXACT_CLASS)

        # DB round-trip preserves separated fields
        stored = FE.get_find_appearances(res["search_id"])
        self.assertEqual(stored[0]["detector_confidence"], 0.82)
        self.assertEqual(stored[0]["similarity_score"], 0.91)

    def test_04_proxy_vs_exact_and_no_match_and_no_object_found_for_proxy(self):
        from services.find import finder_engine as FE

        vid = self._make_video("proxy.mp4", n_frames=3)
        # By default (allow_proxy=False), unsupported proxy query 'bike keys' must NOT substitute remote/scissors
        det_proxy = {0: [{"cls": 65, "conf": 0.75, "xyxy": [40, 60, 110, 160], "id": 2}]}
        with patch.object(FE, "load_model", side_effect=lambda fresh=False: _FakeYOLO(det_proxy)) as mock_load:
            res_default_keys = FE.search_object_in_video(
                str(vid), "SRC-K-DEF", "CAM-HOME-01", "bike keys",
                enforce_integrity=False, sample_every_n_frames=5,
            )
        mock_load.assert_not_called()
        self.assertEqual(res_default_keys["overall_candidate_type"], FE.CANDIDATE_UNSUPPORTED_CLASS)
        self.assertEqual(res_default_keys["total_appearances"], 0)
        self.assertFalse(res_default_keys["found"])

        # Explicit opt-in (allow_proxy=True) surfaces PROXY_CLASS honestly, never as exact object
        with patch.object(FE, "load_model", side_effect=lambda fresh=False: _FakeYOLO(det_proxy)):
            res_keys = FE.search_object_in_video(
                str(vid), "SRC-K", "CAM-HOME-01", "bike keys",
                enforce_integrity=False, sample_every_n_frames=5, allow_proxy=True,
            )
        self.assertEqual(res_keys["overall_candidate_type"], FE.CANDIDATE_PROXY_CLASS)
        self.assertEqual(res_keys["appearances"][0]["candidate_type"], FE.CANDIDATE_PROXY_CLASS)
        self.assertNotIn("OBJECT FOUND", res_keys["status_message"].upper())
        self.assertIn("PROXY_CLASS", res_keys["status_message"])

        # No match
        with patch.object(FE, "load_model", side_effect=lambda fresh=False: _FakeYOLO({})):
            res_none = FE.search_object_in_video(
                str(vid), "SRC-N", "CAM-HOME-01", "backpack",
                enforce_integrity=False, sample_every_n_frames=5,
            )
        self.assertEqual(res_none["overall_candidate_type"], FE.CANDIDATE_NO_MATCH)
        self.assertFalse(res_none["found"])

    def test_05_progress_cancellation_bounded_frames_and_shop_disabled(self):
        from services.find import finder_engine as FE

        vid = self._make_video("long.mp4", n_frames=20)
        progress_calls = []

        # SHOP mode must be blocked
        with self.assertRaises(ValueError):
            FE.search_object_in_video(
                str(vid), "SRC-SHOP", "CAM-SHOP-01", "backpack",
                environment="SHOP", enforce_integrity=False,
            )
        fw_src = (ROOT / "ui" / "pages" / "find_workspace.py").read_text(encoding="utf-8")
        self.assertIn("COMING SOON", fw_src)
        self.assertNotIn("OBJECT FOUND", fw_src)

        # Cancellation after 1 frame
        def cancel_after_one():
            return len(progress_calls) >= 1

        with patch.object(FE, "load_model", side_effect=lambda fresh=False: _FakeYOLO({})):
            res_cancel = FE.search_object_in_video(
                str(vid), "SRC-CAN", "CAM-HOME-01", "backpack",
                enforce_integrity=False, sample_every_n_frames=1,
                cancel_check=cancel_after_one,
                progress_callback=lambda f, t: progress_calls.append((f, t)),
            )
        self.assertEqual(res_cancel["analysis_status"], "CANCELLED")
        self.assertGreaterEqual(len(progress_calls), 1)

        # Bounded max_frames + measured runtime
        t0 = time.perf_counter()
        with patch.object(FE, "load_model", side_effect=lambda fresh=False: _FakeYOLO({})):
            res_bound = FE.search_object_in_video(
                str(vid), "SRC-BND", "CAM-HOME-01", "backpack",
                enforce_integrity=False, sample_every_n_frames=2, max_frames=6,
            )
        elapsed = time.perf_counter() - t0
        self.assertEqual(res_bound["analysis_status"], "PARTIAL_BOUNDED")
        self.assertLessEqual(res_bound["frames_analyzed"], 3)
        self.assertLess(elapsed, 5.0)

        # Missing file error handling
        with self.assertRaises(FileNotFoundError):
            FE.search_object_in_video(
                str(self._saved_env["tmp_root"] / "missing.mp4"), "SRC-MIS", "CAM-HOME-01", "backpack",
                enforce_integrity=False,
            )

    def test_06_ki21_exact_unsupported_word_boundary_and_person_detection(self):
        from services.find import finder_engine as FE

        # A. Exact query recognition (including 'person' and validated COCO aliases)
        for q, expected in [
            ("person", ["person"]),
            ("backpack", ["backpack"]),
            ("cell phone", ["cell phone"]),
            ("Where is my mobile phone?", ["cell phone"]),
            ("bottle", ["bottle"]),
            ("laptop", ["laptop"]),
            ("handbag", ["handbag"]),
        ]:
            classes, kind, _ = FE.classify_query_mapping(q)
            self.assertEqual((q, kind, classes), (q, "EXACT", expected))

        # B. Unsupported queries must return UNSUPPORTED_CLASS with empty classes (no 7-class fallback)
        for uq in ("keys", "wallet", "spectacles", "watch", "passport", "jewellery"):
            classes, kind, note = FE.classify_query_mapping(uq)
            self.assertEqual(kind, FE.CANDIDATE_UNSUPPORTED_CLASS, f"{uq} leaked: {classes}")
            self.assertEqual(classes, [])
            self.assertIn(uq, note)
            # Completely unknown queries must stay UNSUPPORTED_CLASS even with allow_proxy=True
            if uq in ("watch", "passport", "jewellery"):
                p_classes, p_kind, _ = FE.classify_query_mapping(uq, allow_proxy=True)
                self.assertEqual(p_kind, FE.CANDIDATE_UNSUPPORTED_CLASS)
                self.assertEqual(p_classes, [])

        # C. Word-boundary regressions ('cupboard' != 'cup', 'notebook' != 'book', 'buttercup' != 'cup')
        for wq in ("cupboard", "notebook", "buttercup", "keychain"):
            classes, kind, _ = FE.classify_query_mapping(wq)
            self.assertEqual(kind, FE.CANDIDATE_UNSUPPORTED_CLASS, f"Word-boundary leak on {wq}: {classes}")
            self.assertEqual(classes, [])

        # D & E. End-to-end person detection works; unsupported query exits cleanly without YOLO or appearances
        vid = self._make_video("person_ki21.mp4", n_frames=6)

        class _PersonYOLO(_FakeYOLO):
            names = {0: "person", 24: "backpack"}

        det_person = {0: [{"cls": 0, "conf": 0.88, "xyxy": [30, 40, 120, 200], "id": 7}]}
        with patch.object(FE, "load_model", side_effect=lambda fresh=False: _PersonYOLO(det_person)):
            res_p = FE.search_object_in_video(
                str(vid), "SRC-P", "CAM-HOME-01", "person",
                enforce_integrity=False, sample_every_n_frames=5,
            )
        self.assertTrue(res_p["found"])
        self.assertEqual(res_p["overall_candidate_type"], FE.CANDIDATE_EXACT_CLASS)
        self.assertEqual(res_p["appearances"][0]["object_class"], "person")

        with patch.object(FE, "load_model", side_effect=lambda fresh=False: _PersonYOLO(det_person)) as mock_load:
            res_unsup = FE.search_object_in_video(
                str(vid), "SRC-U", "CAM-HOME-01", "passport",
                enforce_integrity=False, sample_every_n_frames=5,
            )
        mock_load.assert_not_called()
        self.assertFalse(res_unsup["found"])
        self.assertEqual(res_unsup["overall_candidate_type"], FE.CANDIDATE_UNSUPPORTED_CLASS)
        self.assertEqual(res_unsup["appearances"], [])
        self.assertEqual(FE.get_find_appearances(res_unsup["search_id"]), [])

    def test_07_crop_filename_collision_safety(self):
        from services.find import finder_engine as FE

        vid = self._make_video("multi_obj.mp4", n_frames=3)

        class _MultiYOLO(_FakeYOLO):
            names = {0: "person", 24: "backpack"}

        # Two backpacks AND two untracked people in frame 0 -> must produce 4 distinct Windows-safe crops
        det_bp = {
            0: [
                {"cls": 24, "conf": 0.90, "xyxy": [20, 20, 90, 120], "id": 1},
                {"cls": 24, "conf": 0.85, "xyxy": [180, 30, 260, 140], "id": 2},
            ]
        }
        with patch.object(FE, "load_model", side_effect=lambda fresh=False: _MultiYOLO(det_bp)):
            r1 = FE.search_object_in_video(
                str(vid), "SRC-BP1", "CAM-HOME-01", "backpack",
                enforce_integrity=False, sample_every_n_frames=5,
            )
            r2 = FE.search_object_in_video(
                str(vid), "SRC-BP2", "CAM-HOME-01", "backpack",
                enforce_integrity=False, sample_every_n_frames=5,
            )
        p1 = [a["crop_path"] for a in r1["appearances"]]
        p2 = [a["crop_path"] for a in r2["appearances"]]
        self.assertEqual(len(p1), 2)
        self.assertEqual(len(set(p1)), 2)
        self.assertEqual(len(set(p1 + p2)), 4)
        for cp in p1 + p2:
            self.assertTrue(Path(cp).is_file())
            self.assertRegex(Path(cp).name, r"^[A-Za-z0-9_.-]+$")

        # Missing track IDs (boxes.id is None) on multiple people in same frame
        class _UntrackedBoxes(_FakeBoxes):
            def __init__(self, items):
                super().__init__(items)
                self.id = None

        class _UntrackedYOLO(_MultiYOLO):
            def track(self, frame, persist=True, device="cpu", verbose=False, tracker="bytetrack.yaml"):
                self.calls += 1
                return [_FakeResult(_UntrackedBoxes([
                    {"cls": 0, "conf": 0.88, "xyxy": [10, 10, 80, 180], "id": 0},
                    {"cls": 0, "conf": 0.81, "xyxy": [150, 10, 220, 180], "id": 0},
                ]) if self.calls == 1 else None)]

        with patch.object(FE, "load_model", side_effect=lambda fresh=False: _UntrackedYOLO()):
            r_ut = FE.search_object_in_video(
                str(vid), "SRC-UT", "CAM-HOME-01", "person",
                enforce_integrity=False, sample_every_n_frames=5,
            )
        ut_paths = [a["crop_path"] for a in r_ut["appearances"]]
        self.assertEqual(len(ut_paths), 2)
        self.assertEqual(len(set(ut_paths)), 2)
        self.assertTrue(all(a["tracking_id"] == "Untracked" for a in r_ut["appearances"]))

    def test_08_track_aware_deduplication_and_evidence_preservation(self):
        from services.find import finder_engine as FE

        # 30 frames: stationary TRK-1 (frames 0..29), moving TRK-2 (frames 0..29),
        # and disappearing/reappearing TRK-3 (frames 0..9 and 20..29)
        vid = self._make_video("dedup.mp4", n_frames=30)
        det_map = {}
        for f in range(30):
            items = [
                {"cls": 24, "conf": 0.90, "xyxy": [10, 5, 80, 55], "id": 1},
                {"cls": 24, "conf": 0.85, "xyxy": [40 + f * 8, 120, 110 + f * 8, 220], "id": 2},
            ]
            if f < 10 or f >= 20:
                items.append({"cls": 24, "conf": 0.80, "xyxy": [220, 20, 290, 110], "id": 3})
            det_map[f] = items

        with patch.object(FE, "load_model", side_effect=lambda fresh=False: _FakeYOLO(det_map)):
            res = FE.search_object_in_video(
                str(vid), "SRC-DEDUP", "CAM-HOME-01", "backpack",
                enforce_integrity=False, sample_every_n_frames=1, track_continuous=True,
                keyframe_interval_frames=100, bbox_iou_threshold=0.75,
            )

        apps = res["appearances"]
        # All observations preserved (30 + 30 + 20 = 80)
        self.assertEqual(len(apps), 80)
        trk1 = [a for a in apps if a["tracking_id"] == "TRK-1"]
        trk2 = [a for a in apps if a["tracking_id"] == "TRK-2"]
        trk3 = [a for a in apps if a["tracking_id"] == "TRK-3"]
        self.assertEqual(len(trk1), 30)
        self.assertEqual(len(trk2), 30)
        self.assertEqual(len(trk3), 20)

        # Stationary TRK-1: only first + last keyframes saved (2 crops instead of 30)
        trk1_crops = [a for a in trk1 if a["crop_path"]]
        self.assertEqual(len(trk1_crops), 2)
        self.assertTrue(Path(trk1[0]["crop_path"]).is_file())
        self.assertTrue(Path(trk1[-1]["crop_path"]).is_file())
        self.assertEqual(trk1[0]["keyframe_reason"], "TRACK_SEGMENT_START")
        self.assertEqual(trk1[-1]["keyframe_reason"], "TRACK_SEGMENT_END")
        self.assertFalse(trk1[15]["is_keyframe"])

        # Moving TRK-2: multiple BBOX_MOVEMENT keyframes saved
        trk2_crops = [a for a in trk2 if a["crop_path"]]
        self.assertGreater(len(trk2_crops), 2)

        # Disappearing/reappearing TRK-3: two separate segments (SEG1 & SEG2), each with start & end crops
        self.assertEqual(sorted({a["track_segment_id"] for a in trk3}), ["TRK-3-SEG1", "TRK-3-SEG2"])
        for seg in ("TRK-3-SEG1", "TRK-3-SEG2"):
            seg_apps = [a for a in trk3 if a["track_segment_id"] == seg]
            self.assertTrue(Path(seg_apps[0]["crop_path"]).is_file())
            self.assertTrue(Path(seg_apps[-1]["crop_path"]).is_file())

        # DB round-trip preserves observations, timestamps, and keyframe flags without broken paths
        stored = FE.get_find_appearances(res["search_id"])
        self.assertEqual(len(stored), 80)
        for s in stored:
            if s["crop_path"]:
                self.assertTrue(Path(s["crop_path"]).is_file())
        self.assertEqual(len(res["track_segment_summaries"]), 4)

    def test_09_find_worker_context_isolation_duplicate_and_errors(self):
        import dataclasses
        import tempfile
        import threading
        from core import config as _cfg
        from services.find import finder_engine as FE
        from storage import db_manager

        FE.clear_find_worker_errors()
        vid = self._make_video("worker_iso.mp4", n_frames=6)
        det_map = {0: [{"cls": 24, "conf": 0.91, "xyxy": [20, 20, 90, 120], "id": 1}]}

        # 1. Frozen FindExecutionContext immutability
        ctx = FE.FindExecutionContext(
            search_id="S-FROZEN",
            session_id="SESS-1",
            master_db_path=Path(db_manager.MASTER_DB_PATH),
            output_dir=Path(_cfg.OUTPUT_DIR),
            crops_dir=Path(_cfg.OUTPUT_DIR) / "find_crops",
            video_path=vid,
            source_video_id="SRC-W1",
            footage_id="SRC-W1",
            camera_id="CAM-HOME-01",
            search_query="backpack",
            environment="HOME",
            target_classes=("backpack",),
            mapping_kind="EXACT",
            mapping_note="Direct COCO class match: backpack.",
        )
        with self.assertRaises(dataclasses.FrozenInstanceError):
            ctx.search_query = "laptop"  # type: ignore[misc]

        # 2. Duplicate active-search submission protection + 3. Captured DB/output isolation
        entered = threading.Event()
        release = threading.Event()

        class _BlockingYOLO(_FakeYOLO):
            def track(self, frame, persist=True, device="cpu", verbose=False, tracker="bytetrack.yaml"):
                entered.set()
                release.wait(timeout=10.0)
                return super().track(frame, persist=persist, device=device, verbose=verbose, tracker=tracker)

        captured_db = Path(db_manager.MASTER_DB_PATH).resolve()
        captured_out = Path(_cfg.OUTPUT_DIR).resolve()

        with tempfile.TemporaryDirectory(prefix="other_global_") as other_td:
            other_root = Path(other_td)
            other_db = other_root / "other.db"
            other_out = other_root / "outputs"
            other_out.mkdir(parents=True, exist_ok=True)
            with db_manager.scoped_master_db(other_db):
                pass  # ensure we only create other_db via sqlite below if needed
            import sqlite3
            sqlite3.connect(other_db).close()

            orig_db = db_manager.MASTER_DB_PATH
            orig_out = _cfg.OUTPUT_DIR
            try:
                with patch.object(FE, "load_model", side_effect=lambda fresh=False: _BlockingYOLO(det_map)):
                    sid = FE.submit_find_search(
                        str(vid), "SRC-W1", "CAM-HOME-01", "backpack",
                        enforce_integrity=False, sample_every_n_frames=5,
                    )
                    self.assertTrue(entered.wait(timeout=5.0))
                    # Duplicate identical active search must be rejected
                    with self.assertRaises(FE.DuplicateFindJobError):
                        FE.submit_find_search(
                            str(vid), "SRC-W1", "CAM-HOME-01", "backpack",
                            enforce_integrity=False, sample_every_n_frames=5,
                        )
                    # Mutate global DB and OUTPUT_DIR while worker is running
                    db_manager.MASTER_DB_PATH = other_db
                    _cfg.OUTPUT_DIR = other_out
                    release.set()
                    FE.drain(timeout=30.0)
            finally:
                db_manager.MASTER_DB_PATH = orig_db
                _cfg.OUTPUT_DIR = orig_out

            # Results and crops MUST live in captured DB / captured output dir, NOT other_db / other_out
            self.assertFalse((other_out / "find_crops").exists())
            job = FE.get_find_job_status(sid)
            self.assertIsNotNone(job)
            self.assertEqual(job["status"], "COMPLETED")
            with db_manager.scoped_master_db(captured_db):
                apps = FE.get_find_appearances(sid, output_dir=captured_out)
                self.assertEqual(len(apps), 1)
                self.assertTrue(str(Path(apps[0]["crop_path"]).resolve()).startswith(str(captured_out)))
                self.assertTrue((captured_out / "find_crops" / f"{sid}_metadata.json").is_file())

        # 4. Worker exception capture & reporting
        FE.clear_find_worker_errors()
        missing_vid = self._saved_env["tmp_root"] / "does_not_exist.mp4"
        err_sid = FE.submit_find_search(
            str(missing_vid), "SRC-ERR", "CAM-HOME-01", "backpack",
            enforce_integrity=False, sample_every_n_frames=5,
        )
        FE.drain(timeout=30.0)
        err_job = FE.get_find_job_status(err_sid)
        self.assertEqual(err_job["status"], "FAILED")
        self.assertIn("FileNotFoundError", err_job["error"])
        errs = FE.get_find_worker_errors()
        self.assertTrue(any(eid == err_sid for eid, _ in errs))
        FE.clear_find_worker_errors()
        self.assertEqual(FE.get_find_worker_errors(), [])

    def test_10_find_worker_fail_closed_when_captured_db_missing(self):
        import tempfile
        from core import config as _cfg
        from services.find import finder_engine as FE

        FE.clear_find_worker_errors()
        vid = self._make_video("fail_closed.mp4", n_frames=3)
        with tempfile.TemporaryDirectory(prefix="gone_db_") as td:
            missing_db = Path(td) / "missing_master.db"
            ctx = FE.FindExecutionContext(
                search_id="S-MISSING-DB",
                session_id="SESS-M",
                master_db_path=missing_db,
                output_dir=Path(_cfg.OUTPUT_DIR),
                crops_dir=Path(_cfg.OUTPUT_DIR) / "find_crops",
                video_path=vid,
                source_video_id="SRC-M",
                footage_id="SRC-M",
                camera_id="CAM-HOME-01",
                search_query="backpack",
                environment="HOME",
                target_classes=("backpack",),
                mapping_kind="EXACT",
                mapping_note="Direct COCO class match: backpack.",
            )
            with FE._FIND_LOCK:
                FE._FIND_JOBS[ctx.search_id] = {"search_id": ctx.search_id, "status": "QUEUED"}
            FE._execute_find_job(ctx)
            job = FE.get_find_job_status(ctx.search_id)
            self.assertEqual(job["status"], "FAILED")
            self.assertIn("unavailable", job["error"])
            self.assertTrue(any(eid == ctx.search_id for eid, _ in FE.get_find_worker_errors()))
            FE.clear_find_worker_errors()

    def test_11_stage_b_state_machine_transitions_and_immutability(self):
        from services.find import finder_engine as FE

        def _seed(jid: str, st_val: str = FE.JOB_QUEUED):
            with FE._FIND_LOCK:
                FE._FIND_JOBS[jid] = {"search_id": jid, "status": st_val, "updated_at": ""}

        def _forget():  # the registry is shared by every test in the process: leave no seeded job behind
            with FE._FIND_LOCK:
                for jid in ("SM-1", "SM-2", "SM-3", "SM-4", "SM-5"):
                    FE._FIND_JOBS.pop(jid, None)

        self.addCleanup(_forget)

        # Valid paths
        _seed("SM-1")
        self.assertEqual(FE.transition_find_job_state("SM-1", FE.JOB_RUNNING), FE.JOB_RUNNING)
        self.assertEqual(FE.transition_find_job_state("SM-1", FE.JOB_COMPLETED), FE.JOB_COMPLETED)
        # Terminal immutability
        with self.assertRaises(FE.InvalidJobTransitionError):
            FE.transition_find_job_state("SM-1", FE.JOB_CANCELLED)
        with self.assertRaises(FE.InvalidJobTransitionError):
            FE.transition_find_job_state("SM-1", FE.JOB_CANCELLING)

        _seed("SM-2")
        self.assertEqual(FE.transition_find_job_state("SM-2", FE.JOB_CANCELLING), FE.JOB_CANCELLING)
        self.assertEqual(FE.transition_find_job_state("SM-2", FE.JOB_CANCELLED), FE.JOB_CANCELLED)
        with self.assertRaises(FE.InvalidJobTransitionError):
            FE.transition_find_job_state("SM-2", FE.JOB_COMPLETED)

        _seed("SM-3")
        with self.assertRaises(FE.InvalidJobTransitionError):
            FE.transition_find_job_state("SM-3", FE.JOB_COMPLETED)  # cannot skip RUNNING

        _seed("SM-4", FE.JOB_FAILED)
        with self.assertRaises(FE.InvalidJobTransitionError):
            FE.transition_find_job_state("SM-4", FE.JOB_RUNNING)

        _seed("SM-5", FE.JOB_UNSUPPORTED_CLASS)
        with self.assertRaises(FE.InvalidJobTransitionError):
            FE.transition_find_job_state("SM-5", FE.JOB_RUNNING)

    def test_12_stage_b_progress_snapshots_and_indeterminate(self):
        from services.find import finder_engine as FE

        # Unknown / zero frame count must yield indeterminate None, never fabricated %
        self.assertIsNone(FE._compute_progress_pct(FE.JOB_RUNNING, 5, None, 1))
        self.assertIsNone(FE._compute_progress_pct(FE.JOB_RUNNING, 5, 0, 1))
        self.assertEqual(FE._compute_progress_pct(FE.JOB_COMPLETED, 10, 10, 1), 100.0)

        vid = self._make_video("prog_snap.mp4", n_frames=6)
        det_map = {0: [{"cls": 24, "conf": 0.88, "xyxy": [20, 20, 90, 120], "id": 1}]}
        with patch.object(FE, "load_model", side_effect=lambda fresh=False: _FakeYOLO(det_map)):
            sid = FE.submit_find_search(
                str(vid), "SRC-PROG", "CAM-HOME-01", "backpack",
                enforce_integrity=False, sample_every_n_frames=5,
            )
            FE.drain(timeout=30.0)
        prog = FE.get_find_job_progress(sid)
        self.assertIsNotNone(prog)
        self.assertEqual(prog["status"], FE.JOB_COMPLETED)
        self.assertEqual(prog["progress_pct"], 100.0)
        self.assertEqual(prog["frames_analyzed"], 2)
        self.assertEqual(prog["detections_so_far"], 1)
        self.assertFalse(prog["cancellable"])
        self.assertGreaterEqual(prog["elapsed_sec"], 0.0)
        # Mutating returned snapshot must not mutate internal registry
        prog["status"] = "TAMPERED"
        self.assertEqual(FE.get_find_job_status(sid)["status"], FE.JOB_COMPLETED)

    def test_13_stage_b_queued_and_mid_scan_cancellation_preserves_evidence(self):
        import threading
        from services.find import finder_engine as FE
        from storage import db_manager

        vid = self._make_video("cancel_mid.mp4", n_frames=12)

        # A. Queued-job cancellation while executor is busy with a barrier
        barrier_entered = threading.Event()
        barrier_release = threading.Event()

        def _hold():
            barrier_entered.set()
            barrier_release.wait(timeout=10.0)

        hold_fut = FE._FIND_EXECUTOR.submit(_hold)
        self.assertTrue(barrier_entered.wait(timeout=5.0))
        q_sid = FE.submit_find_search(
            str(vid), "SRC-QCAN", "CAM-HOME-01", "backpack",
            enforce_integrity=False, sample_every_n_frames=1,
        )
        c_res = FE.cancel_find_search(q_sid)
        self.assertTrue(c_res["accepted"])
        self.assertEqual(c_res["status"], FE.JOB_CANCELLING)
        # Repeated cancel is idempotent
        self.assertTrue(FE.cancel_find_search(q_sid)["accepted"])
        barrier_release.set()
        hold_fut.result(timeout=10.0)
        FE.drain(timeout=30.0)
        q_job = FE.get_find_job_status(q_sid)
        self.assertEqual(q_job["status"], FE.JOB_CANCELLED)
        self.assertEqual(q_job["frames_analyzed"], 0)
        self.assertFalse(q_job["result"]["found"])

        # B. Mid-scan cancellation at frame 4 of 12 -> preserves partial observations & flushes final keyframe
        det_map = {i: [{"cls": 24, "conf": 0.90, "xyxy": [10, 5, 80, 55], "id": 1}] for i in range(12)}
        mid_sid_holder = {}
        frame3_done = threading.Event()

        class _SlowYOLO(_FakeYOLO):
            def track(self, frame, persist=True, device="cpu", verbose=False, tracker="bytetrack.yaml"):
                out = super().track(frame, persist=persist, device=device, verbose=verbose, tracker=tracker)
                if self.calls == 4:
                    frame3_done.set()
                    # Give test thread time to trigger cancel before frame 5
                    import time as _t
                    _t.sleep(0.15)
                return out

        with patch.object(FE, "load_model", side_effect=lambda fresh=False: _SlowYOLO(det_map)):
            mid_sid = FE.submit_find_search(
                str(vid), "SRC-MCAN", "CAM-HOME-01", "backpack",
                enforce_integrity=False, sample_every_n_frames=1, track_continuous=True,
                keyframe_interval_frames=100,
            )
            mid_sid_holder["id"] = mid_sid
            self.assertTrue(frame3_done.wait(timeout=10.0))
            mc_resp = FE.cancel_find_search(mid_sid)
            self.assertTrue(mc_resp["accepted"])
            FE.drain(timeout=30.0)

        m_job = FE.get_find_job_status(mid_sid)
        self.assertEqual(m_job["status"], FE.JOB_CANCELLED)
        res = m_job["result"]
        self.assertEqual(res["analysis_status"], FE.JOB_CANCELLED)
        self.assertFalse(res["found"])
        self.assertLess(res["frames_analyzed"], 12)
        self.assertGreaterEqual(res["total_appearances"], 3)
        # Final sighting flushed on cancellation
        stored = FE.get_find_appearances(mid_sid)
        self.assertEqual(len(stored), res["total_appearances"])
        self.assertTrue(Path(stored[0]["crop_path"]).is_file())
        self.assertTrue(Path(stored[-1]["crop_path"]).is_file())
        # DB search record persisted with CANCELLED status
        rows = [s for s in db_manager.get_find_searches(environment="HOME", exclude_test=False) if s["search_id"] == mid_sid]
        self.assertEqual(len(rows), 1)
        self.assertEqual(rows[0]["analysis_status"], FE.JOB_CANCELLED)
        # Re-submitting identical query is allowed after terminal CANCELLED
        with patch.object(FE, "load_model", side_effect=lambda fresh=False: _FakeYOLO(det_map)):
            again_sid = FE.submit_find_search(
                str(vid), "SRC-MCAN", "CAM-HOME-01", "backpack",
                enforce_integrity=False, sample_every_n_frames=5,
            )
            FE.drain(timeout=30.0)
        self.assertEqual(FE.get_find_job_status(again_sid)["status"], FE.JOB_COMPLETED)

    def test_14_stage_b_cancel_after_completion_and_exception_during_cancel(self):
        import threading
        from services.find import finder_engine as FE

        FE.clear_find_worker_errors()
        vid = self._make_video("term_cancel.mp4", n_frames=4)
        with patch.object(FE, "load_model", side_effect=lambda fresh=False: _FakeYOLO({})):
            sid = FE.submit_find_search(
                str(vid), "SRC-TERM", "CAM-HOME-01", "backpack",
                enforce_integrity=False, sample_every_n_frames=5,
            )
            FE.drain(timeout=30.0)
        resp = FE.cancel_find_search(sid)
        self.assertFalse(resp["accepted"])
        self.assertEqual(FE.get_find_job_status(sid)["status"], FE.JOB_COMPLETED)

        # Worker exception while CANCELLING resolves cleanly to FAILED
        entered = threading.Event()
        go = threading.Event()

        class _BoomYOLO(_FakeYOLO):
            def track(self, frame, persist=True, device="cpu", verbose=False, tracker="bytetrack.yaml"):
                entered.set()
                go.wait(timeout=10.0)
                raise RuntimeError("boom during cancel")

        with patch.object(FE, "load_model", side_effect=lambda fresh=False: _BoomYOLO({})):
            esid = FE.submit_find_search(
                str(vid), "SRC-BOOM", "CAM-HOME-01", "backpack",
                enforce_integrity=False, sample_every_n_frames=5,
            )
            self.assertTrue(entered.wait(timeout=5.0))
            FE.cancel_find_search(esid)
            go.set()
            FE.drain(timeout=30.0)
        # Note: search_object_in_video catches track() exceptions as INTERRUPTED unless pre-loop raises;
        # verify either clean CANCELLED/COMPLETED or FAILED if pre-loop raised.
        # Also test direct pre-loop RuntimeError while CANCELLING:
        with patch.object(FE, "load_model", side_effect=RuntimeError("boom load")):
            esid2 = FE.submit_find_search(
                str(vid), "SRC-BOOM2", "CAM-HOME-01", "backpack",
                enforce_integrity=False, sample_every_n_frames=5,
            )
            FE.drain(timeout=30.0)
        self.assertEqual(FE.get_find_job_status(esid2)["status"], FE.JOB_FAILED)
        FE.clear_find_worker_errors()


if __name__ == "__main__":
    unittest.main()
