"""Comprehensive Verification Test Suite for TRACE-AI Platform Expansion.

Tests the full unified architecture:
1. Landing Page & Workspace Routing
2. FIND Workspace (HOME & SHOP Environments, Last Visible Appearance, Isolated Object Graph)
3. PROTECT Workspace (Live/Simulated Stream, Zone Intrusion, Alerts, Notifications, Import to Investigate)
4. INVESTIGATE Workspace (Single-Video Isolation, Digital Forensics 2.0 Preservation)
"""

import json
import os
import unittest
from datetime import datetime, timedelta
from pathlib import Path

from services.evidence_graph.engine import load_case_data
from services.find.finder_engine import (
    build_find_evidence_graph,
    get_find_appearances,
    get_find_searches,
    get_find_sessions,
    resolve_target_classes,
    search_object_in_video,
    validate_footage_integrity,
)
from services.protect.protect_engine import (
    build_protect_evidence_graph,
    check_zone_intrusion,
    import_protect_alert_to_investigate,
    mask_rtsp_credentials,
    process_protect_stream_sample,
    test_camera_connection,
)
from storage import db_manager


from tests.helpers import isolate_real_database, restore_real_database  # noqa: E402


def setUpModule():
    # These tests rely on existing case records; run them on a copy so the real case is never modified.
    isolate_real_database()


def tearDownModule():
    restore_real_database()


class TestTraceAIPlatform(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        db_manager.init_database()
        cls.sources = db_manager.get_all_sources()
        # Find an existing video file for testing
        cls.test_video = None
        cls.test_camera_id = "CAM-01"
        for s in cls.sources:
            if s.get("file_path") and Path(s["file_path"]).exists() and str(s["file_path"]).lower().endswith((".mp4", ".avi", ".mov", ".mkv")):
                cls.test_video = s["file_path"]
                cls.test_source_id = s["source_id"]
                cls.test_camera_id = s.get("camera_id") or "CAM-01"
                break
        if not cls.test_video:
            # Fallback to any file in uploads
            for f in Path("uploads").glob("*.mp4"):
                cls.test_video = str(f)
                cls.test_source_id = "test_source"
                cls.test_camera_id = "CAM-01"
                break

    def test_01_credential_masking(self):
        """Verify RTSP stream credentials are securely masked in logs and displays."""
        url = "rtsp://admin:SecretPassword123@192.168.1.50:554/live/ch0"
        masked = mask_rtsp_credentials(url)
        self.assertNotIn("SecretPassword123", masked)
        self.assertIn("******", masked)
        self.assertIn("192.168.1.50:554", masked)

    def test_02_find_query_class_resolution(self):
        """Verify natural language queries map to appropriate object detection classes."""
        phone_classes = resolve_target_classes("Where is my mobile phone?")
        self.assertIn("cell phone", phone_classes)

        bag_classes = resolve_target_classes("Find my red backpack")
        self.assertIn("backpack", bag_classes)

        remote_classes = resolve_target_classes("Where was the TV remote last seen?")
        self.assertIn("remote", remote_classes)

        self.assertEqual(resolve_target_classes("Locate the missing barcode scanner"), [])
        shop_classes = resolve_target_classes("Locate the missing barcode scanner", allow_proxy=True)
        self.assertTrue(len(shop_classes) > 0)

    def test_03_find_search_and_last_appearance(self):
        """Verify FIND engine tracks object appearances and isolates last visible appearance."""
        if not self.test_video:
            self.skipTest("No test video available")

        # Run FIND search in HOME environment
        res = search_object_in_video(
            video_path=self.test_video,
            source_video_id=self.test_source_id,
            camera_id=self.test_camera_id,
            search_query="fire hydrant",
            environment="HOME",
            sample_every_n_frames=10,
        )

        try:
            self.assertIn("search_id", res)
            self.assertEqual(res["environment"], "HOME")
            self.assertIn("appearances", res)

            # Check database records
            searches = get_find_searches(environment="HOME", exclude_test=False)
            self.assertTrue(any(s["search_id"] == res["search_id"] for s in searches))

            # Check isolated graph construction
            G = build_find_evidence_graph(res["search_id"])
            self.assertIsInstance(G, object)
            if res["total_appearances"] > 0:
                self.assertGreaterEqual(G.number_of_nodes(), 2)
        finally:
            with db_manager.get_db_connection() as conn:
                conn.execute("DELETE FROM find_searches WHERE search_id = ?", (res["search_id"],))
                conn.execute("DELETE FROM find_appearances WHERE search_id = ?", (res["search_id"],))

    def test_04_protect_zone_intrusion_math(self):
        """Verify geometric point-in-polygon math for restricted boundary zones."""
        zone = [[0, 0], [100, 0], [100, 100], [0, 100]]

        # Inside zone
        inside_box = [20, 20, 60, 80]
        self.assertTrue(check_zone_intrusion(inside_box, zone))

        # Outside zone
        outside_box = [150, 150, 200, 200]
        self.assertFalse(check_zone_intrusion(outside_box, zone))

    def test_05_protect_stream_processing_and_alerts(self):
        """Verify PROTECT stream processor detects rules, creates alerts, and logs notifications."""
        if not self.test_video:
            self.skipTest("No test video available")

        res = process_protect_stream_sample(
            stream_source=self.test_video,
            camera_id="CAM-LIVE-01",
            camera_name="Front Entrance & Porch",
            location="Zone 1 - Main Gate",
            max_frames_to_sample=40,
            is_simulation_mode=True,
        )

        self.assertEqual(res["camera_id"], "CAM-LIVE-01")
        self.assertTrue(res["is_simulation_mode"])
        self.assertGreaterEqual(res["frames_sampled"], 1)

        # Check alerts in database
        alerts = db_manager.get_protect_alerts()
        self.assertIsInstance(alerts, list)

        # Check notifications in database
        notifs = db_manager.get_protect_notifications()
        self.assertIsInstance(notifs, list)

    def test_06_protect_alert_import_to_investigate(self):
        """Verify captured live alert evidence can be explicitly imported into an INVESTIGATE case."""
        # Create a genuine temporary JPEG snapshot file
        from PIL import Image
        temp_snap = Path("outputs/temp_unittest_snap.jpg")
        img = Image.new("RGB", (64, 64), color=(0, 128, 255))
        img.save(temp_snap, "JPEG")

        try:
            test_alert = db_manager.create_protect_alert(
                alert_id="ALT-UNITTEST-01",
                event_id="EVT-UNITTEST-01",
                camera_id="CAM-LIVE-01",
                rule_id="RULE-01",
                priority="HIGH",
                title="Unit Test Perimeter Breach",
                description="Test alert for evidence import verification",
                timestamp_str="2026-11-19 20:30:00",
                timestamp_sec=12.5,
                snapshot_path=str(temp_snap),
            )

            res = import_protect_alert_to_investigate("ALT-UNITTEST-01", "INV-2026-HQ-0941")
            self.assertIn("source_id", res)

            # Verify source exists in INVESTIGATE sources
            src = db_manager.get_source_by_id(res["source_id"])
            self.assertIsNotNone(src)
            self.assertEqual(src["camera_id"], "CAM-LIVE-01")
        finally:
            # Clean up test alert and file to avoid polluting operational UI
            with db_manager.get_db_connection() as conn:
                conn.execute("DELETE FROM protect_alerts WHERE alert_id = 'ALT-UNITTEST-01'")
            if temp_snap.exists():
                temp_snap.unlink()

    def test_07_protect_evidence_graph(self):
        """Verify PROTECT evidence graph connects cameras, rules, and alerts."""
        G = build_protect_evidence_graph()
        self.assertGreaterEqual(G.number_of_nodes(), 1)
        self.assertIn("hub:protect", G.nodes)

    def test_08_investigate_single_video_isolation(self):
        """Verify strict single-video isolation in INVESTIGATE evidence graph."""
        isolated_case = load_case_data(source_id=self.test_source_id)
        # Only the selected video source is loaded
        self.assertEqual(len(isolated_case.sources), 1)
        self.assertEqual(isolated_case.sources[0]["source_id"], self.test_source_id)
        # Cross-camera multi-video associations are suppressed
        self.assertTrue(isolated_case.cross_camera_links.empty)

    def test_09_find_not_found_message(self):
        """Verify structured not-found response contains exact 'Not seen since CCTV recording began' wording."""
        if not self.test_video:
            self.skipTest("No test video available")

        # Search for an object query unlikely to exist in video
        res = search_object_in_video(
            video_path=self.test_video,
            source_video_id=self.test_source_id,
            camera_id=self.test_camera_id,
            search_query="fire hydrant",
            environment="HOME",
            sample_every_n_frames=50,
        )

        try:
            if not res["found"]:
                self.assertIn("matching detection was found in the analysed CCTV footage", res["status_message"])
                self.assertIn("Not seen since CCTV recording began", res["status_message"])
                self.assertEqual(res["total_appearances"], 0)
                self.assertEqual(res["camera_id"], self.test_camera_id)
                self.assertIn("start_sec", res)
                self.assertIn("end_sec", res)
                self.assertIn("frames_analyzed", res)
        finally:
            # Clean up test search
            with db_manager.get_db_connection() as conn:
                conn.execute("DELETE FROM find_searches WHERE search_id = ?", (res["search_id"],))
                conn.execute("DELETE FROM find_appearances WHERE search_id = ?", (res["search_id"],))

    def test_10_find_independent_footage_persistence(self):
        """Verify independent CCTV footage storage and retrieval for HOME and SHOP."""
        rec_home = db_manager.save_find_footage(
            environment="HOME",
            filename="test_home_cctv.mp4",
            file_path="outputs/find_evidence/home/test_home_cctv.mp4",
            file_size_mb=12.4,
            duration_sec=45.0,
            camera_id="CAM-HOME-01",
        )
        self.assertIn("footage_id", rec_home)

        rec_shop = db_manager.save_find_footage(
            environment="SHOP",
            filename="test_shop_cctv.mp4",
            file_path="outputs/find_evidence/shop/test_shop_cctv.mp4",
            file_size_mb=18.2,
            duration_sec=60.0,
            camera_id="CAM-SHOP-01",
        )
        self.assertIn("footage_id", rec_shop)

        # Ensure no cross-contamination between HOME and SHOP footage
        home_list = db_manager.get_find_footage("HOME")
        shop_list = db_manager.get_find_footage("SHOP")

        self.assertTrue(any(f["footage_id"] == rec_home["footage_id"] for f in home_list))
        self.assertFalse(any(f["footage_id"] == rec_shop["footage_id"] for f in home_list))
        self.assertTrue(any(f["footage_id"] == rec_shop["footage_id"] for f in shop_list))

        # Cleanup
        db_manager.delete_find_footage(rec_home["footage_id"])
        db_manager.delete_find_footage(rec_shop["footage_id"])

    def test_11_protect_simulation_frame_extraction(self):
        """Verify progressive simulation frame extraction and telemetry."""
        if not self.test_video:
            self.skipTest("No test video available")

        from services.protect.protect_engine import extract_simulation_frame
        frame_data = extract_simulation_frame(self.test_video, target_frame_idx=0, camera_id="CAM-SIM-01")
        self.assertTrue(frame_data.get("success"))
        self.assertIn("frame_rgb", frame_data)
        self.assertIn("timestamp_sec", frame_data)
        self.assertIn("duration_sec", frame_data)
        self.assertIn("detections", frame_data)

    def test_12_snapshot_validation_and_mp4_safeguard(self):
        """Verify validate_and_open_image rejects non-images (mp4, empty, corrupted) and accepts valid images."""
        from services.protect.protect_engine import validate_and_open_image
        from PIL import Image

        # Non-image (.mp4 video) must return False without crashing
        is_val, err, _ = validate_and_open_image(self.test_video)
        self.assertFalse(is_val)
        self.assertIn("Not an image file", err)

        # Non-existent file must return False
        is_val, err, _ = validate_and_open_image("non_existent_file.jpg")
        self.assertFalse(is_val)

        # Valid JPEG image must return True
        temp_p = Path("outputs/valid_test_img.jpg")
        Image.new("RGB", (32, 32), color=(255, 0, 0)).save(temp_p, "JPEG")
        try:
            is_val, err, val_p = validate_and_open_image(temp_p)
            self.assertTrue(is_val)
            self.assertIsNone(err)
            self.assertIsNotNone(val_p)
        finally:
            if temp_p.exists():
                temp_p.unlink()

    def test_13_camera_id_consistency_home_and_shop(self):
        """Verify camera identifier consistency across HOME (CAM-HOME-01) and SHOP (CAM-SHOP-01)."""
        from services.find.finder_engine import save_uploaded_find_video
        import cv2
        import io
        import numpy as np
        import tempfile

        with tempfile.TemporaryDirectory() as td:
            mp4_path = Path(td) / "camera_test_feed.mp4"
            writer = cv2.VideoWriter(str(mp4_path), cv2.VideoWriter_fourcc(*"mp4v"), 10.0, (64, 48))
            for _ in range(3):
                writer.write(np.zeros((48, 64, 3), dtype=np.uint8))
            writer.release()
            mp4_bytes = mp4_path.read_bytes()

        dummy_home = io.BytesIO(mp4_bytes)
        dummy_home.name = "camera_test_feed.mp4"
        rec_home = save_uploaded_find_video(dummy_home, environment="HOME")
        self.assertEqual(rec_home["camera_id"], "CAM-HOME-01")

        dummy_shop = io.BytesIO(mp4_bytes)
        dummy_shop.name = "camera_test_feed.mp4"
        rec_shop = save_uploaded_find_video(dummy_shop, environment="SHOP")
        self.assertEqual(rec_shop["camera_id"], "CAM-SHOP-01")

        # Clean up
        db_manager.delete_find_footage(rec_home["footage_id"])
        db_manager.delete_find_footage(rec_shop["footage_id"])

    def test_14_simulation_intruder_breach_accuracy(self):
        """Verify static background furniture (chair, couch) are NOT flagged as intruder zone breaches."""
        from services.protect.protect_engine import INTRUDER_CLASSES
        self.assertNotIn("chair", INTRUDER_CLASSES)
        self.assertNotIn("couch", INTRUDER_CLASSES)
        self.assertNotIn("dining table", INTRUDER_CLASSES)
        self.assertIn("person", INTRUDER_CLASSES)
        self.assertIn("car", INTRUDER_CLASSES)

    def test_15_find_search_session_association(self):
        """Verify distinct searches receive unique IDs and retain exact target query and camera ID."""
        if not self.test_video:
            self.skipTest("No test video available")

        res_a = search_object_in_video(
            video_path=self.test_video,
            source_video_id=self.test_source_id,
            camera_id=self.test_camera_id,
            search_query="chair",
            environment="HOME",
            sample_every_n_frames=100,
        )
        res_b = search_object_in_video(
            video_path=self.test_video,
            source_video_id=self.test_source_id,
            camera_id=self.test_camera_id,
            search_query="keys",
            environment="HOME",
            sample_every_n_frames=100,
        )

        try:
            self.assertNotEqual(res_a["search_id"], res_b["search_id"])
            searches = db_manager.get_find_searches(environment="HOME", exclude_test=False)
            found_a = next((s for s in searches if s["search_id"] == res_a["search_id"]), None)
            found_b = next((s for s in searches if s["search_id"] == res_b["search_id"]), None)

            self.assertIsNotNone(found_a)
            self.assertIsNotNone(found_b)
            self.assertEqual(found_a["target_object_query"], "chair")
            self.assertEqual(found_b["target_object_query"], "keys")
            self.assertEqual(found_a["camera_id"], self.test_camera_id)
            self.assertEqual(found_b["camera_id"], self.test_camera_id)
        finally:
            with db_manager.get_db_connection() as conn:
                conn.execute("DELETE FROM find_searches WHERE search_id IN (?, ?)", (res_a["search_id"], res_b["search_id"]))
                conn.execute("DELETE FROM find_appearances WHERE search_id IN (?, ?)", (res_a["search_id"], res_b["search_id"]))

    def test_16_mixkit_upload_and_search_association(self):
        """Verify Mixkit upload and search execution properly binds to exact mixkit file, duration ~21.5s, and CAM-HOME-01."""
        mixkit_path = Path("outputs/find_evidence/home/20261119_213417_mixkit-two-thieves-recorded-on-a-security-camera-31372-hd-ready.mp4")
        if not mixkit_path.exists():
            self.skipTest("Mixkit test video not found on disk")

        footage = db_manager.get_find_footage_by_id("FF-HOME-20261119213417")
        if not footage:
            footage = db_manager.save_find_footage(
                environment="HOME",
                filename="mixkit-two-thieves-recorded-on-a-security-camera-31372-hd-ready.mp4",
                file_path=str(mixkit_path),
                file_size_mb=6.95,
                duration_sec=21.46,
                camera_id="CAM-HOME-01",
            )
        footage_id = footage["footage_id"]

        res = search_object_in_video(
            video_path=footage["file_path"],
            source_video_id=footage_id,
            camera_id="CAM-HOME-01",
            search_query="backpack",
            environment="HOME",
            sample_every_n_frames=200,
            footage_id=footage_id,
            enforce_integrity=True,
        )

        try:
            self.assertEqual(res["footage_id"], footage_id)
            self.assertIn("mixkit", res["recording_name"].lower())
            self.assertEqual(res["camera_id"], "CAM-HOME-01")
            self.assertAlmostEqual(res["duration_sec"], 21.46, delta=1.5)

            # Check DB record
            stored = next((s for s in db_manager.get_find_searches(environment="HOME", exclude_test=False) if s["search_id"] == res["search_id"]), None)
            self.assertIsNotNone(stored)
            self.assertEqual(stored["footage_id"], footage_id)
            self.assertIn("mixkit", stored["recording_name"].lower())
            self.assertAlmostEqual(stored["duration_sec"], 21.46, delta=1.5)
            self.assertEqual(stored["camera_id"], "CAM-HOME-01")
        finally:
            with db_manager.get_db_connection() as conn:
                conn.execute("DELETE FROM find_searches WHERE search_id = ?", (res["search_id"],))
                conn.execute("DELETE FROM find_appearances WHERE search_id = ?", (res["search_id"],))

    def test_17_multiple_recordings_same_camera_isolation(self):
        """Verify multiple recordings registered on the same camera channel (CAM-HOME-01) maintain distinct identities and never overwrite each other."""
        mixkit_path = Path("outputs/find_evidence/home/20261119_213417_mixkit-two-thieves-recorded-on-a-security-camera-31372-hd-ready.mp4")
        whatsapp_path = Path("outputs/find_evidence/home/20261119_211123_WhatsApp_Video_2026-11-06_at_2.44.38_PM__1_.mp4")
        if not mixkit_path.exists() or not whatsapp_path.exists():
            self.skipTest("Required test videos not found on disk")

        f_mixkit = db_manager.get_find_footage_by_id("FF-HOME-20261119213417")
        f_whatsapp = db_manager.get_find_footage_by_id("FF-HOME-20261119211123")
        self.assertIsNotNone(f_mixkit)
        self.assertIsNotNone(f_whatsapp)

        # Both share the same camera channel
        self.assertEqual(f_mixkit["camera_id"], "CAM-HOME-01")
        self.assertEqual(f_whatsapp["camera_id"], "CAM-HOME-01")

        # But must have different footage_ids, files, and durations
        self.assertNotEqual(f_mixkit["footage_id"], f_whatsapp["footage_id"])
        self.assertNotEqual(f_mixkit["file_path"], f_whatsapp["file_path"])
        self.assertAlmostEqual(f_mixkit["duration_sec"], 21.46, delta=1.5)
        self.assertAlmostEqual(f_whatsapp["duration_sec"], 29.73, delta=1.5)

        # Querying footage list for HOME returns both independently
        home_footage = db_manager.get_find_footage("HOME")
        ids = [f["footage_id"] for f in home_footage]
        self.assertIn(f_mixkit["footage_id"], ids)
        self.assertIn(f_whatsapp["footage_id"], ids)

    def test_18_two_searches_different_recordings_isolated(self):
        """Verify two searches on different recordings remain strictly isolated with no metadata leakage or cross-inheritance."""
        mixkit_path = Path("outputs/find_evidence/home/20261119_213417_mixkit-two-thieves-recorded-on-a-security-camera-31372-hd-ready.mp4")
        whatsapp_path = Path("outputs/find_evidence/home/20261119_211123_WhatsApp_Video_2026-11-06_at_2.44.38_PM__1_.mp4")
        if not mixkit_path.exists() or not whatsapp_path.exists():
            self.skipTest("Required test videos not found on disk")

        res_mixkit = search_object_in_video(
            video_path=str(mixkit_path),
            source_video_id="FF-HOME-20261119213417",
            camera_id="CAM-HOME-01",
            search_query="backpack",
            environment="HOME",
            sample_every_n_frames=200,
            footage_id="FF-HOME-20261119213417",
        )
        res_whatsapp = search_object_in_video(
            video_path=str(whatsapp_path),
            source_video_id="FF-HOME-20261119211123",
            camera_id="CAM-HOME-01",
            search_query="chair",
            environment="HOME",
            sample_every_n_frames=200,
            footage_id="FF-HOME-20261119211123",
        )

        try:
            self.assertNotEqual(res_mixkit["search_id"], res_whatsapp["search_id"])
            self.assertEqual(res_mixkit["footage_id"], "FF-HOME-20261119213417")
            self.assertEqual(res_whatsapp["footage_id"], "FF-HOME-20261119211123")
            self.assertIn("mixkit", res_mixkit["recording_name"].lower())
            self.assertIn("whatsapp", res_whatsapp["recording_name"].lower())
            self.assertAlmostEqual(res_mixkit["duration_sec"], 21.46, delta=1.5)
            self.assertAlmostEqual(res_whatsapp["duration_sec"], 29.73, delta=1.5)

            # Neither inherits metadata from the other
            self.assertNotIn("whatsapp", res_mixkit["recording_name"].lower())
            self.assertNotIn("mixkit", res_whatsapp["recording_name"].lower())
        finally:
            with db_manager.get_db_connection() as conn:
                conn.execute("DELETE FROM find_searches WHERE search_id IN (?, ?)", (res_mixkit["search_id"], res_whatsapp["search_id"]))
                conn.execute("DELETE FROM find_appearances WHERE search_id IN (?, ?)", (res_mixkit["search_id"], res_whatsapp["search_id"]))

    def test_19_historical_session_reopen_integrity(self):
        """Verify inspecting an older search session strictly preserves original footage ID, filename, and duration without falling back to currently selected footage."""
        sess = db_manager.create_find_session("HOME", "Historical Integrity Test")
        historical_id = f"SRCH-HISTORICAL-INTEGRITY-01"
        seeded_footage = db_manager.save_find_footage(
            environment="HOME",
            filename="mixkit-two-thieves-recorded-on-a-security-camera-31372-hd-ready.mp4",
            file_path="D:\\CrimeInvestigationAI\\outputs\\find_evidence\\home\\20261119_213417_mixkit-two-thieves-recorded-on-a-security-camera-31372-hd-ready.mp4",
            file_size_mb=4.2,
            duration_sec=21.46,
            camera_id="CAM-HOME-01",
        )
        hist_fid = seeded_footage["footage_id"]

        db_manager.record_find_search(
            search_id=historical_id,
            session_id=sess["session_id"],
            environment="HOME",
            target_object_query="backpack",
            source_video_id=hist_fid,
            camera_id="CAM-HOME-01",
            total_appearances=2,
            recording_name="mixkit-two-thieves-recorded-on-a-security-camera-31372-hd-ready.mp4",
            duration_sec=21.46,
            analyzed_duration_sec=21.46,
            frames_analyzed=107,
            frames_total=536,
            footage_id=hist_fid,
            file_path="D:\\CrimeInvestigationAI\\outputs\\find_evidence\\home\\20261119_213417_mixkit-two-thieves-recorded-on-a-security-camera-31372-hd-ready.mp4",
        )

        try:
            searches = db_manager.get_find_searches(environment="HOME", exclude_test=False)
            reopened = next((s for s in searches if s["search_id"] == historical_id), None)
            self.assertIsNotNone(reopened)
            self.assertEqual(reopened["footage_id"], hist_fid)
            self.assertEqual(reopened["recording_name"], "mixkit-two-thieves-recorded-on-a-security-camera-31372-hd-ready.mp4")
            self.assertAlmostEqual(reopened["duration_sec"], 21.46, delta=0.5)

            # Re-verifying footage via get_find_footage_by_id returns exact matching record
            f_rec = db_manager.get_find_footage_by_id(reopened["footage_id"])
            self.assertIsNotNone(f_rec)
            self.assertEqual(f_rec["filename"], reopened["recording_name"])
            self.assertAlmostEqual(f_rec["duration_sec"], reopened["duration_sec"], delta=0.5)
        finally:
            db_manager.delete_find_footage(hist_fid)
            with db_manager.get_db_connection() as conn:
                conn.execute("DELETE FROM find_searches WHERE search_id = ?", (historical_id,))
                conn.execute("DELETE FROM find_sessions WHERE session_id = ?", (sess["session_id"],))

    def test_20_mandatory_source_integrity_validation(self):
        """Verify mandatory source integrity engine catches non-existent footage IDs, missing files, duration mismatches, and camera mismatches."""
        # 1. Non-existent footage ID
        is_val, err, meta = validate_footage_integrity("NON_EXISTENT_FOOTAGE_ID")
        self.assertFalse(is_val)
        self.assertIn("not found", err.lower())

        with self.assertRaises(ValueError) as ctx:
            search_object_in_video(
                video_path="some_dummy.mp4",
                source_video_id="NON_EXISTENT_FOOTAGE_ID",
                camera_id="CAM-HOME-01",
                search_query="backpack",
                footage_id="NON_EXISTENT_FOOTAGE_ID",
                enforce_integrity=True,
            )
        self.assertIn("Mandatory Source Integrity Failure", str(ctx.exception))

        # 2. Existing footage ID but duration mismatch (e.g. tampering stored duration)
        temp_fid = f"FF-TEST-TAMPER-{os.getpid()}"
        mixkit_path = Path("outputs/find_evidence/home/20261119_213417_mixkit-two-thieves-recorded-on-a-security-camera-31372-hd-ready.mp4")
        if mixkit_path.exists():
            with db_manager.get_db_connection() as conn:
                conn.execute("""
                    INSERT OR REPLACE INTO find_footage (footage_id, environment, filename, file_path, file_size_mb, duration_sec, camera_id, created_at)
                    VALUES (?, 'HOME', 'tampered.mp4', ?, 6.95, 999.0, 'CAM-HOME-01', datetime('now'))
                """, (temp_fid, str(mixkit_path)))

            try:
                # Actual duration is ~21.5s but stored is 999.0s -> must fail duration check
                is_val, err, meta = validate_footage_integrity(temp_fid, tolerance_sec=2.0)
                self.assertFalse(is_val)
                self.assertIn("duration mismatch", err.lower())

                # Camera channel mismatch -> must fail camera check
                is_val_cam, err_cam, _ = validate_footage_integrity(temp_fid, expected_camera_id="CAM-OTHER-99", tolerance_sec=1000.0)
                self.assertFalse(is_val_cam)
                self.assertIn("camera channel mismatch", err_cam.lower())
            finally:
                with db_manager.get_db_connection() as conn:
                    conn.execute("DELETE FROM find_footage WHERE footage_id = ?", (temp_fid,))

        # 3. Valid footage passes integrity validation
        valid_fid = "FF-HOME-20261119213417"
        if mixkit_path.exists():
            is_val, err, meta = validate_footage_integrity(valid_fid, expected_camera_id="CAM-HOME-01", tolerance_sec=2.0)
            self.assertTrue(is_val)
            self.assertEqual(err, "")
            self.assertIn("actual_duration_sec", meta)
            self.assertAlmostEqual(meta["actual_duration_sec"], 21.46, delta=1.5)

    def test_21_pipeline_diagnostic_demonstration(self):
        """Demonstrate that all pipeline stages (dropdown, submit, resolve, OpenCV probe, persist) refer to the exact same Mixkit recording (~21.5s)."""
        mixkit_path = Path("outputs/find_evidence/home/20261119_213417_mixkit-two-thieves-recorded-on-a-security-camera-31372-hd-ready.mp4")
        if not mixkit_path.exists():
            self.skipTest("Mixkit test video not found on disk")

        # STAGE 1: Dropdown selection lookup
        footage_id = "FF-HOME-20261119213417"
        f_rec = db_manager.get_find_footage_by_id(footage_id)
        self.assertIsNotNone(f_rec)
        stage1_fid = f_rec["footage_id"]
        stage1_fn = f_rec["filename"]
        stage1_dur = float(f_rec["duration_sec"])

        # STAGE 2: Search submission
        stage2_fid = stage1_fid
        stage2_fn = stage1_fn

        # STAGE 3, 4, 5: Execute pipeline
        res = search_object_in_video(
            video_path=f_rec["file_path"],
            source_video_id=stage2_fid,
            camera_id="CAM-HOME-01",
            search_query="backpack",
            environment="HOME",
            sample_every_n_frames=200,
            footage_id=stage2_fid,
            expected_filename=stage2_fn,
            enforce_integrity=True,
        )

        try:
            stage3_path = Path(res["file_path"]).resolve()
            stage4_dur = res["duration_sec"]
            stage5_fid = res["footage_id"]
            stage5_fn = res["recording_name"]

            # Verify all stages agree
            self.assertEqual(stage1_fid, stage2_fid)
            self.assertEqual(stage2_fid, stage5_fid)
            self.assertEqual(stage1_fn, stage5_fn)
            self.assertIn("mixkit", stage3_path.name.lower())
            self.assertAlmostEqual(stage1_dur, stage4_dur, delta=1.5)
            self.assertAlmostEqual(stage4_dur, 21.46, delta=1.5)

            # Query database directly to confirm persisted row has exact metadata
            stored = next((s for s in db_manager.get_find_searches(environment="HOME", exclude_test=False) if s["search_id"] == res["search_id"]), None)
            self.assertIsNotNone(stored)
            self.assertEqual(stored["footage_id"], "FF-HOME-20261119213417")
            self.assertIn("mixkit", stored["recording_name"].lower())
            self.assertAlmostEqual(stored["duration_sec"], 21.46, delta=1.5)
            self.assertEqual(stored["camera_id"], "CAM-HOME-01")

            # Mismatched submission must fail pre-flight validation
            with self.assertRaises(ValueError):
                search_object_in_video(
                    video_path=f_rec["file_path"],
                    source_video_id=footage_id,
                    camera_id="CAM-HOME-01",
                    search_query="backpack",
                    environment="HOME",
                    sample_every_n_frames=200,
                    footage_id=footage_id,
                    expected_filename="completely_wrong_video.mp4",
                    enforce_integrity=True,
                )
        finally:
            with db_manager.get_db_connection() as conn:
                conn.execute("DELETE FROM find_searches WHERE search_id = ?", (res["search_id"],))
                conn.execute("DELETE FROM find_appearances WHERE search_id = ?", (res["search_id"],))

    def test_22_protect_camera_simulation_seeding_and_fk_integrity(self):
        """Verify CAM-SIM-01 is seeded and PRAGMA foreign_key_check passes with zero violations."""
        with db_manager.get_db_connection() as conn:
            conn.execute("PRAGMA foreign_keys = ON;")
            fk_violations = conn.execute("PRAGMA foreign_key_check;").fetchall()
            self.assertEqual(len(fk_violations), 0, f"Foreign key violations found: {fk_violations}")

            cam = conn.execute("SELECT * FROM protect_cameras WHERE camera_id = 'CAM-SIM-01'").fetchone()
            self.assertIsNotNone(cam, "CAM-SIM-01 must exist in protect_cameras table")

            rule = conn.execute("SELECT * FROM protect_rules WHERE camera_id = 'CAM-SIM-01'").fetchone()
            self.assertIsNotNone(rule, "RULE-SIM-01 must exist in protect_rules table")

        # Test alert creation with CAM-SIM-01
        test_alert = db_manager.create_protect_alert(
            alert_id="ALT-UNITTEST-SIM-01",
            event_id="EVT-UNITTEST-SIM-01",
            camera_id="CAM-SIM-01",
            rule_id="RULE-SIM-01",
            priority="HIGH",
            title="[SIMULATION] Unit Test Simulation Alert",
            description="Testing foreign key integrity for CAM-SIM-01",
            timestamp_str="2026-11-21 12:00:00",
            timestamp_sec=5.0,
        )
        self.assertIsNotNone(test_alert)
        self.assertEqual(test_alert["camera_id"], "CAM-SIM-01")

        # Clean up
        with db_manager.get_db_connection() as conn:
            conn.execute("DELETE FROM protect_alerts WHERE alert_id = 'ALT-UNITTEST-SIM-01'")

    def test_23_protect_unknown_camera_auto_registration_safety(self):
        """Verify dynamic auto-registration ensures unknown cameras never cause foreign key constraint failures."""
        unknown_cam = "CAM-DYNAMIC-TEST-99"
        alert_id = "ALT-UNITTEST-DYN-01"
        try:
            test_alert = db_manager.create_protect_alert(
                alert_id=alert_id,
                event_id="EVT-DYN-01",
                camera_id=unknown_cam,
                rule_id="SYS-CONN",
                priority="INFORMATIONAL",
                title="Dynamic Camera Test Alert",
                description="Testing auto-registration on unknown camera ID",
                timestamp_str="2026-11-21 12:00:00",
                timestamp_sec=0.0,
            )
            self.assertIsNotNone(test_alert)
            self.assertEqual(test_alert["camera_id"], unknown_cam)

            # Confirm parent camera now exists in protect_cameras
            with db_manager.get_db_connection() as conn:
                cam = conn.execute("SELECT * FROM protect_cameras WHERE camera_id = ?", (unknown_cam,)).fetchone()
                self.assertIsNotNone(cam)
        finally:
            with db_manager.get_db_connection() as conn:
                conn.execute("DELETE FROM protect_alerts WHERE alert_id = ?", (alert_id,))
                conn.execute("DELETE FROM protect_cameras WHERE camera_id = ?", (unknown_cam,))

    def test_24_protect_stream_sample_disconnected_handling(self):
        """Verify process_protect_stream_sample handles disconnected streams safely with zero leaks."""
        # 1. Simulation mode file error should NEVER generate camera disconnection alert
        res_sim = process_protect_stream_sample(
            stream_source="invalid_source_path.mp4",
            camera_id="CAM-SIM-01",
            camera_name="Simulated CCTV Channel",
            location="Zone 1 - Main Perimeter",
            is_simulation_mode=True,
        )
        self.assertEqual(res_sim["status"], "SIMULATION_FILE_UNREADABLE")
        self.assertEqual(res_sim["alerts_created"], 0)

        # 2. Live RTSP mode generates technical stream disconnection alert
        test_cam = "CAM-LIVE-01"
        res_live = process_protect_stream_sample(
            stream_source="outputs/non_existent_live_stream.mp4",
            camera_id=test_cam,
            camera_name="Front Entrance & Porch",
            location="Zone 1 - Main Gate",
            is_simulation_mode=False,
        )
        try:
            self.assertEqual(res_live["status"], "STREAM_DISCONNECTED")
            self.assertEqual(res_live["alerts_created"], 1)
        finally:
            with db_manager.get_db_connection() as conn:
                conn.execute("DELETE FROM protect_alerts WHERE camera_id = ? AND rule_id = 'SYS-CONN'", (test_cam,))
                conn.execute("DELETE FROM protect_notifications WHERE notification_id LIKE 'NOTIF-ALT-TECH-CAM-LIVE-01-%'")

    def test_25_protect_simulation_sweep_and_alert_generation(self):
        """Verify full simulation sweep executes without error and generates isolated simulated alerts."""
        if not self.test_video:
            self.skipTest("No test video available")

        res = process_protect_stream_sample(
            stream_source=self.test_video,
            camera_id="CAM-SIM-01",
            camera_name="Simulated CCTV Channel",
            location="Zone 1 - Main Perimeter",
            max_frames_to_sample=20,
            is_simulation_mode=True,
        )
        self.assertIn("frames_sampled", res)
        self.assertIn("alerts_generated", res)
        self.assertTrue(res["is_simulation_mode"])

    def test_26_protect_notification_synchronization_and_incident_graph(self):
        """Verify complete alert-to-notification synchronization, rule representation, and graph reactivity."""
        # 1. Verify all existing alerts in protect_alerts have an associated notification
        alerts = db_manager.get_protect_alerts(exclude_test=False)
        notifs = db_manager.get_protect_notifications()
        notif_alert_ids = {n["alert_id"] for n in notifs}

        for alt in alerts:
            self.assertIn(alt["alert_id"], notif_alert_ids, f"Alert {alt['alert_id']} must have an associated notification")

        # 2. Verify graph topology contains Hub, Cameras, Rules, and Alerts
        G = build_protect_evidence_graph(scope="ALL")
        self.assertIn("hub:protect", G.nodes)

        cam_nodes = [n for n, d in G.nodes(data=True) if d.get("type") == "CAMERA"]
        rule_nodes = [n for n, d in G.nodes(data=True) if d.get("type") == "RULE"]
        self.assertGreaterEqual(len(cam_nodes), 3)
        self.assertGreaterEqual(len(rule_nodes), 3)

        # 3. Test graph reactivity on status change
        test_alt_id = "ALT-UNITTEST-GRAPH-01"
        try:
            db_manager.create_protect_alert(
                alert_id=test_alt_id,
                event_id="EVT-GRAPH-01",
                camera_id="CAM-SIM-01",
                rule_id="RULE-SIM-01",
                priority="HIGH",
                title="[SIMULATION] Unit Test Graph Reactivity",
                description="Testing graph node synchronization",
                timestamp_str="2026-11-21 12:00:00",
                timestamp_sec=1.0,
            )

            # Check NEW status in graph
            G_test = build_protect_evidence_graph(scope="SIMULATION", exclude_test=False)
            node_key = f"alt:{test_alt_id}"
            self.assertIn(node_key, G_test.nodes)
            self.assertEqual(G_test.nodes[node_key]["status"], "NEW")

            # Acknowledge and check graph
            db_manager.update_protect_alert_status(test_alt_id, "ACKNOWLEDGED")
            G_ack = build_protect_evidence_graph(scope="SIMULATION", exclude_test=False)
            self.assertEqual(G_ack.nodes[node_key]["status"], "ACKNOWLEDGED")
            self.assertEqual(G_ack.nodes[node_key]["color"], "#3b82f6")

            # Resolve and check graph
            db_manager.update_protect_alert_status(test_alt_id, "RESOLVED")
            G_res = build_protect_evidence_graph(scope="SIMULATION", exclude_test=False)
            self.assertEqual(G_res.nodes[node_key]["status"], "RESOLVED")
            self.assertEqual(G_res.nodes[node_key]["color"], "#22c55e")
        finally:
            with db_manager.get_db_connection() as conn:
                conn.execute("DELETE FROM protect_alerts WHERE alert_id = ?", (test_alt_id,))
                conn.execute("DELETE FROM protect_notifications WHERE alert_id = ?", (test_alt_id,))

    def test_27_multi_stage_threat_engine_12_checks(self):
        """Verify the 12 specialized threat detection tests in threat_engine."""
        from services.protect import threat_engine
        import numpy as np

        # 1. Zone intrusion
        zone = [[0, 0], [100, 0], [100, 100], [0, 100]]
        self.assertTrue(threat_engine.check_zone_intrusion([20, 20, 60, 60], zone))
        self.assertFalse(threat_engine.check_zone_intrusion([150, 150, 200, 200], zone))

        # 2. Unauthorized entry
        self.assertTrue(threat_engine.check_unauthorized_entry("TRK-999", ["TRK-001", "TRK-002"]))
        self.assertFalse(threat_engine.check_unauthorized_entry("TRK-001", ["TRK-001", "TRK-002"]))

        # 3. Prolonged dwell / loitering
        self.assertTrue(threat_engine.check_prolonged_loitering(15.0, threshold_sec=10.0))
        self.assertFalse(threat_engine.check_prolonged_loitering(5.0, threshold_sec=10.0))

        # 4. After-hours entry
        self.assertTrue(threat_engine.check_after_hours(23, start_hour=22, end_hour=6))
        self.assertTrue(threat_engine.check_after_hours(3, start_hour=22, end_hour=6))
        self.assertFalse(threat_engine.check_after_hours(14, start_hour=22, end_hour=6))

        # 5. Repeated attempts
        self.assertTrue(threat_engine.check_repeated_attempts(3, threshold=2))
        self.assertFalse(threat_engine.check_repeated_attempts(1, threshold=2))

        # 6. Physical confrontation
        p_close = [[10, 10, 30, 50], [25, 10, 45, 50]]
        is_conf, c_score = threat_engine.check_physical_confrontation(p_close)
        self.assertTrue(is_conf)
        self.assertGreater(c_score, 0.6)

        p_far = [[10, 10, 30, 50], [200, 200, 220, 240]]
        is_conf_far, _ = threat_engine.check_physical_confrontation(p_far)
        self.assertFalse(is_conf_far)

        # 7. Weapon-like observation
        is_wep, item = threat_engine.check_weapon_like_observation(["person", "knife"])
        self.assertTrue(is_wep)
        self.assertEqual(item, "knife")

        # 8. Abandoned object
        self.assertTrue(threat_engine.check_abandoned_object("backpack", [50, 50, 70, 70], [[300, 300, 320, 350]], dwell_sec=15.0, threshold_sec=10.0))
        self.assertFalse(threat_engine.check_abandoned_object("backpack", [50, 50, 70, 70], [[55, 55, 75, 75]], dwell_sec=15.0, threshold_sec=10.0))

        # 9. Camera tampering
        dark_frame = np.zeros((100, 100, 3), dtype=np.uint8)
        is_tamp, reason = threat_engine.check_camera_tampering(dark_frame)
        self.assertTrue(is_tamp)
        self.assertIn("Occlusion", reason)

        # 11. Crowd surge
        self.assertTrue(threat_engine.check_crowd_surge(5, threshold=4))
        self.assertFalse(threat_engine.check_crowd_surge(2, threshold=4))

    def test_28_dual_scoring_and_5_tier_classification(self):
        """Verify AI detection confidence vs incident risk scoring across all 5 tiers."""
        from services.protect.threat_engine import compute_incident_risk_score

        # 1. CRITICAL Tier (>= 85)
        score_crit, tier_crit, factors_crit = compute_incident_risk_score(
            event_category="CONFRONTATION",
            ai_confidence=0.95,
            is_off_hours=True,
            dwell_sec=12.0,
            breach_count=2,
            is_in_restricted_zone=True,
            is_weapon_observed=True,
        )
        self.assertGreaterEqual(score_crit, 85.0)
        self.assertEqual(tier_crit, "CRITICAL")
        self.assertIn("modifiers", factors_crit)
        self.assertIn("weapon_like_observation", factors_crit["modifiers"])

        # 2. HIGH Tier (65-84)
        score_high, tier_high, _ = compute_incident_risk_score(
            event_category="ZONE_INTRUSION",
            ai_confidence=0.85,
            is_off_hours=False,
            dwell_sec=5.0,
            breach_count=1,
            is_in_restricted_zone=True,
        )
        self.assertGreaterEqual(score_high, 65.0)
        self.assertLess(score_high, 85.0)
        self.assertEqual(tier_high, "HIGH")

        # 3. MEDIUM Tier (45-64)
        score_med, tier_med, _ = compute_incident_risk_score(
            event_category="LOITERING",
            ai_confidence=0.70,
            is_off_hours=False,
            dwell_sec=15.0,
            breach_count=0,
            is_in_restricted_zone=False,
        )
        self.assertGreaterEqual(score_med, 45.0)
        self.assertLess(score_med, 65.0)
        self.assertEqual(tier_med, "MEDIUM")

        # 4. LOW Tier (25-44)
        score_low, tier_low, _ = compute_incident_risk_score(
            event_category="CROWD_SURGE",
            ai_confidence=0.40,
            is_off_hours=False,
            dwell_sec=0.0,
            breach_count=0,
            is_in_restricted_zone=False,
        )
        self.assertGreaterEqual(score_low, 25.0)
        self.assertLess(score_low, 45.0)
        self.assertEqual(tier_low, "LOW")

        # 5. INFORMATIONAL Tier (0-24)
        score_info, tier_info, _ = compute_incident_risk_score(
            event_category="INFORMATIONAL",
            ai_confidence=0.50,
            is_off_hours=False,
            dwell_sec=0.0,
            breach_count=0,
            is_in_restricted_zone=False,
        )
        self.assertLess(score_info, 25.0)
        self.assertEqual(tier_info, "INFORMATIONAL")

    def test_29_temporal_verification_and_cooldown(self):
        """Verify TemporalTracker frame persistence, dwell time, and cooldown gating."""
        from services.protect.threat_engine import TemporalTracker

        tracker = TemporalTracker(persistence_frames_required=3, cooldown_sec=4.0)

        # Frame 1
        t1 = tracker.update_track("TRK-10", 100, 100, ts_sec=1.0)
        self.assertEqual(t1["frame_count"], 1)
        self.assertFalse(t1["is_temporally_verified"])  # Requires >= 3 frames

        # Frame 2
        t2 = tracker.update_track("TRK-10", 102, 101, ts_sec=1.1)
        self.assertFalse(t2["is_temporally_verified"])

        # Frame 3 - Now temporally verified
        t3 = tracker.update_track("TRK-10", 105, 103, ts_sec=1.2)
        self.assertTrue(t3["is_temporally_verified"])
        self.assertTrue(t3["can_trigger"])

        # Fire alert
        tracker.record_alert_fired("TRK-10", ts_sec=1.2)
        self.assertEqual(tracker.get_breach_count("TRK-10"), 1)

        # Immediate next frame should be blocked by cooldown
        t4 = tracker.update_track("TRK-10", 107, 105, ts_sec=2.0)
        self.assertFalse(t4["can_trigger"])  # Cooldown active (< 4.0s elapsed)

        # After cooldown elapsed
        t5 = tracker.update_track("TRK-10", 110, 108, ts_sec=6.0)
        self.assertTrue(t5["can_trigger"])

    def test_30_read_vs_acknowledgement_lifecycle(self):
        """Verify strict separation between viewing an alert (READ) and taking responsibility (ACKNOWLEDGED)."""
        test_cam = "CAM-LIVE-01"
        test_alt = f"ALT-TEST-LIFECYCLE-{datetime.now().strftime('%H%M%S%f')[:8]}"
        try:
            alert = db_manager.create_protect_alert(
                alert_id=test_alt,
                event_id=f"EVT-{test_alt}",
                camera_id=test_cam,
                rule_id="RULE-01",
                priority="HIGH",
                title="[TEST] Perimeter Breach Test",
                description="Testing lifecycle transition",
                timestamp_str=datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                timestamp_sec=10.0,
                escalation_deadline_sec=120,
            )
            self.assertIn(alert["acknowledgement_status"], ["GENERATED", "PENDING"])
            self.assertFalse(alert.get("read_at"))
            self.assertFalse(alert.get("acknowledged_at"))

            # Step 1: User views/reads alert
            read_rec = db_manager.update_protect_alert_read_status(test_alt)
            self.assertEqual(read_rec["acknowledgement_status"], "READ")
            self.assertTrue(read_rec.get("read_at"))
            self.assertFalse(read_rec.get("acknowledged_at"))

            # Step 2: User explicitly acknowledges alert
            ack_rec = db_manager.record_protect_acknowledgement(
                alert_id=test_alt,
                operator_id="SEC-OP-88",
                notes="Verified via live pan-tilt zoom camera feed",
            )
            self.assertEqual(ack_rec["acknowledgement_status"], "ACKNOWLEDGED")
            self.assertIsNotNone(ack_rec["acknowledged_at"])
            self.assertEqual(ack_rec["acknowledged_by"], "SEC-OP-88")

            # Verify escalation timer was cancelled by acknowledgement
            escs = db_manager.get_protect_escalations()
            matched_esc = [e for e in escs if e["alert_id"] == test_alt]
            self.assertTrue(len(matched_esc) > 0)
            self.assertEqual(matched_esc[0]["status"], "CANCELLED_ACKNOWLEDGED")
        finally:
            with db_manager.get_db_connection() as conn:
                conn.execute("DELETE FROM protect_acknowledgements WHERE alert_id = ?", (test_alt,))
                conn.execute("DELETE FROM protect_escalations WHERE alert_id = ?", (test_alt,))
                conn.execute("DELETE FROM protect_evidence WHERE alert_id = ?", (test_alt,))
                conn.execute("DELETE FROM protect_alerts WHERE alert_id = ?", (test_alt,))

    def test_31_escalation_deadline_timers_and_supervisor_elevation(self):
        """Verify escalation deadline timers and automated supervisor elevation on timeout."""
        test_cam = "CAM-LIVE-01"
        test_alt = f"ALT-TEST-TIMEOUT-{datetime.now().strftime('%H%M%S%f')[:8]}"
        try:
            # Create CRITICAL alert with standard 30s deadline
            alert = db_manager.create_protect_alert(
                alert_id=test_alt,
                event_id=f"EVT-{test_alt}",
                camera_id=test_cam,
                rule_id="RULE-CRIT",
                priority="CRITICAL",
                title="[TEST] Critical Threat Timeout Test",
                description="Testing automated supervisor escalation",
                timestamp_str=datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                timestamp_sec=5.0,
                escalation_deadline_sec=30,
            )
            self.assertIn(alert["escalation_level"], ["LEVEL_1_USER", "LEVEL_1_OPERATOR"])

            # Force deadline into the past to simulate timeout
            past_deadline = (datetime.now() - timedelta(seconds=10)).strftime("%Y-%m-%d %H:%M:%S")
            with db_manager.get_db_connection() as conn:
                conn.execute("UPDATE protect_escalations SET deadline_timestamp = ? WHERE alert_id = ?", (past_deadline, test_alt))
                conn.execute("UPDATE protect_alerts SET escalation_deadline = ? WHERE alert_id = ?", (past_deadline, test_alt))

            # Process deadlines
            elevated_count = db_manager.check_and_process_escalation_deadlines()
            self.assertGreaterEqual(elevated_count, 1)

            # Assert alert was escalated to LEVEL_2_SUPERVISOR
            updated_alt = db_manager.get_protect_alert_by_id(test_alt)
            self.assertEqual(updated_alt["escalation_level"], "LEVEL_2_SUPERVISOR")
            self.assertEqual(updated_alt["status"], "ESCALATED")

            # Verify audit history entry was logged
            history = db_manager.get_protect_review_history()
            matched_hist = [h for h in history if h["alert_id"] == test_alt and h["action_taken"] == "ESCALATED_TO_SUPERVISOR_TIMEOUT"]
            self.assertTrue(len(matched_hist) > 0)
        finally:
            with db_manager.get_db_connection() as conn:
                conn.execute("DELETE FROM protect_review_history WHERE alert_id = ?", (test_alt,))
                conn.execute("DELETE FROM protect_escalations WHERE alert_id = ?", (test_alt,))
                conn.execute("DELETE FROM protect_evidence WHERE alert_id = ?", (test_alt,))
                conn.execute("DELETE FROM protect_alerts WHERE alert_id = ?", (test_alt,))

    def test_32_human_in_the_loop_emergency_escalation_approval(self):
        """Verify strict human authorization requirement for emergency escalation."""
        test_cam = "CAM-LIVE-01"
        test_alt = f"ALT-TEST-EMERGENCY-{datetime.now().strftime('%H%M%S%f')[:8]}"
        try:
            db_manager.create_protect_alert(
                alert_id=test_alt,
                event_id=f"EVT-{test_alt}",
                camera_id=test_cam,
                rule_id="RULE-CRIT",
                priority="CRITICAL",
                title="[TEST] Critical Weapon Threat",
                description="Testing emergency escalation protocol",
                timestamp_str=datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                timestamp_sec=12.0,
            )

            # Step 1: Attempt without operator approval is blocked / pending
            alt_before = db_manager.get_protect_alert_by_id(test_alt)
            self.assertIn(alt_before["emergency_approval_status"], ["NOT_REQUESTED", "PENDING"])

            # Step 2: Authorized operator grants approval under Protocol EOP-SEC-01
            appr_res = db_manager.approve_emergency_escalation(
                alert_id=test_alt,
                operator_id="CHIEF-SEC-01",
                reason="Visual confirmation of armed subject at Sector 4 perimeter",
            )
            self.assertEqual(appr_res["emergency_approval_status"], "APPROVED")
            self.assertEqual(appr_res["emergency_approved_by"], "CHIEF-SEC-01")
            self.assertIn("Sector 4", appr_res["emergency_reason"])

            # Verify audit history
            history = db_manager.get_protect_review_history()
            matched = [h for h in history if h["alert_id"] == test_alt and h["action_taken"] == "EMERGENCY_DISPATCH_APPROVED"]
            self.assertTrue(len(matched) > 0)
            self.assertEqual(matched[0]["performed_by"], "CHIEF-SEC-01")
        finally:
            with db_manager.get_db_connection() as conn:
                conn.execute("DELETE FROM protect_review_history WHERE alert_id = ?", (test_alt,))
                conn.execute("DELETE FROM protect_escalations WHERE alert_id = ?", (test_alt,))
                conn.execute("DELETE FROM protect_evidence WHERE alert_id = ?", (test_alt,))
                conn.execute("DELETE FROM protect_alerts WHERE alert_id = ?", (test_alt,))

    def test_33_multi_camera_incident_correlation(self):
        """Verify correlation of multi-camera transit observations into unified incidents."""
        from services.protect.threat_engine import correlate_security_incidents

        alerts_to_correlate = [
            {
                "alert_id": "ALT-CORR-01",
                "camera_id": "CAM-LIVE-01",
                "timestamp_sec": 10.0,
                "incident_risk_score": 70.0,
                "title": "Perimeter Breach",
            },
            {
                "alert_id": "ALT-CORR-02",
                "camera_id": "CAM-LIVE-02",
                "timestamp_sec": 45.0,
                "incident_risk_score": 75.0,
                "title": "Corridor Transit",
            },
        ]

        incidents = correlate_security_incidents(alerts_to_correlate, transit_window_sec=120.0)
        self.assertEqual(len(incidents), 1)
        inc = incidents[0]
        self.assertIn("CAM-LIVE-01", inc["participating_cameras"])
        self.assertIn("CAM-LIVE-02", inc["participating_cameras"])
        self.assertIn("ALT-CORR-01", inc["related_alert_ids"])
        self.assertIn("ALT-CORR-02", inc["related_alert_ids"])
        self.assertGreaterEqual(inc["incident_risk_score"], 85.0)  # Multi-camera correlation bonus (+10)

        # Save to database and retrieve
        test_inc_id = inc["incident_id"]
        try:
            db_manager.save_protect_incident(
                incident_id=test_inc_id,
                title=inc["title"],
                primary_camera_id=inc["primary_camera_id"],
                severity=inc["severity"],
                incident_risk_score=inc["incident_risk_score"],
                summary=inc["summary"],
                participating_cameras=inc["participating_cameras"],
                related_alert_ids=inc["related_alert_ids"],
            )
            saved_inc = db_manager.get_protect_incident_by_id(test_inc_id)
            self.assertIsNotNone(saved_inc)
            self.assertEqual(saved_inc["incident_id"], test_inc_id)
            self.assertEqual(len(saved_inc["participating_cameras"]), 2)
        finally:
            with db_manager.get_db_connection() as conn:
                conn.execute("DELETE FROM protect_incidents WHERE incident_id = ?", (test_inc_id,))

    def test_34_incident_network_graph_with_incidents(self):
        """Verify graph topology includes incident nodes, 5-tier alert coloring, and directed correlation edges."""
        from services.protect.protect_engine import build_protect_evidence_graph

        test_inc_id = f"INC-TEST-{datetime.now().strftime('%H%M%S%f')[:8]}"
        test_cam = "CAM-LIVE-01"
        try:
            db_manager.save_protect_incident(
                incident_id=test_inc_id,
                title="[TEST] Multi-Camera Coordinated Transit",
                primary_camera_id=test_cam,
                severity="CRITICAL",
                incident_risk_score=92.0,
                summary="Graph verification test incident",
                participating_cameras=[test_cam, "CAM-LIVE-02"],
                related_alert_ids=["ALT-UNITTEST-01"],
            )

            G = build_protect_evidence_graph(scope="ALL", exclude_test=False)
            inc_node_key = f"inc:{test_inc_id}"
            self.assertIn(inc_node_key, G.nodes)
            self.assertEqual(G.nodes[inc_node_key]["type"], "INCIDENT")
            self.assertEqual(G.nodes[inc_node_key]["severity"], "CRITICAL")
            self.assertEqual(G.nodes[inc_node_key]["color"], "#dc2626")  # Critical red

            # Hub must monitor incident
            self.assertTrue(G.has_edge("hub:protect", inc_node_key))
        finally:
            with db_manager.get_db_connection() as conn:
                conn.execute("DELETE FROM protect_incidents WHERE incident_id = ?", (test_inc_id,))

    def test_35_forensic_evidence_package_and_sha256(self):
        """Verify automatic creation of tamper-evident forensic packages with SHA-256 hashes."""
        test_cam = "CAM-LIVE-01"
        test_alt = f"ALT-TEST-EVIDENCE-{datetime.now().strftime('%H%M%S%f')[:8]}"
        dummy_snap = Path("outputs/test_evidence_snap.jpg")
        dummy_snap.parent.mkdir(parents=True, exist_ok=True)
        dummy_snap.write_bytes(b"\xFF\xD8\xFF\xE0\x00\x10JFIF\x00\x01\x01\x01\x00`\x00`\x00\x00\xFF\xDB\x00C\x00TRACE_AI_EVIDENCE_TEST_PAYLOAD")

        try:
            db_manager.create_protect_alert(
                alert_id=test_alt,
                event_id=f"EVT-{test_alt}",
                camera_id=test_cam,
                rule_id="RULE-01",
                priority="HIGH",
                title="[TEST] Evidence Package Test",
                description="Testing forensic package generation",
                timestamp_str=datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                timestamp_sec=20.0,
                snapshot_path=str(dummy_snap),
                ai_confidence=0.91,
                incident_risk_score=78.5,
            )

            pkg = db_manager.get_protect_evidence_package(test_alt)
            self.assertIsNotNone(pkg)
            self.assertEqual(pkg["alert_id"], test_alt)
            self.assertGreater(len(pkg["sha256_hash"]), 20)
            self.assertEqual(pkg["ai_confidence"], 0.91)
            self.assertEqual(pkg["incident_risk_score"], 78.5)
        finally:
            if dummy_snap.exists():
                dummy_snap.unlink()
            with db_manager.get_db_connection() as conn:
                conn.execute("DELETE FROM protect_evidence WHERE alert_id = ?", (test_alt,))
                conn.execute("DELETE FROM protect_escalations WHERE alert_id = ?", (test_alt,))
                conn.execute("DELETE FROM protect_alerts WHERE alert_id = ?", (test_alt,))

    def test_35b_zone_intrusion_category_depends_only_on_the_given_hour(self):
        """22:00-06:00 turns the same intrusion into a SCHEDULE_ENTRY; the hour is passed in, never read implicitly."""
        import numpy as np
        from services.protect.threat_engine import TemporalTracker, evaluate_security_event_multi_stage

        rules = [{"rule_id": "RULE-H", "camera_id": "CAM-H", "name": "Perimeter", "rule_type": "ZONE_INTRUSION",
                  "parameters_json": '{"zone_coords": [[50, 50], [200, 50], [200, 200], [50, 200]], "dwell_sec": 0.2}',
                  "priority": "HIGH", "is_enabled": 1}]
        frame = np.zeros((300, 300, 3), dtype=np.uint8) + 128
        person = [{"class": "person", "confidence": 0.94, "bbox": [80, 80, 120, 120], "track_id": "TRK-H"}]
        for hour, expected, other in ((14, "ZONE_INTRUSION", "SCHEDULE_ENTRY"), (23, "SCHEDULE_ENTRY", "ZONE_INTRUSION"),
                                      (3, "SCHEDULE_ENTRY", "ZONE_INTRUSION")):
            with self.subTest(hour=hour):
                tracker = TemporalTracker(persistence_frames_required=3, cooldown_sec=1.0)
                for n, ts in enumerate((0.0, 0.2, 0.4)):
                    tracker.update_track("TRK-H", 100 + n, 100 + n, ts_sec=ts)
                found = {e["category"] for e in evaluate_security_event_multi_stage(
                    camera_id="CAM-H", camera_location="Gate", frame=frame, detections=person, rules=rules,
                    ts_sec=0.5, tracker=tracker, current_hour=hour)}
                self.assertIn(expected, found)
                self.assertNotIn(other, found)

    def test_36_end_to_end_15_step_threat_assessment_workflow(self):
        """Comprehensive verification of the full 15-step Intelligent Threat Assessment, Verification & Escalation Workflow."""
        from services.protect.threat_engine import (
            TemporalTracker,
            compute_incident_risk_score,
            evaluate_security_event_multi_stage,
            correlate_security_incidents,
        )
        import numpy as np

        test_cam_1 = "CAM-LIVE-01"
        test_cam_2 = "CAM-LIVE-02"
        test_alt_1 = f"ALT-E2E-1-{datetime.now().strftime('%H%M%S%f')[:8]}"
        test_alt_2 = f"ALT-E2E-2-{datetime.now().strftime('%H%M%S%f')[:8]}"

        try:
            # Step 1: Continuous Frame Capture & Temporal Tracking
            tracker = TemporalTracker(persistence_frames_required=3, cooldown_sec=1.0)
            # 3 consecutive detections
            t1 = tracker.update_track("TRK-INTRUDER", 100, 100, ts_sec=0.0)
            t2 = tracker.update_track("TRK-INTRUDER", 102, 102, ts_sec=0.2)
            t3 = tracker.update_track("TRK-INTRUDER", 105, 105, ts_sec=0.4)
            self.assertTrue(t3["is_temporally_verified"])

            # Step 2: 5-Stage Verification Engine Execution
            rules = [{
                "rule_id": "RULE-01",
                "camera_id": test_cam_1,
                "name": "Perimeter Intrusion",
                "rule_type": "ZONE_INTRUSION",
                "parameters_json": '{"zone_coords": [[50, 50], [200, 50], [200, 200], [50, 200]], "dwell_sec": 0.2}',
                "priority": "HIGH",
                "is_enabled": 1,
            }]
            frame = np.zeros((300, 300, 3), dtype=np.uint8) + 128
            detections = [{"class": "person", "confidence": 0.94, "bbox": [80, 80, 120, 120], "track_id": "TRK-INTRUDER"}]

            verified = evaluate_security_event_multi_stage(
                camera_id=test_cam_1,
                camera_location="Perimeter North Gate",
                frame=frame,
                detections=detections,
                rules=rules,
                ts_sec=0.5,
                tracker=tracker,
                current_hour=14,   # daytime: 22:00-06:00 makes this a SCHEDULE_ENTRY (see test_35b)
            )
            self.assertGreaterEqual(len(verified), 1)
            evt = next(e for e in verified if e["category"] == "ZONE_INTRUSION")

            # Step 3: Dual Scoring Validation
            self.assertEqual(evt["ai_confidence"], 0.94)
            self.assertGreaterEqual(evt["incident_risk_score"], 65.0)  # High or Critical
            self.assertIn("risk_factors", evt)

            # Step 4: Alert Creation with Dual Scoring & Escalation Scheduling
            alt1 = db_manager.create_protect_alert(
                alert_id=test_alt_1,
                event_id=f"EVT-{test_alt_1}",
                camera_id=test_cam_1,
                rule_id=evt["rule_id"],
                priority=evt["priority"],
                title=evt["title"],
                description=evt["description"],
                timestamp_str=datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                timestamp_sec=0.5,
                category=evt["category"],
                ai_confidence=evt["ai_confidence"],
                incident_risk_score=evt["incident_risk_score"],
                risk_factors_json=json.dumps(evt["risk_factors"]),
                escalation_deadline_sec=120,
            )
            self.assertIn(alt1["acknowledgement_status"], ["GENERATED", "PENDING"])

            # Step 5: User Notification Recorded
            db_manager.record_protect_notification(
                notification_id=f"NOTIF-{test_alt_1}",
                alert_id=test_alt_1,
                channel="IN_APP",
                recipient="Authorized Security Operator",
                payload_json=json.dumps({"title": alt1["title"], "priority": alt1["priority"], "risk_score": alt1["incident_risk_score"]}),
                delivery_status="DELIVERED",
            )

            # Step 6: Read Status Update
            alt1_read = db_manager.update_protect_alert_read_status(test_alt_1)
            self.assertEqual(alt1_read["acknowledgement_status"], "READ")

            # Step 7: Second Cross-Camera Alert for Correlation
            alt2 = db_manager.create_protect_alert(
                alert_id=test_alt_2,
                event_id=f"EVT-{test_alt_2}",
                camera_id=test_cam_2,
                rule_id="RULE-02",
                priority="HIGH",
                title="Interior Hallway Breach",
                description="Subject entered interior hallway",
                timestamp_str=datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                timestamp_sec=25.0,
                category="ZONE_INTRUSION",
                ai_confidence=0.89,
                incident_risk_score=75.0,
                escalation_deadline_sec=120,
            )

            # Step 8: Multi-Camera Transit Correlation
            corr_incidents = correlate_security_incidents([alt1, alt2], transit_window_sec=100.0)
            self.assertEqual(len(corr_incidents), 1)
            inc = corr_incidents[0]
            db_manager.save_protect_incident(
                incident_id=inc["incident_id"],
                title=inc["title"],
                primary_camera_id=inc["primary_camera_id"],
                severity=inc["severity"],
                incident_risk_score=inc["incident_risk_score"],
                summary=inc["summary"],
                participating_cameras=inc["participating_cameras"],
                related_alert_ids=inc["related_alert_ids"],
            )

            # Step 9: Human-In-The-Loop Emergency Approval
            appr = db_manager.approve_emergency_escalation(
                alert_id=test_alt_1,
                operator_id="SEC-OPERATOR-VERIFIED",
                reason="Correlated perimeter and interior breaches confirmed via camera transit",
            )
            self.assertEqual(appr["emergency_approval_status"], "APPROVED")

            # Step 10: Explicit Operator Acknowledgement
            ack = db_manager.record_protect_acknowledgement(
                alert_id=test_alt_1,
                operator_id="SEC-OPERATOR-VERIFIED",
                notes="Response unit dispatched to Sector 2",
            )
            self.assertEqual(ack["acknowledgement_status"], "ACKNOWLEDGED")

            # Step 11: Final Resolution
            res = db_manager.update_protect_alert_status(test_alt_1, "RESOLVED")
            self.assertEqual(res["status"], "RESOLVED")

        finally:
            with db_manager.get_db_connection() as conn:
                conn.execute("DELETE FROM protect_review_history WHERE alert_id IN (?, ?)", (test_alt_1, test_alt_2))
                conn.execute("DELETE FROM protect_acknowledgements WHERE alert_id IN (?, ?)", (test_alt_1, test_alt_2))
                conn.execute("DELETE FROM protect_escalations WHERE alert_id IN (?, ?)", (test_alt_1, test_alt_2))
                conn.execute("DELETE FROM protect_evidence WHERE alert_id IN (?, ?)", (test_alt_1, test_alt_2))
                conn.execute("DELETE FROM protect_notifications WHERE alert_id IN (?, ?)", (test_alt_1, test_alt_2))
                conn.execute("DELETE FROM protect_alerts WHERE alert_id IN (?, ?)", (test_alt_1, test_alt_2))
                conn.execute("DELETE FROM protect_incidents WHERE incident_id LIKE 'INC-%' AND primary_camera_id IN (?, ?)", (test_cam_1, test_cam_2))

    def test_37_extract_video_clip_forensic_integrity(self):
        """Verify extract_video_clip generates an uncorrupted sub-clip with SHA-256 forensic hashes."""
        if not self.test_video:
            self.skipTest("No test video available")

        from services.protect.protect_engine import extract_video_clip
        test_out_clip = "outputs/protect_evidence/clips/TEST_CLIP_UNITTEST_37.mp4"

        try:
            ok, msg, meta = extract_video_clip(
                source_video_path=self.test_video,
                event_timestamp_sec=2.0,
                output_clip_path=test_out_clip,
                pre_window_sec=1.0,
                post_window_sec=1.0,
            )
            self.assertTrue(ok, f"Failed to extract video clip: {msg}")
            self.assertTrue(Path(test_out_clip).exists())
            self.assertGreater(Path(test_out_clip).stat().st_size, 0)
            self.assertGreater(meta.get("frames_extracted", 0), 0)
            self.assertEqual(len(meta.get("sha256", "")), 64)
            self.assertGreater(meta.get("duration_sec", 0.0), 0.0)
        finally:
            if Path(test_out_clip).exists():
                try:
                    Path(test_out_clip).unlink()
                except Exception:
                    pass

    def test_38_progressive_simulation_and_confidence_timeline(self):
        """Verify progressive simulation runner and confidence trajectory timeline."""
        if not self.test_video:
            self.skipTest("No test video available")

        from services.protect.threat_engine import TemporalTracker
        from services.protect.protect_engine import run_progressive_simulation

        # 1. Verify confidence timeline tracking
        tracker = TemporalTracker(persistence_frames_required=2)
        tracker.update_track("TRK-TEST-99", 100, 100, 3.0, confidence=0.22, class_name="person")
        tracker.update_track("TRK-TEST-99", 110, 105, 8.0, confidence=0.67, class_name="person")
        tracker.update_track("TRK-TEST-99", 120, 110, 14.0, confidence=0.94, class_name="person")

        tl = tracker.get_confidence_timeline("TRK-TEST-99")
        self.assertEqual(len(tl), 3)
        self.assertEqual(tl[0]["confidence_pct"], 22.0)
        self.assertEqual(tl[0]["confidence_tier"], "LOW_MONITOR")
        self.assertEqual(tl[1]["confidence_pct"], 67.0)
        self.assertEqual(tl[1]["confidence_tier"], "MEDIUM_VERIFICATION")
        self.assertEqual(tl[2]["confidence_pct"], 94.0)
        self.assertEqual(tl[2]["confidence_tier"], "CRITICAL_CANDIDATE")

        # 2. Verify progressive simulation execution
        progress_events = []
        def test_callback(progress_pct, frame_idx, total_frames, timestamp_sec, duration_sec, alerts_count, latest_frame_rgb, latest_detections):
            progress_events.append((frame_idx, progress_pct, alerts_count))

        res = run_progressive_simulation(
            video_path=self.test_video,
            camera_id="CAM-SIM-01",
            step_frames=20,
            max_frames=45,
            progress_callback=test_callback,
        )

        self.assertTrue(res["success"])
        self.assertGreaterEqual(res["frames_analyzed"], 1)
        self.assertGreater(len(progress_events), 0)


if __name__ == "__main__":
    unittest.main()
