"""End-to-end tests for Digital Forensics 2.0 and Hybrid 3D Incident Reconstruction."""

from __future__ import annotations

import hashlib
import math
import struct
import tempfile
import unittest
import wave
from pathlib import Path

from PIL import Image

from tests.helpers import isolate_real_database, restore_real_database

from services.audio.acoustic_forensics import run_acoustic_forensic_audit
from services.forensics.image_forensics import run_image_forensic_audit
from services.reconstruction.cctv_spatial_extractor import extract_cctv_3d_events
from services.reconstruction.event_schema import (
    EPISTEMIC_HYPOTHETICAL,
    EPISTEMIC_OBSERVED,
    SOURCE_CCTV,
    SOURCE_TEXT,
)
from services.reconstruction.hybrid_correlator import (
    merge_and_detect_conflicts,
    save_reconstruction_session,
)
from services.reconstruction.narrative_parser import parse_narrative_to_events
from services.reconstruction.scene_builder import SCENE_TYPES, build_scene_config
from services.reconstruction.voice_input import save_and_transcribe_voice_narrative
from storage import db_manager


def setUpModule():
    # test_07 registers uploads and saves detections; run on a copy so the real case is never modified.
    isolate_real_database()


def tearDownModule():
    restore_real_database()


class TestForensics20AndHybrid3D(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        db_manager.init_database()

    def test_01_image_forensics_exif_ela_and_immutability(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            img_path = Path(td) / "test_scene.jpg"
            img = Image.new("RGB", (160, 120), color=(40, 90, 160))
            img.save(img_path, format="JPEG", quality=88)
            raw_before = hashlib.sha256(img_path.read_bytes()).hexdigest()

            src_id = f"IMG-TEST-{raw_before[:8]}"
            db_manager.save_source_record(
                source_id=src_id,
                source_name="test_scene.jpg",
                file_path=str(img_path),
                modality="Photo",
                camera_id="PHOTO-TEST-01",
                file_size_bytes=img_path.stat().st_size,
                sha256_hash=raw_before,
            )
            try:
                rep = run_image_forensic_audit(str(img_path), src_id, expected_sha256=raw_before)
                self.assertEqual(rep["hash_status"], "MATCH")
                self.assertEqual(rep["width"], 160)
                self.assertEqual(rep["height"], 120)
                self.assertTrue(Path(rep["ela_heatmap_path"]).is_file())
                self.assertTrue(Path(rep["noise_map_path"]).is_file())
                # Verify original file was never modified
                raw_after = hashlib.sha256(img_path.read_bytes()).hexdigest()
                self.assertEqual(raw_before, raw_after)

                saved = db_manager.get_image_forensic_reports(source_id=src_id)
                self.assertTrue(len(saved) >= 1)
                self.assertEqual(saved[0]["report_id"], rep["report_id"])
            finally:
                with db_manager.get_db_connection() as conn:
                    conn.execute("DELETE FROM evidence_sources WHERE source_id = ?", (src_id,))

    def test_02_image_forensics_missing_file_raises(self) -> None:
        with self.assertRaises(FileNotFoundError):
            run_image_forensic_audit("non_existent_image_12345.jpg", "SRC-MISSING")

    def test_03_acoustic_forensics_metadata_waveform_and_spectrogram(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            wav_path = Path(td) / "test_audio.wav"
            sr = 16000
            n_samples = sr * 2  # 2 seconds
            with wave.open(str(wav_path), "wb") as wf:
                wf.setnchannels(1)
                wf.setsampwidth(2)
                wf.setframerate(sr)
                frames = bytearray()
                for i in range(n_samples):
                    # Quiet ambient + sharp impulse at 1.0s
                    val = int(18000 * math.sin(2 * math.pi * 440 * i / sr)) if 16000 <= i < 16800 else int(120 * math.sin(2 * math.pi * 60 * i / sr))
                    frames.extend(struct.pack("<h", val))
                wf.writeframes(bytes(frames))

            src_id = "AUD-TEST-01"
            db_manager.save_source_record(
                source_id=src_id,
                source_name="test_audio.wav",
                file_path=str(wav_path),
                modality="Audio",
                camera_id="AUDIO-TEST-01",
                file_size_bytes=wav_path.stat().st_size,
                sha256_hash="0" * 64,
            )
            try:
                res = run_acoustic_forensic_audit(str(wav_path), src_id)
                self.assertTrue(res["has_audio"])
                self.assertEqual(res["metadata"]["native_sample_rate"], sr)
                self.assertTrue(Path(res["waveform_path"]).is_file())
                self.assertTrue(Path(res["spectrogram_path"]).is_file())
                self.assertGreaterEqual(res["events_detected"], 1)
            finally:
                with db_manager.get_db_connection() as conn:
                    conn.execute("DELETE FROM acoustic_events WHERE source_id = ?", (src_id,))
                    conn.execute("DELETE FROM evidence_sources WHERE source_id = ?", (src_id,))

    def test_04_scene_builder_and_narrative_parser_hypothetical_only(self) -> None:
        for stype in SCENE_TYPES:
            cfg = build_scene_config(stype)
            self.assertTrue(cfg["is_approximate_geometry"])
            self.assertIn("floor", cfg)

        scene = build_scene_config("Room")
        narrative = (
            "At approximately 10:30 PM, a person entered the room through the rear entrance. "
            "At 10:35 PM they approached the table, picked up a red backpack and left through the main door."
        )
        parsed = parse_narrative_to_events(narrative, scene, source_type=SOURCE_TEXT)
        events = parsed["events"]
        self.assertGreaterEqual(len(events), 3)
        for ev in events:
            self.assertEqual(ev["epistemic_status"], EPISTEMIC_HYPOTHETICAL)
            self.assertEqual(ev["source_type"], SOURCE_TEXT)
        actions = [e["action"] for e in events]
        self.assertIn("enters", actions)
        self.assertIn("picks_up", actions)
        self.assertIn("exits", actions)
        self.assertTrue(any("backpack" in e["target_object"] for e in events))

    def test_05_hybrid_correlator_conflict_detection_and_review_audit(self) -> None:
        scene = build_scene_config("Room")
        cctv_ev = [{
            "event_id": "EV-CCTV-TEST1",
            "timestamp_sec": 0.0,
            "end_sec": 3.0,
            "time_label": "00:00.00",
            "entity_id": "CAM-01:TRK-1",
            "entity_label": "Person [TRK-1]",
            "entity_type": "person",
            "action": "exits",
            "location": "Main Door",
            "target_object": "",
            "pos_x": 4.0, "pos_y": 0.0, "pos_z": 4.0,
            "dest_x": 4.2, "dest_y": 0.0, "dest_z": 4.0,
            "source_type": SOURCE_CCTV,
            "source_ref": "frame_001.jpg",
            "evidence_id": "OBS-1",
            "camera_id": "CAM-01",
            "confidence": 0.91,
            "epistemic_status": EPISTEMIC_OBSERVED,
            "uncertainty_reason": "",
            "conflict_group": "",
            "review_status": "Pending",
            "reviewer_notes": "",
        }]
        nar_parsed = parse_narrative_to_events(
            "At 10:30 PM a person entered through the rear entrance.", scene, source_type=SOURCE_TEXT
        )
        merged, conflicts = merge_and_detect_conflicts(cctv_ev, nar_parsed["events"], [])
        self.assertGreaterEqual(len(conflicts), 1)
        self.assertTrue(any(e["conflict_group"] for e in merged))

        rid = save_reconstruction_session(
            investigation_id=db_manager.create_investigation("Hybrid Recon Test Case")["investigation_id"],
            title="Unit Test Hybrid Recon",
            mode="HYBRID",
            scene_type="Room",
            scene_config=scene,
            events=merged,
            conflicts=conflicts,
            narrative_text="Test narrative",
        )
        try:
            loaded_evs = db_manager.get_hybrid_events(rid)
            self.assertEqual(len(loaded_evs), len(merged))
            db_manager.review_hybrid_event(loaded_evs[0]["event_id"], rid, "APPROVE", "Verified against frame")
            revs = db_manager.get_hybrid_event_reviews(rid)
            self.assertEqual(len(revs), 1)
            self.assertEqual(revs[0]["action"], "APPROVE")
        finally:
            with db_manager.get_db_connection() as conn:
                conn.execute("DELETE FROM hybrid_reconstructions WHERE recon_id = ?", (rid,))

    def test_06_empty_narrative_and_empty_voice_buffer(self) -> None:
        scene = build_scene_config("Room")
        empty = parse_narrative_to_events("   ", scene)
        self.assertEqual(empty["events"], [])
        self.assertTrue(len(empty["ambiguities"]) >= 1)
        with self.assertRaises(ValueError):
            save_and_transcribe_voice_narrative(b"")

    def test_07_e2e_upload_case_selector_cctv_isolation_and_3d(self) -> None:
        import io
        import cv2
        import numpy as np
        from services.media.intake import register_upload
        from services.detection import yolo_detector
        from services.reconstruction.blender_scene_compiler import compile_reconstruction_to_glb

        class _MemUpload(io.BytesIO):
            def __init__(self, data: bytes, name: str):
                super().__init__(data)
                self.name = name

        def _make_mp4_bytes(color_bgr: tuple[int, int, int]) -> bytes:
            with tempfile.TemporaryDirectory() as td:
                p = Path(td) / "clip.mp4"
                fourcc = cv2.VideoWriter_fourcc(*"mp4v")
                vw = cv2.VideoWriter(str(p), fourcc, 10.0, (320, 240))
                for i in range(15):
                    frame = np.full((240, 320, 3), color_bgr, dtype=np.uint8)
                    cv2.rectangle(frame, (20 + i * 5, 60), (70 + i * 5, 180), (240, 240, 240), -1)
                    vw.write(frame)
                vw.release()
                return p.read_bytes()

        case = db_manager.create_investigation(
            "INV-E2E-TEST-01", "E2E Case Isolation Test", "CR-E2E-01", "Test Detective"
        )
        cid = case["investigation_id"]
        created_sources = []
        created_glbs = []
        try:
            b1 = _make_mp4_bytes((30, 60, 90))
            b2 = _make_mp4_bytes((90, 30, 40))

            r1 = register_upload(_MemUpload(b1, "alpha_cam.mp4"), "CCTV", investigation_id=cid)
            self.assertEqual(r1.status, "registered")
            created_sources.append(r1.source)

            # Duplicate hash must warn and not create a second record
            r1_dup = register_upload(_MemUpload(b1, "alpha_cam.mp4"), "CCTV", investigation_id=cid)
            self.assertEqual(r1_dup.status, "duplicate")

            # Same filename with different content must NOT overwrite alpha_cam.mp4
            r2 = register_upload(_MemUpload(b2, "alpha_cam.mp4"), "CCTV", investigation_id=cid)
            self.assertEqual(r2.status, "registered")
            self.assertNotEqual(r1.source["source_id"], r2.source["source_id"])
            created_sources.append(r2.source)

            case_list = db_manager.get_sources_for_case(cid, "CCTV", exclude_test=True)
            case_ids = {s["source_id"] for s in case_list}
            self.assertEqual(case_ids, {r1.source["source_id"], r2.source["source_id"]})

            # Analyse only video 1 and verify isolation from video 2
            det1, _, _ = yolo_detector.run_cctv_detection_tracking(
                video_path=r1.source["file_path"],
                video_id=r1.source["source_id"],
                source_name=r1.source["source_name"],
                camera_id=r1.source["camera_id"],
            )
            for d in det1:
                d["Investigation ID"] = cid
            if det1:
                db_manager.save_observations_batch(det1)
            db_manager.set_processing_status(r1.source["source_id"], "Processed")

            # Verify Blender scene compiler accepts extracted or case-scoped events
            scene = build_scene_config("Room")
            evs_1 = extract_cctv_3d_events([r1.source["source_id"]], scene)
            evs_2 = extract_cctv_3d_events([r2.source["source_id"]], scene)
            self.assertEqual(evs_2, [])  # video 2 was not analysed, must not leak video 1 events

            glb = compile_reconstruction_to_glb(f"E2E-{cid[:8]}", "Room", evs_1, force=True)
            created_glbs.append(glb)
            self.assertTrue(glb.is_file())
        finally:
            with db_manager.get_db_connection() as conn:
                for s in created_sources:
                    conn.execute("DELETE FROM evidence_sources WHERE source_id = ?", (s["source_id"],))
                    try:
                        Path(s["file_path"]).unlink(missing_ok=True)
                    except Exception:
                        pass
                conn.execute("DELETE FROM investigations WHERE investigation_id = ?", (cid,))
            for g in created_glbs:
                try:
                    g.unlink(missing_ok=True)
                except Exception:
                    pass


if __name__ == "__main__":
    unittest.main()
