"""Master Upgrade Acceptance & Integration Test Suite.

Tests:
1. Case isolation, create_investigation unification, and cache key isolation
2. Evidence Gatekeeper state machine, cross-case blocking, quarantine, and durable job recovery
3. Unified Digital Forensics Orchestrator (CCTV, Photo, Audio controlled statuses)
4. Cytoscape.js Evidence Graph rendering & epistemic classification
5. PROTECT BoundedCameraMonitor backpressure, blackout/frozen detection, multi-camera isolation & segment hashing
6. Fresh-evidence E2E pipeline with 2 distinct videos + same-filename/different-content upload
"""

from __future__ import annotations

import io
import os
import sys
import tempfile
import unittest
import uuid
import wave
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from tests.helpers import isolate_real_database, restore_real_database

from services.evidence_graph.engine import build_evidence_graph, load_case_data
from services.forensics.unified_orchestrator import CONTROLLED_STATUSES, run_unified_forensic_examination
from services.gatekeeper.gatekeeper import (
    authorize_operation,
    complete_job,
    create_job,
    get_chain_of_custody,
    get_lifecycle_state,
    list_jobs,
    recover_interrupted_jobs,
    transition_lifecycle,
)
from services.media.cache_isolation import build_evidence_cache_key
from services.media.intake import register_upload
from services.protect.live_monitor import BoundedCameraMonitor, MultiCameraMonitorRegistry, finalize_segment_with_hash
from storage import db_manager
from ui.components_graph.cytoscape_viewer import render_cytoscape_graph_html


def setUpModule():
    # These tests create cases, uploads, jobs and audit entries; run them on a copy of the case database.
    isolate_real_database()


def tearDownModule():
    restore_real_database()


class _FakeUpload(io.BytesIO):
    def __init__(self, name: str, data: bytes):
        super().__init__(data)
        self.name = name
        self._data = data
        self.size = len(data)
        self.file_id = f"{name}_{uuid.uuid4().hex[:6]}"

    def getvalue(self) -> bytes:
        return self._data


def _make_mp4_bytes(color_bgr: tuple[int, int, int], frames: int = 15) -> bytes:
    nonce = uuid.uuid4().hex[:6]
    with tempfile.NamedTemporaryFile(suffix=".mp4", delete=False) as tf:
        tmp_path = tf.name
    try:
        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        vw = cv2.VideoWriter(tmp_path, fourcc, 5.0, (160, 120))
        for i in range(frames):
            img = np.full((120, 160, 3), color_bgr, dtype=np.uint8)
            cv2.putText(img, f"{nonce}-{i}", (10 + i * 2, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 2)
            vw.write(img)
        vw.release()
        return Path(tmp_path).read_bytes()
    finally:
        Path(tmp_path).unlink(missing_ok=True)


def _make_png_bytes(color_rgb: tuple[int, int, int]) -> bytes:
    buf = io.BytesIO()
    Image.new("RGB", (128, 128), color=color_rgb).save(buf, format="PNG")
    return buf.getvalue()


def _make_wav_bytes(freq_hz: float = 440.0, duration_s: float = 1.0) -> bytes:
    sr = 16000
    t = np.linspace(0, duration_s, int(sr * duration_s), endpoint=False)
    samples = (0.3 * np.sin(2 * np.pi * freq_hz * t) * 32767).astype(np.int16)
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(samples.tobytes())
    return buf.getvalue()


class MasterUpgradeTests(unittest.TestCase):
    def setUp(self):
        self.created_sources: list[str] = []
        self.created_cases: list[str] = []

    def tearDown(self):
        with db_manager.get_db_connection() as conn:
            for sid in self.created_sources:
                src = db_manager.get_source_by_id(sid)
                conn.execute("DELETE FROM observations WHERE source_id = ?", (sid,))
                conn.execute("DELETE FROM evidence_lifecycle WHERE source_id = ?", (sid,))
                conn.execute("DELETE FROM gatekeeper_decisions WHERE source_id = ?", (sid,))
                conn.execute("DELETE FROM chain_of_custody_events WHERE source_id = ?", (sid,))
                conn.execute("DELETE FROM processing_jobs WHERE source_id = ?", (sid,))
                conn.execute("DELETE FROM evidence_sources WHERE source_id = ?", (sid,))
                if src and src.get("file_path"):
                    try:
                        Path(src["file_path"]).unlink(missing_ok=True)
                    except PermissionError:
                        pass
            for cid in self.created_cases:
                conn.execute("DELETE FROM investigations WHERE investigation_id = ?", (cid,))

    def test_01_cache_key_and_same_name_different_content(self):
        k1 = build_evidence_cache_key("SRC-1", "aaaa1111", "yolo-8", {"conf": 0.35})
        k2 = build_evidence_cache_key("SRC-1", "bbbb2222", "yolo-8", {"conf": 0.35})
        self.assertNotEqual(k1, k2)

        case_id = f"INV-TEST-{uuid.uuid4().hex[:6].upper()}"
        self.created_cases.append(case_id)
        db_manager.create_investigation(title="Same-Name Test Case", investigation_id=case_id)

        r1 = register_upload(_FakeUpload("shared_cam.mp4", _make_mp4_bytes((30, 60, 180))), "CCTV", investigation_id=case_id)
        r2 = register_upload(_FakeUpload("shared_cam.mp4", _make_mp4_bytes((180, 60, 30))), "CCTV", investigation_id=case_id)
        self.assertEqual(r1.status, "registered")
        self.assertEqual(r2.status, "registered")
        self.created_sources.extend([r1.source["source_id"], r2.source["source_id"]])
        self.assertNotEqual(r1.source["source_id"], r2.source["source_id"])
        self.assertNotEqual(r1.source["sha256_hash"], r2.source["sha256_hash"])

    def test_02_gatekeeper_state_machine_cross_case_and_jobs(self):
        case_a = f"INV-TESTA-{uuid.uuid4().hex[:6].upper()}"
        case_b = f"INV-TESTB-{uuid.uuid4().hex[:6].upper()}"
        self.created_cases.extend([case_a, case_b])
        db_manager.create_investigation(title="Case A", investigation_id=case_a)
        db_manager.create_investigation(title="Case B", investigation_id=case_b)

        res = register_upload(_FakeUpload("gate_cam.mp4", _make_mp4_bytes((20, 140, 20))), "CCTV", investigation_id=case_a)
        self.assertEqual(res.status, "registered")
        sid = res.source["source_id"]
        self.created_sources.append(sid)

        # Cross-case must be denied
        wrong_case = authorize_operation(sid, "VIDEO_DETECTION", case_id=case_b)
        self.assertFalse(wrong_case.allowed)
        self.assertEqual(wrong_case.state, "WRONG_CASE")

        # Valid transitions
        transition_lifecycle(sid, "EXAMINING", "Unit test exam")
        transition_lifecycle(sid, "CLEARED_FOR_PROCESSING", "Unit test cleared")
        lc = get_lifecycle_state(sid)
        self.assertEqual(lc["state"], "CLEARED_FOR_PROCESSING")

        # Quarantine blocks processing & invalid transition raises
        transition_lifecycle(sid, "QUARANTINED", "Simulated tamper")
        with self.assertRaises(ValueError):
            transition_lifecycle(sid, "PROCESSED", "Should fail")
        blocked = authorize_operation(sid, "VIDEO_DETECTION", case_id=case_a)
        self.assertFalse(blocked.allowed)
        self.assertEqual(blocked.state, "QUARANTINED")

        # Chain of custody recorded
        coc = get_chain_of_custody(source_id=sid)
        self.assertGreaterEqual(len(coc), 3)

        # Durable job & recovery
        jid = create_job(case_a, "FORENSIC_EXAMINATION", source_id=sid)
        recovered = recover_interrupted_jobs()
        self.assertGreaterEqual(recovered, 1)
        jobs = [j for j in list_jobs(case_id=case_a) if j["job_id"] == jid]
        self.assertEqual(jobs[0]["status"], "FAILED")

    def test_03_unified_forensics_orchestrator_photo_and_audio(self):
        case_id = f"INV-TESTFX-{uuid.uuid4().hex[:6].upper()}"
        self.created_cases.append(case_id)
        db_manager.create_investigation(title="Forensics Test Case", investigation_id=case_id)

        p_res = register_upload(_FakeUpload("scene_photo.png", _make_png_bytes((90, 120, 200))), "Photo", investigation_id=case_id)
        a_res = register_upload(_FakeUpload("scene_audio.wav", _make_wav_bytes()), "Audio", investigation_id=case_id)
        self.created_sources.extend([p_res.source["source_id"], a_res.source["source_id"]])

        p_rep = run_unified_forensic_examination(p_res.source["source_id"])
        a_rep = run_unified_forensic_examination(a_res.source["source_id"])

        for rep in (p_rep, a_rep):
            self.assertIn(rep["overall_status"], ("PASS", "WARNING", "FAIL"))
            for t in rep["tests"]:
                self.assertIn(t["status"], CONTROLLED_STATUSES)
        self.assertTrue(any(t["status"] == "NOT APPLICABLE" for t in p_rep["tests"]))
        self.assertTrue(any(t["status"] == "NOT APPLICABLE" for t in a_rep["tests"]))

    def test_04_fresh_e2e_and_cytoscape_graph(self):
        case_id = f"INV-TESTE2E-{uuid.uuid4().hex[:6].upper()}"
        self.created_cases.append(case_id)
        db_manager.create_investigation(title="Fresh E2E Case", investigation_id=case_id)

        v1 = register_upload(_FakeUpload("fresh_cam_a.mp4", _make_mp4_bytes((50, 50, 200))), "CCTV", investigation_id=case_id)
        v2 = register_upload(_FakeUpload("fresh_cam_b.mp4", _make_mp4_bytes((50, 200, 50))), "CCTV", investigation_id=case_id)
        self.created_sources.extend([v1.source["source_id"], v2.source["source_id"]])

        for s in (v1.source, v2.source):
            fx = run_unified_forensic_examination(s["source_id"])
            self.assertIn(fx["overall_status"], ("PASS", "WARNING"))
            dec = authorize_operation(s["source_id"], "VIDEO_DETECTION", case_id=case_id)
            self.assertTrue(dec.allowed)

        data = load_case_data(investigation_id=case_id)
        eg = build_evidence_graph(data)
        self.assertGreaterEqual(eg.graph.number_of_nodes(), 2)
        html = render_cytoscape_graph_html(eg, list(eg.graph.nodes))
        self.assertIn("cytoscape", html.lower())
        self.assertIn("Provenance Inspector", html)

    def test_05_protect_bounded_monitor_and_segment_hash(self):
        reg = MultiCameraMonitorRegistry(max_queue_size=4)
        cam1 = reg.get("CAM-LIVE-01")
        cam2 = reg.get("CAM-LIVE-02")

        # Push 6 frames into queue of size 4 -> 2 dropped
        for i in range(6):
            cam1.push_frame(np.full((64, 64, 3), 120, dtype=np.uint8), i)
        self.assertEqual(cam1.dropped_frames, 2)
        self.assertEqual(len(cam1.queue), 4)
        self.assertEqual(len(cam2.queue), 0)  # camera isolation

        # Blackout frame triggers TAMPER_SUSPECTED
        cam2.push_frame(np.zeros((64, 64, 3), dtype=np.uint8), 0)
        _, health = cam2.pop_and_inspect()
        self.assertEqual(health.status, "TAMPER_SUSPECTED")

        cam1.mark_disconnected()
        cam1.mark_reconnected()
        self.assertEqual(cam1.reconnect_count, 1)

        with tempfile.NamedTemporaryFile(suffix=".mp4", delete=False) as tf:
            tf.write(b"segment-bytes")
            seg_path = Path(tf.name)
        try:
            meta = finalize_segment_with_hash(seg_path)
            self.assertEqual(len(meta["sha256"]), 64)
            self.assertEqual(meta["size_bytes"], 13)
        finally:
            seg_path.unlink(missing_ok=True)


if __name__ == "__main__":
    unittest.main()
