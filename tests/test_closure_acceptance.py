"""Closure Acceptance, Concurrency & Integration Test Suite."""

from __future__ import annotations

import inspect
import io
import sys
import tempfile
import unittest
import uuid
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from tests.helpers import isolate_real_database, restore_real_database

from services.forensics.unified_orchestrator import CONTROLLED_STATUSES, run_unified_forensic_examination
from services.gatekeeper.gatekeeper import (
    DuplicateJobError,
    complete_job,
    create_job,
    register_evidence_lifecycle,
)
from services.media.intake import register_upload
from services.protect.protect_engine import get_live_monitor_registry, process_protect_stream_sample
from storage import db_manager, forensic_store
from ui.pages import evidence_graph, protect_workspace


def setUpModule():
    # These tests create cases, uploads and reviews; run them on a copy of the case database.
    isolate_real_database()


def tearDownModule():
    restore_real_database()


class _Upload(io.BytesIO):
    def __init__(self, name: str, data: bytes):
        super().__init__(data)
        self.name = name
        self._data = data
        self.size = len(data)
        self.file_id = f"{name}_{uuid.uuid4().hex[:6]}"

    def getvalue(self) -> bytes:
        return self._data


def _make_mp4(frames: int = 12) -> bytes:
    nonce = uuid.uuid4().hex[:6]
    with tempfile.NamedTemporaryFile(suffix=".mp4", delete=False) as tf:
        p = Path(tf.name)
    try:
        vw = cv2.VideoWriter(str(p), cv2.VideoWriter_fourcc(*"mp4v"), 5.0, (160, 120))
        for i in range(frames):
            img = np.full((120, 160, 3), (40, 80, 150), dtype=np.uint8)
            cv2.putText(img, f"{nonce}-{i}", (10, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 2)
            vw.write(img)
        vw.release()
        return p.read_bytes()
    finally:
        p.unlink(missing_ok=True)


def _make_doc_img(path: Path) -> None:
    im = Image.new("RGB", (320, 200), (240, 240, 240))
    d = ImageDraw.Draw(im)
    d.rectangle([20, 20, 300, 180], outline=(10, 10, 10), width=2)
    d.text((35, 50), "DOC #2026-99\nTOTAL: $120.00", fill=(0, 0, 0))
    im.save(path, format="PNG")


class ClosureAcceptanceTests(unittest.TestCase):
    def setUp(self):
        self.sources: list[str] = []
        self.cases: list[str] = []
        self.files: list[Path] = []

    def tearDown(self):
        with db_manager.get_db_connection() as conn:
            for sid in self.sources:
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
            for cid in self.cases:
                conn.execute("DELETE FROM investigations WHERE investigation_id = ?", (cid,))
        for fp in self.files:
            fp.unlink(missing_ok=True)

    def test_01_concurrent_duplicate_job_blocking(self):
        cid = f"INV-CONC-{uuid.uuid4().hex[:6].upper()}"
        self.cases.append(cid)
        db_manager.create_investigation(title="Concurrency Test", investigation_id=cid)
        sid = f"SRC-CONC-{uuid.uuid4().hex[:6]}"

        def _submit():
            return create_job(cid, "VIDEO_DETECTION", source_id=sid)

        successes = []
        dups = 0
        with ThreadPoolExecutor(max_workers=8) as pool:
            futs = [pool.submit(_submit) for _ in range(8)]
            for f in futs:
                try:
                    successes.append(f.result())
                except DuplicateJobError:
                    dups += 1

        self.assertEqual(len(successes), 1)
        self.assertEqual(dups, 7)

        # Completing allows a subsequent job
        complete_job(successes[0], {"ok": True})
        j_next = create_job(cid, "VIDEO_DETECTION", source_id=sid)
        self.assertNotEqual(j_next, successes[0])
        complete_job(j_next, {"ok": True})
        with db_manager.get_db_connection() as conn:
            conn.execute("DELETE FROM processing_jobs WHERE case_id = ?", (cid,))

    def test_02_cctv_reexam_independent_history_and_modules(self):
        cid = f"INV-REEX-{uuid.uuid4().hex[:6].upper()}"
        self.cases.append(cid)
        db_manager.create_investigation(title="Reexam Case", investigation_id=cid)

        res = register_upload(_Upload("reexam_cam.mp4", _make_mp4()), "CCTV", investigation_id=cid)
        self.assertEqual(res.status, "registered")
        sid = res.source["source_id"]
        sha = res.source["sha256_hash"]
        self.sources.append(sid)

        rep1 = run_unified_forensic_examination(sid, force_reexamine=True)
        rep2 = run_unified_forensic_examination(sid, force_reexamine=True)

        keys = {t["test_key"] for t in rep2["tests"]}
        for expected_key in (
            "DF_AUTH_SCREEN",
            "DF_FRAME_EXAMINER",
            "DF_COVERAGE_GAP",
            "DF_FORENSIC_REPORT",
            "DF_ENHANCEMENT_GUARD",
            "DF_HYPOTHESIS_LINK",
        ):
            self.assertIn(expected_key, keys)
        for t in rep2["tests"]:
            self.assertIn(t["status"], CONTROLLED_STATUSES)

        with db_manager.get_db_connection() as conn:
            rows = conn.execute(
                "SELECT exam_id FROM forensic_examinations WHERE sha256_at_intake = ?",
                (sha,),
            ).fetchall()
        self.assertGreaterEqual(len(rows), 2)
        self.assertEqual(len({r["exam_id"] for r in rows}), len(rows))

        # Investigator review on forensic exam
        exam_id = rows[0]["exam_id"]
        forensic_store.set_review(exam_id, "Approved", "Verified by closure audit")
        ex = forensic_store.get_examination(exam_id)
        self.assertEqual(ex["review_status"], "Approved")

    def test_03_document_modality_and_observation_review(self):
        cid = f"INV-DOC-{uuid.uuid4().hex[:6].upper()}"
        self.cases.append(cid)
        db_manager.create_investigation(title="Document Case", investigation_id=cid)

        with tempfile.NamedTemporaryFile(suffix=".png", delete=False) as tf:
            doc_path = Path(tf.name)
        self.files.append(doc_path)
        _make_doc_img(doc_path)

        from services.gatekeeper.gatekeeper import compute_sha256
        sha = compute_sha256(doc_path)
        sid = f"DOC-{uuid.uuid4().hex[:8].upper()}"
        self.sources.append(sid)
        db_manager.save_source_record(
            source_id=sid,
            source_name="audit_receipt.png",
            file_path=str(doc_path),
            modality="Document",
            camera_id="DOC-01",
            file_size_bytes=doc_path.stat().st_size,
            sha256_hash=sha,
            investigation_id=cid,
        )
        register_evidence_lifecycle(sid, cid, sha256=sha, state="REGISTERED")

        rep = run_unified_forensic_examination(sid)
        keys = {t["test_key"]: t["status"] for t in rep["tests"]}
        self.assertIn("DF_DOC_LAYOUT", keys)
        self.assertEqual(keys["DF_ENHANCEMENT_GUARD"], "NOT APPLICABLE")

        # Observation review workflow
        obs_id = f"OBS-DOC-{uuid.uuid4().hex[:6]}"
        db_manager.save_observation({
            "Observation ID": obs_id,
            "Modality": "Document",
            "Source ID": sid,
            "Source": "audit_receipt.png",
            "Camera ID": "DOC-01",
            "Timestamp": "00:00.00",
            "Timestamp (seconds)": 0.0,
            "Object": "document",
            "Confidence": 0.99,
            "Observation": "Invoice receipt text",
        })
        db_manager.update_observation_review(obs_id, "Approved", "Confirmed receipt")
        df = db_manager.get_all_observations_df(investigation_id=cid)
        self.assertEqual(df.iloc[0]["Review Status"], "Approved")

    def test_04_protect_engine_live_monitor_and_graph_review_filter(self):
        with tempfile.NamedTemporaryFile(suffix=".mp4", delete=False) as tf:
            vid_path = Path(tf.name)
        self.files.append(vid_path)
        vid_path.write_bytes(_make_mp4(15))

        cam_id = f"CAM-SIM-{uuid.uuid4().hex[:4].upper()}"
        out = process_protect_stream_sample(
            str(vid_path),
            cam_id,
            "Audit Sim Cam",
            "Gate",
            max_frames_to_sample=15,
            is_simulation_mode=True,
        )
        self.assertIn("stream_health", out)
        self.assertGreater(out["stream_health"]["processed_frames"], 0)
        self.assertIn(cam_id, get_live_monitor_registry().summary())

        self.assertIn("get_live_monitor_registry", inspect.getsource(protect_workspace))
        self.assertIn("g_review_status", inspect.getsource(evidence_graph.render))


if __name__ == "__main__":
    unittest.main()
