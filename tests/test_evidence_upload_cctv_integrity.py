"""Synthetic-fixture acceptance & regression tests for Evidence Upload Options A, B, and C.

Covers:
  - Option A: Atom-like Digital Forensics Workflow reusing all 6 workstations.
  - Option B: Standard CCTV Export Integrity Check & baseline comparison.
  - Option C: Advanced CCTV Source Integrity (Modes 1, 2, 3) with synthetic tamper fixtures.
  - Evidence Upload Streamlit UI integration (AppTest), non-blocking behavior, and preservation.
"""

from __future__ import annotations

import hashlib
import io
import json
import math
from pathlib import Path
from typing import List

import av
import cv2
import numpy as np
from PIL import Image

from tests.helpers import TempDatabaseCase

# Import modules whose output directories are bound at import time BEFORE any test patches paths, so
# tests.helpers redirects them into the temporary environment (otherwise thumbnails land in the real outputs/).
import services.media.media_processor  # noqa: E402,F401
import services.media.intake  # noqa: E402,F401


def _write_synthetic_video(
    path: Path,
    frames: List[np.ndarray],
    *,
    fps: int = 24,
    codec: str = "mpeg4",
    gop_size: int = 12,
    bit_rate: int = 400_000,
    pts_gap_after: int | None = None,
    pts_gap_ticks: int = 0,
    with_audio: bool = False,
) -> Path:
    """Create a deterministic synthetic MP4/AVI video using PyAV."""
    container = av.open(str(path), mode="w")
    vstream = container.add_stream(codec, rate=fps)
    h, w = frames[0].shape[:2]
    vstream.width = w
    vstream.height = h
    vstream.pix_fmt = "yuv420p"
    vstream.gop_size = gop_size
    vstream.bit_rate = bit_rate

    astream = None
    if with_audio:
        astream = container.add_stream("aac", rate=16000)
        astream.layout = "mono"

    pts_cursor = 0
    for idx, bgr in enumerate(frames):
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        vframe = av.VideoFrame.from_ndarray(rgb, format="rgb24")
        vframe.pts = pts_cursor
        pts_cursor += 1 + (pts_gap_ticks if pts_gap_after is not None and idx == pts_gap_after else 0)
        for pkt in vstream.encode(vframe):
            container.mux(pkt)
    for pkt in vstream.encode():
        container.mux(pkt)

    if astream is not None:
        sr = 16000
        dur_s = max(1.0, len(frames) / float(fps))
        n_samples = int(sr * dur_s)
        t = np.linspace(0, dur_s, n_samples, endpoint=False, dtype=np.float32)
        wave = (0.25 * np.sin(2 * math.pi * 440.0 * t)).astype(np.float32)
        for start in range(0, n_samples, 1024):
            chunk = wave[start:start + 1024]
            aframe = av.AudioFrame.from_ndarray(chunk.reshape(1, -1), format="flt", layout="mono")
            aframe.sample_rate = sr
            aframe.pts = start
            for pkt in astream.encode(aframe):
                container.mux(pkt)
        for pkt in astream.encode():
            container.mux(pkt)

    container.close()
    return path


def _moving_frames(count: int = 40, w: int = 160, h: int = 120) -> List[np.ndarray]:
    """Generate realistic textured moving frames with deterministic distinct motion per frame."""
    out: List[np.ndarray] = []
    rng = np.random.default_rng(12345)
    bg = cv2.GaussianBlur(rng.integers(30, 85, size=(h, w, 3), dtype=np.uint8), (5, 5), 1.5)
    for i in range(count):
        img = bg.copy()
        x = int((i * 4) % (w - 30))
        y = int(20 + 25 * math.sin(i * 0.25))
        cv2.rectangle(img, (x, y), (x + 24, y + 24), (20, 220, 240), -1)
        cv2.putText(img, f"{i:02d}", (10, h - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
        out.append(img)
    return out


class _NamedUpload(io.BytesIO):
    def __init__(self, name: str, data: bytes):
        super().__init__(data)
        self.name = name
        self.file_id = f"fid-{hashlib.sha256(name.encode() + data[:32]).hexdigest()[:12]}"


class UploadIntegrityTests(TempDatabaseCase):
    def setUp(self):
        super().setUp()
        from storage import db_manager

        inv = db_manager.create_investigation(
            title="Synthetic Evidence Upload Test Case",
            case_number="CR-TEST-UPLOAD-01",
            lead_investigator="Test Examiner",
            investigation_id="INV-TEST-UPL-01",
        )
        self.case_id = inv["investigation_id"]

    def _register_video(self, path: Path, cam_id: str = "CAM-01") -> dict:
        from services.media.intake import register_upload

        up = _NamedUpload(path.name, path.read_bytes())
        res = register_upload(up, "CCTV", investigation_id=self.case_id)
        self.assertIn(res.status, ("registered", "duplicate"))
        self.assertIsNotNone(res.source)
        return res.source

    def _register_photo(self, name: str = "scene.jpg") -> dict:
        from services.media.intake import register_upload

        img = np.full((120, 160, 3), 110, dtype=np.uint8)
        cv2.putText(img, "EVIDENCE PASS 102", (10, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1)
        p = Path(self._saved_env["tmp_root"]) / name
        Image.fromarray(cv2.cvtColor(img, cv2.COLOR_BGR2RGB)).save(p, format="JPEG", quality=92)
        up = _NamedUpload(name, p.read_bytes())
        res = register_upload(up, "Photo", investigation_id=self.case_id)
        self.assertEqual(res.status, "registered")
        return res.source

    # ------------------------------------------------------------------
    # Option A — Digital Forensics Workflow (Atom-like + 6 Workstations)
    # ------------------------------------------------------------------
    def test_01_option_a_atom_workflow_and_reexamination(self):
        from services.forensics.hypothesis_lab import add_and_evaluate_hypothesis
        from services.gatekeeper import gatekeeper
        from services.upload_integrity import list_source_examinations, run_digital_forensics_workflow
        from storage import db_manager

        add_and_evaluate_hypothesis("HYP-01", "Subject entered via main frame", "person near camera", investigation_id=self.case_id)
        vpath = Path(self._saved_env["tmp_root"]) / "base_cctv.mp4"
        _write_synthetic_video(vpath, _moving_frames(36), fps=24, with_audio=True)
        src = self._register_video(vpath)
        orig_sha = src["sha256_hash"]

        # 2026-12-05: Workstation 1 no longer runs a second synchronous 11-test examination. A fresh request
        # links the examination queued at intake (or queues one) and the record says so (PENDING).
        res1 = run_digital_forensics_workflow(
            src["source_id"],
            self.case_id,
            reexamine=True,
            skip_protocols=["P6_HYPOTHESIS_WORKSTATION"],
        )
        by_id = {s["protocol_id"]: s for s in res1["stages"]}
        self.assertEqual(len(by_id), 7)
        self.assertIn(by_id["P2_INTEGRITY_WORKSTATION"]["status"], ("PENDING", "COMPLETED"))
        from services.forensics import examination as FX

        FX.drain(timeout=600)
        res_reuse = run_digital_forensics_workflow(
            src["source_id"], self.case_id, reexamine=False, skip_protocols=["P6_HYPOTHESIS_WORKSTATION"],
        )
        self.assertEqual(res_reuse["protocol_status"], "COMPLETED")
        self.assertEqual(res_reuse["overall_status"], res_reuse["protocol_status"])
        self.assertIn(res_reuse["forensic_assessment"], ("NO_ANOMALY", "POTENTIAL_TAMPERING", "HIGH_CONCERN", "INCONCLUSIVE"))
        by_id = {s["protocol_id"]: s for s in res_reuse["stages"]}
        self.assertEqual(by_id["P1_ACQUISITION_VALIDATION"]["status"], "COMPLETED")
        self.assertIn(by_id["P2_INTEGRITY_WORKSTATION"]["status"], ("COMPLETED", "INCONCLUSIVE"))
        self.assertIn("Reused", by_id["P2_INTEGRITY_WORKSTATION"]["summary"])
        self.assertEqual(by_id["P3_ACOUSTIC_WORKSTATION"]["status"], "COMPLETED")
        # Coverage is read-only case context now (the audit rewrites the case gap table, so it is not re-run here)
        self.assertIn(by_id["P4_COVERAGE_WORKSTATION"]["status"], ("INFORMATIONAL", "UNAVAILABLE"))
        # EXIF/document screening applies to photographs only (no frame derivative is written for CCTV)
        self.assertEqual(by_id["P5_DOCUMENT_WORKSTATION"]["status"], "NOT_APPLICABLE")
        self.assertEqual(by_id["P6_HYPOTHESIS_WORKSTATION"]["status"], "SKIPPED")
        self.assertIn(by_id["P7_ENHANCEMENT_WORKSTATION"]["status"], ("INFORMATIONAL", "UNAVAILABLE"))

        # Re-examination on Photo with Hypothesis active & non-destructive enhancement derivative
        psrc = self._register_photo("doc_scene.jpg")
        pres = run_digital_forensics_workflow(
            psrc["source_id"],
            self.case_id,
            reexamine=True,
            create_enhancement_derivative=True,
        )
        self.assertEqual(pres["overall_status"], "COMPLETED")
        self.assertEqual(pres["forensic_assessment"], "NOT_ASSESSED")
        p_stages = {s["protocol_id"]: s for s in pres["stages"]}
        self.assertEqual(p_stages["P3_ACOUSTIC_WORKSTATION"]["status"], "NOT_APPLICABLE")
        self.assertEqual(p_stages["P5_DOCUMENT_WORKSTATION"]["status"], "COMPLETED")
        # Hypotheses are case-level context, not a finding about this photograph
        self.assertEqual(p_stages["P6_HYPOTHESIS_WORKSTATION"]["status"], "INFORMATIONAL")
        self.assertEqual(p_stages["P7_ENHANCEMENT_WORKSTATION"]["status"], "COMPLETED")

        # Derivative stays separate and never creates a duplicate evidence_source
        all_sources = db_manager.get_sources_for_case(self.case_id, exclude_test=False)
        self.assertEqual(len(all_sources), 2)

        # Second examination of CCTV does not overwrite first & appends custody event
        res2 = run_digital_forensics_workflow(src["source_id"], self.case_id, reexamine=True)
        hist = list_source_examinations(self.case_id, src["source_id"], capability="DIGITAL_FORENSICS_EXAMINATION")
        self.assertEqual(len(hist), 3)
        self.assertNotEqual(res1["record_id"], res2["record_id"])
        self.assertEqual(hashlib.sha256(Path(src["file_path"]).read_bytes()).hexdigest(), orig_sha)

        custody = gatekeeper.get_chain_of_custody(source_id=src["source_id"], case_id=self.case_id)
        actions = [e["action"] for e in custody]
        self.assertIn("DF_WORKFLOW_REEXAMINED", actions)

    def test_02_option_a_mandatory_failure_blocks_completed_status(self):
        from services.upload_integrity import run_digital_forensics_workflow

        vpath = Path(self._saved_env["tmp_root"]) / "vanishing.mp4"
        _write_synthetic_video(vpath, _moving_frames(20), fps=24)
        src = self._register_video(vpath)
        # Simulate missing original on disk (or tampered external disk copy) without touching uploads code
        stored = Path(src["file_path"])
        stored.unlink()

        res = run_digital_forensics_workflow(src["source_id"], self.case_id, reexamine=True)
        self.assertEqual(res["overall_status"], "FAILED_MANDATORY_PROTOCOL")
        self.assertNotEqual(res["overall_status"], "COMPLETED")

    # ------------------------------------------------------------------
    # Option B — Standard CCTV Export Integrity Check
    # ------------------------------------------------------------------
    def test_03_option_b_standard_export_matches_and_mismatches(self):
        from services.upload_integrity import extract_export_profile, run_standard_export_integrity_check

        frames = _moving_frames(36, w=160, h=120)
        v_orig = Path(self._saved_env["tmp_root"]) / "cam_export_ref.mp4"
        _write_synthetic_video(v_orig, frames, fps=24, codec="mpeg4", gop_size=12, bit_rate=400_000)
        src = self._register_video(v_orig)
        ref_prof = extract_export_profile(src["file_path"])
        self.assertTrue(ref_prof["ok"])

        # 1. Exact matching baseline -> NO SIGNIFICANT ANOMALY DETECTED
        match_res = run_standard_export_integrity_check(
            src["source_id"], self.case_id, reference_profile=ref_prof,
        )
        self.assertEqual(match_res["assessment"], "NO SIGNIFICANT ANOMALY DETECTED")
        self.assertEqual(len(match_res["deviations"]), 0)

        # 2. Missing reference characteristics -> INCONCLUSIVE when no fields comparable.
        # (2026-12-05: unknown keys such as "custom_empty" are now rejected by schema validation, so the
        # fixture uses a descriptive-only profile.)
        inc_res = run_standard_export_integrity_check(
            src["source_id"], self.case_id, reference_profile={"profile_id": "EMPTY-PROFILE"},
        )
        self.assertEqual(inc_res["assessment"], "INCONCLUSIVE")
        self.assertGreater(len(inc_res["missing_reference_characteristics"]), 0)

        # 3. Codec + resolution + fps + GOP + container mismatch fixture
        frames_hi = _moving_frames(45, w=320, h=240)
        v_diff = Path(self._saved_env["tmp_root"]) / "cam_export_reencoded.mkv"
        _write_synthetic_video(v_diff, frames_hi, fps=12, codec="libx264", gop_size=30, bit_rate=1_200_000)
        src_diff = self._register_video(v_diff)

        dev_res = run_standard_export_integrity_check(
            src_diff["source_id"], self.case_id, reference_source_id=src["source_id"],
        )
        self.assertEqual(dev_res["comparison_mode"], "registered_source")
        self.assertIn(dev_res["assessment"], ("POTENTIAL INCONSISTENCY DETECTED", "HIGH FORENSIC CONCERN"))
        dev_chars = {d["characteristic"] for d in dev_res["deviations"]}
        self.assertIn("Container format", dev_chars)
        self.assertIn("Video codec", dev_chars)
        self.assertIn("Resolution & dimensions", dev_chars)
        self.assertIn("Frame rate (fps)", dev_chars)
        self.assertIn("GOP structure", dev_chars)

    # ------------------------------------------------------------------
    # Option C — Advanced CCTV Source Integrity (Modes 1, 2, 3)
    # ------------------------------------------------------------------
    def test_04_option_c_mode1_mode2_and_mode3_fixtures(self):
        from services.upload_integrity import extract_export_profile, run_advanced_source_integrity
        from storage import db_manager

        base_frames = _moving_frames(48, w=160, h=120)
        orig_path = Path(self._saved_env["tmp_root"]) / "orig_native.mp4"
        _write_synthetic_video(orig_path, base_frames, fps=24, codec="mpeg4", gop_size=12, with_audio=True)
        src_orig = self._register_video(orig_path)
        orig_sha = hashlib.sha256(Path(src_orig["file_path"]).read_bytes()).hexdigest()

        # Mode 1 clean check -> NO SIGNIFICANT ANOMALY DETECTED
        m1_clean = run_advanced_source_integrity(src_orig["source_id"], self.case_id, mode="submitted_only")
        self.assertEqual(m1_clean["assessment"], "NO SIGNIFICANT ANOMALY DETECTED")

        # Mode 1 frozen segment inside motion + PTS gap fixture
        frozen = list(base_frames)
        for idx in range(18, 34):  # freeze moving frame 17 for 16 frames (~0.67s > FREEZE_MIN_S)
            frozen[idx] = base_frames[17].copy()
        frozen_path = Path(self._saved_env["tmp_root"]) / "frozen_gap.mp4"
        _write_synthetic_video(frozen_path, frozen, fps=24, pts_gap_after=10, pts_gap_ticks=20)
        src_frozen = self._register_video(frozen_path)
        m1_bad = run_advanced_source_integrity(src_frozen["source_id"], self.case_id, mode="submitted_only")
        self.assertIn(m1_bad["assessment"], ("POTENTIAL INCONSISTENCY DETECTED", "HIGH FORENSIC CONCERN"))
        kinds_m1 = {f["kind"] for f in m1_bad["findings"]}
        self.assertTrue(kinds_m1 & {"PRESENTATION_GAP", "FROZEN_SEGMENT_IN_MOTION", "STRUCTURAL_MOTION_DISCONTINUITY"})

        # Mode 2: reference profile with a provenance claim vs insufficient profile.
        # (2026-12-05: the mode is "reference_profile_comparison"; the legacy name is still accepted, but the
        # profile is recorded as SELF_DECLARED and never "verified" because of a provenance string.)
        bad_ref = run_advanced_source_integrity(
            src_orig["source_id"], self.case_id, mode="verified_reference_profile",
            reference_profile={"profile_id": "UNVERIFIED", "verified_fields": {"video_codec": "mpeg4"}},
        )
        self.assertEqual(bad_ref["assessment"], "INCONCLUSIVE")
        self.assertEqual(bad_ref["mode"], "reference_profile_comparison")

        prof = extract_export_profile(src_orig["file_path"])
        good_ref = {
            "profile_id": "NVR-DOC-01",
            "source_documentation": "Synthetic Camera Lab Spec v1.0",
            "version": "1.0",
            "verified_fields": {
                "container_format": prof["container_format"],
                "video_codec": prof["video_codec"],
                "resolution": prof["resolution"],
                "nominal_fps": prof["nominal_fps"],
            },
            "inferred_fields": {"encoder_tag": "test-synthetic"},
        }
        m2_ok = run_advanced_source_integrity(
            src_orig["source_id"], self.case_id, mode="verified_reference_profile", reference_profile=good_ref,
        )
        self.assertEqual(m2_ok["assessment"], "NO SIGNIFICANT ANOMALY DETECTED")
        self.assertEqual(m2_ok["detail"]["coverage"]["reference_matched"], 4)
        self.assertFalse(m2_ok["detail"]["reference_provenance"]["independently_verified"])
        self.assertEqual(m2_ok["detail"]["reference_provenance"]["origin"], "SELF_DECLARED")

        # Mode 3: original recording vs tampered (deleted + reordered + substituted frames)
        tampered_frames = (
            base_frames[:12]                       # original head
            + list(reversed(base_frames[12:20]))   # reordered segment
            + [np.full((120, 160, 3), 230, dtype=np.uint8)] * 4  # substituted white frames
            + base_frames[30:]                     # deleted 20..29
        )
        tamp_path = Path(self._saved_env["tmp_root"]) / "reordered_deleted_sub.mp4"
        _write_synthetic_video(tamp_path, tampered_frames, fps=24, codec="mpeg4", gop_size=12)
        src_tamp = self._register_video(tamp_path)

        m3_res = run_advanced_source_integrity(
            src_tamp["source_id"], self.case_id, mode="original_recording_comparison",
            original_source_id=src_orig["source_id"],
        )
        self.assertEqual(m3_res["assessment"], "HIGH FORENSIC CONCERN")
        m3_kinds = {f["kind"] for f in m3_res["findings"]}
        self.assertIn("MISSING_FRAMES_VS_ORIGINAL", m3_kinds)
        self.assertIn("ADDITIONAL_OR_SUBSTITUTED_FRAMES", m3_kinds)
        self.assertIn("REORDERED_FRAME_SEQUENCE", m3_kinds)

        # Original evidence bytes unchanged & non-blocking: observations can still be saved
        self.assertEqual(hashlib.sha256(Path(src_orig["file_path"]).read_bytes()).hexdigest(), orig_sha)
        db_manager.save_observations_batch([{
            "Observation ID": "OBS-NONBLOCK-01",
            "Source ID": src_tamp["source_id"],
            "Camera ID": src_tamp["camera_id"],
            "Modality": "CCTV",
            "Timestamp (seconds)": 1.0,
            "Object": "person",
            "Confidence": 0.85,
            "Review Status": "Pending",
        }], investigation_id=self.case_id)
        obs_df = db_manager.get_all_observations_df(investigation_id=self.case_id)
        self.assertIn("OBS-NONBLOCK-01", obs_df["Observation ID"].tolist())

    # ------------------------------------------------------------------
    # Evidence Upload Page (AppTest) UI Verification
    # ------------------------------------------------------------------
    def test_05_evidence_upload_ui_renders_all_three_capabilities(self):
        from streamlit.testing.v1 import AppTest

        vpath = Path(self._saved_env["tmp_root"]) / "ui_check.mp4"
        _write_synthetic_video(vpath, _moving_frames(24), fps=24)
        self._register_video(vpath)

        page_path = str(Path(__file__).resolve().parent.parent / "ui" / "pages" / "evidence_upload.py")
        at = AppTest.from_file(page_path, default_timeout=60)
        at.session_state["active_investigation_id"] = self.case_id
        at.run()
        self.assertFalse(at.exception)

        chk_labels = [c.label for c in at.checkbox]
        self.assertTrue(any("Option A" in lbl for lbl in chk_labels))
        self.assertTrue(any("Option B" in lbl for lbl in chk_labels))
        self.assertTrue(any("Option C" in lbl for lbl in chk_labels))

        btn_labels = [b.label for b in at.button]
        self.assertTrue(any("Option A" in lbl for lbl in btn_labels))
        self.assertTrue(any("Option B" in lbl for lbl in btn_labels))
        self.assertTrue(any("Option C" in lbl for lbl in btn_labels))

    def test_06_upload_dispatch_and_original_duplication_mode3(self):
        from unittest.mock import patch
        import streamlit as st
        from services.upload_integrity import list_source_examinations, run_advanced_source_integrity
        from ui.pages.evidence_upload import _run_selected_upload_options

        base_frames = _moving_frames(30, w=160, h=120)
        orig_p = Path(self._saved_env["tmp_root"]) / "orig_dispatch.mp4"
        _write_synthetic_video(orig_p, base_frames, fps=24)
        src_orig = self._register_video(orig_p)

        # Simulate ticking Options A, B, C during upload (isolated dict session_state).
        # (2026-12-05: the up_opt_c_mode_* key was never set by any widget and was removed; upload-time Option C is
        # always Mode 1, and the notices now go to session state instead of being lost on st.rerun.)
        mock_ss = {
            f"up_opt_a_{self.case_id}": True,
            f"up_opt_b_{self.case_id}": True,
            f"up_opt_c_{self.case_id}": True,
        }
        with patch.object(st, "session_state", mock_ss):
            _run_selected_upload_options([src_orig], self.case_id)
        self.assertEqual(len(mock_ss[f"up_notices_{self.case_id}"]), 3)

        self.assertEqual(len(list_source_examinations(self.case_id, src_orig["source_id"], "DIGITAL_FORENSICS_EXAMINATION")), 1)
        self.assertEqual(len(list_source_examinations(self.case_id, src_orig["source_id"], "STANDARD_CCTV_EXPORT_INTEGRITY")), 1)
        adv_hist = list_source_examinations(self.case_id, src_orig["source_id"], "ADVANCED_CCTV_SOURCE_INTEGRITY")
        self.assertEqual(len(adv_hist), 1)
        self.assertEqual(adv_hist[0]["mode"], "submitted_only")

        # Mode 3 duplication fixture: duplicate moving frame 10 three extra times
        dup_frames = base_frames[:11] + [base_frames[10].copy()] * 3 + base_frames[11:]
        dup_p = Path(self._saved_env["tmp_root"]) / "dup_vs_orig.mp4"
        _write_synthetic_video(dup_p, dup_frames, fps=24)
        src_dup = self._register_video(dup_p)
        m3_dup = run_advanced_source_integrity(
            src_dup["source_id"], self.case_id, mode="original_recording_comparison", original_source_id=src_orig["source_id"],
        )
        self.assertIn(m3_dup["assessment"], ("POTENTIAL INCONSISTENCY DETECTED", "HIGH FORENSIC CONCERN"))
        self.assertIn("REPEATED_ORIGINAL_FRAMES", {f["kind"] for f in m3_dup["findings"]})
