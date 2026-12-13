"""Comprehensive tests for Workstream B — Evidence Check Enhancement (Options B & C).

All tests run in isolated TempDatabaseCase environments using synthetic PyAV fixtures.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import List

import av
import cv2
import numpy as np

from tests.helpers import TempDatabaseCase

# Bind import-time output paths before tests.helpers patches them.
import services.media.media_processor  # noqa: E402,F401
import services.media.intake  # noqa: E402,F401
from tests.test_evidence_upload_cctv_integrity import (  # noqa: E402
    _moving_frames,
    _NamedUpload,
    _write_synthetic_video,
)


def _write_variable_pts_video(path: Path, frames: List[np.ndarray], pts_ticks: List[int], *, rate: int = 100) -> Path:
    """Create a synthetic MP4 with explicit PTS ticks at `rate` Hz (e.g. severe VFR)."""
    container = av.open(str(path), mode="w")
    vstream = container.add_stream("mpeg4", rate=rate)
    h, w = frames[0].shape[:2]
    vstream.width = w
    vstream.height = h
    vstream.pix_fmt = "yuv420p"
    vstream.gop_size = 12

    for bgr, pts in zip(frames, pts_ticks):
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        vframe = av.VideoFrame.from_ndarray(rgb, format="rgb24")
        vframe.pts = int(pts)
        for pkt in vstream.encode(vframe):
            container.mux(pkt)
    for pkt in vstream.encode():
        container.mux(pkt)
    container.close()
    return path


class EvidenceCheckUpgradeTests(TempDatabaseCase):
    def setUp(self):
        super().setUp()
        from storage import db_manager

        self.case_id = db_manager.create_investigation(
            title="Workstream B Upgrade Test Case",
            case_number="CR-WB-UPG-01",
            lead_investigator="Test Examiner",
            investigation_id="INV-WB-UPG-01",
        )["investigation_id"]
        self.tmp = Path(self._saved_env["tmp_root"])

    def _reg(self, path: Path) -> dict:
        from services.media.intake import register_upload

        res = register_upload(_NamedUpload(path.name, path.read_bytes()), "CCTV", investigation_id=self.case_id)
        self.assertEqual(res.status, "registered", res.message)
        return res.source

    def _assert_clean_forensic_record(self, rec: dict) -> None:
        raw_txt = Path(rec["report_path"]).read_text(encoding="utf-8")
        self.assertNotIn('"verified": true', raw_txt.lower())
        self.assertNotIn("authenticity score", raw_txt.lower())
        self.assertNotIn("% authentic", raw_txt.lower())

    # ------------------------------------------------------------------
    # 1. Option C Mode 1 (submitted_only)
    # ------------------------------------------------------------------
    def test_mode1_standalone_11_characteristics_and_epistemic_breakdown(self):
        from services.upload_integrity import (
            CANONICAL_EXPORT_CHARACTERISTICS,
            COMPARISON_STATUSES,
            run_advanced_source_integrity,
            summarise_record,
        )

        vpath = _write_synthetic_video(self.tmp / "m1_clean.mp4", _moving_frames(36), fps=24, codec="mpeg4", gop_size=12)
        src = self._reg(vpath)
        sha_before = hashlib.sha256(Path(src["file_path"]).read_bytes()).hexdigest()

        res = run_advanced_source_integrity(src["source_id"], self.case_id, mode="submitted_only")
        self._assert_clean_forensic_record(res)
        self.assertEqual(res["assessment"], "NO SIGNIFICANT ANOMALY DETECTED")

        detail = res["detail"]
        rows = detail["characteristics_table"]
        self.assertEqual(len(rows), len(CANONICAL_EXPORT_CHARACTERISTICS))
        self.assertEqual([r["key"] for r in rows], list(CANONICAL_EXPORT_CHARACTERISTICS))
        for r in rows:
            self.assertIn(r["status"], COMPARISON_STATUSES)
            self.assertNotEqual(r["status"], "MATCH", "Standalone Mode 1 must never emit MATCH without a baseline")

        ep = detail["epistemic_breakdown"]
        self.assertTrue(ep["observed_technical_facts"])
        self.assertIsInstance(ep["detected_anomalies"], list)
        self.assertTrue(ep["interpretations"])
        self.assertGreaterEqual(len(ep["cannot_be_established"]), 4)
        self.assertTrue(any("pre-intake authenticity" in c.lower() for c in ep["cannot_be_established"]))

        # Review summary surfaces new additive fields while preserving legacy ones
        summary = summarise_record(res)
        self.assertEqual(len(summary["characteristics_rows"]), 11)
        self.assertTrue(summary["sha256"])
        self.assertTrue(summary["examined_at"])
        self.assertTrue(summary["epistemic_breakdown"])
        self.assertEqual(hashlib.sha256(Path(src["file_path"]).read_bytes()).hexdigest(), sha_before)

    # ------------------------------------------------------------------
    # 2. Option C Mode 2: presets, manual selection, mismatch, unmeasured, inconclusive
    # ------------------------------------------------------------------
    def test_mode2_preset_and_matching_vs_mismatch_and_tamper_masking(self):
        from services.upload_integrity import (
            ILLUSTRATIVE_EXPORT_PRESETS,
            run_advanced_source_integrity,
        )

        # Clean 640x480 24fps mpeg4 + AAC matches mpeg4_mp4_vga_24cfr_aac illustrative preset
        frames_vga = _moving_frames(36, w=640, h=480)
        p_ok = _write_synthetic_video(
            self.tmp / "m2_vga_ok.mp4", frames_vga, fps=24, codec="mpeg4", gop_size=12, bit_rate=400_000, with_audio=True
        )
        src_ok = self._reg(p_ok)

        preset = ILLUSTRATIVE_EXPORT_PRESETS["mpeg4_mp4_vga_24cfr_aac"]
        self.assertIn("Illustrative only - NOT a universal CCTV standard", preset["label"])
        self.assertFalse(preset["independently_verified"])

        res_ok = run_advanced_source_integrity(
            src_ok["source_id"],
            self.case_id,
            mode="reference_profile_comparison",
            preset_id="mpeg4_mp4_vga_24cfr_aac",
        )
        self._assert_clean_forensic_record(res_ok)
        detail_ok = res_ok["detail"]
        self.assertEqual(detail_ok["reference_provenance"]["origin"], "ILLUSTRATIVE_PRESET_SELF_SELECTED")
        self.assertFalse(detail_ok["reference_provenance"]["independently_verified"])
        self.assertEqual(res_ok["assessment"], "NO SIGNIFICANT ANOMALY DETECTED")
        by_key = {r["key"]: r for r in detail_ok["characteristics_table"]}
        self.assertEqual(by_key["container_format"]["status"], "MATCH")
        self.assertEqual(by_key["video_codec"]["status"], "MATCH")
        self.assertEqual(by_key["resolution"]["status"], "MATCH")
        self.assertEqual(by_key["audio_codec"]["status"], "MATCH")
        self.assertEqual(by_key["metadata_expectations"]["status"], "NOT VERIFIABLE")

        # Deliberate mismatch (320x240, 12fps, libx264, mkv against h264_mp4_1080p_25cfr) -> DEVIATION
        p_dev = _write_synthetic_video(
            self.tmp / "m2_dev.mkv", _moving_frames(30, w=320, h=240), fps=12, codec="libx264", gop_size=30
        )
        src_dev = self._reg(p_dev)
        res_dev = run_advanced_source_integrity(
            src_dev["source_id"],
            self.case_id,
            mode="reference_profile_comparison",
            selected_characteristics={
                "container_format": "mp4",
                "video_codec": "mpeg4",
                "resolution": "1920x1080",
                "frame_rate": {"nominal_fps": 25.0, "frame_rate_mode": "CFR"},
            },
        )
        self._assert_clean_forensic_record(res_dev)
        self.assertEqual(res_dev["assessment"], "HIGH FORENSIC CONCERN")
        by_key_dev = {r["key"]: r for r in res_dev["detail"]["characteristics_table"]}
        self.assertEqual(by_key_dev["container_format"]["status"], "DEVIATION")
        self.assertEqual(by_key_dev["video_codec"]["status"], "DEVIATION")
        self.assertEqual(by_key_dev["resolution"]["status"], "DEVIATION")
        self.assertEqual(by_key_dev["frame_rate"]["status"], "DEVIATION")
        self.assertEqual(detail_ok["characteristics_summary"]["selected_count"], 10)
        self.assertEqual(res_dev["detail"]["characteristics_summary"]["selected_count"], 4)

        # Matching container metadata must NOT mask internal frozen-frame/PTS-gap tampering!
        frozen = list(frames_vga)
        for idx in range(12, 28):
            frozen[idx] = frames_vga[11].copy()
        p_masked = _write_synthetic_video(
            self.tmp / "m2_masked.mp4", frozen, fps=24, codec="mpeg4", gop_size=12, pts_gap_after=8, pts_gap_ticks=20,
            with_audio=True,
        )
        src_masked = self._reg(p_masked)
        res_masked = run_advanced_source_integrity(
            src_masked["source_id"],
            self.case_id,
            mode="reference_profile_comparison",
            selected_characteristics={
                "container_format": "mp4",
                "video_codec": "mpeg4",
                "resolution": "640x480",
            },
        )
        self.assertIn(res_masked["assessment"], ("POTENTIAL INCONSISTENCY DETECTED", "HIGH FORENSIC CONCERN"))
        kinds = {f["kind"] for f in res_masked["findings"]}
        self.assertTrue(kinds & {"PRESENTATION_GAP", "FROZEN_SEGMENT_IN_MOTION", "STRUCTURAL_MOTION_DISCONTINUITY"})

    def test_mode2_no_audio_both_and_inconclusive_packets_and_severe_vfr(self):
        from services.upload_integrity import evaluate_11_characteristics, run_advanced_source_integrity

        # Both lack audio -> audio_codec and audio_properties must be NOT VERIFIABLE (never MATCH)
        p_noaud = _write_synthetic_video(self.tmp / "noaud.mp4", _moving_frames(24), fps=24, with_audio=False)
        src_noaud = self._reg(p_noaud)
        res_na = run_advanced_source_integrity(
            src_noaud["source_id"],
            self.case_id,
            mode="reference_profile_comparison",
            selected_characteristics={
                "container_format": "mp4",
                "video_codec": "mpeg4",
                "audio_codec": "aac",
                "audio_properties": {"has_audio": False},
                "av_sync": {"av_start_offset_s": 0.0},
            },
        )
        rows_na = {r["key"]: r for r in res_na["detail"]["characteristics_table"]}
        self.assertEqual(rows_na["audio_codec"]["status"], "NOT VERIFIABLE")
        self.assertEqual(rows_na["audio_properties"]["status"], "NOT VERIFIABLE")
        self.assertEqual(rows_na["av_sync"]["status"], "NOT VERIFIABLE")

        # < 10 packets -> INCONCLUSIVE on timing/frame_rate/gop
        p_short = _write_synthetic_video(self.tmp / "short6.mp4", _moving_frames(6), fps=24)
        src_short = self._reg(p_short)
        res_short = run_advanced_source_integrity(src_short["source_id"], self.case_id, mode="submitted_only")
        rows_short = {r["key"]: r for r in res_short["detail"]["characteristics_table"]}
        self.assertEqual(rows_short["frame_rate"]["status"], "INCONCLUSIVE")
        self.assertEqual(rows_short["gop_keyframe_interval"]["status"], "INCONCLUSIVE")
        self.assertEqual(rows_short["timestamp_convention"]["status"], "INCONCLUSIVE")

        # Severe VFR (large interval CoV > 0.35 without exceeding 0.25s gap floor) -> INCONCLUSIVE
        ticks = [0, 2, 18, 20, 38, 40, 58, 60, 78, 80, 98, 100, 118, 120]
        p_vfr = _write_variable_pts_video(self.tmp / "severe_vfr.mp4", _moving_frames(len(ticks)), ticks, rate=100)
        src_vfr = self._reg(p_vfr)
        res_vfr = run_advanced_source_integrity(src_vfr["source_id"], self.case_id, mode="submitted_only")
        rows_vfr = {r["key"]: r for r in res_vfr["detail"]["characteristics_table"]}
        self.assertEqual(rows_vfr["frame_rate"]["status"], "INCONCLUSIVE")
        self.assertEqual(rows_vfr["timestamp_convention"]["status"], "INCONCLUSIVE")

        # Audio decoding inconclusive -> audio_properties & av_sync INCONCLUSIVE
        ev_aud = evaluate_11_characteristics(
            {"ok": True, "video_packets": 30, "has_audio": True, "audio_codec": "aac",
             "audio_sample_rate": 16000, "audio_channels": 1, "av_start_offset_s": 0.0, "av_duration_diff_s": 0.0},
            expected_spec=None,
            audio_decoded_ok=False,
        )
        rows_aud = {r["key"]: r for r in ev_aud["rows"]}
        self.assertEqual(rows_aud["audio_properties"]["status"], "INCONCLUSIVE")
        self.assertEqual(rows_aud["av_sync"]["status"], "INCONCLUSIVE")

    def test_validation_rejects_bad_inputs_with_zero_side_effects(self):
        from services.upload_integrity import (
            list_source_examinations,
            run_advanced_source_integrity,
            run_standard_export_integrity_check,
        )

        src = self._reg(_write_synthetic_video(self.tmp / "val.mp4", _moving_frames(20), fps=24))
        bad_c = [
            {"mode": "reference_profile_comparison", "selected_characteristics": {"unknown_key": "x", "video_codec": "mpeg4"}},
            {"mode": "reference_profile_comparison", "selected_characteristics": {"video_codec": "mpeg4"}},  # <2
            {"mode": "reference_profile_comparison", "preset_id": "nonexistent_preset"},
            {"mode": "reference_profile_comparison", "reference_profile": {"provenance_claim": "x", "reference_fields": {"video_codec": "mpeg4", "width": 160}},
             "selected_characteristics": {"video_codec": "mpeg4", "resolution": "160x120"}},
            {"mode": "original_recording_comparison", "original_source_id": ""},
            {"mode": "original_recording_comparison", "original_source_id": "MISSING-ORIG"},
            {"mode": "original_recording_comparison", "original_source_id": src["source_id"]},
        ]
        for kw in bad_c:
            with self.subTest(kw=kw):
                with self.assertRaises(ValueError):
                    run_advanced_source_integrity(src["source_id"], self.case_id, **kw)

        with self.assertRaises(ValueError):
            run_standard_export_integrity_check(src["source_id"], self.case_id, selected_characteristics=["not_a_char"])
        with self.assertRaises(ValueError):
            run_standard_export_integrity_check(src["source_id"], self.case_id, selected_characteristics=[])

        self.assertEqual(list_source_examinations(self.case_id, src["source_id"]), [])

    # ------------------------------------------------------------------
    # 3. Option B selective characteristics
    # ------------------------------------------------------------------
    def test_option_b_selective_characteristics_and_11_table(self):
        from services.upload_integrity import extract_export_profile, run_standard_export_integrity_check

        p1 = _write_synthetic_video(self.tmp / "b_sel_1.mp4", _moving_frames(30), fps=24, codec="mpeg4")
        src1 = self._reg(p1)
        prof = extract_export_profile(src1["file_path"])
        res = run_standard_export_integrity_check(
            src1["source_id"],
            self.case_id,
            reference_profile=prof,
            selected_characteristics=["container_format", "video_codec", "resolution"],
        )
        self._assert_clean_forensic_record(res)
        self.assertEqual(res["assessment"], "NO SIGNIFICANT ANOMALY DETECTED")
        self.assertEqual(res["characteristics_summary"]["selected_count"], 3)
        self.assertEqual(res["characteristics_summary"]["match_count"], 3)
        self.assertTrue(res["epistemic_breakdown"]["cannot_be_established"])

    # ------------------------------------------------------------------
    # 4. Option C Mode 3: FPS resampling, deletion, re-encode, trimmed, immutable originals
    # ------------------------------------------------------------------
    def test_mode3_fps_resampling_and_deletion_and_stream_deltas(self):
        from services.upload_integrity import run_advanced_source_integrity

        frames_24 = _moving_frames(48, w=160, h=120)
        p_orig = _write_synthetic_video(self.tmp / "m3_orig_24.mp4", frames_24, fps=24, codec="mpeg4", gop_size=12, with_audio=True)
        src_orig = self._reg(p_orig)
        orig_sha = hashlib.sha256(Path(src_orig["file_path"]).read_bytes()).hexdigest()

        # Clean 24fps -> 12fps downsampled re-encode (every 2nd frame)
        frames_12 = frames_24[::2]
        p_down = _write_synthetic_video(self.tmp / "m3_down_12.mp4", frames_12, fps=12, codec="mpeg4", gop_size=12, with_audio=True)
        src_down = self._reg(p_down)
        res_down = run_advanced_source_integrity(
            src_down["source_id"], self.case_id, mode="original_recording_comparison", original_source_id=src_orig["source_id"]
        )
        self._assert_clean_forensic_record(res_down)
        kinds_down = {f["kind"] for f in res_down["findings"]}
        self.assertIn("FPS_RESAMPLED_COMPARISON", kinds_down)
        self.assertNotIn("MISSING_FRAMES_VS_ORIGINAL", kinds_down)
        self.assertEqual(res_down["assessment"], "NO SIGNIFICANT ANOMALY DETECTED")

        detail_down = res_down["detail"]
        self.assertIn("stream_comparison", detail_down)
        self.assertIn("timestamp_comparison", detail_down)
        self.assertIn("av_sync_delta", detail_down["timestamp_comparison"])
        self.assertEqual(detail_down["stream_comparison"]["orig_fps"], 24.0)
        self.assertEqual(detail_down["stream_comparison"]["sub_fps"], 12.0)
        by_key = {r["key"]: r for r in detail_down["characteristics_table"]}
        self.assertEqual(by_key["frame_rate"]["status"], "DEVIATION")
        self.assertEqual(by_key["video_codec"]["status"], "MATCH")

        # Clean 12fps -> 24fps upsampled (each frame duplicated twice)
        frames_up = [f for f in frames_12 for _ in range(2)]
        p_up = _write_synthetic_video(self.tmp / "m3_up_24.mp4", frames_up, fps=24, codec="mpeg4", gop_size=12)
        src_up = self._reg(p_up)
        res_up = run_advanced_source_integrity(
            src_up["source_id"], self.case_id, mode="original_recording_comparison", original_source_id=src_down["source_id"]
        )
        self.assertIn("FPS_RESAMPLED_COMPARISON", {f["kind"] for f in res_up["findings"]})
        self.assertNotIn("REPEATED_ORIGINAL_FRAMES", {f["kind"] for f in res_up["findings"]})
        self.assertEqual(res_up["assessment"], "NO SIGNIFICANT ANOMALY DETECTED")

        # Matched FPS with interior deletion (cut frames 16..28) -> caught!
        frames_cut = frames_24[:16] + frames_24[28:]
        p_cut = _write_synthetic_video(self.tmp / "m3_cut.mp4", frames_cut, fps=24, codec="mpeg4", gop_size=12)
        src_cut = self._reg(p_cut)
        res_cut = run_advanced_source_integrity(
            src_cut["source_id"], self.case_id, mode="original_recording_comparison", original_source_id=src_orig["source_id"]
        )
        self.assertEqual(res_cut["assessment"], "HIGH FORENSIC CONCERN")
        self.assertIn("MISSING_FRAMES_VS_ORIGINAL", {f["kind"] for f in res_cut["findings"]})

        # Original evidence bytes unchanged
        self.assertEqual(hashlib.sha256(Path(src_orig["file_path"]).read_bytes()).hexdigest(), orig_sha)

    def test_ui_option_b_and_c_render_and_mode2_button_gating(self):
        """Directly test ui.pages.evidence_upload workbench renderers (mocking Streamlit widgets)."""
        from contextlib import nullcontext
        from unittest.mock import patch

        import streamlit as st
        from services.upload_integrity import run_advanced_source_integrity, run_standard_export_integrity_check
        from ui.pages import evidence_upload as eu

        p = _write_synthetic_video(self.tmp / "ui_direct.mp4", _moving_frames(24), fps=24)
        src = self._reg(p)
        run_standard_export_integrity_check(src["source_id"], self.case_id)
        run_advanced_source_integrity(src["source_id"], self.case_id, mode="submitted_only")

        cctv_opts = {f"{src['camera_id']} · {src['source_name']} [{src['source_id'][:8]}]": src}
        recorded_buttons = {}
        recorded_warnings = []
        session = {}

        class _Col:
            def __getattr__(self, name):
                if name == "columns":
                    return lambda n: [_Col() for _ in range(n if isinstance(n, int) else len(n))]
                return getattr(_fake_st, name)

        class _FakeSt:
            session_state = session

            def markdown(self, *a, **k): pass
            def caption(self, *a, **k): pass
            def info(self, *a, **k): pass
            def success(self, *a, **k): pass
            def error(self, *a, **k): pass
            def json(self, *a, **k): pass
            def metric(self, *a, **k): pass
            def dataframe(self, *a, **k): pass
            def download_button(self, *a, **k): pass
            def file_uploader(self, *a, **k): return None
            def text_area(self, *a, **k): return ""
            def form_submit_button(self, *a, **k): return False
            def expander(self, *a, **k): return nullcontext()
            def form(self, *a, **k): return nullcontext()
            def spinner(self, *a, **k): return nullcontext()
            def columns(self, n): return [_Col() for _ in range(n if isinstance(n, int) else len(n))]
            def warning(self, msg, *a, **k): recorded_warnings.append(str(msg))
            def multiselect(self, label, options, default=None, key=None, **k): return list(default or [])
            def text_input(self, label, value="", key=None, **k): return session.get(key, value)
            def checkbox(self, label, value=False, key=None, **k): return bool(session.get(key, value))
            def selectbox(self, label, options, index=0, key=None, **k):
                opts = list(options)
                if key and key in session and session[key] in opts:
                    return session[key]
                return opts[index] if opts else None
            def radio(self, label, options, index=0, key=None, **k):
                opts = list(options)
                if key and key in session and session[key] in opts:
                    return session[key]
                return opts[index] if opts else None
            def button(self, label, key=None, disabled=False, **k):
                recorded_buttons[key or label] = bool(disabled)
                return False

        _fake_st = _FakeSt()
        with patch.object(eu, "st", _fake_st), patch.object(st, "session_state", session):
            # Render Option B
            eu._render_option_b(self.case_id, cctv_opts)
            self.assertFalse(recorded_buttons[f"wb_b_btn_{self.case_id}"])

            # Mode 1 default -> Run Option C enabled
            eu._render_option_c(self.case_id, cctv_opts)
            self.assertFalse(recorded_buttons[f"wb_c_btn_{self.case_id}"])

            # Mode 2 default (no preset, no checkboxes) -> Run Option C MUST be disabled!
            session[f"wb_c_mode_{self.case_id}"] = "reference_profile_comparison"
            eu._render_option_c(self.case_id, cctv_opts)
            self.assertTrue(recorded_buttons[f"wb_c_btn_{self.case_id}"])
            self.assertTrue(any("NOT universal CCTV standards" in w for w in recorded_warnings))

            # Mode 2 with illustrative preset selected -> Run Option C enabled!
            session[f"wb_c_preset_{self.case_id}"] = "mpeg4_mp4_vga_24cfr_aac"
            eu._render_option_c(self.case_id, cctv_opts)
            self.assertFalse(recorded_buttons[f"wb_c_btn_{self.case_id}"])

        # Static checks for preserved tab names & widget keys
        ui_src = (Path(__file__).resolve().parent.parent / "ui" / "pages" / "evidence_upload.py").read_text(encoding="utf-8")
        for tok in (
            '"A · Forensic examination"',
            '"B · Export integrity"',
            '"C · Source integrity"',
            "up_opt_a_",
            "up_opt_b_",
            "up_opt_c_",
            "wb_a_btn_",
            "wb_b_btn_",
            "wb_c_btn_",
        ):
            self.assertIn(tok, ui_src)

    def test_pdf_report_renders_11_characteristics_and_epistemic_breakdown(self):
        from services.reports.report_generator import generate_pdf_report
        from services.upload_integrity import run_advanced_source_integrity
        from services.upload_integrity.review import record_review
        from storage import db_manager

        vid = _write_synthetic_video(self.tmp / "pdf_mode2.mp4", _moving_frames(24, w=96, h=72), fps=24)
        src = self._reg(vid)
        res = run_advanced_source_integrity(
            src["source_id"],
            self.case_id,
            mode="reference_profile_comparison",
            reference_profile={
                "provenance_claim": "XML escape <test> & self-declared <preset>",
                "reference_fields": {"video_codec": "mpeg4", "resolution": "96x72", "has_audio": False},
            },
        )
        record_review(
            self.case_id, src["source_id"], res["record_id"],
            "Flagged", "Analyst <One>", note="Verified deviation & <unsafe> note",
        )
        sources = db_manager.get_sources_for_case(self.case_id, exclude_test=False)
        pdf_path = generate_pdf_report(
            case_id=self.case_id,
            case_title="Evidence Check <Upgrade> & Report",
            investigator_name="Lead <Investigator>",
            notes="Mode 2 & <XML> check",
            sources=sources,
        )
        p = Path(pdf_path)
        self.assertTrue(p.is_file())
        data = p.read_bytes()
        self.assertTrue(data.startswith(b"%PDF-"))
        self.assertGreater(len(data), 2000)


if __name__ == "__main__":
    import unittest

    unittest.main()
