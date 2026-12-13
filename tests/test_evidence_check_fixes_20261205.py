"""Regression tests for the 2026-12-05 Evidence Check (Evidence upload, Options A/B/C) fixes.

All media here is SYNTHETIC: short videos generated with PyAV into a temporary directory. Every test runs in an
isolated temporary database/upload/output environment (tests.helpers.TempDatabaseCase).
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from unittest.mock import patch

import cv2
import numpy as np

from tests.helpers import TempDatabaseCase

# Bind import-time output paths before tests.helpers patches them (see test_evidence_upload_cctv_integrity).
import services.media.media_processor  # noqa: E402,F401
import services.media.intake  # noqa: E402,F401
from tests.test_evidence_upload_cctv_integrity import (  # noqa: E402
    _moving_frames,
    _NamedUpload,
    _write_synthetic_video,
)

PAGE = str(Path(__file__).resolve().parent.parent / "ui" / "pages" / "evidence_upload.py")


def _static_frames(n: int = 48, w: int = 160, h: int = 120):
    """Synthetic static CCTV-like scene with a brief passing object (frames 30-33)."""
    rng = np.random.default_rng(1)
    bg = cv2.GaussianBlur(rng.integers(30, 200, size=(h, w, 3), dtype=np.uint8), (5, 5), 1.5)
    frames = [bg.copy() for _ in range(n)]
    for i in range(30, 34):
        cv2.rectangle(frames[i], (10 + 3 * i, 40), (40 + 3 * i, 90), (20, 200, 240), -1)
    return frames


class _Base(TempDatabaseCase):
    def setUp(self):
        super().setUp()
        from storage import db_manager

        self.case_id = db_manager.create_investigation(
            title="Synthetic Evidence Check fixes", case_number="CR-TEST-EC-01",
            lead_investigator="Test Examiner", investigation_id="INV-TEST-EC-01",
        )["investigation_id"]
        self.tmp = Path(self._saved_env["tmp_root"])

    def video(self, name: str, frames, **kw) -> dict:
        from services.media.intake import register_upload

        p = _write_synthetic_video(self.tmp / name, frames, **kw)
        res = register_upload(_NamedUpload(p.name, p.read_bytes()), "CCTV", investigation_id=self.case_id)
        self.assertEqual(res.status, "registered", res.message)
        return res.source

    def exams_for(self, sha: str):
        from storage import db_manager

        with db_manager.get_db_connection() as conn:
            return [dict(r) for r in conn.execute(
                "SELECT exam_id, status, context_ref FROM forensic_examinations WHERE sha256_at_intake = ?", (sha,))]


class OptionAFixes(_Base):
    def test_no_second_examination_beside_the_queued_one(self):  # defect 1
        from services.forensics import examination as FX
        from services.upload_integrity import run_digital_forensics_workflow

        src = self.video("a_queue.mp4", _moving_frames(30))
        res = run_digital_forensics_workflow(src["source_id"], self.case_id, reexamine=False)
        exams = self.exams_for(src["sha256_hash"])
        self.assertEqual(len(exams), 1, f"exactly one examination of these bytes: {exams}")
        self.assertEqual(exams[0]["context_ref"], src["source_id"])
        p2 = next(s for s in res["stages"] if s["protocol_id"] == "P2_INTEGRITY_WORKSTATION")
        self.assertEqual(p2["metrics"]["exam_id"], exams[0]["exam_id"])
        self.assertEqual(res["linked_exam_id"], exams[0]["exam_id"])

        # A fresh request while one is active links it; after completion it queues exactly one more.
        FX.drain(timeout=600)
        again = run_digital_forensics_workflow(src["source_id"], self.case_id, reexamine=True)
        exams2 = self.exams_for(src["sha256_hash"])
        self.assertEqual(len(exams2), 2)
        self.assertTrue(all(e["context_ref"] == src["source_id"] for e in exams2))
        self.assertIn(again["forensic_assessment"], ("PENDING", "NO_ANOMALY", "POTENTIAL_TAMPERING",
                                                     "HIGH_CONCERN", "INCONCLUSIVE"))

    def test_protocol_status_and_forensic_assessment_are_separate(self):  # defect 2
        from services.forensics import examination as FX
        from services.upload_integrity import run_digital_forensics_workflow

        fr = _moving_frames(48)
        for i in range(18, 34):
            fr[i] = fr[17].copy()
        src = self.video("a_suspicious.mp4", fr, pts_gap_after=10, pts_gap_ticks=20)
        FX.drain(timeout=600)
        res = run_digital_forensics_workflow(src["source_id"], self.case_id, reexamine=False)
        self.assertEqual(res["protocol_status"], "COMPLETED")
        self.assertEqual(res["overall_status"], res["protocol_status"])
        self.assertIn(res["forensic_assessment"], ("POTENTIAL_TAMPERING", "HIGH_CONCERN"))
        self.assertTrue(any("not proof" in w for w in res["warnings"]))

    def test_missing_intake_hash_is_inconclusive(self):  # defect 4
        from services.media.intake import register_upload
        from services.upload_integrity import run_digital_forensics_workflow
        from storage import db_manager

        img = np.full((120, 160, 3), 90, dtype=np.uint8)
        p = self.tmp / "nohash.png"
        cv2.imwrite(str(p), img)
        src = register_upload(_NamedUpload(p.name, p.read_bytes()), "Photo", investigation_id=self.case_id).source
        with db_manager.get_db_connection() as conn:   # temporary test database only
            conn.execute("UPDATE evidence_sources SET sha256_hash = '' WHERE source_id = ?", (src["source_id"],))
        res = run_digital_forensics_workflow(src["source_id"], self.case_id)
        p1 = res["stages"][0]
        self.assertEqual(p1["status"], "INCONCLUSIVE")
        self.assertEqual(res["protocol_status"], "INCONCLUSIVE")

    def test_no_derivative_frame_written_for_cctv(self):  # defect 3 (temp frame)
        from core import config as cfg
        from services.upload_integrity import run_digital_forensics_workflow

        src = self.video("a_frames.mp4", _moving_frames(24))
        res = run_digital_forensics_workflow(src["source_id"], self.case_id)
        p5 = next(s for s in res["stages"] if s["protocol_id"] == "P5_DOCUMENT_WORKSTATION")
        self.assertEqual(p5["status"], "NOT_APPLICABLE")
        self.assertFalse((Path(cfg.OUTPUT_DIR) / "upload_examinations" / "_tmp_doc_frames").exists())


class OptionBFixes(_Base):
    def test_profile_validation_rejects_bad_input_without_a_record(self):  # defect 10
        from services.upload_integrity import list_source_examinations, run_standard_export_integrity_check

        src = self.video("b_val.mp4", _moving_frames(24))
        bad = [
            {"reference_profile": {"regular_gop_frames": "twelve"}},
            {"reference_profile": {"codec": "h264"}},                      # unknown key
            {"reference_profile": {"resolution": "big"}},
            {"reference_profile_bytes": b"{not json"},
            {"reference_profile": {"video_codec": "mpeg4"}, "reference_source_id": src["source_id"]},
        ]
        for kw in bad:
            with self.subTest(kw=str(kw)[:60]):
                with self.assertRaises(ValueError):
                    run_standard_export_integrity_check(src["source_id"], self.case_id, **kw)
        self.assertEqual(list_source_examinations(self.case_id, src["source_id"]), [])

    def test_profile_is_self_declared_hashed_and_kept(self):  # defect 10 / 7 (B)
        from services.upload_integrity import extract_export_profile, run_standard_export_integrity_check

        src = self.video("b_prof.mp4", _moving_frames(24))
        prof = extract_export_profile(src["file_path"])
        raw = json.dumps({"profile_id": "P1", "provenance_claim": "investigator note",
                          "video_codec": prof["video_codec"], "resolution": prof["resolution"]}).encode()
        res = run_standard_export_integrity_check(src["source_id"], self.case_id, reference_profile_bytes=raw,
                                                  reference_profile_name="p.json")
        base = res["baseline"]
        self.assertEqual(base["origin"], "SELF_DECLARED")
        self.assertFalse(base["independently_verified"])
        self.assertEqual(base["sha256"], hashlib.sha256(raw).hexdigest())
        self.assertEqual(Path(base["retained_copy"]).read_bytes(), raw)
        self.assertEqual(res["comparison_thresholds"]["gop_tolerance_frames"], 2)

    def test_nothing_comparable_is_inconclusive(self):  # defect 12
        from services.upload_integrity import run_standard_export_integrity_check

        src = self.video("b_inc.mp4", _moving_frames(24))
        self_only = run_standard_export_integrity_check(src["source_id"], self.case_id)
        self.assertEqual(self_only["comparison_mode"], "no_external_baseline")
        if not self_only["anomaly_indicators"]:
            self.assertEqual(self_only["assessment"], "INCONCLUSIVE")
        desc = run_standard_export_integrity_check(src["source_id"], self.case_id,
                                                   reference_profile={"profile_id": "only-a-name"})
        self.assertEqual(desc["assessment"], "INCONCLUSIVE")

    def test_reference_source_must_pass_gatekeeper(self):  # defect 14
        from services.upload_integrity import run_standard_export_integrity_check

        a = self.video("b_a.mp4", _moving_frames(24))
        b = self.video("b_b.mp4", _moving_frames(30))
        Path(b["file_path"]).unlink()                    # temp copy only
        with self.assertRaisesRegex(ValueError, "Gatekeeper refused the baseline"):
            run_standard_export_integrity_check(a["source_id"], self.case_id, reference_source_id=b["source_id"])

    def test_low_severity_field_stays_low(self):  # defect 13
        from services.upload_integrity import extract_export_profile, run_standard_export_integrity_check

        src = self.video("b_low.mp4", _moving_frames(24))
        prof = extract_export_profile(src["file_path"])
        res = run_standard_export_integrity_check(
            src["source_id"], self.case_id,
            reference_profile={"video_codec": prof["video_codec"], "reported_creation_time": "1999-01-01T00:00:00"},
        )
        dev = [d for d in res["deviations"] if d["characteristic"] == "Container creation_time metadata"]
        self.assertEqual([d["severity"] for d in dev], ["low"])
        if not res["anomaly_indicators"]:
            self.assertEqual(res["assessment"], "NO SIGNIFICANT ANOMALY DETECTED")


class OptionCFixes(_Base):
    def _m3(self, sub, orig):
        from services.upload_integrity import run_advanced_source_integrity

        return run_advanced_source_integrity(sub["source_id"], self.case_id, mode="original_recording_comparison",
                                             original_source_id=orig["source_id"])

    def test_mode3_static_reencode_is_not_flagged(self):  # defect 6 (static)
        frames = _static_frames()
        orig = self.video("c_static_orig.mp4", frames, bit_rate=400_000)
        sub = self.video("c_static_reenc.mp4", frames, bit_rate=900_000, gop_size=24)
        res = self._m3(sub, orig)
        kinds = {f["kind"] for f in res["findings"]}
        self.assertNotEqual(res["assessment"], "HIGH FORENSIC CONCERN", res["findings"])
        self.assertFalse(kinds & {"MISSING_FRAMES_VS_ORIGINAL", "REORDERED_FRAME_SEQUENCE"}, res["findings"])

    def test_mode3_trimmed_export_is_coverage_not_deletion(self):  # defect 6 (trim)
        mv = _moving_frames(60)
        orig = self.video("c_full.mp4", mv)
        sub = self.video("c_trim.mp4", mv[20:44])
        res = self._m3(sub, orig)
        kinds = {f["kind"] for f in res["findings"]}
        self.assertIn("PARTIAL_COVERAGE_OF_ORIGINAL", kinds)
        self.assertNotIn("MISSING_FRAMES_VS_ORIGINAL", kinds)
        self.assertEqual(res["assessment"], "NO SIGNIFICANT ANOMALY DETECTED")

    def test_mode3_unrelated_recording_is_inconclusive(self):  # defect 6 (unrelated)
        orig = self.video("c_unrel_orig.mp4", _static_frames())
        sub = self.video("c_unrel_sub.mp4", _moving_frames(60))
        res = self._m3(sub, orig)
        self.assertEqual(res["assessment"], "INCONCLUSIVE")
        self.assertEqual([f["kind"] for f in res["findings"]], ["NOT_SAME_FOOTAGE"])
        self.assertIn("do not appear to depict the same footage", res["findings"][0]["message"])

    def test_mode2_profile_is_self_declared_never_verified(self):  # defect 7
        from services.upload_integrity import run_advanced_source_integrity

        src = self.video("c_m2.mp4", _moving_frames(24))
        raw = json.dumps({"provenance": "x", "verified_fields": {"video_codec": "mpeg4", "width": 160}}).encode()
        res = run_advanced_source_integrity(src["source_id"], self.case_id, mode="reference_profile_comparison",
                                            reference_profile_bytes=raw, reference_profile_name="ref.json")
        prov = res["detail"]["reference_provenance"]
        self.assertEqual(prov["origin"], "SELF_DECLARED")
        self.assertFalse(prov["independently_verified"])
        self.assertNotIn("verified", prov)
        self.assertEqual(prov["sha256"], hashlib.sha256(raw).hexdigest())
        self.assertEqual(Path(prov["retained_copy"]).read_bytes(), raw)
        self.assertNotIn('"verified": true', Path(res["report_path"]).read_text(encoding="utf-8"))

    def test_mode2_unmeasured_fields_are_not_mismatches(self):  # review finding 2026-12-05
        from services.upload_integrity import run_advanced_source_integrity

        src = self.video("c_m2_noaudio.mp4", _moving_frames(24))       # synthetic, no audio track
        only_unmeasured = {"provenance_claim": "investigator note",
                           "reference_fields": {"audio_codec": "aac", "audio_sample_rate": 16000}}
        res = run_advanced_source_integrity(src["source_id"], self.case_id, mode="reference_profile_comparison",
                                            reference_profile=only_unmeasured)
        cov = res["detail"]["coverage"]
        self.assertEqual((cov["reference_mismatched"], cov["reference_not_measured"]), (0, 2))
        self.assertEqual(res["assessment"], "INCONCLUSIVE")
        kinds = {f["kind"] for f in res["findings"]}
        self.assertFalse(any(k.startswith("REFERENCE_DEVIATION_") for k in kinds))
        self.assertIn("REFERENCE_FIELDS_NOT_MEASURED", kinds)

        mixed = {"provenance_claim": "investigator note",
                 "reference_fields": {"video_codec": "mpeg4", "audio_codec": "aac", "audio_sample_rate": 16000}}
        res2 = run_advanced_source_integrity(src["source_id"], self.case_id, mode="reference_profile_comparison",
                                             reference_profile=mixed)
        self.assertEqual(res2["detail"]["coverage"]["reference_matched"], 1)
        self.assertEqual(res2["detail"]["coverage"]["reference_mismatched"], 0)
        self.assertNotEqual(res2["assessment"], "HIGH FORENSIC CONCERN")
        self.assertFalse(any(f["kind"].startswith("REFERENCE_DEVIATION_") for f in res2["findings"]))

    def test_mode3_original_must_be_a_gatekeeper_cleared_case_source(self):  # defect 8
        from services.upload_integrity import run_advanced_source_integrity

        a = self.video("c_o_a.mp4", _moving_frames(24))
        b = self.video("c_o_b.mp4", _moving_frames(30))
        with self.assertRaises(ValueError):
            run_advanced_source_integrity(a["source_id"], self.case_id, mode="original_recording_comparison",
                                          original_source_id=a["source_id"])
        with self.assertRaises(TypeError):
            run_advanced_source_integrity(a["source_id"], self.case_id, mode="original_recording_comparison",
                                          original_file_path=b["file_path"])
        none = run_advanced_source_integrity(a["source_id"], self.case_id, mode="original_recording_comparison")
        self.assertEqual(none["findings"][0]["kind"], "ORIGINAL_RECORDING_NOT_SELECTED")
        Path(b["file_path"]).unlink()                    # temp copy only
        with self.assertRaisesRegex(ValueError, "Gatekeeper refused the original"):
            run_advanced_source_integrity(a["source_id"], self.case_id, mode="original_recording_comparison",
                                          original_source_id=b["source_id"])


class CustodyFixes(_Base):
    def test_custody_failure_is_recorded_not_swallowed(self):  # defect 15
        from services.gatekeeper import gatekeeper
        from services.upload_integrity import run_standard_export_integrity_check, verify_record_content
        from services.upload_integrity.store import list_source_examinations

        src = self.video("k.mp4", _moving_frames(24))
        ok = run_standard_export_integrity_check(src["source_id"], self.case_id)
        events = gatekeeper.get_chain_of_custody(source_id=src["source_id"], case_id=self.case_id)
        self.assertTrue(any(ok["custody"]["content_sha256"] in str(e.get("details")) for e in events))

        with patch.object(gatekeeper, "record_custody_event", side_effect=RuntimeError("custody db locked")):
            bad = run_standard_export_integrity_check(src["source_id"], self.case_id)
        self.assertEqual(bad["custody"]["status"], "FAILED")
        self.assertIn("custody db locked", bad["custody"]["error"])
        stored = json.loads(Path(bad["report_path"]).read_text(encoding="utf-8"))
        self.assertEqual(stored["custody"]["status"], "FAILED")
        self.assertTrue(verify_record_content(stored))
        idx = (Path(bad["report_path"]).parent / "history_index.jsonl").read_text(encoding="utf-8").splitlines()
        self.assertEqual(json.loads(idx[-1])["custody_status"], "FAILED")
        self.assertEqual(len(list_source_examinations(self.case_id, src["source_id"])), 2)


class PageFixes(_Base):
    def _page(self):
        from streamlit.testing.v1 import AppTest

        at = AppTest.from_file(PAGE, default_timeout=180)
        at.session_state["active_investigation_id"] = self.case_id
        at.run()
        self.assertFalse(at.exception)
        return at

    def test_mode_inputs_are_enforced(self):
        self.video("p_one.mp4", _moving_frames(24))
        at = self._page()
        c_btn = lambda: at.button(key=f"wb_c_btn_{self.case_id}")  # noqa: E731
        self.assertFalse(c_btn().disabled, "Mode 1 needs only the recording")
        at.radio(key=f"wb_c_mode_{self.case_id}").set_value("reference_profile_comparison").run()
        self.assertTrue(c_btn().disabled, "Mode 2 needs a reference profile")
        at.radio(key=f"wb_c_mode_{self.case_id}").set_value("original_recording_comparison").run()
        self.assertTrue(c_btn().disabled, "Mode 3 needs a second registered recording")
        at.radio(key=f"wb_b_baseline_{self.case_id}").set_value("investigator_profile").run()
        self.assertTrue(at.button(key=f"wb_b_btn_{self.case_id}").disabled)
        at.radio(key=f"wb_b_baseline_{self.case_id}").set_value("registered_source").run()
        self.assertTrue(at.button(key=f"wb_b_btn_{self.case_id}").disabled)
        self.assertFalse(at.exception)
        tabs = [t.label for t in at.tabs]
        for short in ("A · Forensic examination", "B · Export integrity", "C · Source integrity"):
            self.assertIn(short, tabs)

    def test_gatekeeper_refusal_is_a_clean_error(self):  # defect 11
        src = self.video("p_ref.mp4", _moving_frames(24))
        at = self._page()
        Path(src["file_path"]).unlink()                  # temp copy only
        at.button(key=f"wb_b_btn_{self.case_id}").click().run()
        self.assertFalse(at.exception, [str(e.value) for e in at.exception])
        self.assertTrue(any("Gatekeeper refused" in e.value for e in at.error))
        at.button(key=f"wb_c_btn_{self.case_id}").click().run()
        self.assertFalse(at.exception)

    def test_options_render_above_the_upload_tabs(self):  # defect 18
        self.video("p_order.mp4", _moving_frames(24))
        at = self._page()
        keys = [c.key for c in at.checkbox]
        self.assertLess(keys.index(f"up_opt_a_{self.case_id}"),
                        next(i for i, k in enumerate(keys) if str(k).startswith("chk_del_vid_")))
