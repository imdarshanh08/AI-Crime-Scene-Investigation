"""Evidence Check (Options A/B/C) review workflow and PDF integration (2026-12-05 mission, item #17).

Records here are SYNTHETIC dictionaries saved through store.save_examination_record in an isolated temporary
database/output environment (tests.helpers.TempDatabaseCase); no real case data or media is used.
"""

from __future__ import annotations

import json
from pathlib import Path
from unittest.mock import patch

from tests.helpers import TempDatabaseCase

# Bind import-time output paths (EVIDENCE_FRAMES_DIR etc.) so tests.helpers can patch them per test;
# without this, register_upload wrote a thumbnail into the real outputs/evidence_frames/.
import services.media.media_processor  # noqa: E402,F401
import services.media.intake  # noqa: E402,F401

PAGE = Path(__file__).resolve().parent.parent / "ui" / "pages" / "evidence_upload.py"
CASE = "CASE-REV-1"
SRC = "srcrev000001"


def _b_record():
    return {
        "record_id": "STDEXP-TEST-0001",
        "evidence_id": SRC,
        "comparison_mode": "registered_source",
        "baseline": {"type": "REGISTERED_CASE_RECORDING"},
        "assessment": "NO SIGNIFICANT ANOMALY DETECTED",
        "assessment_reason": "2 compared properties agree <with> the baseline & no indicators (not proof of authenticity).",
        "matched_characteristics": [{"characteristic": "Video codec", "value": "h264"},
                                    {"characteristic": "GOP structure", "value": "228 frames"}],
        "deviations": [],
        "anomaly_indicators": [],
        "comparison_thresholds": {"gop_tolerance_frames": 2, "bitrate_max_ratio": 2.0},
        "limitations": [],
    }


def _c_record():
    return {
        "record_id": "ADVINT-TEST-0001",
        "mode": "original_recording_comparison",
        "mode_label": "Mode 3 - original recording comparison",
        "assessment": "INCONCLUSIVE",
        "findings": [{"kind": "NOT_SAME_FOOTAGE", "severity": "info", "message": "0 of 780 frames match"}],
        "detail": {"frame_comparison": {"overlap_ratio_submitted": 0.0}},
        "limitations": [],
    }


class EvidenceCheckReviewTests(TempDatabaseCase):
    def setUp(self):
        super().setUp()
        from services.upload_integrity import store

        self.store = store
        self.b_path = store.save_examination_record(CASE, SRC, "STANDARD_CCTV_EXPORT_INTEGRITY", _b_record(),
                                                    custody_action="STANDARD_EXPORT_INTEGRITY_CHECK")
        self.c_path = store.save_examination_record(CASE, SRC, "ADVANCED_CCTV_SOURCE_INTEGRITY", _c_record(),
                                                    custody_action="ADVANCED_CCTV_SOURCE_INTEGRITY")

    # -- isolation ---------------------------------------------------------
    def test_records_are_written_in_the_isolated_output_dir(self):
        from core import config

        self.assertIn("crime_ai_test_", str(self.b_path))
        self.assertTrue(str(self.b_path).startswith(str(config.OUTPUT_DIR)))

    # -- review sidecar ------------------------------------------------------
    def test_review_appends_sidecar_and_leaves_record_unchanged(self):
        from services.upload_integrity import read_review_chain, record_review
        from storage import db_manager

        before = self.b_path.read_bytes()
        sha_before = json.loads(before)["custody"]["content_sha256"]
        res = record_review(CASE, SRC, "STDEXP-TEST-0001", "Approved", "  Examiner   One ", "Looks consistent")
        self.assertEqual(self.b_path.read_bytes(), before)
        rec = json.loads(self.b_path.read_text(encoding="utf-8"))
        self.assertTrue(self.store.verify_record_content(rec))
        self.assertEqual(self.store.record_content_sha256(rec), sha_before)
        self.assertEqual(res["reviewer_name"], "Examiner One")
        self.assertEqual(res["reviewer_identity"], "SELF_DECLARED_NOT_AUTHENTICATED")
        self.assertEqual(res["record_content_sha256"], sha_before)
        self.assertEqual(res["assessment_at_review"], "NO SIGNIFICANT ANOMALY DETECTED")
        self.assertTrue(res["reviewed_at_utc"].endswith("+00:00"))
        self.assertEqual(res["audit_log_status"], "RECORDED")
        chain = read_review_chain(self.b_path, "STDEXP-TEST-0001")
        self.assertEqual((chain["chain_status"], chain["current_status"]), ("INTACT", "Approved"))
        logs = db_manager.get_audit_logs(limit=None)
        hit = logs[logs["action"] == "EVIDENCE_CHECK_REVIEW"]
        self.assertEqual(len(hit), 1)
        self.assertEqual(hit.iloc[0]["entity_id"], SRC)
        self.assertIn("self-declared, not authenticated", hit.iloc[0]["details"])
        self.assertIn(res["entry_sha256"], hit.iloc[0]["details"])

    def test_reviews_chain_and_latest_status_wins(self):
        from services.upload_integrity import REVIEW_STATUS_LABELS, read_review_chain, record_review
        from services.upload_integrity.review import GENESIS_HASH

        r1 = record_review(CASE, SRC, "ADVINT-TEST-0001", "Flagged", "A", "needs frame check")
        r2 = record_review(CASE, SRC, "ADVINT-TEST-0001", "Rejected", "B", "")
        self.assertEqual(r1["prev_entry_sha256"], GENESIS_HASH)
        self.assertEqual(r2["prev_entry_sha256"], r1["entry_sha256"])
        chain = read_review_chain(self.c_path, "ADVINT-TEST-0001")
        self.assertEqual(chain["current_status"], "Rejected")
        self.assertEqual([e["seq"] for e in chain["entries"]], [1, 2])
        self.assertEqual(REVIEW_STATUS_LABELS["Flagged"], "Flagged (needs further examination)")
        # Review never rewrites the assessment
        rec = json.loads(self.c_path.read_text(encoding="utf-8"))
        self.assertEqual(rec["assessment"], "INCONCLUSIVE")

    def test_vocabulary_matches_application_review_statuses(self):
        from core.config import REVIEW_STATUSES
        from services.upload_integrity import REVIEW_STATUS_LABELS

        self.assertEqual(list(REVIEW_STATUS_LABELS), list(REVIEW_STATUSES))

    def test_invalid_input_refused(self):
        from services.upload_integrity import record_review

        with self.assertRaises(ValueError):
            record_review(CASE, SRC, "STDEXP-TEST-0001", "Verified", "A")
        with self.assertRaises(ValueError):
            record_review(CASE, SRC, "STDEXP-TEST-0001", "Approved", "   ")
        with self.assertRaises(ValueError):  # record of this case looked up under another case
            record_review("OTHER-CASE", SRC, "STDEXP-TEST-0001", "Approved", "A")
        with self.assertRaises(ValueError):
            record_review(CASE, SRC, "NO-SUCH-RECORD", "Approved", "A")

    def test_tampered_sidecar_is_integrity_failure_and_blocks_append(self):
        from services.upload_integrity import read_review_chain, record_review
        from services.upload_integrity.review import reviews_path

        record_review(CASE, SRC, "STDEXP-TEST-0001", "Flagged", "A", "first")
        record_review(CASE, SRC, "STDEXP-TEST-0001", "Approved", "B", "second")
        side = reviews_path(self.b_path)
        lines = side.read_text(encoding="utf-8").splitlines()
        e = json.loads(lines[0])
        e["note"] = "edited later"
        lines[0] = json.dumps(e, sort_keys=True, separators=(",", ":"))
        side.write_text("\n".join(lines) + "\n", encoding="utf-8")
        tampered = side.read_bytes()
        chain = read_review_chain(self.b_path, "STDEXP-TEST-0001")
        self.assertEqual(chain["chain_status"], "BROKEN")
        self.assertIsNone(chain["current_status"])
        self.assertTrue(any("entry_sha256" in err for err in chain["errors"]))
        with self.assertRaises(ValueError):
            record_review(CASE, SRC, "STDEXP-TEST-0001", "Rejected", "C")
        self.assertEqual(side.read_bytes(), tampered)

    def test_removed_line_breaks_chain(self):
        from services.upload_integrity import read_review_chain, record_review
        from services.upload_integrity.review import reviews_path

        for s in ("Flagged", "Rejected", "Approved"):
            record_review(CASE, SRC, "STDEXP-TEST-0001", s, "A")
        side = reviews_path(self.b_path)
        lines = side.read_text(encoding="utf-8").splitlines()
        side.write_text(lines[0] + "\n" + lines[2] + "\n", encoding="utf-8")
        chain = read_review_chain(self.b_path, "STDEXP-TEST-0001")
        self.assertEqual(chain["chain_status"], "BROKEN")
        self.assertTrue(any("prev_entry_sha256" in err for err in chain["errors"]))

    def test_tampered_record_cannot_be_approved(self):
        from services.upload_integrity import read_review_chain, record_integrity, record_review

        rec = json.loads(self.b_path.read_text(encoding="utf-8"))
        rec["assessment"] = "HIGH FORENSIC CONCERN"
        self.b_path.write_text(json.dumps(rec, indent=2), encoding="utf-8")
        self.assertEqual(record_integrity(rec)["status"], "CONTENT_MISMATCH")
        with self.assertRaises(ValueError):
            record_review(CASE, SRC, "STDEXP-TEST-0001", "Approved", "A")
        res = record_review(CASE, SRC, "STDEXP-TEST-0001", "Rejected", "A", "content changed")
        self.assertEqual(res["record_integrity_at_review"], "CONTENT_MISMATCH")
        self.assertEqual(read_review_chain(self.b_path, "STDEXP-TEST-0001")["chain_status"], "INTACT")

    # -- case collection -----------------------------------------------------
    def test_collection_reports_failures_instead_of_dropping(self):
        from services.upload_integrity import collect_case_evidence_checks

        d = self.b_path.parent
        rec = json.loads(self.b_path.read_text(encoding="utf-8"))
        rec["custody"]["content_sha256"] = "f" * 64  # stored hash rewritten
        self.b_path.write_text(json.dumps(rec), encoding="utf-8")
        (d / "BROKEN-0001.json").write_text("{not json", encoding="utf-8")
        (d / "GONE-0001.reviews.jsonl").write_text("{}\n", encoding="utf-8")
        with open(d / "history_index.jsonl", "a", encoding="utf-8") as fh:
            fh.write(json.dumps({"record_id": "MISSING-1", "file": "MISSING-1.json", "content_sha256": "a" * 64}) + "\n")
        foreign = dict(_c_record(), record_id="ADVINT-FOREIGN", capability="ADVANCED_CCTV_SOURCE_INTEGRITY",
                       case_id="CASE-OTHER")
        (d / "ADVINT-FOREIGN.json").write_text(json.dumps(foreign), encoding="utf-8")

        out = collect_case_evidence_checks(CASE)
        by_id = {i["record_id"]: i for i in out["items"]}
        self.assertEqual(by_id["STDEXP-TEST-0001"]["integrity"]["status"], "CONTENT_MISMATCH")
        self.assertEqual(by_id["BROKEN-0001"]["integrity"]["status"], "UNREADABLE")
        self.assertEqual(by_id["ADVINT-TEST-0001"]["integrity"]["status"], "MATCH")
        self.assertNotIn("ADVINT-FOREIGN", by_id)
        probs = " ".join(out["problems"])
        self.assertIn("MISSING-1.json", probs)
        self.assertIn("GONE-0001.reviews.jsonl", probs)
        self.assertIn("ADVINT-FOREIGN.json", probs)
        self.assertEqual(collect_case_evidence_checks("CASE-EMPTY")["items"], [])

    def test_index_mismatch_detected_when_record_and_stored_hash_rewritten(self):
        from services.upload_integrity import collect_case_evidence_checks

        rec = json.loads(self.b_path.read_text(encoding="utf-8"))
        rec["assessment"] = "HIGH FORENSIC CONCERN"
        rec["custody"]["content_sha256"] = self.store.record_content_sha256(rec)  # consistent forgery
        self.b_path.write_text(json.dumps(rec), encoding="utf-8")
        item = {i["record_id"]: i for i in collect_case_evidence_checks(CASE)["items"]}["STDEXP-TEST-0001"]
        self.assertEqual(item["integrity"]["status"], "INDEX_MISMATCH")

    # -- PDF -----------------------------------------------------------------
    def _pdf_texts(self):
        from reportlab.platypus import Paragraph, SimpleDocTemplate, Table

        from services.reports import report_generator

        texts = []

        def walk(obj):
            if isinstance(obj, Paragraph):
                texts.append(obj.text)
            elif isinstance(obj, Table):
                for row in obj._cellvalues:
                    for c in row:
                        for x in (c if isinstance(c, list) else [c]):
                            walk(x)

        real_build = SimpleDocTemplate.build

        def spy(doc_self, story, *a, **kw):
            for f in story:
                walk(f)
            return real_build(doc_self, story, *a, **kw)

        with patch.object(SimpleDocTemplate, "build", spy):
            path = report_generator.generate_pdf_report(case_title="T", case_id=CASE, sources=[])
        return path, "\n".join(texts)

    def test_pdf_includes_records_reviews_and_integrity(self):
        from services.upload_integrity import record_review
        from services.upload_integrity.review import reviews_path

        record_review(CASE, SRC, "STDEXP-TEST-0001", "Approved", "Dr <b>X</b> & Co", "note with <i>markup</i> & amp")
        record_review(CASE, SRC, "ADVINT-TEST-0001", "Flagged", "Y", "frame check")
        side = reviews_path(self.c_path)
        side.write_text(side.read_text(encoding="utf-8").replace("frame check", "edited"), encoding="utf-8")

        path, text = self._pdf_texts()
        self.assertTrue(Path(path).is_file())
        self.assertIn("crime_ai_test_", path)
        self.assertGreater(Path(path).stat().st_size, 1000)
        self.assertIn("Evidence Check Records", text)
        self.assertIn("indicator, not proof", text)
        self.assertIn("B - Standard CCTV Export Integrity Check", text)
        self.assertIn("C - Advanced CCTV Source Integrity", text)
        self.assertIn("Video codec: h264", text)
        self.assertIn("gop_tolerance_frames=2", text)
        sha = json.loads(self.b_path.read_text(encoding="utf-8"))["custody"]["content_sha256"]
        self.assertIn(sha, text)
        self.assertIn("MATCH", text)
        self.assertIn("self-declared", text)
        # escaped, not interpreted as markup
        self.assertIn("Dr &lt;b&gt;X&lt;/b&gt; &amp; Co", text)
        self.assertNotIn("<b>X</b>", text)
        self.assertIn("agree &lt;with&gt; the baseline &amp;", text)
        # tampered review history is shown as an integrity failure
        self.assertIn("INTEGRITY FAILURE in review history", text)

    def test_pdf_shows_tampered_record(self):
        rec = json.loads(self.b_path.read_text(encoding="utf-8"))
        rec["assessment"] = "NO SIGNIFICANT ANOMALY DETECTED (edited)"
        self.b_path.write_text(json.dumps(rec), encoding="utf-8")
        _path, text = self._pdf_texts()
        self.assertIn("CONTENT_MISMATCH", text)
        self.assertIn("INTEGRITY FAILURE", text)

    # -- UI wiring ------------------------------------------------------------
    def test_ui_wires_review_panel_for_each_option(self):
        src = PAGE.read_text(encoding="utf-8")
        self.assertEqual(src.count("_review_panel(case_id, latest"), 3)
        self.assertIn("self-declared, not an authenticated identity", src)
        self.assertIn("unchanged by review", src)


class EvidenceCheckReviewPageTests(TempDatabaseCase):
    def test_review_form_records_review_without_changing_record(self):
        from streamlit.testing.v1 import AppTest

        from services.media.intake import register_upload
        from services.upload_integrity import read_review_chain, run_advanced_source_integrity
        from storage import db_manager
        from tests.test_evidence_upload_cctv_integrity import _moving_frames, _NamedUpload, _write_synthetic_video

        case_id = db_manager.create_investigation(title="Synthetic review UI", case_number="CR-TEST-REV-01",
                                                  lead_investigator="Test", investigation_id="INV-TEST-REV-01")["investigation_id"]
        p = _write_synthetic_video(Path(self._saved_env["tmp_root"]) / "rev.mp4", _moving_frames(24))
        src = register_upload(_NamedUpload(p.name, p.read_bytes()), "CCTV", investigation_id=case_id).source
        rec = run_advanced_source_integrity(src["source_id"], case_id, mode="submitted_only")
        before = Path(rec["report_path"]).read_bytes()

        at = AppTest.from_file(str(PAGE), default_timeout=180)
        at.session_state["active_investigation_id"] = case_id
        at.run()
        self.assertFalse(at.exception, [str(e.value) for e in at.exception])
        key = f"wb_c_rev_{case_id}_{rec['record_id']}"
        at.selectbox(key=f"{key}_status").set_value("Flagged")
        at.text_input(key=f"{key}_who").input("UI Reviewer")
        at.text_area(key=f"{key}_note").input("check frames 10-20")
        next(b for b in at.button if "Record review" in str(b.label)).click().run()
        self.assertFalse(at.exception, [str(e.value) for e in at.exception])
        chain = read_review_chain(rec["report_path"], rec["record_id"])
        self.assertEqual(chain["current_status"], "Flagged")
        self.assertEqual(chain["current_entry"]["reviewer_name"], "UI Reviewer")
        self.assertEqual(Path(rec["report_path"]).read_bytes(), before)


if __name__ == "__main__":
    import unittest

    unittest.main()
