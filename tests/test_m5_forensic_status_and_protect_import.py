"""Milestone 5 fixes: video test status from findings (DEF-DF-03) and the PROTECT alert import.

Temporary databases and folders only (TempDatabaseCase). The forensic tests run the real
examination on a generated video; one case replaces the examination's test runner with a fixed
result to put a real finding behind neutral wording.
"""

from __future__ import annotations

import hashlib
import io
import re
import sys
import unittest
from pathlib import Path
from unittest.mock import patch

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from tests.helpers import TempDatabaseCase  # noqa: E402  (must come before core.config)

import cv2  # noqa: E402
import numpy as np  # noqa: E402

from services.forensics import examination as FX  # noqa: E402
from services.forensics import unified_orchestrator as UO  # noqa: E402
from services.forensics.findings import Finding, TestResult  # noqa: E402
from services.media import intake  # noqa: E402
from services.protect import protect_engine as PE  # noqa: E402
from storage import db_manager, forensic_store  # noqa: E402

TRIGGER_WORDS = re.compile(r"anomal|mismatch|tamper|suspicious", re.I)


class _Upload(io.BytesIO):
    def __init__(self, data: bytes, name: str):
        super().__init__(data)
        self.name, self.size = name, len(data)


def noise_video(path: Path, frames: int = 30) -> bytes:
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), 10.0, (96, 64))
    rng = np.random.default_rng(11)
    for _ in range(frames):
        writer.write(rng.integers(0, 255, (64, 96, 3), dtype=np.uint8))
    writer.release()
    return path.read_bytes()


class VideoTestStatusTests(TempDatabaseCase):
    def setUp(self):
        super().setUp()
        self.tmp = Path(self._saved_env["tmp_root"])
        self.addCleanup(FX.drain)
        self.case = db_manager.create_investigation("Forensic Status Case")["investigation_id"]
        res = intake.register_upload(_Upload(noise_video(self.tmp / "clean.mp4"), "clean.mp4"), "CCTV",
                                     investigation_id=self.case)
        self.assertEqual(res.status, "registered")
        self.source_id = res.source["source_id"]
        FX.drain()

    def test_status_follows_findings_not_summary_wording(self):
        rep = UO.run_unified_forensic_examination(self.source_id, force_reexamine=True)
        exam = forensic_store.list_examinations(context_ref=self.source_id).iloc[0]
        stored = forensic_store.get_findings(exam["exam_id"])
        significant = set(stored[stored["strength"].isin(["moderate", "strong"])]["test_key"]) if not stored.empty else set()
        video_rows = [t for t in rep["tests"] if t["test_key"].startswith("T") and t["metrics"].get("raw_status") == "COMPLETED"]
        self.assertTrue(video_rows, "control: completed video tests were reported")
        worded = [t for t in video_rows if TRIGGER_WORDS.search(t["summary"] or "")]
        self.assertTrue(worded, "control: some clean summaries contain words like 'suspicious' or 'tampering'")
        for t in video_rows:
            expected = "WARNING" if t["test_key"] in significant else "PASS"
            self.assertEqual(t["status"], expected, f"{t['test_key']}: {t['summary']}")

    def test_a_real_finding_behind_neutral_wording_is_a_warning(self):
        finding = Finding(test_key="T05_timestamps", kind="timestamp_gap", strength="moderate",
                          explanation="Gap of 4.0 s between frames.")
        fixed = {"tests": [TestResult("T05_timestamps", "COMPLETED", "2 gap(s) in the presentation timestamps.",
                                      findings=[finding])],
                 "assessment": "POTENTIAL_TAMPERING", "reason": "one moderate finding", "frames": 30}
        with patch.object(FX, "run_tests", lambda *a, **k: fixed):
            rep = UO.run_unified_forensic_examination(self.source_id, force_reexamine=True)
        row = next(t for t in rep["tests"] if t["test_key"] == "T05_timestamps")
        self.assertEqual(row["status"], "WARNING")
        self.assertEqual(rep["overall_status"], "WARNING")
        self.assertEqual(rep["gatekeeper_state"], "REVIEW_REQUIRED")

    def test_cached_examination_is_mapped_the_same_way(self):
        first = UO.run_unified_forensic_examination(self.source_id, force_reexamine=True)
        again = UO.run_unified_forensic_examination(self.source_id, force_reexamine=False)
        status = lambda rep: {t["test_key"]: t["status"] for t in rep["tests"] if t["test_key"].startswith("T")}
        # The cached path also lists the hash test (T01); a fresh run reports it separately.
        shared = set(status(first)) & set(status(again))
        self.assertGreaterEqual(len(shared), 5, "control: the two reports share most video tests")
        self.assertEqual({k: status(again)[k] for k in shared}, {k: status(first)[k] for k in shared})

    def test_evidence_without_an_investigation_is_refused(self):
        db_manager.save_source_record("SRC-NOCASE", "x.mp4", str(self.tmp / "clean.mp4"), "CCTV",
                                      sha256_hash="ab" * 32, investigation_id="")
        events_before = len(self._custody())
        with self.assertRaises(ValueError):
            UO.run_unified_forensic_examination("SRC-NOCASE")
        self.assertEqual(len(self._custody()), events_before, "nothing was filed under a default case")

    def _custody(self):
        with db_manager.get_db_connection() as conn:
            return conn.execute("SELECT * FROM chain_of_custody_events").fetchall()


class ProtectImportTests(TempDatabaseCase):
    def setUp(self):
        super().setUp()
        self.tmp = Path(self._saved_env["tmp_root"])
        self.case_a = db_manager.create_investigation("Import Case A")["investigation_id"]
        self.case_b = db_manager.create_investigation("Import Case B")["investigation_id"]

    def _alert(self, alert_id: str, shade: int, ai_confidence: float = 0.0) -> Path:
        snap = self.tmp / f"{alert_id}.png"
        cv2.imwrite(str(snap), np.full((24, 24, 3), shade, np.uint8))
        db_manager.create_protect_alert(alert_id=alert_id, event_id=f"EVT-{alert_id}", camera_id="CAM-SIM-01",
                                        rule_id="RULE-01", priority="HIGH", title=f"Zone intrusion {alert_id}",
                                        description="seeded", timestamp_str="2026-11-28 10:00:00", timestamp_sec=3.0,
                                        snapshot_path=str(snap), ai_confidence=ai_confidence)
        return snap

    def test_two_alerts_with_the_same_prefix_get_separate_records(self):
        snap1 = self._alert("ALT-SIM-CAM-SIM-01-0001", 40)
        snap2 = self._alert("ALT-SIM-CAM-SIM-01-0002", 200)
        r1 = PE.import_protect_alert_to_investigate("ALT-SIM-CAM-SIM-01-0001", self.case_a)
        before = db_manager.get_source_by_id(r1["source_id"])
        r2 = PE.import_protect_alert_to_investigate("ALT-SIM-CAM-SIM-01-0002", self.case_a)
        self.assertNotEqual(r1["source_id"], r2["source_id"])
        self.assertNotEqual(r1["observation_id"], r2["observation_id"])
        self.assertEqual(db_manager.get_source_by_id(r1["source_id"]), before, "the first import is untouched")
        for res, snap in ((r1, snap1), (r2, snap2)):
            src = db_manager.get_source_by_id(res["source_id"])
            self.assertEqual(Path(src["file_path"]).resolve(), snap.resolve())
            self.assertEqual(src["sha256_hash"], hashlib.sha256(snap.read_bytes()).hexdigest())

    def test_import_needs_an_existing_investigation(self):
        self._alert("ALT-SIM-NOCASE-01", 90)
        before = len(db_manager.get_all_sources())
        for case in ("", "   ", "INV-DOES-NOT-EXIST"):
            with self.subTest(case=case), self.assertRaises(ValueError):
                PE.import_protect_alert_to_investigate("ALT-SIM-NOCASE-01", case)
        with self.assertRaises(TypeError):
            PE.import_protect_alert_to_investigate("ALT-SIM-NOCASE-01")       # no default case any more
        self.assertEqual(len(db_manager.get_all_sources()), before)

    def test_import_into_a_second_investigation_is_refused(self):
        self._alert("ALT-SIM-TWICE-01", 120)
        res = PE.import_protect_alert_to_investigate("ALT-SIM-TWICE-01", self.case_a)
        again = PE.import_protect_alert_to_investigate("ALT-SIM-TWICE-01", self.case_a)   # same case: allowed
        self.assertEqual(again["source_id"], res["source_id"])
        with self.assertRaises(ValueError):
            PE.import_protect_alert_to_investigate("ALT-SIM-TWICE-01", self.case_b)
        self.assertEqual(db_manager.get_source_by_id(res["source_id"])["investigation_id"], self.case_a)

    def test_imported_snapshot_is_listed_in_its_case_and_records_only_what_the_alert_had(self):
        self._alert("ALT-SIM-VISIBLE-01", 60)
        res = PE.import_protect_alert_to_investigate("ALT-SIM-VISIBLE-01", self.case_a)
        listed = {s["source_id"] for s in db_manager.get_sources_for_case(self.case_a, exclude_test=True)}
        self.assertIn(res["source_id"], listed, "the import must appear in the case's evidence list")
        obs = db_manager.get_all_observations_df(investigation_id=self.case_a)
        row = obs[obs["Observation ID"] == res["observation_id"]].iloc[0]
        self.assertEqual(row["Bounding Box"], "")
        self.assertEqual(row["Track ID"], "Not applicable")
        self.assertEqual(float(row["Confidence"]), 0.0, "the stored alert confidence, not an invented 0.85")

    def test_changed_snapshot_is_not_silently_re_registered(self):
        snap = self._alert("ALT-SIM-CHANGED-01", 30)
        PE.import_protect_alert_to_investigate("ALT-SIM-CHANGED-01", self.case_a)
        cv2.imwrite(str(snap), np.full((24, 24, 3), 250, np.uint8))
        with self.assertRaises(ValueError):
            PE.import_protect_alert_to_investigate("ALT-SIM-CHANGED-01", self.case_a)


# ====================================================================== forensic workstations
import json  # noqa: E402

from streamlit.testing.v1 import AppTest  # noqa: E402

from services.forensics import document_forensics as DOC  # noqa: E402
from services.forensics import hypothesis_lab as HYP  # noqa: E402
from tests.test_phase3c2_scoping import _screen  # noqa: E402


class WorkstationScopeTests(TempDatabaseCase):
    def setUp(self):
        super().setUp()
        self.tmp = Path(self._saved_env["tmp_root"])
        self.a = db_manager.create_investigation("Workstation Case A")["investigation_id"]
        self.b = db_manager.create_investigation("Workstation Case B")["investigation_id"]
        for x, case in (("A", self.a), ("B", self.b)):
            photo = self.tmp / f"{x.lower()}_doc.png"
            cv2.imwrite(str(photo), np.full((32, 32, 3), 70 if x == "A" else 170, np.uint8))
            db_manager.save_source_record(f"SRC-{x}-DOC", photo.name, str(photo), "Photo", camera_id=f"CAM-{x}D",
                                          sha256_hash=hashlib.sha256(photo.read_bytes()).hexdigest(),
                                          investigation_id=case)
            db_manager.save_source_record(f"SRC-{x}-CAM", f"{x.lower()}_cam.mp4", str(self.tmp / "none.mp4"), "CCTV",
                                          camera_id=f"CAM-{x}1", sha256_hash=x * 64, investigation_id=case)
            db_manager.save_observation({
                "Observation ID": f"OBS-{x}-BAG", "Modality": "CCTV", "Source": f"{x.lower()}_cam.mp4",
                "Source ID": f"SRC-{x}-CAM", "Camera ID": f"CAM-{x}1", "Timestamp": "00:02",
                "Timestamp (seconds)": 2.0, "Object": "backpack", "Track ID": "T1", "Confidence": 0.9,
                "Bounding Box": "[1, 1, 9, 9]", "Observation": f"backpack carried past CAM-{x}1",
                "Review Status": "Pending"})

    def _evidence_ids(self, hyp_id):
        return {e["evidence_id"] for e in db_manager.get_hypothesis_evidence(hyp_id)}

    def test_hypothesis_is_evaluated_only_against_its_own_case(self):
        HYP.add_and_evaluate_hypothesis("HYP-A-1", "Backpack carried", "A person carried a backpack",
                                        investigation_id=self.a)
        ids = self._evidence_ids("HYP-A-1")
        self.assertIn("OBS-A-BAG", ids, "control: the case's own matching observation is linked")
        self.assertNotIn("OBS-B-BAG", ids)

    def test_two_hypotheses_keep_their_own_links_to_the_same_evidence(self):
        HYP.add_and_evaluate_hypothesis("HYP-A-1", "Backpack carried", "backpack seen", investigation_id=self.a)
        HYP.add_and_evaluate_hypothesis("HYP-A-2", "Backpack left", "backpack left behind", investigation_id=self.a)
        self.assertIn("OBS-A-BAG", self._evidence_ids("HYP-A-1"), "the first hypothesis keeps its link")
        self.assertIn("OBS-A-BAG", self._evidence_ids("HYP-A-2"))

    def test_an_id_already_used_elsewhere_cannot_overwrite_that_hypothesis(self):
        HYP.add_and_evaluate_hypothesis("HYP-01", "Backpack carried", "backpack", investigation_id=self.a)
        with self.assertRaises(ValueError):
            HYP.add_and_evaluate_hypothesis("HYP-01", "Other", "something else", investigation_id=self.b)
        row = next(h for h in db_manager.get_hypotheses() if h["hypothesis_id"] == "HYP-01")
        self.assertEqual((row["investigation_id"], row["title"]), (self.a, "Backpack carried"))

    def test_no_invented_missing_evidence_and_no_default_case(self):
        HYP.add_and_evaluate_hypothesis("HYP-A-DOOR", "Entry", "A person came in through the main door entrance",
                                        investigation_id=self.a)
        types = {e["evidence_type"] for e in db_manager.get_hypothesis_evidence("HYP-A-DOOR")}
        self.assertNotIn("MISSING_EXPECTED", types)
        for case in ("", "INV-DOES-NOT-EXIST"):
            with self.subTest(case=case), self.assertRaises(ValueError):
                HYP.add_and_evaluate_hypothesis(f"HYP-X-{len(case)}", "t", "d", investigation_id=case)

    def test_document_artifact_must_come_from_the_selected_case(self):
        photo_b = db_manager.get_source_by_id("SRC-B-DOC")["file_path"]
        with self.assertRaises(ValueError):
            DOC.process_document_artifact(photo_b, "SRC-B-DOC", "VISITOR PASS", investigation_id=self.a)
        with self.assertRaises(ValueError):
            DOC.process_document_artifact(photo_b, "SRC-B-DOC", "VISITOR PASS")
        res = DOC.process_document_artifact(photo_b, "SRC-B-DOC", "VISITOR PASS ID-42", investigation_id=self.b)
        art = db_manager.get_document_artifacts(investigation_id=self.b)[0]
        self.assertEqual((art["source_id"], art["artifact_id"]), ("SRC-B-DOC", res["artifact_id"]))
        self.assertEqual(json.loads(art["metadata_json"])["confidence_status"], "NOT_APPLICABLE")

    def _open(self, page, case):
        at = AppTest.from_file(str(ROOT / "app.py"), default_timeout=180)
        if case is not None:
            at.session_state["active_investigation_id"] = case
        at.run()
        at.switch_page(page).run()
        self.assertEqual([e.value.split("\n")[0] for e in at.exception], [])
        return at

    def test_pages_show_only_the_selected_case(self):
        HYP.add_and_evaluate_hypothesis("HYP-ALPHA", "ALPHA-HYPOTHESIS", "backpack", investigation_id=self.a)
        HYP.add_and_evaluate_hypothesis("HYP-BETA", "BETA-HYPOTHESIS", "backpack", investigation_id=self.b)
        DOC.process_document_artifact(db_manager.get_source_by_id("SRC-A-DOC")["file_path"], "SRC-A-DOC",
                                      "ALPHA-DOCUMENT-TEXT", investigation_id=self.a)
        for case, mine, other in ((self.a, "ALPHA", "BETA"), (self.b, "BETA", "ALPHA")):
            with self.subTest(case=case):
                hyp = _screen(self._open("ui/pages/hypothesis_lab.py", case))
                self.assertIn(f"{mine}-HYPOTHESIS", hyp, "control")
                self.assertNotIn(f"{other}-HYPOTHESIS", hyp)
                doc_at = self._open("ui/pages/document_forensics.py", case)
                files = next(s.options for s in doc_at.selectbox if s.label == "Select Evidence Photo File")
                self.assertTrue(files and all(f"CAM-{mine[0]}" in f for f in files), files)
                doc = _screen(doc_at)
                (self.assertIn if mine == "ALPHA" else self.assertNotIn)("ALPHA-DOCUMENT-TEXT", doc)
        none_screen = _screen(self._open("ui/pages/hypothesis_lab.py", None))
        self.assertNotIn("ALPHA-HYPOTHESIS", none_screen)
        self.assertNotIn("BETA-HYPOTHESIS", none_screen)

    def test_document_page_files_under_the_chosen_source_and_escapes_text(self):
        at = self._open("ui/pages/document_forensics.py", self.b)
        next(t for t in at.text_area if t.label == "Document Text / OCR Transcription").set_value("<b>BOLD-TAG</b> PASS")
        next(b for b in at.button if b.label == "⚡ Process Document Artifact").click().run()
        art = db_manager.get_document_artifacts(investigation_id=self.b)
        self.assertEqual([a["source_id"] for a in art], ["SRC-B-DOC"], "not a hard-coded source ID")
        self.assertIn("&lt;b&gt;BOLD-TAG&lt;/b&gt;", _screen(at), "typed text is shown as text, not markup")



class NoDefaultCaseTests(unittest.TestCase):
    def test_sound_events_are_not_filed_under_a_default_investigation(self):
        from services.audio import acoustic_forensics as AF

        sr = 16000
        wave = (0.05 * np.sin(2 * np.pi * 440 * np.linspace(0, 1.0, sr))).astype(np.float32)
        wave[sr // 2: sr // 2 + 80] += 0.85
        events = AF.detect_sound_events(wave, sr, "SRC-NOCASE")
        self.assertTrue(events, "control: events were detected")
        self.assertEqual({e["investigation_id"] for e in events}, {""})
        self.assertEqual({e["investigation_id"] for e in AF.detect_sound_events(wave, sr, "S", "INV-X")}, {"INV-X"})


if __name__ == "__main__":
    unittest.main()
