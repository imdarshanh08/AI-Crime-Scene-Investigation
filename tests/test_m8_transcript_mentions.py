"""NLP-SEARCH / NLP-MEN (rule-based): transcript search, mentions and shared mentions, per case.

Synthetic segments with known answers, plus the Audio page in two investigations.
"""
from __future__ import annotations

import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from tests.helpers import TempDatabaseCase  # noqa: E402  (must come before core.config)

from streamlit.testing.v1 import AppTest  # noqa: E402

from services.audio import transcript_mentions as TM  # noqa: E402
from storage import db_manager  # noqa: E402
from tests.test_phase3c2_scoping import _screen  # noqa: E402

SEGMENTS = [
    {"observation_id": "OBS-1", "recording": "AUD-01", "timestamp": "00:05",
     "original": "Meet me at 10:30 near Gate 4.", "translation": ""},
    {"observation_id": "OBS-2", "recording": "AUD-01", "timestamp": "00:12",
     "original": "Kal subah milte hain", "translation": "We meet tomorrow morning at gate 4, call 555-123-4567"},
    {"observation_id": "OBS-3", "recording": "AUD-02", "timestamp": "01:40",
     "original": "The van left at 10:30. Gate 45 was closed.", "translation": ""},
    {"observation_id": "OBS-4", "recording": "AUD-03", "timestamp": "00:02",
     "original": "Nothing to report.", "translation": ""},
]


class MentionRuleTests(unittest.TestCase):
    def test_search_matches_whole_words_in_original_and_translation(self):
        self.assertEqual([s["observation_id"] for s in TM.search_transcripts(SEGMENTS, "GATE 4")], ["OBS-1", "OBS-2"],
                         "case-insensitive, translation included, 'Gate 45' is not 'Gate 4'")
        self.assertEqual([s["observation_id"] for s in TM.search_transcripts(SEGMENTS, "  van   left ")], ["OBS-3"])
        self.assertEqual(TM.search_transcripts(SEGMENTS, "   "), [])
        self.assertEqual(TM.search_transcripts(SEGMENTS, "gat"), [], "no partial-word hits")

    def test_mentions_are_patterns_and_vocabulary_tied_to_their_segment(self):
        rows = TM.find_mentions(SEGMENTS, vocabulary=["gate 4", "  "])
        got = {(r["mention"], r["kind"], r["observation_id"]) for r in rows}
        self.assertEqual(got, {
            ("10:30", "time", "OBS-1"), ("gate 4", "vocabulary term", "OBS-1"),
            ("gate 4", "vocabulary term", "OBS-2"), ("555-123-4567", "phone number", "OBS-2"),
            ("10:30", "time", "OBS-3"),
        })
        self.assertTrue(all(r["recording"] and r["timestamp"] for r in rows))

    def test_index_and_shared_mentions_between_recordings(self):
        rows = TM.find_mentions(SEGMENTS, vocabulary=["Gate 4"])
        index = {e["mention"]: e for e in TM.mention_index(rows)}
        self.assertEqual(index["10:30"]["recordings"], ["AUD-01", "AUD-02"])
        self.assertEqual((index["Gate 4"]["recordings"], index["Gate 4"]["occurrences"]), (["AUD-01"], 2))
        self.assertEqual(TM.shared_mentions(rows), [{"recording_a": "AUD-01", "recording_b": "AUD-02",
                                                      "shared": ["10:30"]}])
        self.assertEqual(TM.shared_mentions([]), [])

    def test_ordinary_words_are_not_reference_codes(self):
        from services.forensics.document_forensics import classify_document_type, extract_forensic_entities

        words = "Nothing to report. Nobody came. Identify the inventory. No problem."
        self.assertEqual(extract_forensic_entities(words)["identification_codes"], [])
        self.assertNotEqual(classify_document_type(words, extract_forensic_entities(words), {}),
                            "IDENTIFICATION_BADGE_OR_PERMIT", "no code, no badge words: not a badge")
        codes = extract_forensic_entities("BADGE ID-8849, REF: 88AB12, INV 20261128, POLICE #A7741, ID8849")
        self.assertEqual(codes["identification_codes"],
                         ["ID-8849", "REF: 88AB12", "INV 20261128", "POLICE #A7741", "ID8849"], "control")

    def test_no_name_is_invented_without_a_vocabulary(self):
        rows = TM.find_mentions([{"observation_id": "OBS-9", "recording": "AUD-09", "timestamp": "00:01",
                                  "original": "Ravi met Priya outside the Central Bank in Mysuru.", "translation": ""}])
        self.assertEqual(rows, [], "no names, places or organisations without a model or a listed term")


class AudioPageMentionTests(TempDatabaseCase):
    def setUp(self):
        super().setUp()
        tmp = Path(self._saved_env["tmp_root"])
        self.a = db_manager.create_investigation("Audio Case A")["investigation_id"]
        self.b = db_manager.create_investigation("Audio Case B")["investigation_id"]
        for x, case, said in (("A", self.a, "ALPHAWORD at 10:30 by the shutter"),
                              ("B", self.b, "BETAWORD at 11:45 by the shutter")):
            db_manager.save_source_record(f"SRC-{x}-AUD", f"{x.lower()}.wav", str(tmp / f"{x}.wav"), "Audio",
                                          camera_id=f"AUD-{x}1", sha256_hash=x * 64, investigation_id=case)
            db_manager.save_observation({
                "Observation ID": f"OBS-{x}-SPEECH", "Modality": "Audio", "Source": f"{x.lower()}.wav",
                "Source ID": f"SRC-{x}-AUD", "Camera ID": f"AUD-{x}1", "Timestamp": "00:03",
                "Timestamp (seconds)": 3.0, "Object": "speech", "Confidence": 0.5,
                "Observation": said, "Original Transcript": said, "English Translation": said,
                "Detected Language": "en", "Review Status": "Pending"}, investigation_id=case)

    def _open(self, case):
        at = AppTest.from_file(str(ROOT / "app.py"), default_timeout=180)
        at.session_state["active_investigation_id"] = case
        at.run()
        at.switch_page("ui/pages/audio_analysis.py").run()
        self.assertEqual([e.value.split("\n")[0] for e in at.exception], [])
        return at

    def test_search_and_mentions_cover_only_the_selected_case(self):
        at = self._open(self.a)
        box = next(t for t in at.text_input if t.label == "Search these transcripts (word or phrase)")
        box.set_value("shutter").run()
        screen = _screen(at)
        self.assertIn("1 segment(s) contain", screen, "control: the case's own segment is found")
        self.assertIn("OBS-A-SPEECH", screen)
        self.assertIn("10:30", screen, "control: the case's own mention is listed")
        self.assertNotIn("OBS-B-SPEECH", screen)
        self.assertNotIn("BETAWORD", screen)
        self.assertNotIn("11:45", screen)


if __name__ == "__main__":
    unittest.main()
