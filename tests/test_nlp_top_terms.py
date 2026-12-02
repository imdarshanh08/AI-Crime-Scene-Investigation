"""NLP-TOP (first step): frequent words and phrases in a case's transcripts, with where they occur."""
from __future__ import annotations

import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from tests.helpers import TempDatabaseCase  # noqa: E402  (must come before core.config)

from services.audio.transcript_topics import frequent_terms  # noqa: E402
from storage import db_manager  # noqa: E402

SEGMENTS = [
    {"observation_id": "O1", "recording": "AUD-1", "timestamp": "00:01", "original": "",
     "translation": "The blue van is parked behind the bakery."},
    {"observation_id": "O2", "recording": "AUD-1", "timestamp": "00:09", "original": "",
     "translation": "I said the blue van left the bakery at night."},
    {"observation_id": "O3", "recording": "AUD-2", "timestamp": "00:04", "original": "Blue van again",
     "translation": ""},
    {"observation_id": "O4", "recording": "AUD-2", "timestamp": "00:20", "original": "",
     "translation": "Nothing else to report."},
]


class FrequentTermTests(unittest.TestCase):
    def test_repeated_phrase_and_words_with_their_segments(self):
        rows = {r["term"]: r for r in frequent_terms(SEGMENTS)}
        self.assertEqual(rows["blue van"]["count"], 3)
        self.assertEqual(rows["blue van"]["recordings"], ["AUD-1", "AUD-2"])
        self.assertEqual(len(rows["blue van"]["segments"]), 3)
        self.assertEqual(rows["bakery"]["count"], 2)
        self.assertNotIn("blue", rows, "a word fully covered by a repeated phrase is not listed twice")
        self.assertNotIn("the", rows)
        self.assertNotIn("said", rows, "stop words are removed")
        self.assertEqual(next(iter(rows)), "blue van", "most frequent first")

    def test_single_mentions_are_not_listed_and_empty_input_is_fine(self):
        terms = {r["term"] for r in frequent_terms(SEGMENTS)}
        self.assertNotIn("night", terms)
        self.assertEqual(frequent_terms([]), [])


class AudioPageTermsTests(TempDatabaseCase):
    def test_audio_page_lists_frequent_terms_of_this_case_only(self):
        from streamlit.testing.v1 import AppTest

        tmp = Path(self._saved_env["tmp_root"])
        a = db_manager.create_investigation("Terms A")["investigation_id"]
        b = db_manager.create_investigation("Terms B")["investigation_id"]
        texts = {(a, 1): "The shutter near the loading dock was open", (a, 2): "Close the loading dock shutter now",
                 (b, 1): "BETAWORD shutter shutter"}
        for (case, n), text in texts.items():
            sid = f"SRC-{case[-4:]}"
            if not db_manager.get_source_by_id(sid):
                db_manager.save_source_record(sid, f"{sid}.wav", str(tmp / f"{sid}.wav"), "Audio", camera_id=f"AUD-{n}",
                                              sha256_hash=sid[-1] * 64, investigation_id=case)
            db_manager.save_observation({"Observation ID": f"OBS-{case[-4:]}-{n}", "Modality": "Audio",
                                         "Source": f"{sid}.wav", "Source ID": sid, "Camera ID": "AUD-1",
                                         "Timestamp": f"00:0{n}", "Timestamp (seconds)": float(n), "Object": "speech",
                                         "Confidence": 0.5, "Observation": text, "Original Transcript": text,
                                         "English Translation": text, "Detected Language": "en",
                                         "Review Status": "Pending"}, investigation_id=case)
        at = AppTest.from_file(str(ROOT / "app.py"), default_timeout=180)
        at.session_state["active_investigation_id"] = a
        at.run()
        at.switch_page("ui/pages/audio_analysis.py").run()
        self.assertEqual([e.value.splitlines()[0] for e in at.exception], [])
        table = next(f.value for f in at.dataframe if "Term" in f.value.columns)
        self.assertIn("loading dock", table["Term"].tolist())
        self.assertNotIn("BETAWORD", " ".join(table["Where"]))


if __name__ == "__main__":
    unittest.main()
