"""Rule-based conversation intelligence on hand-written transcript rows: every finding keeps its provenance."""
from __future__ import annotations

import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import tests.helpers  # noqa: E402,F401  (must come before core.config)

from services.audio import conversation_intel as CI  # noqa: E402
from services.audio import transcript_mentions as TM  # noqa: E402
from services.audio import transcript_topics as TT  # noqa: E402


def row(oid, sid, cam, t0, t1, original, translation="", lang="en", channel=None):
    return {"Observation ID": oid, "Modality": "Audio", "Source ID": sid, "Source": f"{sid}.wav", "Camera ID": cam,
            "Timestamp": f"{t0}-{t1}", "Timestamp (seconds)": t0, "Segment End (seconds)": t1,
            "Observation": (f"[Channel {channel}] " if channel else "") + "Speech detected",
            "Original Transcript": original, "English Translation": translation or original, "Detected Language": lang}


ROWS = [
    row("o1", "S1", "AUD-1", 1.0, 4.0, "I talked to Ravi Kumar yesterday near Majestic Bus Stand.", channel=1),
    row("o2", "S1", "AUD-1", 5.0, 8.0, "He said bring the cash at nine o'clock tonight, don't tell anyone.", channel=2),
    row("o3", "S1", "AUD-1", 9.0, 12.0, "The white van KA 01 AB 1234 from Sharma Logistics Pvt Ltd was parked there. "
                                        "Call 98450 12345 or 080-555-1234 on 12/11/2026.", channel=1),
    row("o4", "S2", "AUD-2", 2.0, 6.0, "रवि कुमार मैजेस्टिक बस स्टैंड पर था",
        "Ravi Kumar was at Majestic Bus Stand in Bengaluru with Inspector Rao.", lang="hi"),
    row("o5", "S3", "AUD-3", 1.0, 2.0, "Nothing happened here today."),
]


class ConversationIntelTests(unittest.TestCase):
    def setUp(self):
        self.segs = CI.segments_from_observations(ROWS)
        self.res = CI.analyse_conversation(self.segs, focus_source_id="S1")

    def _values(self, kind, res=None):
        return {e["value"] for e in (res or self.res)["entities"] if e["kind"] == kind}

    def test_entities_by_rule_with_provenance(self):
        self.assertEqual(self._values("person name (mentioned)"), {"Ravi Kumar"})
        self.assertIn("Majestic Bus Stand", self._values("location"))
        self.assertEqual(self._values("organisation"), {"Sharma Logistics Pvt Ltd"})
        self.assertEqual(self._values("vehicle"), {"white van"})
        self.assertEqual(self._values("registration-like code"), {"KA 01 AB 1234"})
        self.assertTrue({"98450 12345", "080-555-1234"} <= self._values("phone number"))
        self.assertIn("12/11/2026", self._values("date"))
        self.assertTrue({"nine o'clock", "tonight", "yesterday"} <= self._values("time expression (spoken)"))
        for e in self.res["entities"]:
            for key in ("source_id", "observation_id", "start", "end", "excerpt", "method"):
                self.assertIsNotNone(e.get(key), f"{key} missing on {e['kind']} {e['value']}")
            self.assertEqual(e["source_id"], "S1", "focus recording only")
            self.assertIn(e["value"].split()[0].lower(), e["excerpt"].lower())
        ravi = next(e for e in self.res["entities"] if e["value"] == "Ravi Kumar")
        self.assertEqual((ravi["observation_id"], ravi["start"], ravi["end"], ravi["channel"]), ("o1", 1.0, 4.0, 1))

    def test_translation_is_analysed_and_the_original_kept(self):
        res = CI.analyse_conversation(self.segs, focus_source_id="S2")
        rao = next(e for e in res["entities"] if e["value"] == "Rao")
        self.assertEqual(rao["text_field"], "translation")
        self.assertEqual(rao["original_text"], "रवि कुमार मैजेस्टिक बस स्टैंड पर था")
        self.assertIn("Bengaluru", self._values("location", res))
        # "Ravi Kumar" has no cue in this segment; it is found because a cue introduced it in another recording
        ravi = next(e for e in res["entities"] if e["value"] == "Ravi Kumar")
        self.assertIn("after a cue elsewhere", ravi["method"])

    def test_statements_are_ranked_by_cues_and_entities(self):
        top = self.res["statements"][0]
        self.assertEqual(top["observation_id"], "o2")
        cats = {c["category"] for c in top["cues"]}
        self.assertTrue({"reported speech", "money", "time reference", "urgency or secrecy wording"} <= cats)
        self.assertIn("rule-based ranking", top["method"])
        self.assertNotIn("o5", [s["observation_id"] for s in self.res["statements"]])

    def test_coreference_is_a_labelled_heuristic(self):
        links = {c["pronoun"].lower(): c for c in self.res["coreferences"]}
        self.assertEqual(links["he"]["resolved_to"], "Ravi Kumar")
        self.assertEqual(links["he"]["antecedent_observation_id"], "o1")
        self.assertEqual(links["there"]["resolved_to"], "Majestic Bus Stand")
        self.assertTrue(all("heuristic" in c["method"] and "may be wrong" in c["method"]
                            for c in self.res["coreferences"]))

    def test_repeated_entities_and_leads_across_the_case(self):
        rep = {(r["kind"], r["value"]): r for r in self.res["repeated_entities"]}
        self.assertEqual(rep[("person name (mentioned)", "Ravi Kumar")]["sources"], ["S1", "S2"])
        self.assertIn(("location", "Majestic Bus Stand"), rep)
        occ = rep[("location", "Majestic Bus Stand")]["occurrences"]
        self.assertEqual({o["observation_id"] for o in occ}, {"o1", "o4"})
        self.assertTrue(any(l["basis"] == "repeated entity across recordings" for l in self.res["leads"]))
        self.assertTrue(all(l["refs"] for l in self.res["leads"]))
        alone = CI.analyse_conversation([s for s in self.segs if s["source_id"] == "S1"], focus_source_id="S1")
        self.assertEqual(alone["repeated_entities"], [], "one recording: nothing repeats across recordings")

    def test_topics_categories_and_spoken_times(self):
        cats = {c["category"]: c for c in self.res["topics"]["categories"]}
        self.assertIn("cash", cats["money and payment"]["words"])
        self.assertEqual(cats["money and payment"]["segments"][0]["observation_id"], "o2")
        self.assertIn("not a topic model", TT.LEXICON_NOTE.lower())
        self.assertEqual([t["value"] for t in TM.spoken_time_expressions("Come at 10 pm on Friday, not tomorrow morning")],
                         ["10 pm", "on Friday", "tomorrow morning"])
        self.assertEqual(TM.spoken_time_expressions(""), [])

    def test_no_identity_or_guilt_language_and_empty_input(self):
        text = str(self.res).lower()
        for word in ("suspect", "criminal", "guilty", "identified as", "same person"):
            self.assertNotIn(word, text)
        empty = CI.analyse_conversation([])
        self.assertEqual((empty["entities"], empty["statements"], empty["leads"]), ([], [], []))


if __name__ == "__main__":
    unittest.main()
