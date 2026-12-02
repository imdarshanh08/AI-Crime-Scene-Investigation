"""FND-QRY: FIND query normalisation.

"bagpack" was refused as an unsupported class (0 frames analysed) although backpack is a COCO class;
"car keys" searched for cars. Spelling, spacing and same-object variants are now applied with a note;
an object word used as a modifier is not searched on its own; any other close spelling is only
suggested, never searched automatically. Substitutes (wallet, keys, spectacles) stay unsupported.
"""
from __future__ import annotations

import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from tests.helpers import TempDatabaseCase  # noqa: E402  (must come before core.config)

from services.find import finder_engine as FE  # noqa: E402


class QueryNormalisationTests(unittest.TestCase):
    def test_variants_map_to_the_class_with_a_note(self):
        for q, cls in (("bagpack", "backpack"), ("back pack", "backpack"), ("rucksack", "backpack"),
                       ("backpak near the door", "backpack"), ("cellphone", "cell phone"), ("labtop", "laptop"),
                       ("umbrela", "umbrella"), ("bottel", "bottle"), ("fridge", "refrigerator")):
            with self.subTest(q=q):
                classes, kind, note = FE.classify_query_mapping(q)
                self.assertEqual((classes, kind), ([cls], "EXACT"))
                self.assertIn("Query normalised", note)

    def test_plurals_and_phrases(self):
        for q, cls in (("backpacks", ["backpack"]), ("umbrellas", ["umbrella"]),
                       ("red backpack with stripes", ["backpack"]), ("person carrying a bag", ["person"]),
                       ("my phone and keys", ["cell phone"]), ("tv remote", ["remote"])):
            with self.subTest(q=q):
                self.assertEqual(FE.classify_query_mapping(q)[:2], (cls, "EXACT"))

    def test_a_longer_class_name_is_not_split(self):
        self.assertEqual(FE.classify_query_mapping("teddy bear")[0], ["teddy bear"])
        self.assertEqual(FE.classify_query_mapping("hot dog")[0], ["hot dog"])

    def test_a_modifier_is_not_searched_on_its_own(self):
        for q, word in (("car keys", "car"), ("laptop bag", "laptop"), ("phone charger", "phone")):
            with self.subTest(q=q):
                classes, kind, note = FE.classify_query_mapping(q)
                self.assertEqual((classes, kind), ([], FE.CANDIDATE_UNSUPPORTED_CLASS))
                self.assertIn("only describes the object", note)
                self.assertNotIn("Did you mean", note, "the rejected modifier is never re-offered")

    def test_substitutes_and_word_boundaries_stay_unsupported(self):
        for q in ("keys", "wallet", "spectacles", "watch", "passport", "jewellery", "cupboard", "notebook",
                  "buttercup", "keychain", "cart"):
            with self.subTest(q=q):
                self.assertEqual(FE.classify_query_mapping(q)[:2], ([], FE.CANDIDATE_UNSUPPORTED_CLASS))

    def test_close_spellings_are_suggested_not_searched(self):
        classes, kind, note = FE.classify_query_mapping("umbrrella")
        self.assertEqual((classes, kind), ([], FE.CANDIDATE_UNSUPPORTED_CLASS))
        self.assertIn("Did you mean 'umbrella'?", note)
        self.assertEqual(FE.suggest_query_class("suitcsae"), "suitcase")
        self.assertIsNone(FE.suggest_query_class("passport"))


class SuggestionButtonTests(TempDatabaseCase):
    def test_the_unsupported_result_offers_the_suggestion(self):
        from unittest import mock

        from streamlit.testing.v1 import AppTest

        at = AppTest.from_file(str(ROOT / "app.py"), default_timeout=180)
        at.run()
        at.switch_page("ui/pages/find_workspace.py").run()
        self.assertEqual([e.value.splitlines()[0] for e in at.exception], [])
        # Rendering the unsupported block needs a stored search; the callback itself is what matters here.
        from ui.pages import find_workspace as FW

        with mock.patch.object(FW.st, "session_state", {}) as state:
            FW._use_query_suggestion("HOME", "umbrella")
        self.assertEqual(state["query_input_HOME"], "umbrella")
        self.assertEqual(state["current_find_query_HOME"], "umbrella")


if __name__ == "__main__":
    unittest.main()
