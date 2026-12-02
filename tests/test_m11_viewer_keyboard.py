"""R3D / UI-A11Y: the forensic 3D viewer can be used from the keyboard (static check of the generated page).

No browser is run here: the test checks that every clickable chip and event row is made
focusable and operable with Enter/Space, that the canvas takes focus with arrow-key panning, and
that the evidence frame gets a text alternative.
"""
from __future__ import annotations

import re
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from ui.components_3d.forensic_viewer import build_viewer_html  # noqa: E402


class ViewerKeyboardTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        with tempfile.TemporaryDirectory() as td:
            glb = Path(td) / "x.glb"
            glb.write_bytes(b"glTF" + b"\0" * 16)
            spec = {"recon_id": "R", "title": "T", "duration_s": 5, "time_basis": "single recording",
                    "environment": {"note": "n"}, "entities": [], "cameras": [], "provenance": {},
                    "events": [{"t": 1.0, "label": "a", "epistemic": "OBSERVED", "entity_id": "e"}]}
            cls.html = build_viewer_html(spec, glb)

    def test_every_click_only_element_is_also_keyboard_operable(self):
        script = self.html
        self.assertIn('function kb(el, label)', script)
        self.assertIn('ev.key === "Enter" || ev.key === " "', script)
        clickable = re.findall(r"\b(s|d)\.onclick = ", script)              # chips (s) and event rows (d)
        made_keyboard = re.findall(r"\bkb\((s|d), ", script)
        self.assertEqual(len(clickable), 3, "control: category chips, event rows, layer chips")
        self.assertEqual(sorted(clickable), sorted(made_keyboard))
        self.assertEqual(script.count('setAttribute("aria-pressed", String('), 2, "toggles announce their state")

    def test_canvas_takes_focus_and_pans_with_arrow_keys(self):
        self.assertIn("renderer.domElement.tabIndex = 0;", self.html)
        self.assertIn("controls.listenToKeyEvents(renderer.domElement);", self.html)
        self.assertIn('renderer.domElement.setAttribute("aria-label"', self.html)

    def test_the_evidence_frame_gets_a_text_alternative(self):
        self.assertIn('img.alt = "Original evidence frame nearest the playhead', self.html)

    def test_playback_controls_are_native_buttons(self):
        for control in ("play", "prevEv", "stepB", "stepF", "nextEv"):
            self.assertIn(f'<button id="{control}">', self.html)
        self.assertIn('<input id="scrub" type="range"', self.html)


if __name__ == "__main__":
    unittest.main()
