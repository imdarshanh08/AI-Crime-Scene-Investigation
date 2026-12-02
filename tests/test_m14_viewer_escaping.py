"""Legacy 3D viewer: investigator text cannot inject markup or close the script block.

Static check of the HTML the real viewer function produces (no browser). A browser test needs a
running server, which this session was not permitted to start.
"""

from __future__ import annotations

import re
import sys
import unittest
from pathlib import Path
from unittest.mock import patch

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import streamlit  # noqa: E402

from ui.components_3d import detroit_viewer as DV  # noqa: E402

HOSTILE = "</script><script>window.PWNED=1</script><!-- <img src=x onerror=alert(1)>"


def render(events):
    captured = []
    with patch.object(streamlit, "iframe", lambda html, **kw: captured.append(html), create=True), \
            patch.object(DV.components, "html", lambda html, **kw: captured.append(html)):
        DV.render_detroit_3d_viewer({"room": {"width": 8, "depth": 6}, "cameras": [], "objects": []}, events)
    assert captured, "the viewer produced no HTML"
    return captured[0]


def event(text):
    return {"event_id": "EV-1", "timestamp_sec": 1.0, "end_sec": 2.0, "time_label": text, "entity_id": "E1",
            "entity_label": text, "action": text, "location": text, "target_object": text, "source_type": "TEXT",
            "camera_id": text, "epistemic_status": "HYPOTHETICAL", "uncertainty_reason": text,
            "pos_x": 0, "pos_z": 0, "dest_x": 1, "dest_z": 1}


class ViewerEscapingTests(unittest.TestCase):
    def test_hostile_event_text_cannot_close_the_script_block(self):
        benign = render([event("A person walked")])
        hostile = render([event(HOSTILE)])
        self.assertEqual(hostile.count("</script>"), benign.count("</script>"), "the payload added a </script>")
        start = hostile.index("const DATA = ")
        data_line = hostile[start:hostile.index("\n", start)]
        self.assertIn("PWNED", data_line, "control: the hostile text is in the embedded data")
        # Inside a script block only a literal end tag "</" or a comment opener "<!--" changes parsing.
        self.assertNotIn("</", data_line)
        self.assertNotIn("<!--", data_line)

    def test_every_inspector_field_is_escaped(self):
        html = render([event("x")])
        inspector = html[html.index("function showInspector"):html.index("function updateTimeline")]
        raw = re.findall(r"\$\{ev\.[a-z_]+\}", inspector) + re.findall(r"\+ ev\.[a-z_]+ \+", inspector)
        self.assertEqual(raw, [], f"fields inserted without esc(): {raw}")
        self.assertGreaterEqual(inspector.count("esc(ev."), 8, "control: the fields are passed through esc()")
        self.assertIn("function esc(", html)


if __name__ == "__main__":
    unittest.main()
