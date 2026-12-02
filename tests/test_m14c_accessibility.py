"""UI-A11Y: static WCAG 2.1 AA checks that code can show, and the Settings page with a selected case.

Contrast (1.4.3), moving content (2.2.2), use of colour (1.4.1) and text alternatives (1.1.1). A
browser and screen-reader review was not possible in this environment; see the ledger (UI-A11Y).
"""
from __future__ import annotations

import ast
import json
import re
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from tests.helpers import TempDatabaseCase  # noqa: E402  (must come before core.config)

from streamlit.testing.v1 import AppTest  # noqa: E402

from storage import db_manager  # noqa: E402

UI_FILES = [ROOT / "app.py"] + sorted((ROOT / "ui").rglob("*.py"))
BACKGROUNDS = {"page": "#050914", "panel": "#0d172a"}


def _luminance(hexcol: str) -> float:
    hexcol = hexcol.lstrip("#")
    if len(hexcol) == 3:
        hexcol = "".join(c * 2 for c in hexcol)
    chans = []
    for i in (0, 2, 4):
        c = int(hexcol[i:i + 2], 16) / 255
        chans.append(c / 12.92 if c <= 0.04045 else ((c + 0.055) / 1.055) ** 2.4)
    return 0.2126 * chans[0] + 0.7152 * chans[1] + 0.0722 * chans[2]


def contrast(a: str, b: str) -> float:
    hi, lo = sorted((_luminance(a), _luminance(b)), reverse=True)
    return (hi + 0.05) / (lo + 0.05)


class StaticAccessibilityTests(unittest.TestCase):
    def test_contrast_helper_matches_known_values(self):
        self.assertAlmostEqual(contrast("#000000", "#ffffff"), 21.0, places=2)
        self.assertAlmostEqual(contrast("#777777", "#ffffff"), 4.48, places=2)

    def test_text_colours_meet_aa_contrast_on_page_and_panels(self):
        low = []
        for f in UI_FILES:
            for n, line in enumerate(f.read_text(encoding="utf-8").splitlines(), 1):
                for m in re.finditer(r"(?<![-\w])color\s*:\s*(#[0-9a-fA-F]{6}|#[0-9a-fA-F]{3})\b", line):
                    worst = min(contrast(m.group(1), bg) for bg in BACKGROUNDS.values())
                    if worst < 4.5:
                        low.append(f"{f.relative_to(ROOT)}:{n} {m.group(1)} {worst:.2f}:1")
        theme = (ROOT / "ui" / "theme.py").read_text(encoding="utf-8")
        for name, col in re.findall(r"--(text-[a-z]+):\s*(#[0-9a-fA-F]{6})", theme):
            worst = min(contrast(col, bg) for bg in BACKGROUNDS.values())
            if worst < 4.5:
                low.append(f"--{name} {col} {worst:.2f}:1")
        self.assertEqual(low, [])

    def test_no_endless_animation_and_reduced_motion_is_respected(self):
        endless = [f"{f.relative_to(ROOT)}" for f in UI_FILES
                   if re.search(r"animation\s*:[^;\n]*\binfinite\b", f.read_text(encoding="utf-8"))]
        self.assertEqual(endless, [])
        self.assertIn("prefers-reduced-motion: reduce", (ROOT / "ui" / "theme.py").read_text(encoding="utf-8"))

    def test_every_image_has_a_text_alternative(self):
        missing = []
        for f in UI_FILES:
            source = f.read_text(encoding="utf-8")
            for node in ast.walk(ast.parse(source)):
                if isinstance(node, ast.Call) and getattr(node.func, "attr", None) == "image":
                    if "caption" not in {k.arg for k in node.keywords} and len(node.args) < 2:
                        missing.append(f"{f.relative_to(ROOT)}:{node.lineno}")
            for n, line in enumerate(source.splitlines(), 1):
                if "<img" in line and "alt=" not in line:
                    missing.append(f"{f.relative_to(ROOT)}:{n} <img>")
        self.assertEqual(missing, [])


class GraphStatusCueTests(TempDatabaseCase):
    STATUSES = ("Approved", "Rejected", "Flagged", "Pending")

    def setUp(self):
        super().setUp()
        self.case = db_manager.create_investigation("A11y Graph Case")["investigation_id"]
        db_manager.save_source_record("SRC-A11Y", "a.mp4", "a.mp4", "CCTV", camera_id="CAM-A11Y",
                                      sha256_hash="ef" * 32, investigation_id=self.case)
        for i, status in enumerate(self.STATUSES):
            db_manager.save_observation({
                "Observation ID": f"OBS-A11Y-{status}", "Modality": "CCTV", "Source": "a.mp4", "Source ID": "SRC-A11Y",
                "Camera ID": "CAM-A11Y", "Timestamp": f"00:0{i}", "Timestamp (seconds)": float(i), "Object": "person",
                "Track ID": "", "Confidence": 0.9, "Bounding Box": "[1, 1, 9, 9]", "Observation": f"person {status}",
                "Review Status": status})

    def _graph(self):
        from services.evidence_graph.engine import build_evidence_graph, load_case_data

        return build_evidence_graph(load_case_data(investigation_id=self.case))

    def test_review_status_is_shown_by_line_style_not_only_colour(self):
        from services.evidence_graph.visualization import STATUS_BORDER_STYLE, render_graph_html
        from ui.components_graph.cytoscape_viewer import render_cytoscape_graph_html

        eg = self._graph()
        html = render_cytoscape_graph_html(eg, list(eg.graph.nodes))
        elements = json.loads(re.search(r"const ELEMENTS = (.*);\n", html).group(1).replace("<\\/", "</"))
        styles = {}
        for node in elements["nodes"]:
            status = eg.graph.nodes[node["data"]["id"]].get("status")
            if status in self.STATUSES:
                styles[status] = node["data"]["border_style"]
        self.assertEqual(set(styles), set(self.STATUSES), "control: one node per status")
        self.assertEqual(styles, {s: STATUS_BORDER_STYLE[s] for s in self.STATUSES})
        self.assertEqual(len(set(styles.values())), 4, "four statuses, four line styles")
        self.assertIn("'border-style': 'data(border_style)'", html)
        legacy = render_graph_html(eg, list(eg.graph.nodes))
        self.assertIn('"borderDashes": [8, 4]', legacy)
        self.assertIn('"borderDashes": [2, 4]', legacy)


class SettingsPageTests(TempDatabaseCase):
    def test_settings_page_renders_for_a_selected_case(self):
        case = db_manager.create_investigation("Settings Case")["investigation_id"]
        for x in ("1", "2"):
            db_manager.save_source_record(f"SRC-ST{x}", f"s{x}.mp4", f"s{x}.mp4", "CCTV", camera_id=f"CAM-ST{x}",
                                          sha256_hash=x * 64, investigation_id=case)
        at = AppTest.from_file(str(ROOT / "app.py"), default_timeout=180)
        at.session_state["active_investigation_id"] = case
        at.run()
        at.switch_page("ui/pages/settings.py").run()
        self.assertEqual([e.value.split("\n")[0] for e in at.exception], [])
        self.assertIn("Camera transit windows", [h.value for h in at.subheader])


if __name__ == "__main__":
    unittest.main()
