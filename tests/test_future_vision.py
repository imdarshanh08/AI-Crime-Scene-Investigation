"""Future Vision section (2026-12-02): content completeness against the owner's brief and the three PDFs, status
discipline, separation of the community-assistance concepts, HTML escaping, and the page rendering in the app."""
from __future__ import annotations

import copy
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from tests.helpers import TempDatabaseCase  # noqa: E402

from streamlit.testing.v1 import AppTest  # noqa: E402

from ui.future_vision import content_pillars as CP  # noqa: E402
from ui.future_vision import content_shared as SH  # noqa: E402
from ui.future_vision import render as R  # noqa: E402
from ui.future_vision.content_advanced import ADVANCED  # noqa: E402
from ui.future_vision.content_anti_crime import ANTI_CRIME  # noqa: E402
from ui.future_vision.content_safety import SAFETY  # noqa: E402
from ui.future_vision.model import STATUSES  # noqa: E402

ITEMS = ANTI_CRIME + SAFETY + ADVANCED
ALL_PILLAR_ITEMS = ITEMS + [CP.EMBEDDED_FLAGSHIP] + CP.PILLAR_ITEMS
NAMES = {i["name"] for i in ITEMS}
ALL_NAMES = {i["name"] for i in ALL_PILLAR_ITEMS}

REQUIRED = {
    "anti_crime": ["Neighbourhood Intelligence Network (NIN)", "Personal Asset & Vehicle Protection",
                   "Warehouse & Enterprise Asset Protection", "Shared Security Intelligence Network",
                   "Crime-Pattern & Incident Correlation"],
    "safety": ["Smart Home & Child Safety", "Elderly Safety", "Pet & Visitor Safety", "Child or Pet Left in a Parked Vehicle",
               "Home, Fire, Gas, Water & Environmental Hazard Intelligence", "Pool & Playground Safety",
               "Community Emergency Intelligence", "Crowd Safety & Flow Intelligence",
               "Ambulance & Emergency-Resource Coordination", "Women's Safety — User-Controlled SOS",
               "Mobile Community Assist", "Neighbour-to-Neighbour Help Network",
               "FOODBRIDGE — Community Food Assistance Intelligence", "School Transportation Safety",
               "Road & Public-Space Safety", "Industrial, Construction & Workplace Safety",
               "Wildlife & Biological Hazard Intelligence", "Water Leakage & Flood Intelligence"],
    "advanced": ["Advanced FIND — Visual, Language & Reference-Image Search",
                 "Detection, Tracking & Anonymous Cross-Camera Association", "CCTV Crime Intelligence & Model Training",
                 "Advanced CCTV Settings & Camera Management", "Advanced Digital Forensics — Video",
                 "Advanced Image Forensics", "Advanced Audio Intelligence & Acoustic Forensics",
                 "Evidence Graph & Investigative Network Analysis", "Spatial Intelligence & Geographical Map",
                 "Hybrid 3D Incident Reconstruction", "PROTECT Live Intelligence & Alert Operations Centre",
                 "Investigator AI Assistant & Case-Aware Retrieval",
                 "AI Benchmarking, Dataset Governance & Model Lifecycle", "Platform Architecture, Security & Reliability",
                 "INVESTIGATE — Full Evidence & Case Lifecycle"],
}
FOUNDATIONS = ["Event Intelligence Engine", "Risk and Severity Engine", "Alert Operations Centre",
               "Geospatial & Floor-Plan Engine", "Sensor Registry & Fusion", "Voice Alert Engine",
               "Mobile & Responder Layer", "Evidence & Audit Foundation", "Model Registry & Governance"]


def by_name(name):
    return next(i for i in ITEMS if i["name"] == name)


class ContentCompletenessTests(unittest.TestCase):
    def test_every_named_innovation_is_present_in_its_part(self):
        for part, names in REQUIRED.items():
            for n in names:
                self.assertIn(n, NAMES)
                self.assertEqual(by_name(n)["part"], part, n)
        self.assertEqual(len(ITEMS), sum(len(v) for v in REQUIRED.values()))
        self.assertEqual(len({i["id"] for i in ITEMS}), len(ITEMS))

    def test_every_innovation_has_the_eleven_part_structure_and_a_human_step(self):
        for i in ITEMS:
            for f in ("name", "hierarchy", "status", "purpose", "environments", "intelligence", "workflow",
                      "technologies", "benefit", "safeguards", "metrics"):
                self.assertTrue(i[f], f"{i['name']}: {f}")
            self.assertIn(i["status"], STATUSES)
            self.assertGreaterEqual(len(i["workflow"]), 4)
            self.assertTrue(any(k == "H" for k, _ in i["workflow"]), i["name"])
            for s in i["subs"]:
                self.assertTrue(any(k == "H" for k, _ in s["workflow"]), s["name"])

    def test_sentinel_missions_and_shared_foundations(self):
        self.assertEqual([f["name"] for f in SH.FOUNDATIONS], FOUNDATIONS)
        for f in SH.FOUNDATIONS:
            self.assertTrue(any(k == "H" for k, _ in f["workflow"]))
        self.assertEqual(len(SH.SHARED_INTELLIGENCE), 16)
        self.assertIn("not a third mission", SH.INTRO)
        self.assertEqual(len(SH.ROADMAP_STAGES), 5)
        self.assertEqual(len(SH.SENSOR_DIMENSIONS), 10)
        self.assertIn("use-case dependent", SH.SENSOR_CONCLUSION)
        self.assertTrue(any(k == "H" for k, _ in SH.SENSOR_RESEARCH_WORKFLOW))

    def test_three_community_assistance_concepts_are_separate(self):
        mca, n2n, food = (by_name("Mobile Community Assist"), by_name("Neighbour-to-Neighbour Help Network"),
                          by_name("FOODBRIDGE — Community Food Assistance Intelligence"))
        self.assertEqual(len({mca["id"], n2n["id"], food["id"]}), 3)
        self.assertEqual(len({tuple(mca["workflow"]), tuple(n2n["workflow"]), tuple(food["workflow"])}), 3)
        self.assertEqual([t for _, t in n2n["workflow"]], [
            "Resident submits an assistance request", "Verify membership, consent and eligibility",
            "Identify nearby opted-in neighbours", "Notify eligible neighbours", "A responder accepts the request",
            "Show directions and assistance status", "Complete the request, expire it or escalate to professional assistance"])
        self.assertEqual(len(food["workflow"]), 8)
        self.assertIn("A volunteer observes a possible need", [t for _, t in food["workflow"]])
        joined = " ".join(food["safeguards"]).lower()
        for banned in ("homeless or hungry", "facial recognition", "cross-camera tracking", "vulnerability profiles",
                       "exact location", "decline"):
            self.assertIn(banned, joined)
        self.assertIn("never decides", food["purpose"])

    def test_corrections_and_status_discipline(self):
        self.assertNotIn("Mr. Shadow", " ".join(NAMES))
        a2 = by_name("Personal Asset & Vehicle Protection")
        self.assertTrue(any("Normal Monitoring" in x and "NOT finalized" in x for x in a2["not_finalized"]))
        self.assertFalse(any("Normal Monitoring" in x for x in a2["intelligence"]))
        self.assertIn("not finding a lost phone", " ".join(
            by_name("Advanced FIND — Visual, Language & Reference-Image Search")["intelligence"]).lower())
        protect = by_name("PROTECT Live Intelligence & Alert Operations Centre")
        self.assertIn("already exists", protect["foundation_note"])
        self.assertIn("ROXANNE-inspired, not an equivalent", " ".join(
            s["purpose"] for s in by_name("Advanced Audio Intelligence & Acoustic Forensics")["subs"]))
        self.assertTrue(any("dispatch" in s.lower() and "authorization" in s.lower()
                            for s in by_name("Ambulance & Emergency-Resource Coordination")["safeguards"]))
        forensics = " ".join(by_name("Advanced Digital Forensics — Video")["safeguards"])
        self.assertIn("does not independently prove", forensics)
        for i in SAFETY + ANTI_CRIME:     # no SENTINEL capability may claim to exist
            self.assertNotEqual(i["status"], "Existing foundation", i["name"])
        wildlife = " ".join(by_name("Wildlife & Biological Hazard Intelligence")["safeguards"]).lower()
        self.assertIn("no claim of guaranteed animal detection", wildlife)

    def test_rendering_escapes_text(self):
        evil = copy.deepcopy(by_name("Elderly Safety"))
        evil["name"] = '<img src=x onerror="alert(1)">'
        evil["purpose"] = "<script>alert(1)</script>"
        html_out = R.detail_html(evil) + R.card_html(evil)
        self.assertNotIn("<img src=x", html_out)
        self.assertNotIn("<script>", html_out)
        self.assertIn("&lt;script&gt;", html_out)

    def test_workflow_diagram_labels_every_step_kind_in_text(self):
        out = R.workflow_html(by_name("FOODBRIDGE — Community Food Assistance Intelligence")["workflow"], "t")
        self.assertEqual(out.count('class="fv-step'), 8)
        self.assertIn("HUMAN DECISION", out)
        self.assertIn("Step 8:", out)


class FutureVisionPageTests(TempDatabaseCase):
    def _open(self):
        at = AppTest.from_file(str(ROOT / "app.py"), default_timeout=120)
        at.run()
        at.switch_page("ui/pages/future_vision.py").run()
        self.assertEqual([x.value for x in at.exception], [])
        return at

    def test_page_is_registered_and_renders_all_sections(self):
        self.assertIn('"ui/pages/future_vision.py"', (ROOT / "app.py").read_text(encoding="utf-8"))
        at = self._open()
        self.assertEqual([t.label for t in at.tabs], [
            "Overview",
            "Pillar 01 · Intelligent Hardware",
            "Pillar 02 · Distributed Intelligence",
            "Pillar 03 · Evidence Sovereignty",
            "Pillar 04 · Resilient & Responsible",
            "Pillar 05 · Impact, AGRI-FIND & SENTINEL",
            "Foundations & Research",
            "Roadmap",
        ])
        opens = [b for b in at.button if b.key and b.key.startswith("fv_open_")]
        self.assertEqual(len(opens), len(ALL_PILLAR_ITEMS))
        self.assertEqual({b.label for b in opens}, {f"Open: {n}" for n in ALL_NAMES})
        html_blobs = " ".join(el.value for el in at.get("html"))
        self.assertGreaterEqual(html_blobs.count("<img "), 11)
        self.assertIn("PROPOSED FUTURE DEVELOPMENT", html_blobs)
        self.assertIn("AI-EMBEDDED INTELLIGENT CCTV", html_blobs)
        self.assertIn("Pending Owner Brief Recovery", html_blobs)

    def test_search_filters_the_cards(self):
        at = self._open()
        at.text_input(key="fv_search").set_value("FOODBRIDGE").run()
        opens = [b.label for b in at.button if b.key and b.key.startswith("fv_open_")]
        self.assertEqual(opens, ["Open: FOODBRIDGE — Community Food Assistance Intelligence"])

    def test_inline_details_render_every_safety_innovation(self):
        at = self._open()
        at.toggle(key="fv_inline_safety").set_value(True).run()
        self.assertEqual([x.value for x in at.exception], [])
        html_blobs = " ".join(el.value for el in at.get("html"))
        for i in SAFETY:
            self.assertIn(f"<h2>{R.e(i['name'])}</h2>", html_blobs, i["name"])

    def test_page_reads_and_writes_no_data(self):
        src = (ROOT / "ui" / "pages" / "future_vision.py").read_text(encoding="utf-8")
        for forbidden in ("db_manager", "sqlite", "requests", "open(", "subprocess"):
            self.assertNotIn(forbidden, src)


if __name__ == "__main__":
    unittest.main()
