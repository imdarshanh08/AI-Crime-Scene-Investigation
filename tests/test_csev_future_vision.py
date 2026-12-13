"""CSEV — CCTV Sovereign Evidence Vault (Future Vision flagship, 2026-12-02): content correctness and page rendering.
CSEV is future-proposal content only; these tests check the content, not any CSEV software (none exists)."""
from __future__ import annotations

import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from tests.helpers import TempDatabaseCase  # noqa: E402

from streamlit.testing.v1 import AppTest  # noqa: E402

from ui.future_vision import content_csev as CS  # noqa: E402
from ui.future_vision import render as R  # noqa: E402
from ui.future_vision.content_advanced import ADVANCED  # noqa: E402
from ui.future_vision.content_anti_crime import ANTI_CRIME  # noqa: E402
from ui.future_vision.content_safety import SAFETY  # noqa: E402

COMPONENT_NAMES = [
    "CSEV-01 · Sovereign Encryption & Owner-Controlled Access", "CSEV-02 · Continuous Cloud Evidence Replication",
    "CSEV-03 · One-Hour Evidence Segmentation", "CSEV-04 · Cryptographic Recording Continuity",
    "CSEV-05 · Anti-Deletion & Recording Tamper Intelligence", "CSEV-06 · Advanced Digital Forensic Verification",
    "CSEV-07 · Investigator Evidence Retrieval & Secure Release"]


def text_of(item) -> str:
    parts = [item["purpose"], item["benefit"]] + item["intelligence"] + item["safeguards"] + item["metrics"]
    parts += [t for _, t in item["workflow"]]
    for _, lines in item.get("extra_sections", []):
        parts += lines
    return " ".join(parts)


class CsevContentTests(unittest.TestCase):
    def test_name_hierarchy_and_status(self):
        self.assertEqual(CS.NAME, "CSEV — CCTV Sovereign Evidence Vault")
        self.assertEqual(CS.HIERARCHY, "TRACE-AI SENTINEL → ANTI-CRIME → CCTV Evidence Persistence & Anti-Deletion "
                                       "Intelligence → CSEV — CCTV Sovereign Evidence Vault")
        self.assertEqual(CS.FLAGSHIP["part"], "anti_crime")
        self.assertEqual(CS.FLAGSHIP["status"], "Future proposal")
        self.assertIn("Research candidate", CS.FLAGSHIP["also"])
        self.assertIn("not implemented", CS.SCOPE_NOTE.lower())
        self.assertEqual(CS.PRINCIPLE, "Deleting a local recording should not mean destroying the evidence.")
        self.assertEqual(dict(CS.FOUR_CLAIMS)["Actual CSEV software"], "Not implemented")
        self.assertEqual(dict(CS.FOUR_CLAIMS)["Real-world CCTV validation"], "Not performed")

    def test_seven_components_with_full_structure(self):
        self.assertEqual([c["name"] for c in CS.COMPONENTS], COMPONENT_NAMES)
        for c in CS.COMPONENTS:
            self.assertTrue(c["hierarchy"].startswith(CS.HIERARCHY))
            self.assertNotEqual(c["status"], "Existing foundation")
            self.assertTrue(any(k == "H" for k, _ in c["workflow"]), c["name"])
            for f in ("technologies", "safeguards", "metrics", "environments", "intelligence"):
                self.assertTrue(c[f], f"{c['name']}: {f}")
            html_out = R.detail_html(c)
            self.assertEqual(html_out.count('class="fv-step'), len(c["workflow"]) + sum(len(s["workflow"]) for s in c["subs"]))

    def test_micro_segments_are_sent_before_the_hour_is_packaged(self):
        steps = [t for _, t in CS.COMPONENTS[2]["workflow"]]
        first_a = next(i for i, t in enumerate(steps) if "Layer A" in t)
        first_b = next(i for i, t in enumerate(steps) if "Layer B" in t)
        self.assertLess(first_a, first_b)
        self.assertIn("every few seconds", steps[first_a])
        arch = [t for _, t in CS.ARCHITECTURE]
        order = ["CCTV cameras / NVR", "Authenticated recording gateway", "Encryption and camera identity",
                 "Continuous micro-segment transmission", "CSEV cloud evidence vault", "One-hour evidence packaging",
                 "Hashing + signatures + continuity verification", "Retention-locked independent preservation",
                 "Anti-deletion & tamper intelligence", "Owner-controlled access authorisation",
                 "Authorised investigator retrieval", "TRACE-AI INVESTIGATE + Digital Forensics"]
        self.assertEqual([next(i for i, t in enumerate(arch) if t.startswith(o)) for o in order], list(range(12)))
        self.assertIn("alongside", CS.PARALLEL_NOTE)
        self.assertIn("No container", " ".join(CS.COMPONENTS[2]["safeguards"]))

    def test_timeline_marks_gaps_truthfully(self):
        self.assertEqual([r[0] for r in CS.TIMELINE], ["09:00–10:00", "10:00–11:00", "11:00–12:00", "12:00–13:00"])
        for _, cells, _ in CS.TIMELINE:
            self.assertEqual(len(cells), 60)
        last = CS.TIMELINE[-1]
        self.assertIn("M", last[1])
        self.assertIn("NOT sealed", last[2])
        self.assertIn("not labelled tampering", dict(CS.TIMELINE_LEGEND)["M"])
        out = R.timeline_html("Camera 17", CS.TIMELINE, CS.TIMELINE_LEGEND)
        self.assertEqual(out.count("<i class=\"fv-c-"), 240 + len(CS.TIMELINE_LEGEND))

    def test_five_scenarios_and_offline_honesty(self):
        self.assertEqual([s[0] for s in CS.SCENARIOS], [
            "Scenario A — Local CCTV Deletion", "Scenario B — Camera Destruction", "Scenario C — Footage Trimming",
            "Scenario D — Internet Disconnection", "Scenario E — Cloud Deletion Attempt"])
        for _, _, steps in CS.SCENARIOS:
            self.assertTrue(any(k == "H" for k, _ in steps))
        d = " ".join(t for _, t in CS.SCENARIOS[3][2])
        self.assertIn("NOT yet preserved off-site", d)
        self.assertIn("NOT yet preserved off-site", dict(CS.UPLOAD_STATUSES)["Local buffer active"])
        self.assertEqual(len(CS.UPLOAD_STATUSES), 10)
        self.assertIn("footage not yet uploaded is NOT preserved off-site", " ".join(CS.COMPONENTS[1]["safeguards"]))

    def test_owner_authority_and_delegated_recovery(self):
        self.assertEqual(CS.AUTHORITY[0][1], "Organisation CEO / designated owner authority")
        self.assertIn("No automatic access", CS.AUTHORITY[4][2])
        rules = " ".join(CS.AUTHORITY_RULES)
        for phrase in ("must not be the only possible recovery authority", "dual-control", "single compromised account",
                       "succession", "emergency/legal access", "does not automatically receive the ability to decrypt"):
            self.assertIn(phrase, rules)

    def test_encryption_is_not_confused_with_deletion_protection(self):
        rows = dict(CS.ENCRYPTION_VS_DELETION)
        self.assertIn("does not stop anyone from deleting", rows["Encryption (CSEV-01)"])
        self.assertIn("deletion", " ".join(rows.values()).lower())
        self.assertIn("does not prevent deletion", " ".join(CS.COMPONENTS[0]["safeguards"]))

    def test_forensic_limitations_and_no_accusation(self):
        s = " ".join(CS.COMPONENTS[5]["safeguards"])
        for phrase in ("hash mismatch proves two bitstreams differ", "Re-encoding naturally changes hashes",
                       "not guaranteed to identify every modification", "Without an independent original",
                       "technical findings"):
            self.assertIn(phrase, s)
        self.assertIn("six workstations", CS.COMPONENTS[5]["purpose"])
        self.assertIn("never automatically as criminal tampering", " ".join(CS.COMPONENTS[3]["safeguards"]))
        self.assertIn("No automatic accusation", " ".join(CS.COMPONENTS[4]["safeguards"]))
        self.assertEqual(len(CS.COMPONENTS[4]["intelligence"]), 18)

    def test_storage_plan_uses_explicit_assumptions(self):
        one = CS.storage_plan(1)
        # (2.0 + 0.064) Mbps × 86 400 s / 8 = 22.29 GB/day, +2 % overhead = 22.74 GB/day
        self.assertAlmostEqual(one["gb_day_per_camera"], 2.064e6 * 86400 / 8 / 1e9 * 1.02, places=6)
        self.assertAlmostEqual(one["stored_tb"], one["upload_gb_day"] * 30 * 2 / 1000, places=6)
        self.assertEqual([r["cameras"] for r in CS.PLAN_ROWS], [1, 10, 50, 100])
        hundred = CS.PLAN_ROWS[-1]
        self.assertAlmostEqual(hundred["upload_gb_day"], one["upload_gb_day"] * 100, places=4)
        self.assertAlmostEqual(hundred["provisioned_mbps"], hundred["sustained_mbps"] * 1.25, places=6)
        notes = " ".join(CS.ASSUMPTION_NOTES)
        for phrase in ("2.0 Mbps", "24 hours", "30 days", "2 stored copies", "Prices are NOT assumed"):
            self.assertIn(phrase, notes)

    def test_safeguards_cover_law_and_prohibitions(self):
        s = " ".join(v for _, v in CS.SAFEGUARDS)
        for phrase in ("Digital Personal Data Protection Act, 2023", "subject to legal review", "dual approval",
                       "No unauthorised interception", "no automatic external law-enforcement dispatch",
                       "no automatic accusation", "legal preservation holds"):
            self.assertIn(phrase.lower(), s.lower())
        self.assertEqual(len(CS.TECHNOLOGIES), 15)
        self.assertEqual(len(CS.CRITERIA), 13)

    def test_existing_innovations_untouched(self):
        self.assertEqual((len(ANTI_CRIME), len(SAFETY), len(ADVANCED)), (5, 18, 15))
        self.assertNotIn("CSEV", [i["id"] for i in ANTI_CRIME + SAFETY + ADVANCED])


class CsevPageTests(TempDatabaseCase):
    def _open(self):
        at = AppTest.from_file(str(ROOT / "app.py"), default_timeout=120)
        at.run()
        at.switch_page("ui/pages/future_vision.py").run()
        self.assertEqual([x.value for x in at.exception], [])
        return at

    def test_flagship_renders_once_with_components_and_diagrams(self):
        at = self._open()
        self.assertEqual(len(at.tabs), 8)
        blobs = " ".join(el.value for el in at.get("html"))
        self.assertGreaterEqual(blobs.count('class="fv-wrap fv-flag"'), 2)
        self.assertIn(R.e(CS.NAME), blobs)
        self.assertIn('aria-label="Workflow: CSEV architecture"', blobs)
        self.assertIn("Illustrative one-hour evidence timeline", blobs)
        for name, _, _ in CS.SCENARIOS:
            self.assertIn(f'aria-label="Workflow: {R.e(name)}"', blobs)
        csev_buttons = [b.label for b in at.button if b.key and b.key.startswith("fv_csev_open_")]
        self.assertEqual(csev_buttons, [f"Open: {n}" for n in COMPONENT_NAMES])
        # 38 existing SENTINEL/ADVANCED + 9 Pillar 01-05 new proposed items = 47 unique cards (no duplicate CSEV)
        self.assertEqual(len([b for b in at.button if b.key and b.key.startswith("fv_open_")]), 47)

    def test_inline_components_and_search(self):
        at = self._open()
        at.toggle(key="fv_csev_inline").set_value(True).run()
        blobs = " ".join(el.value for el in at.get("html"))
        for n in COMPONENT_NAMES:
            self.assertIn(f"<h2>{R.e(n)}</h2>", blobs)
        at.text_input(key="fv_search").set_value("trimmed").run()
        self.assertEqual([b.label for b in at.button if b.key and b.key.startswith("fv_csev_open_")],
                         ["Open: CSEV-05 · Anti-Deletion & Recording Tamper Intelligence",
                          "Open: CSEV-06 · Advanced Digital Forensic Verification"])
        at.text_input(key="fv_search").set_value("FOODBRIDGE").run()
        self.assertEqual([b for b in at.button if b.key and b.key.startswith("fv_csev_open_")], [])

    def test_calculator_reports_without_assuming_prices(self):
        at = self._open()
        at.number_input(key="fv_csev_calc_cams").set_value(50).run()
        self.assertEqual([x.value for x in at.exception], [])
        self.assertTrue(any("no price is assumed" in c.value for c in at.caption))


if __name__ == "__main__":
    unittest.main()
