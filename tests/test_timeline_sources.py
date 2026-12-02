"""Case timeline sources: acoustic events and imported PROTECT alerts under strict clock-basis rules."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from tests.helpers import TempDatabaseCase  # noqa: E402  (before core.config)
from core.timebase import Timebase  # noqa: E402
from services.events import timeline_sources as TS  # noqa: E402
from storage import db_manager  # noqa: E402


def _ev(eid, case, sid, start, end, label, status="NOT_MEASURED_RULE_BASED_LABEL"):
    return {"event_id": eid, "investigation_id": case, "source_id": sid, "start_sec": start, "end_sec": end,
            "event_label": label, "confidence": None, "confidence_status": status, "is_impulse": 1}


class TimelineSourcesTests(TempDatabaseCase):
    def setUp(self):
        super().setUp()
        tmp = Path(self._saved_env["tmp_root"]).resolve()
        self.assertIn(tmp, Path(db_manager.MASTER_DB_PATH).resolve().parents, "isolated database")
        self.a = db_manager.create_investigation("Timeline A")["investigation_id"]
        self.b = db_manager.create_investigation("Timeline B")["investigation_id"]
        for sid, case in (("SRC-TL-ANC1", self.a), ("SRC-TL-ANC2", self.a), ("SRC-TL-REL", self.a),
                          ("SRC-TL-REL2", self.a), ("SRC-TL-B", self.b)):
            db_manager.save_source_record(sid, f"{sid}.wav", str(tmp / f"{sid}.wav"), "Audio", camera_id=f"CAM-{sid}",
                                          sha256_hash=sid[-1] * 64, investigation_id=case)
        db_manager.update_source_metadata("SRC-TL-ANC1", recorded_start="2026-11-20 10:00:00")
        db_manager.update_source_metadata("SRC-TL-ANC2", recorded_start="2026-11-20 10:00:05")
        db_manager.save_acoustic_events([
            _ev("AC-ANC1-AMB", self.a, "SRC-TL-ANC1", 0.0, 60.0, "AMBIENT_NOISE_FLOOR", "NOT_APPLICABLE"),
            _ev("AC-ANC1-001", self.a, "SRC-TL-ANC1", 10.0, 10.2, "GLASS_BREAK_OR_SHATTER_CANDIDATE"),
            _ev("AC-ANC2-001", self.a, "SRC-TL-ANC2", 6.0, 6.1, "IMPACT_OR_PERCUSSIVE_STRIKE"),   # abs 10:00:11
            _ev("AC-REL-001", self.a, "SRC-TL-REL", 10.0, 10.2, "FOOTSTEP_THUD_CANDIDATE"),
            _ev("AC-REL-002", self.a, "SRC-TL-REL", 12.2, 12.3, "UNCLASSIFIED_ACOUSTIC_TRANSIENT"),  # gap exactly 2.0
            _ev("AC-REL2-001", self.a, "SRC-TL-REL2", 10.0, 10.2, "FOOTSTEP_THUD_CANDIDATE"),
            _ev("AC-B-001", self.b, "SRC-TL-B", 10.0, 10.2, "GLASS_BREAK_OR_SHATTER_CANDIDATE"),
            _ev("AC-REL-XCASE", self.b, "SRC-TL-REL", 11.0, 11.1, "FOOTSTEP_THUD_CANDIDATE"),  # names other case
        ])
        for aid, cam, title, ts_str, ts_sec, case in (
            ("ALT-TL-A1", "CAM-LIVE-1", "Zone intrusion", "2026-11-20 10:00:10", 10.0, self.a),
            ("ALT-TL-A2", "SIM-CAM-2", "[SIMULATION] Loud impulse", "2026-11-21 08:30:00", 3.5, self.a),
            ("ALT-TL-B1", "CAM-LIVE-3", "Other case alert", "2026-11-20 10:00:10", 10.0, self.b),
            ("ALT-TL-NONE", "CAM-LIVE-4", "Never imported", "2026-11-20 10:00:10", 10.0, ""),
        ):
            db_manager.create_protect_alert(aid, f"EV-{aid}", cam, "RULE-02", "HIGH", title, "desc", ts_str, ts_sec)
            if case:
                with db_manager.get_db_connection() as conn:
                    conn.execute("UPDATE protect_alerts SET investigation_id = ? WHERE alert_id = ?", (case, aid))

    def _items(self, case):
        return {i.record_id: i for i in TS.collect_case_timeline(case).items}

    def test_anchored_vs_unanchored_acoustic_events(self):
        items = self._items(self.a)
        anc = items["AC-ANC1-001"]
        self.assertEqual(anc.clock_basis, TS.CLOCK_ANCHORED)
        self.assertEqual(anc.display_time, "2026-11-20 10:00:10.000")
        self.assertEqual(anc.anchor_start, "2026-11-20 10:00:00")
        self.assertEqual(anc.offset_sec, 10.0, "source-relative offset kept")
        self.assertEqual(anc.epistemic_class, "INFERRED")
        self.assertIn("No model confidence", anc.confidence_note)
        rel = items["AC-REL-001"]
        self.assertEqual(rel.clock_basis, TS.CLOCK_SOURCE_RELATIVE)
        self.assertIsNone(rel.display_time, "no absolute time without a verified start")
        self.assertEqual(rel.clock_group, "source:SRC-TL-REL")
        self.assertEqual(rel.original_time, {"start_sec": 10.0, "end_sec": 10.2})
        self.assertEqual(items["AC-REL-002"].epistemic_class, "ESTIMATED")
        amb = items["AC-ANC1-AMB"]
        self.assertFalse(amb.pairable)
        self.assertEqual(amb.epistemic_class, "ESTIMATED")

    def test_case_scope_excludes_other_cases_and_fails_closed(self):
        items = self._items(self.a)
        self.assertNotIn("AC-B-001", items, "another case's recording")
        self.assertNotIn("AC-REL-XCASE", items, "event row naming another case")
        self.assertTrue(any("another investigation" in n for n in TS.collect_case_timeline(self.a).notes))
        self.assertNotIn("ALT-TL-B1", items, "other case's alert")
        self.assertNotIn("ALT-TL-NONE", items, "alert never imported")
        self.assertIn("ALT-TL-B1", self._items(self.b))
        self.assertEqual(TS.collect_case_timeline("").items, [])
        self.assertEqual(TS.alert_items(""), [])
        self.assertEqual(TS.acoustic_items("")[0], [])

    def test_alert_times_preserved_and_never_merged(self):
        items = self._items(self.a)
        live, sim = items["ALT-TL-A1"], items["ALT-TL-A2"]
        self.assertEqual(live.original_time, {"timestamp_str": "2026-11-20 10:00:10", "timestamp_sec": 10.0})
        self.assertEqual(live.clock_basis, TS.CLOCK_PROTECT_PASS)
        self.assertIsNone(live.display_time, "pass wall clock is not presented as the event time")
        self.assertIsNone(live.offset_sec)
        self.assertFalse(live.pairable)
        self.assertIn("not necessarily the time of the event", live.uncertainty)
        self.assertEqual(live.confidence_note, "Rule-based candidate alert, not a confirmed incident.")
        self.assertFalse(live.is_simulation)
        self.assertTrue(sim.is_simulation)
        self.assertIn("SIMULATION", sim.uncertainty)
        # Alert pass time 10:00:10 equals the anchored glass-break time, yet nothing pairs with an alert.
        pairs = TS.co_occurrences(list(items.values()), window_sec=60.0)["pairs"]
        self.assertFalse([p for p in pairs if p["item_a"].startswith("alert:") or p["item_b"].startswith("alert:")])
        # Stored row untouched.
        row = db_manager.get_protect_alert_by_id("ALT-TL-A1")
        self.assertEqual((row["timestamp_str"], row["timestamp_sec"]), ("2026-11-20 10:00:10", 10.0))

    def test_co_occurrence_only_for_comparable_clocks(self):
        data = TS.collect_case_timeline(self.a)
        res = TS.co_occurrences(data.items, window_sec=2.0, timebase=data.timebase)
        got = {frozenset((p["item_a"], p["item_b"])): p for p in res["pairs"]}
        # Same recording, gap exactly at the window: paired (inclusive), shared clock.
        same = got[frozenset(("acoustic:AC-REL-001", "acoustic:AC-REL-002"))]
        self.assertEqual(same["clock_basis"], "shared-clock")
        self.assertAlmostEqual(same["gap_sec"], 2.0)
        self.assertEqual(same["relation"], "co-occurrence, not causation")
        # Both anchored: 10:00:10.0-10.2 and 10:00:11.0-11.1 -> gap 0.8 s.
        anc = got[frozenset(("acoustic:AC-ANC1-001", "acoustic:AC-ANC2-001"))]
        self.assertEqual(anc["clock_basis"], "anchored")
        self.assertAlmostEqual(anc["gap_sec"], 0.8, places=3)
        # Two unanchored recordings with identical offsets: never paired.
        self.assertNotIn(frozenset(("acoustic:AC-REL-001", "acoustic:AC-REL2-001")), got)
        # Anchored vs unanchored recording: never paired.
        self.assertFalse([k for k in got if "acoustic:AC-ANC1-001" in k and "acoustic:AC-REL-001" in k])
        # Baseline is never paired.
        self.assertFalse([k for k in got if "acoustic:AC-ANC1-AMB" in k])
        # Just below the gap: not paired.
        tight = TS.co_occurrences(data.items, window_sec=1.99, timebase=data.timebase)["pairs"]
        self.assertFalse([p for p in tight if {p["item_a"], p["item_b"]} ==
                          {"acoustic:AC-REL-001", "acoustic:AC-REL-002"}])
        # Without an explicit timebase the anchors carried by the items are used.
        self.assertEqual(len(TS.co_occurrences(data.items, window_sec=2.0)["pairs"]), len(res["pairs"]))

    def test_mixed_timezone_anchors_not_compared(self):
        db_manager.update_source_metadata("SRC-TL-ANC2", recorded_start="2026-11-20 10:00:05+05:30")
        data = TS.collect_case_timeline(self.a)
        pairs = TS.co_occurrences(data.items, window_sec=1e6, timebase=data.timebase)["pairs"]
        self.assertFalse([p for p in pairs if {p["item_a"], p["item_b"]} ==
                          {"acoustic:AC-ANC1-001", "acoustic:AC-ANC2-001"}])

    def test_import_ids_match_protect_and_graph(self):
        from services.evidence_graph.engine import _protect_import_ids as graph_ids
        from services.protect.protect_engine import _import_ids as protect_ids

        for aid in ("ALT-TL-A1", "ALT-X"):
            self.assertEqual(TS._protect_import_ids(aid), protect_ids(aid))
            self.assertEqual(TS._protect_import_ids(aid), graph_ids(aid))

    def test_timeline_page_renders_section(self):
        from streamlit.testing.v1 import AppTest

        at = AppTest.from_file(str(ROOT / "app.py"), default_timeout=180)
        at.session_state["active_investigation_id"] = self.a
        at.run()
        at.switch_page("ui/pages/event_timeline.py").run()
        self.assertEqual([e.value.splitlines()[0] for e in at.exception], [])
        self.assertIn("Alerts and acoustic events", [s.value for s in at.subheader])
        csv = " ".join(f.value.to_csv(index=False) for f in at.dataframe)
        self.assertIn("AC-ANC1-001", csv)
        self.assertIn("2026-11-20 10:00:10", csv)
        self.assertIn("ALT-TL-A1", csv)
        self.assertNotIn("ALT-TL-B1", csv, "other case's alert hidden")
        self.assertNotIn("AC-B-001", csv)
        self.assertTrue(any("co-occurrence, not causation" in f.value.to_csv(index=False) for f in at.dataframe))
        self.assertTrue(at.number_input(key=f"tl_sources_cooc_window_{self.a}"))

    def test_timeline_page_fails_closed_without_case(self):
        from streamlit.testing.v1 import AppTest

        at = AppTest.from_file(str(ROOT / "app.py"), default_timeout=180)
        at.run()
        at.switch_page("ui/pages/event_timeline.py").run()
        self.assertEqual([e.value.splitlines()[0] for e in at.exception], [])
        self.assertNotIn("Alerts and acoustic events", [s.value for s in at.subheader])
        self.assertFalse(at.dataframe)


if __name__ == "__main__":
    unittest.main()
