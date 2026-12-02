"""Isolated Phase 2.1 regression tests for all audit-identified defects."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from tests.helpers import TempDatabaseCase, obs


class GlobalAccessAndScopeTests(TempDatabaseCase):
    def test_unscoped_and_invalid_queries_return_empty(self):
        from services.evidence_graph.engine import load_case_data
        from storage import db_manager

        case_a = db_manager.create_investigation("Case A")["investigation_id"]
        db_manager.save_source_record(
            source_id="SRC-A", source_name="a.mp4", file_path="a.mp4",
            modality="CCTV", camera_id="CAM-A", sha256_hash="aaa", investigation_id=case_a,
        )
        oa = obs("OBS-A", "SRC-A", "CAM-A", 1.0, track="T1")
        oa["Investigation ID"] = case_a
        db_manager.save_observation(oa)

        # Unscoped returns empty
        unscoped = load_case_data()
        self.assertEqual(unscoped.sources, [])
        self.assertTrue(unscoped.observations.empty)

        # Invalid investigation ID / missing source ID returns empty
        bad_case = load_case_data(investigation_id="INV-DOES-NOT-EXIST")
        self.assertEqual(bad_case.sources, [])
        self.assertTrue(bad_case.observations.empty)

        bad_src = load_case_data(source_id="SRC-MISSING")
        self.assertEqual(bad_src.sources, [])
        self.assertTrue(bad_src.observations.empty)

        # Valid case A returns only case A
        ok_a = load_case_data(investigation_id=case_a)
        self.assertEqual([s["source_id"] for s in ok_a.sources], ["SRC-A"])

    def test_ui_pages_never_enable_allow_global(self):
        for rel in (
            "ui/pages/evidence_graph.py",
            "ui/pages/dashboard.py",
            "ui/pages/incident_reconstruction.py",
            "ui/pages/reports.py",
            "ui/pages/repository.py",
        ):
            src = (ROOT / rel).read_text(encoding="utf-8")
            self.assertNotIn("allow_global", src, f"{rel} must never pass allow_global")
            self.assertIn("active_investigation_id", src, f"{rel} must read active_investigation_id")


class CrossCameraTransitTests(unittest.TestCase):
    def test_transit_requires_verified_sync_and_configured_window(self):
        from services.correlation.track_association import _timing
        from services.evidence_graph.engine import build_evidence_graph
        from core.timebase import Timebase
        from tests.test_evidence_graph import association, scenario

        # 1. Unconfigured window in _timing returns ok=None (never True)
        tb = Timebase.from_sources([
            {"source_id": "srcA", "recorded_start": "2026-11-06 14:30:00"},
            {"source_id": "srcB", "recorded_start": "2026-11-06 14:30:10"},
        ])
        unconf = _timing(
            tb,
            {"source_id": "srcA", "t_start": 0.0, "t_end": 2.0},
            {"source_id": "srcB", "t_start": 0.0, "t_end": 2.0},
            {"min_seconds": 0.0, "max_seconds": 300.0, "overlapping_views": 0, "configured": False},
        )
        self.assertIsNone(unconf["ok"])

        conf = _timing(
            tb,
            {"source_id": "srcA", "t_start": 0.0, "t_end": 2.0},
            {"source_id": "srcB", "t_start": 0.0, "t_end": 2.0},
            {"min_seconds": 5.0, "max_seconds": 30.0, "overlapping_views": 0, "configured": True},
        )
        self.assertTrue(conf["ok"])

        # 2. Approved + ASSUMED / UNKNOWN / NOT_SYNCHRONIZED / unconfigured -> POSSIBLY_SAME_OBJECT
        for sync_status, basis, reasoning in (
            ("", "anchored", "configured transit window 5-30s satisfied"),
            ("NOT_SYNCHRONIZED", "anchored", "configured transit window 5-30s satisfied"),
            ("", "", "unknown"),
            ("VERIFIED_SYNCHRONIZED", "anchored", "default window"),
        ):
            data = scenario(associations=[association("srcA", "CAM-01-T1-backpack", "srcB", "CAM-02-T7-backpack", status="Approved")])
            for s in data.sources:
                if sync_status:
                    s["sync_status"] = sync_status
            data.track_associations.loc[0, "time_basis"] = basis
            data.track_associations.loc[0, "reasoning"] = reasoning
            eg = build_evidence_graph(data)
            crossed = [d for _, _, d in eg.graph.edges(data=True) if d["relation"] == "CROSSED_CAMERA"]
            self.assertEqual(crossed, [], f"Should not emit CROSSED_CAMERA for {sync_status}/{basis}/{reasoning}")

        # 3. Temporal overlap (order="overlaps") -> POSSIBLY_SAME_OBJECT even if Approved + VERIFIED_SYNCHRONIZED
        data_ov = scenario(associations=[association("srcA", "CAM-01-T1-backpack", "srcB", "CAM-02-T7-backpack",
                                                     order="overlaps", status="Approved")])
        for s in data_ov.sources:
            s["sync_status"] = "VERIFIED_SYNCHRONIZED"
        eg_ov = build_evidence_graph(data_ov)
        self.assertEqual([d for _, _, d in eg_ov.graph.edges(data=True) if d["relation"] == "CROSSED_CAMERA"], [])

        # 4. Full valid transit -> CROSSED_CAMERA
        data_ok = scenario(associations=[association("srcA", "CAM-01-T1-backpack", "srcB", "CAM-02-T7-backpack", status="Approved")])
        for s in data_ok.sources:
            s["sync_status"] = "VERIFIED_SYNCHRONIZED"
        eg_ok = build_evidence_graph(data_ok)
        crossed_ok = [d for _, _, d in eg_ok.graph.edges(data=True) if d["relation"] == "CROSSED_CAMERA"]
        self.assertEqual(len(crossed_ok), 1)
        self.assertEqual(crossed_ok[0]["sync_state"], "VERIFIED_SYNCHRONIZED")


class ConfidenceSemanticsTests(TempDatabaseCase):
    def test_four_confidence_states_round_trip_and_preserve_zero(self):
        from storage import db_manager

        case_id = db_manager.create_investigation("Confidence Case")["investigation_id"]
        db_manager.save_source_record(
            source_id="AUD-CONF", source_name="a.wav", file_path="a.wav",
            modality="Audio", camera_id="MIC-1", sha256_hash="h1", investigation_id=case_id,
        )
        db_manager.save_acoustic_events([
            {"event_id": "AC-ZERO", "investigation_id": case_id, "source_id": "AUD-CONF",
             "start_sec": 0.0, "end_sec": 1.0, "event_label": "SILENCE_TEST", "confidence": 0.0},
            {"event_id": "AC-UNAVAIL", "investigation_id": case_id, "source_id": "AUD-CONF",
             "start_sec": 1.0, "end_sec": 2.0, "event_label": "TEST_1", "confidence": None, "confidence_status": "UNAVAILABLE"},
            {"event_id": "AC-NOTCALC", "investigation_id": case_id, "source_id": "AUD-CONF",
             "start_sec": 2.0, "end_sec": 3.0, "event_label": "TEST_2", "confidence": None, "confidence_status": "NOT_CALCULATED"},
            {"event_id": "AC-NOTAPP", "investigation_id": case_id, "source_id": "AUD-CONF",
             "start_sec": 3.0, "end_sec": 4.0, "event_label": "AMBIENT_NOISE_FLOOR", "confidence": None, "confidence_status": "NOT_APPLICABLE"},
        ])
        by_id = {e["event_id"]: e for e in db_manager.get_acoustic_events(source_id="AUD-CONF")}
        self.assertEqual(by_id["AC-ZERO"]["confidence"], 0.0)
        self.assertEqual(by_id["AC-ZERO"]["confidence_status"], "AVAILABLE")
        self.assertIsNone(by_id["AC-UNAVAIL"]["confidence"])
        self.assertEqual(by_id["AC-UNAVAIL"]["confidence_status"], "UNAVAILABLE")
        self.assertIsNone(by_id["AC-NOTCALC"]["confidence"])
        self.assertEqual(by_id["AC-NOTCALC"]["confidence_status"], "NOT_CALCULATED")
        self.assertIsNone(by_id["AC-NOTAPP"]["confidence"])
        self.assertEqual(by_id["AC-NOTAPP"]["confidence_status"], "NOT_APPLICABLE")


class RelationshipAndProvenanceTests(unittest.TestCase):
    def test_relationship_semantics_and_time_basis(self):
        from services.evidence_graph.engine import build_evidence_graph
        from tests.test_evidence_graph import scenario

        inv = pd.DataFrame([
            {"relationship_id": "r-prox", "source_observation": "a1", "target_observation": "a2",
             "relationship_type": "SUSPICIOUS_PROXIMITY", "status": "Approved", "confidence": None,
             "explanation": "Close in frame", "reviewer_notes": ""},
            {"relationship_id": "r-unanchored", "source_observation": "a1", "target_observation": "c1",
             "relationship_type": "CO_OCCURRENCE", "status": "Pending", "confidence": None,
             "explanation": "Unanchored cams", "reviewer_notes": ""},
        ])
        data = scenario(investigator=inv)
        data.cross_camera_links = pd.DataFrame([{
            "link_id": "CCL-1", "event_a": "E1", "event_b": "E2", "source_a": "srcA", "source_b": "srcC",
            "time_basis": "", "time_gap_seconds": None, "review_status": "Pending", "explanation": "No basis",
        }])
        data.events = pd.DataFrame([
            {"event_id": "E1", "event_title": "Ev1", "source_id": "srcA", "start_seconds": 1.0, "end_seconds": 2.0,
             "object_category": "backpack", "average_confidence": 0.9, "review_status": "Pending", "observation_count": 1, "event_explanation": ""},
            {"event_id": "E2", "event_title": "Ev2", "source_id": "srcC", "start_seconds": 1.0, "end_seconds": 2.0,
             "object_category": "backpack", "average_confidence": 0.9, "review_status": "Pending", "observation_count": 1, "event_explanation": ""},
        ])
        eg = build_evidence_graph(data)
        rels = {(u, v, d["relation"]): d for u, v, d in eg.graph.edges(data=True)}
        self.assertIn(("obs:a1", "obs:a2", "SPATIALLY_PROXIMATE"), rels)
        self.assertNotIn(("obs:a1", "obs:a2", "TEMPORALLY_OVERLAPS"), rels)
        self.assertIn(("obs:a1", "obs:c1", "UNRESOLVED_RELATIONSHIP"), rels)
        self.assertEqual(rels[("evt:E1", "evt:E2", "POSSIBLY_SAME_OBJECT")]["basis"], "UNKNOWN")

    def test_three_provenance_dimensions_remain_independent(self):
        from core.provenance import (
            ESTIMATED,
            HYPOTHETICAL,
            INFERRED,
            OBSERVED,
            REVIEW_STATUSES,
            classify_graph_edge,
            classify_graph_node,
        )

        self.assertIn("System", REVIEW_STATUSES)

        rej_no_conf = classify_graph_node({"type": "Observation", "status": "Rejected", "has_conflict": False})
        self.assertEqual((rej_no_conf["epistemic_class"], rej_no_conf["review_status"], rej_no_conf["conflict_status"]),
                         (ESTIMATED, "Rejected", "None"))

        rej_with_conf = classify_graph_node({"type": "Observation", "status": "Rejected", "has_conflict": True})
        self.assertEqual(rej_with_conf["conflict_status"], "Conflict")

        sys_est = classify_graph_node({"type": "Observation", "status": "System"})
        self.assertEqual((sys_est["epistemic_class"], sys_est["review_status"]), (ESTIMATED, "System"))

        obs_conf = classify_graph_node({"type": "Video Recording", "status": "Approved", "has_conflict": True})
        self.assertEqual((obs_conf["epistemic_class"], obs_conf["conflict_status"]), (OBSERVED, "Conflict"))

        inf_app = classify_graph_edge({"relation": "POSSIBLY_SAME_OBJECT", "status": "Approved"})
        self.assertEqual(inf_app["epistemic_class"], INFERRED)

        hyp_pend = classify_graph_node({"type": "UnknownLegacy", "status": "Pending"})
        self.assertEqual(hyp_pend["epistemic_class"], HYPOTHETICAL)
        self.assertIsNotNone(hyp_pend["provenance_warning"])

    def test_legacy_spec_from_events_never_promotes_to_observed(self):
        from core.provenance import ESTIMATED, OBSERVED
        from services.reconstruction.scene_spec import spec_from_events

        spec = spec_from_events([{
            "event_id": "EV-1", "entity_id": "ENT-1", "entity_label": "Person 1",
            "timestamp_sec": 1.0, "end_sec": 3.0, "epistemic_status": OBSERVED,
            "source_ref": "OBS-FAKE", "action": "walk",
        }])
        ent = spec["entities"][0]
        self.assertEqual(ent["presence"], ESTIMATED)
        self.assertEqual(ent["samples"][0]["epistemic"], ESTIMATED)
        self.assertEqual(ent["samples"][0]["obs_id"], "")


if __name__ == "__main__":
    unittest.main()
