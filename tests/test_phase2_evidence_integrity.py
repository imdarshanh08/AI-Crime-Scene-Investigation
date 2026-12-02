"""Isolated Phase 2 regression tests for evidence integrity, provenance, and graph scoping."""

from __future__ import annotations

import sys
import unittest
import wave
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from tests.helpers import TempDatabaseCase, obs


class ProvenanceAndSemanticsTests(unittest.TestCase):
    def test_canonical_four_epistemic_classes_and_approval_invariance(self):
        from core.provenance import (
            EPISTEMIC_CLASSES,
            ESTIMATED,
            INFERRED,
            OBSERVED,
            classify_graph_edge,
            classify_graph_node,
        )
        from ui.components_graph.cytoscape_viewer import EPISTEMIC_STYLES

        self.assertEqual(EPISTEMIC_CLASSES, ("OBSERVED", "ESTIMATED", "INFERRED", "HYPOTHETICAL"))
        self.assertEqual(set(EPISTEMIC_STYLES.keys()), set(EPISTEMIC_CLASSES))
        self.assertNotIn("CONFLICT", EPISTEMIC_STYLES)
        self.assertNotIn("UNVERIFIED", EPISTEMIC_STYLES)

        pending = classify_graph_node({"type": "Observation", "status": "Pending"})
        approved = classify_graph_node({"type": "Observation", "status": "Approved"})
        self.assertEqual(pending["epistemic_class"], ESTIMATED)
        self.assertEqual(approved["epistemic_class"], ESTIMATED)
        self.assertEqual(approved["review_status"], "Approved")

        src_prov = classify_graph_node({"type": "Video Recording", "status": "Pending"})
        self.assertEqual(src_prov["epistemic_class"], OBSERVED)

        edge_pending = classify_graph_edge({"relation": "POSSIBLY_SAME_OBJECT", "origin": "AI proposal", "status": "Pending"})
        edge_approved = classify_graph_edge({"relation": "POSSIBLY_SAME_OBJECT", "origin": "AI proposal", "status": "Approved"})
        self.assertEqual(edge_pending["epistemic_class"], INFERRED)
        self.assertEqual(edge_approved["epistemic_class"], INFERRED)

    def test_broken_references_and_confidence_separation(self):
        from services.evidence_graph import schema as S
        from services.evidence_graph.engine import _investigator_relation, build_evidence_graph
        from tests.test_evidence_graph import association, scenario

        self.assertEqual(_investigator_relation("SUSPICIOUS_PROXIMITY"), "SPATIALLY_PROXIMATE")

        inv = pd.DataFrame([
            {"relationship_id": "r-src", "source_observation": "missing-a", "target_observation": "a1",
             "relationship_type": "CO_OCCURRENCE", "status": "Pending", "confidence": None, "explanation": "", "reviewer_notes": ""},
            {"relationship_id": "r-dst", "source_observation": "a1", "target_observation": "missing-b",
             "relationship_type": "CO_OCCURRENCE", "status": "Pending", "confidence": None, "explanation": "", "reviewer_notes": ""},
            {"relationship_id": "r-both", "source_observation": "missing-x", "target_observation": "missing-y",
             "relationship_type": "CO_OCCURRENCE", "status": "Pending", "confidence": None, "explanation": "", "reviewer_notes": ""},
        ])
        eg = build_evidence_graph(scenario(investigator=inv, associations=[association("srcA", "CAM-01-T1-backpack", "srcB", "CAM-02-T7-backpack")]))
        self.assertEqual(len(eg.broken_references), 3)
        self.assertEqual({b["missing"] for b in eg.broken_references}, {"source", "target", "both"})
        self.assertEqual(eg.summary()["broken_references"], 3)

        # Deterministic registry/rule edges use confidence=None (not 1.0/0.9/0.7)
        for _, _, d in eg.graph.edges(data=True):
            if d["origin"] in (S.ORIGIN_REGISTRY, S.ORIGIN_RULE):
                self.assertIsNone(d["confidence"], f"Expected None confidence on {d['relation']} ({d['origin']})")

    def test_image_similarity_returns_none_on_invalid_inputs(self):
        from services.find.finder_engine import compute_image_similarity

        self.assertIsNone(compute_image_similarity(None, None))
        self.assertIsNone(compute_image_similarity(np.zeros((0, 0, 3), dtype=np.uint8), np.zeros((10, 10, 3), dtype=np.uint8)))


class IsolatedDatabasePhase2Tests(TempDatabaseCase):
    def test_load_case_data_missing_scope_and_four_db_isolation(self):
        from services.correlation import cross_modal_correlation
        from services.evidence_graph.engine import load_case_data
        from storage import db_manager

        # Missing scope returns empty CaseData safely
        empty = load_case_data()
        self.assertEqual(empty.sources, [])
        self.assertTrue(empty.observations.empty)

        case_a = db_manager.create_investigation("Case A")["investigation_id"]
        case_b = db_manager.create_investigation("Case B")["investigation_id"]

        db_manager.save_source_record(
            source_id="SRC-A", source_name="a.mp4", file_path="a.mp4",
            modality="CCTV", camera_id="CAM-A", sha256_hash="aaa", investigation_id=case_a,
        )
        db_manager.save_source_record(
            source_id="SRC-B", source_name="b.mp4", file_path="b.mp4",
            modality="CCTV", camera_id="CAM-B", sha256_hash="bbb", investigation_id=case_b,
        )
        oa = obs("OBS-A", "SRC-A", "CAM-A", 1.0, track="T1")
        oa["Investigation ID"] = case_a
        ob = obs("OBS-B", "SRC-B", "CAM-B", 1.0, track="T2")
        ob["Investigation ID"] = case_b
        db_manager.save_observation(oa)
        db_manager.save_observation(ob)

        cross_modal_correlation.initialise_correlation_database()
        with db_manager.get_db_connection() as conn:
            conn.execute(
                "INSERT INTO graph_relationships (relationship_id, source_observation, target_observation, "
                "relationship_type, confidence, explanation, status, created_at) "
                "VALUES (?,?,?,?,?,?,?,?)",
                ("REL-B", "OBS-B", "OBS-B", "CO_OCCURRENCE", 0.8, "B only", "Pending", db_manager._now()),
            )
            conn.execute(
                "INSERT INTO track_associations (association_id, source_a, track_a, source_b, track_b, "
                "appearance_similarity, time_order, time_basis, band, reasoning, review_status, created_at, updated_at) "
                "VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?)",
                ("ASSOC-B", "SRC-B", "T2", "SRC-B", "T2", 0.9, "unknown", "none", "Possible match",
                 "B only", "Pending", db_manager._now(), db_manager._now()),
            )

        data_a = load_case_data(investigation_id=case_a)
        self.assertEqual([s["source_id"] for s in data_a.sources], ["SRC-A"])
        self.assertEqual(list(data_a.observations["Observation ID"]), ["OBS-A"])
        self.assertTrue(data_a.investigator_links.empty)
        self.assertTrue(data_a.track_associations.empty)

    def test_scene_spec_estimated_provenance_sha_check_and_rejected_exclusion(self):
        from services.reconstruction.scene_spec import ESTIMATED, build_spec
        from storage import db_manager

        case_id = db_manager.create_investigation("3D Provenance Case")["investigation_id"]
        db_manager.save_source_record(
            source_id="SRC-3D", source_name="cam.mp4", file_path="cam.mp4",
            modality="CCTV", camera_id="CAM-1", sha256_hash="realhash123",
            width=1280, height=720, fps=25.0, investigation_id=case_id,
        )
        o1 = obs("OBS-OK", "SRC-3D", "CAM-1", 1.0, track="CAM-1-T1", status="Approved")
        o1["Bounding Box"] = "[100, 100, 200, 300]"
        o1["Investigation ID"] = case_id
        o2 = obs("OBS-REJ", "SRC-3D", "CAM-1", 2.0, track="CAM-1-T1", status="Rejected")
        o2["Bounding Box"] = "[120, 100, 220, 300]"
        o2["Investigation ID"] = case_id
        db_manager.save_observation(o1)
        db_manager.save_observation(o2)

        # Insert a trajectory run with a mismatched SHA-256 hash
        with db_manager.get_db_connection() as conn:
            conn.execute(
                "INSERT INTO trajectory_runs VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
                ("RUN-BAD", "SRC-3D", "wronghash999", "yolov8n.pt", "bytetrack.yaml",
                 0.35, 25.0, 2, 50, 1, 1.0, 1, 0.5, db_manager._now()),
            )
            conn.execute(
                "INSERT INTO track_points VALUES (?,?,?,?,?,?,?,?,?,?,?)",
                ("RUN-BAD", "SRC-3D", "CAM-1-T1", "person", 50, 2.0, 110.0, 100.0, 210.0, 300.0, 0.85),
            )

        spec = build_spec(source_ids=["SRC-3D"], quality="draft", use_dense=True)
        self.assertEqual(len(spec["entities"]), 1)
        ent = spec["entities"][0]
        self.assertEqual(ent["presence"], ESTIMATED)
        self.assertIn("schematic (uncalibrated)", ent["actions"])
        self.assertNotIn("measured floor speed", ent["actions"])
        # Mismatched SHA-256 dense run must be ignored
        self.assertEqual(spec["provenance"]["trajectory_runs"], {})
        # Rejected sample must not appear in rendered samples
        obs_ids = [s["obs_id"] for s in ent["samples"]]
        self.assertEqual(obs_ids, ["OBS-OK"])

    def test_acoustic_ambient_noise_floor_starts_pending_with_none_confidence(self):
        from services.audio.acoustic_forensics import run_acoustic_forensic_audit
        from storage import db_manager

        wav_path = self._saved_env["tmp_root"] / "tone.wav"
        sr = 16000
        samples = (np.zeros(sr, dtype=np.int16)).tobytes()
        with wave.open(str(wav_path), "wb") as wf:
            wf.setnchannels(1)
            wf.setsampwidth(2)
            wf.setframerate(sr)
            wf.writeframes(samples)

        case_id = db_manager.create_investigation("Audio Case")["investigation_id"]
        db_manager.save_source_record(
            source_id="AUD-1", source_name="tone.wav", file_path=str(wav_path),
            modality="Audio", camera_id="MIC-1", sha256_hash="audhash", investigation_id=case_id,
        )
        res = run_acoustic_forensic_audit(str(wav_path), "AUD-1", investigation_id=case_id)
        events = res.get("events", [])
        amb = [e for e in events if e["event_label"] == "AMBIENT_NOISE_FLOOR"]
        self.assertEqual(len(amb), 1)
        self.assertEqual(amb[0]["review_status"], "Pending")
        self.assertIsNone(amb[0]["confidence"])


if __name__ == "__main__":
    unittest.main()
