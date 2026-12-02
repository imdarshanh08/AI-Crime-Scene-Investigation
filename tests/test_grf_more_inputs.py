"""Evidence graph: forensic examinations, imported PROTECT alerts and FIND search imports as case-scoped,
non-evidential record nodes (GRF more inputs, 2026-11-29). Synthetic records, created only inside the test."""
from __future__ import annotations

import sys
import unittest
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from tests.helpers import TempDatabaseCase, obs  # noqa: E402  (must come before core.config)

from services.evidence_graph import analysis as A  # noqa: E402
from services.evidence_graph import schema as S  # noqa: E402
from services.evidence_graph import engine as E  # noqa: E402
from services.evidence_graph.engine import build_evidence_graph, load_case_data  # noqa: E402
from storage import db_manager, forensic_store  # noqa: E402

NEW_RELATIONS = ("EXAMINED_BY", "IMPORTED_AS", "IMPORTED_FROM_FIND")
SEARCH_A = "SRCH-HOME-20261129101010123456-ABCD"
SEARCH_B = "SRCH-HOME-20261129111111123456-EF01"


def _exam(exam_id, ref, path, created, case_context="INVESTIGATE", assessment="NO_ANOMALY", hash_status="MATCH"):
    forensic_store.create_examination({
        "exam_id": exam_id, "batch_id": "B1", "context": case_context, "context_ref": ref, "is_simulation": 0,
        "file_name": Path(path).name, "file_path": path, "file_size_bytes": 10, "sha256_at_intake": "e" * 64,
        "status": "QUEUED", "stage": "", "progress": 0, "engine_version": "test", "created_at": created})
    forensic_store.save_results(exam_id, [], assessment, "synthetic test record", {}, "e" * 64, hash_status)


def _alert(alert_id, case_id, title="Restricted Zone Intrusion", camera="CAM-P1", rule="RULE-02"):
    now = "2026-11-29 10:00:00"
    with db_manager.get_db_connection() as conn:
        conn.execute("INSERT OR IGNORE INTO protect_cameras (camera_id, name, location, rtsp_url, created_at, "
                     "updated_at) VALUES (?, ?, ?, ?, ?, ?)", (camera, camera, "Test", "file://none", now, now))
        conn.execute("INSERT INTO protect_alerts (alert_id, event_id, camera_id, rule_id, priority, title, description, "
                     "timestamp_str, timestamp_sec, status, investigation_id, created_at, updated_at) "
                     "VALUES (?, ?, ?, ?, 'HIGH', ?, 'person inside zone', '10:00:00', 3.0, 'NEW', ?, ?, ?)",
                     (alert_id, f"EV-{alert_id}", camera, rule, title, case_id, now, now))


def _custody(case_id, source_id, search_id):
    from services.gatekeeper.gatekeeper import record_custody_event

    record_custody_event(case_id, source_id, "Tester (self-declared)", "IMPORTED_FROM_FIND",
                         details=f"FIND search {search_id} ('backpack'), footage F1; 1 sighting(s)")


class MoreGraphInputsTests(TempDatabaseCase):
    def setUp(self):
        super().setUp()
        self.case = db_manager.create_investigation("GRF inputs A")["investigation_id"]
        self.other = db_manager.create_investigation("GRF inputs B")["investigation_id"]
        self.snap = E._protect_import_ids("ALT-A")["snapshot"]
        for sid, case, modality in (("SRC-A1", self.case, "CCTV"), ("FINDSRC0001", self.case, "CCTV"),
                                    (self.snap, self.case, "Photo"), ("SRC-B1", self.other, "CCTV")):
            db_manager.save_source_record(sid, f"{sid}.mp4", f"C:/synthetic/{sid}.mp4", modality,
                                          camera_id=f"CAM-{sid}", sha256_hash=sid[-1] * 64, investigation_id=case)
        db_manager.save_observations_batch([obs("OBS-A1", "SRC-A1", "CAM-SRC-A1", 1.0, track="T1"),
                                            obs("OBS-A2", "SRC-A1", "CAM-SRC-A1", 2.0, track="T1"),
                                            obs("FIND-APP1", "FINDSRC0001", "CAM-FINDSRC0001", 4.0, obj="backpack",
                                                track="FIND-T1")], investigation_id=self.case)
        db_manager.save_observations_batch([obs("OBS-B1", "SRC-B1", "CAM-SRC-B1", 1.0, track="T9")],
                                           investigation_id=self.other)
        _exam("EXAM-A-OLD", "SRC-A1", "C:/synthetic/SRC-A1.mp4", "2026-11-29 09:00:00", assessment="INCONCLUSIVE")
        _exam("EXAM-A-NEW", "SRC-A1", "C:/synthetic/SRC-A1.mp4", "2026-11-29 09:30:00",
              assessment="POTENTIAL_TAMPERING")
        _exam("EXAM-FIND", "FOOT-1", "C:/synthetic/FINDSRC0001.mp4", "2026-11-29 09:10:00", case_context="FIND")
        _exam("EXAM-B", "SRC-B1", "C:/synthetic/SRC-B1.mp4", "2026-11-29 09:20:00")
        _alert("ALT-A", self.case)
        _alert("ALT-SIM", self.case, title="[SIMULATION] Restricted Zone Intrusion", camera="CAM-SIM-01",
               rule="RULE-SIM-01")
        _alert("ALT-B", self.other)
        _alert("ALT-NONE", "")
        _custody(self.case, "FINDSRC0001", SEARCH_A)
        _custody(self.other, "SRC-B1", SEARCH_B)

    def _graph(self, case, **kw):
        eg = build_evidence_graph(load_case_data(investigation_id=case, **kw))
        return eg, eg.graph

    def test_nodes_appear_for_the_case_and_never_for_another(self):
        eg, G = self._graph(self.case)
        self.assertIn("fx:EXAM-A-NEW", G)
        self.assertNotIn("fx:EXAM-A-OLD", G, "only the latest examination of a recording")
        self.assertEqual(G.nodes["fx:EXAM-A-NEW"]["assessment"], "POTENTIAL_TAMPERING", "assessment kept verbatim")
        self.assertIn("not proof", G.nodes["fx:EXAM-A-NEW"]["note"])
        self.assertEqual(G.nodes["fx:EXAM-A-NEW"]["status"], "Pending", "node status is the exam's own review")
        self.assertEqual(G.nodes["fx:EXAM-A-NEW"]["hash_status"], "MATCH")
        self.assertTrue(G.has_edge("src:SRC-A1", "fx:EXAM-A-NEW"))
        self.assertTrue(G.has_edge("src:FINDSRC0001", "fx:EXAM-FIND"), "owned by file path when no source matches")
        self.assertTrue(G.has_edge("alert:ALT-A", f"src:{self.snap}"))
        alert = G.nodes["alert:ALT-A"]
        self.assertIn("candidate", alert["label"])
        self.assertIn("not a confirmed incident", alert["description"])
        self.assertNotIn("incident confirmed", (alert["label"] + alert["description"]).lower())
        sim = G.nodes["alert:ALT-SIM"]
        self.assertEqual(sim["simulation"], "yes")
        self.assertTrue(sim["label"].startswith("Simulation alert"))
        self.assertTrue([b for b in eg.broken_references if b["relation"] == "IMPORTED_AS"
                         and b["from_node"] == "alert:ALT-SIM"], "a missing imported recording is reported")
        self.assertTrue(G.has_edge("src:FINDSRC0001", f"findsearch:{SEARCH_A}"))
        for foreign in ("fx:EXAM-B", "alert:ALT-B", "alert:ALT-NONE", f"findsearch:{SEARCH_B}"):
            self.assertNotIn(foreign, G)

        _, H = self._graph(self.other)
        self.assertIn("fx:EXAM-B", H)
        self.assertIn("alert:ALT-B", H)
        self.assertIn(f"findsearch:{SEARCH_B}", H)
        leaked = [n for n in H if n in ("fx:EXAM-A-NEW", "fx:EXAM-FIND", "alert:ALT-A", "alert:ALT-SIM",
                                        f"findsearch:{SEARCH_A}")]
        self.assertEqual(leaked, [])

    def test_records_are_not_evidence(self):
        eg, G = self._graph(self.case)
        for rel in NEW_RELATIONS:
            self.assertIn(rel, S.RELATIONS)
            self.assertIn(rel, S.EDGE_STYLE)
            self.assertIn(rel, A.STRUCTURAL_RELATIONS)
            self.assertNotIn(rel, S.EVIDENTIAL_RELATIONS)
        for t in S.RECORD_TYPES:
            self.assertIn(t, S.STRUCTURAL_TYPES)
            self.assertIn(t, S.NODE_TYPES)
            self.assertIn(t, S.NODE_STYLE)
        new_edges = [d for _, _, d in G.edges(data=True) if d["relation"] in NEW_RELATIONS]
        self.assertEqual(len(new_edges), 4)
        for d in new_edges:
            self.assertIsNone(d["confidence"])
            self.assertEqual(d["origin"], S.ORIGIN_REGISTRY)
            self.assertTrue(d["provenance"])
        records = {n for n, d in G.nodes(data=True) if d["type"] in S.RECORD_TYPES}
        self.assertEqual(len(records), 5)
        self.assertFalse(records & {r["node"] for r in A.key_evidence(G, top_n=100)})
        self.assertFalse(records & {r["node"] for r in A.isolated_evidence(G)})
        self.assertFalse(records & set().union(*A.evidence_communities(G, min_size=1) or [set()]))
        self.assertEqual(A.evidence_path(G, "obs:OBS-A1", "fx:EXAM-A-NEW", include_structural=False), [])
        self.assertEqual(A.evidence_path(G, "obs:FIND-APP1", f"findsearch:{SEARCH_A}", include_structural=False), [])
        # The FIND search adds no observation and no link to the imported sightings.
        self.assertEqual({n for n in G if n.startswith("obs:")}, {"obs:OBS-A1", "obs:OBS-A2", "obs:FIND-APP1"})
        self.assertEqual(set(G.successors(f"findsearch:{SEARCH_A}")) | set(G.predecessors(f"findsearch:{SEARCH_A}")),
                         {"src:FINDSRC0001"})
        # Viewer styles exist and approval-independent classes are set by the producer, never OBSERVED.
        from ui.components_graph import cytoscape_viewer as CV

        for t in S.RECORD_TYPES:
            self.assertIn(t, CV.NODE_COLORS)
            self.assertIn(t, CV.NODE_SHAPES)
        els = CV.build_cytoscape_elements(eg, list(G.nodes))
        classes = {e["data"]["id"]: e["data"]["epistemic"] for e in els["nodes"]}
        self.assertEqual(classes["fx:EXAM-A-NEW"], "INFERRED")
        self.assertEqual(classes["alert:ALT-A"], "INFERRED")
        self.assertNotEqual(classes[f"findsearch:{SEARCH_A}"], "OBSERVED")

    def test_fingerprint_changes_only_for_the_case(self):
        before, other_before = (load_case_data(investigation_id=c).fingerprint() for c in (self.case, self.other))
        _exam("EXAM-A-NEWER", "SRC-A1", "C:/synthetic/SRC-A1.mp4", "2026-11-29 10:30:00")
        after_exam = load_case_data(investigation_id=self.case).fingerprint()
        self.assertNotEqual(after_exam, before, "a new examination rebuilds the cached graph")
        _alert("ALT-A2", self.case, title="Loitering")
        after_alert = load_case_data(investigation_id=self.case).fingerprint()
        self.assertNotEqual(after_alert, after_exam, "a newly imported alert rebuilds the cached graph")
        forensic_store.set_review("EXAM-A-NEWER", "Flagged", "check")
        self.assertNotEqual(load_case_data(investigation_id=self.case).fingerprint(), after_alert)
        _custody(self.case, "SRC-A1", "SRCH-HOME-20261129121212123456-9999")
        self.assertNotEqual(load_case_data(investigation_id=self.case).fingerprint(), after_alert)
        self.assertEqual(load_case_data(investigation_id=self.other).fingerprint(), other_before,
                         "another case's records never change this case's fingerprint")

    def test_single_recording_graph_and_failure_tolerance(self):
        _, G = self._graph(self.case, source_id="SRC-A1")
        self.assertIn("fx:EXAM-A-NEW", G)
        self.assertFalse([n for n in G if n.startswith(("alert:", "findsearch:", "fx:EXAM-FIND"))])
        _, G = self._graph(self.case, source_id=self.snap)
        self.assertIn("alert:ALT-A", G)
        self.assertNotIn("alert:ALT-SIM", G)
        with mock.patch.object(forensic_store, "list_examinations", side_effect=RuntimeError("store down")):
            data = load_case_data(investigation_id=self.case)
        self.assertEqual(data.examinations, [])
        self.assertTrue(data.protect_alerts)
        self.assertIn("obs:OBS-A1", build_evidence_graph(data).graph)

    def test_import_id_mirror_matches_protect_engine(self):
        try:
            from services.protect.protect_engine import _import_ids
        except Exception as exc:  # the PROTECT video stack may be unavailable in a minimal environment
            self.skipTest(f"protect_engine not importable: {exc}")
        for aid in ("ALT-A", "c0ffee-1234", "ALERT-0001"):
            self.assertEqual(E._protect_import_ids(aid), _import_ids(aid))


if __name__ == "__main__":
    unittest.main()
