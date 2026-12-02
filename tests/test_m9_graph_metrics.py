"""Milestone 9 (first batch): closeness, review-only link proposals, isolated evidence.

Graph functions are checked on small synthetic graphs with known answers. The page check uses a
temporary database (TempDatabaseCase).
"""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from tests.helpers import TempDatabaseCase  # noqa: E402  (must come before core.config)

import networkx as nx  # noqa: E402
from streamlit.testing.v1 import AppTest  # noqa: E402

from services.evidence_graph import analysis as A  # noqa: E402
from services.evidence_graph import schema as S  # noqa: E402
from storage import db_manager  # noqa: E402


def graph(edges, extra_nodes=()):
    """edges: (u, v, relation); every non-camera node is an Observation."""
    G = nx.MultiDiGraph()
    for n, kind in extra_nodes:
        G.add_node(n, type=kind, label=n)
    for u, v, rel in edges:
        for n in (u, v):
            if n not in G:
                G.add_node(n, type=S.CAMERA if n.startswith("cam") else S.OBSERVATION, label=n.upper())
        G.add_edge(u, v, relation=rel, confidence=0.8)
    return G


class GraphMetricTests(unittest.TestCase):
    def test_centre_of_a_chain_scores_highest_on_all_three_metrics(self):
        G = graph([("a", "b", "SUPPORTS"), ("b", "c", "SUPPORTS"), ("c", "d", "SUPPORTS")])
        rows = {r["node"]: r for r in A.key_evidence(G, top_n=10)}
        self.assertEqual(set(rows), {"a", "b", "c", "d"})
        for metric in ("betweenness", "degree", "closeness"):
            self.assertGreater(rows["b"][metric], rows["a"][metric], metric)
        self.assertEqual(set(A.METRIC_MEANING), {"betweenness", "degree", "closeness"})
        self.assertIn("not a measure of importance or involvement", A.METRIC_LIMITS)

    def test_link_proposals_are_unlinked_pairs_with_shared_neighbours_and_change_nothing(self):
        G = graph([("a", "x", "SUPPORTS"), ("b", "x", "SUPPORTS"), ("a", "y", "SUPPORTS"), ("b", "y", "SUPPORTS"),
                   ("c", "x", "SUPPORTS"), ("a", "c", "SUPPORTS"), ("a", "cam1", "CAPTURED_BY"),
                   ("b", "cam1", "CAPTURED_BY")])
        before = sorted(G.edges(keys=True))
        props = A.link_proposals(G, top_n=10)
        pairs = {(p["a"], p["b"]) for p in props}
        self.assertIn(("a", "b"), pairs, "control: a and b share x and y but are not linked")
        self.assertNotIn(("a", "c"), pairs, "an existing relationship is not proposed again")
        self.assertFalse(any("cam1" in pair for pair in pairs), "cameras are never proposed")
        top = props[0]
        self.assertEqual((top["a"], top["b"]), ("a", "b"), "two shared neighbours outrank one")
        self.assertIn("PROPOSAL ONLY", top["status"])
        self.assertEqual(sorted(G.edges(keys=True)), before, "the graph is not modified")

    def test_a_camera_shared_by_two_items_is_not_a_reason_to_link_them(self):
        G = graph([("a", "cam1", "CAPTURED_BY"), ("b", "cam1", "CAPTURED_BY"), ("a", "z", "SUPPORTS"),
                   ("b", "w", "SUPPORTS")])
        self.assertEqual(A.link_proposals(G), [])

    def test_isolated_evidence_lists_items_with_only_registry_links(self):
        G = graph([("a", "b", "SUPPORTS"), ("lonely", "cam1", "CAPTURED_BY")])
        self.assertEqual([r["node"] for r in A.isolated_evidence(G)], ["lonely"])


class GraphPageTests(TempDatabaseCase):
    def test_new_controls_render_for_a_case(self):
        case = db_manager.create_investigation("Graph Case")["investigation_id"]
        db_manager.save_source_record("SRC-G1", "g1.mp4", "g1.mp4", "CCTV", camera_id="CAM-G1", sha256_hash="ab" * 32,
                                      investigation_id=case)
        for oid, t in (("OBS-G1", 1.0), ("OBS-G2", 2.0)):
            db_manager.save_observation({"Observation ID": oid, "Modality": "CCTV", "Source": "g1.mp4",
                                         "Source ID": "SRC-G1", "Camera ID": "CAM-G1", "Timestamp": "00:01",
                                         "Timestamp (seconds)": t, "Object": "person", "Track ID": "T1",
                                         "Confidence": 0.9, "Bounding Box": f"[{t}, 1, 9, 9]",
                                         "Observation": "person", "Review Status": "Pending"})
        at = AppTest.from_file(str(ROOT / "app.py"), default_timeout=180)
        at.session_state["active_investigation_id"] = case
        at.run()
        at.switch_page("ui/pages/evidence_graph.py").run()
        for key in ("g_run_key", "g_run_links", "g_run_isolated"):
            at.checkbox(key=key).check().run()
        self.assertEqual([e.value.split("\n")[0] for e in at.exception], [])
        captions = " ".join(c.value for c in at.caption)
        self.assertIn("not a measure of importance or involvement", captions)
        self.assertIn("linked to nothing but their camera or file", captions)

    def test_grf_scale_unweighted_louvain_memoisation_and_sampled_basis(self):
        # Rule edges often have confidence=None; Louvain must not divide by zero
        G = nx.MultiDiGraph()
        for i in range(6):
            G.add_node(f"obs:{i}", type="Observation", label=f"O{i}", t_start=float(i))
        for u, v in ((0, 1), (1, 2), (2, 0), (3, 4), (4, 5), (5, 3), (2, 3)):
            G.add_edge(f"obs:{u}", f"obs:{v}", relation="SAME_TRACK", confidence=None)
        comms = A.evidence_communities(G, min_size=3)
        self.assertEqual(len(comms), 2)
        self.assertIn("exact", A.centrality_basis(G))
        # Memoised on G.graph
        _ = A.key_evidence(G, top_n=3)
        self.assertIn(A._MEMO, G.graph)
        # Large graph (> BETWEENNESS_SAMPLE) reports sampled basis
        Big = nx.MultiDiGraph()
        for i in range(A.BETWEENNESS_SAMPLE + 5):
            Big.add_node(f"obs:{i}", type="Observation", label=f"O{i}")
            if i > 0:
                Big.add_edge(f"obs:{i-1}", f"obs:{i}", relation="SAME_TRACK", confidence=None)
        self.assertIn("estimated from", A.centrality_basis(Big))
        k_big = A.key_evidence(Big, top_n=5)
        self.assertEqual(len(k_big), 5)


if __name__ == "__main__":
    unittest.main()
