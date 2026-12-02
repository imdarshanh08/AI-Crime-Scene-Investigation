"""GRF: the evidence path is the shortest chain of recorded relationships, not a confidence-weighted one.

Rule-based relationships carry no confidence; weighting by confidence made two unreviewed AI proposals
(0.9 each) a "stronger" route than one direct rule-based fact.
"""
from __future__ import annotations

import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import networkx as nx  # noqa: E402

from services.evidence_graph import analysis as A  # noqa: E402
from services.evidence_graph import schema as S  # noqa: E402


def _graph():
    G = nx.MultiDiGraph()
    for n in ("a", "b", "x"):
        G.add_node(n, type=S.OBSERVATION, label=n.upper())
    G.add_edge("a", "b", relation="SAME_TRACK", confidence=None, reasoning="rule", origin=S.ORIGIN_RULE, status="Rule")
    for u, v in (("a", "x"), ("x", "b")):
        G.add_edge(u, v, relation="POSSIBLY_SAME_OBJECT", confidence=0.9, reasoning="re-id", origin=S.ORIGIN_AI,
                   status="Pending")
    return G


class PathWeightingTests(unittest.TestCase):
    def test_a_direct_rule_link_beats_two_ai_proposals(self):
        hops = A.evidence_path(_graph(), "a", "b", include_structural=False)
        self.assertEqual([(h["from"], h["to"], h["relation"]) for h in hops], [("a", "b", "SAME_TRACK")])

    def test_each_hop_keeps_its_origin_and_status(self):
        G = _graph()
        G.remove_edge("a", "b")
        hops = A.evidence_path(G, "a", "b", include_structural=False)
        self.assertEqual(len(hops), 2)
        self.assertTrue(all(h["origin"] == S.ORIGIN_AI and h["status"] == "Pending" for h in hops))
        self.assertIn("never put on one scale", A.WEIGHTING_NOTE)


if __name__ == "__main__":
    unittest.main()
