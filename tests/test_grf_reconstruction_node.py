"""KI-14 remainder: a durable 3D reconstruction reference appears in the evidence graph as a derived,
non-evidential node linked to the recordings it was built from."""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from tests.helpers import TempDatabaseCase, obs  # noqa: E402  (must come before core.config)

from services.evidence_graph import analysis as A  # noqa: E402
from services.evidence_graph import schema as S  # noqa: E402
from services.evidence_graph.engine import build_evidence_graph, load_case_data  # noqa: E402
from services.reconstruction import reconstruction_registry as REG  # noqa: E402
from storage import db_manager  # noqa: E402


class ReconstructionNodeTests(TempDatabaseCase):
    def setUp(self):
        super().setUp()
        self.case = db_manager.create_investigation("R3D Graph")["investigation_id"]
        self.other = db_manager.create_investigation("R3D Other")["investigation_id"]
        for sid, case in (("SRC-G1", self.case), ("SRC-G2", self.case), ("SRC-GX", self.other)):
            db_manager.save_source_record(sid, f"{sid}.mp4", f"{sid}.mp4", "CCTV", camera_id=f"CAM-{sid}",
                                          sha256_hash=sid[-1] * 64, investigation_id=case)
        db_manager.save_observations_batch([obs("OBS-G1", "SRC-G1", "CAM-SRC-G1", 1.0, track="T1"),
                                            obs("OBS-G2", "SRC-G1", "CAM-SRC-G1", 2.0, track="T1")])
        spec = {"recon_id": "RECON3D-GRAPH1", "title": "Scene", "quality": "draft", "entities": [],
                "provenance": {"sources": ["SRC-G1", "SRC-G2"], "generated_at": "x"}}
        self.ref = REG.record_version(self.case, spec, {"glb_sha256": "a" * 64})["stable_id"]

    def test_node_edges_and_non_evidential_treatment(self):
        data = load_case_data(investigation_id=self.case)
        G = build_evidence_graph(data).graph
        node = f"r3d:{self.ref}"
        self.assertEqual(G.nodes[node]["type"], S.RECONSTRUCTION)
        rels = {(u, d["relation"]) for u, v, d in G.in_edges(node, data=True)}
        self.assertEqual(rels, {("src:SRC-G1", "VISUALISED_IN"), ("src:SRC-G2", "VISUALISED_IN")})
        self.assertTrue(all(d["confidence"] is None for _, _, d in G.in_edges(node, data=True)))
        self.assertNotIn(node, [r["node"] for r in A.key_evidence(G, top_n=50)], "never ranked as key evidence")
        self.assertEqual(A.evidence_path(G, "src:SRC-G1", node, include_structural=False), [],
                         "evidential paths never go through a reconstruction")
        self.assertNotIn("VISUALISED_IN", S.EVIDENTIAL_RELATIONS)

    def test_fingerprint_changes_and_other_cases_do_not_see_it(self):
        before = load_case_data(investigation_id=self.case).fingerprint()
        spec = {"recon_id": "RECON3D-GRAPH2", "title": "Scene v2", "quality": "draft", "entities": [],
                "provenance": {"sources": ["SRC-G1", "SRC-G2"], "generated_at": "y"}}
        REG.record_version(self.case, spec, {"glb_sha256": "b" * 64})
        self.assertNotEqual(load_case_data(investigation_id=self.case).fingerprint(), before, "a new version rebuilds")
        other = build_evidence_graph(load_case_data(investigation_id=self.other)).graph
        self.assertFalse([n for n in other if str(n).startswith("r3d:")])


class ReconstructionNavigationTests(ReconstructionNodeTests):
    def test_the_graph_item_opens_the_reconstruction(self):
        from streamlit.testing.v1 import AppTest

        at = AppTest.from_file(str(ROOT / "app.py"), default_timeout=180)
        at.session_state["active_investigation_id"] = self.case
        at.run()
        at.switch_page("ui/pages/evidence_graph.py").run()
        at.session_state["g_focus_override"] = f"r3d:{self.ref}"
        at.run()
        self.assertEqual([e.value.splitlines()[0] for e in at.exception], [])
        at.button(key=f"g_to_r3d_r3d:{self.ref}").click().run()
        self.assertEqual([e.value.splitlines()[0] for e in at.exception], [])
        self.assertEqual(at.session_state[f"r3d_current_{self.case}"], "RECON3D-GRAPH1")


if __name__ == "__main__":
    import unittest

    unittest.main()
