"""GRF-TMP: evidence activity over time per recording, and first/last sighting of tracked entities."""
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


def _graph():
    G = nx.MultiDiGraph()
    G.add_node("cam:C1", type=S.CAMERA, camera_id="C1")                       # structural: never counted
    G.add_node("src:V1", type=S.VIDEO, source_id="V1", label="v1.mp4", t_start=0.0)
    for i, t in enumerate((5.0, 50.0, 65.0, 130.0)):
        G.add_node(f"obs:{i}", type=S.OBSERVATION, source_id="V1", t_start=t, t_end=t)
    G.add_node("obs:v2", type=S.OBSERVATION, source_id="V2", t_start=10.0)
    G.add_node("obs:untimed", type=S.OBSERVATION, source_id="V1")             # no time: not counted
    G.add_node("ent:p2", type=S.PERSON, label="person #2", source_id="V1", camera_id="C1",
               t_start=60.0, t_end=130.0, observation_count=2)
    G.add_node("ent:p1", type=S.PERSON, label="person #1", source_id="V1", camera_id="C1",
               t_start=5.0, t_end=50.0, observation_count=2)
    return G


class OverTimeTests(unittest.TestCase):
    def test_activity_is_counted_per_recording_and_bin_on_its_own_clock(self):
        rows = A.activity_over_time(_graph(), bin_s=60)
        got = [(r["source_id"], r["bin_start_s"], r["items"]) for r in rows]
        self.assertEqual(got, [("V1", 0.0, 3), ("V1", 60.0, 2), ("V1", 120.0, 1), ("V2", 0.0, 1)])
        self.assertEqual(rows[0]["by_type"], {S.OBSERVATION: 2, S.PERSON: 1})
        self.assertEqual(sum(r["items"] for r in A.activity_over_time(_graph(), bin_s=0)), 7, "bad bin: 60 s used")

    def test_entities_are_listed_by_first_sighting_and_marked_estimated(self):
        spans = A.entity_time_spans(_graph())
        self.assertEqual([(s["label"], s["first_s"], s["last_s"], s["span_s"]) for s in spans],
                         [("person #1", 5.0, 50.0, 45.0), ("person #2", 60.0, 130.0, 70.0)])
        self.assertTrue(all(s["epistemic"] == "ESTIMATED" for s in spans))


class OverTimePageTests(TempDatabaseCase):
    def test_the_over_time_tab_renders_for_a_case(self):
        case = db_manager.create_investigation("Time Case")["investigation_id"]
        db_manager.save_source_record("SRC-T1", "t1.mp4", "t1.mp4", "CCTV", camera_id="CAM-T1", sha256_hash="ab" * 32,
                                      investigation_id=case)
        for oid, t in (("OBS-T1", 1.0), ("OBS-T2", 70.0)):
            db_manager.save_observation({"Observation ID": oid, "Modality": "CCTV", "Source": "t1.mp4",
                                         "Source ID": "SRC-T1", "Camera ID": "CAM-T1", "Timestamp": "00:01",
                                         "Timestamp (seconds)": t, "Object": "person", "Track ID": "T1",
                                         "Confidence": 0.9, "Bounding Box": f"[{t}, 1, 9, 9]",
                                         "Observation": "person", "Review Status": "Pending"})
        at = AppTest.from_file(str(ROOT / "app.py"), default_timeout=180)
        at.session_state["active_investigation_id"] = case
        at.run()
        at.switch_page("ui/pages/evidence_graph.py").run()
        self.assertEqual([e.value.split("\n")[0] for e in at.exception], [])
        self.assertIn(A.TEMPORAL_NOTE, [c.value for c in at.caption])
        self.assertTrue(any("Timed items" in f.value.columns for f in at.dataframe), "control: activity table shown")


if __name__ == "__main__":
    unittest.main()
