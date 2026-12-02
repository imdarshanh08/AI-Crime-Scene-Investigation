"""FND-OCC: FIND track fragments that may be one object seen with a gap (ESTIMATED continuity candidates)."""
from __future__ import annotations

import json
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from tests.helpers import TempDatabaseCase  # noqa: E402  (must come before core.config)

from services.find import finder_engine as FE  # noqa: E402
from services.find.track_continuity import link_track_fragments  # noqa: E402
from storage import db_manager  # noqa: E402


def sighting(seg, t, box, cls="backpack", n=[0]):
    n[0] += 1
    return {"appearance_id": f"APP-{n[0]:03d}", "track_segment_id": seg, "tracking_id": seg.split("-")[0],
            "timestamp_sec": t, "object_class": cls, "bbox_json": json.dumps(box)}


BOX = [100, 100, 160, 200]                      # diagonal about 117 px
NEAR = [130, 105, 190, 205]                     # centre moved 30 px: 0.26 diagonals
FAR = [500, 100, 560, 200]                      # centre moved 400 px: 3.4 diagonals


class ContinuityRuleTests(unittest.TestCase):
    def test_a_fragment_resuming_nearby_after_a_short_gap_is_linked(self):
        res = link_track_fragments([sighting("T1-SEG1", 1.0, BOX), sighting("T1-SEG1", 4.0, BOX),
                                    sighting("T7-SEG1", 5.5, NEAR), sighting("T7-SEG1", 8.0, NEAR)])
        self.assertEqual([(c["segments"], c["sightings"]) for c in res["chains"]], [(["T1-SEG1", "T7-SEG1"], 4)])
        link = res["links"][0]
        self.assertEqual((link["gap_s"], link["shift_diagonals"], link["epistemic"]), (1.5, 0.26, "ESTIMATED"))

    def test_far_away_other_class_overlapping_or_late_fragments_are_not_linked(self):
        base = [sighting("T1-SEG1", 1.0, BOX), sighting("T1-SEG1", 4.0, BOX)]
        for case, other in (("far", sighting("T2-SEG1", 5.0, FAR)),
                            ("other class", sighting("T3-SEG1", 5.0, NEAR, cls="suitcase")),
                            ("overlaps in time", sighting("T4-SEG1", 3.0, NEAR)),
                            ("gap over 3 s", sighting("T5-SEG1", 7.5, NEAR))):
            with self.subTest(case=case):
                self.assertEqual(link_track_fragments(base + [other])["links"], [])

    def test_each_fragment_continues_at_most_once_and_chains_form(self):
        res = link_track_fragments([
            sighting("A-SEG1", 0.0, BOX), sighting("A-SEG1", 2.0, BOX),
            sighting("B-SEG1", 2.5, NEAR), sighting("B-SEG1", 4.0, NEAR),      # closest in time after A
            sighting("C-SEG1", 3.0, BOX),                                      # also near A, but B is closer in time
            sighting("D-SEG1", 5.0, NEAR), sighting("D-SEG1", 6.0, NEAR)])     # continues B
        self.assertEqual([c["segments"] for c in res["chains"]], [["A-SEG1", "B-SEG1", "D-SEG1"]])
        self.assertNotIn("C-SEG1", [l["to_segment"] for l in res["links"]])

    def test_untracked_or_boxless_sightings_are_ignored(self):
        rows = [sighting("Untracked", 1.0, BOX), {"appearance_id": "X", "track_segment_id": "T9-SEG1",
                                                  "timestamp_sec": 2.0, "object_class": "backpack", "bbox_json": "oops"}]
        self.assertEqual(link_track_fragments(rows), {"links": [], "chains": [],
                                                      "settings": {"max_gap_s": 3.0, "max_shift_diagonals": 0.75}})


class FindGraphContinuityTests(TempDatabaseCase):
    def test_stored_sightings_get_a_possibly_continues_edge_in_the_find_graph(self):
        import cv2
        import numpy as np

        video = Path(self._saved_env["tmp_root"]) / "occ_home.mp4"
        writer = cv2.VideoWriter(str(video), cv2.VideoWriter_fourcc(*"mp4v"), 10.0, (64, 48))
        for i in range(20):
            writer.write(np.full((48, 64, 3), i * 10, np.uint8))
        writer.release()
        footage = db_manager.save_find_footage("HOME", video.name, str(video), 0.01, 2.0, "CAM-HOME-01")
        sess = db_manager.create_find_session("HOME", "HOME Search: backpack")
        db_manager.record_find_search(search_id="SRCH-OCC-1", session_id=sess["session_id"], environment="HOME",
                                      target_object_query="backpack", source_video_id=footage["footage_id"],
                                      camera_id="CAM-HOME-01", total_appearances=3, first_seen_sec=1.0, last_seen_sec=6.0)
        rows = []
        for i, (seg, t, box) in enumerate((("T1-SEG1", 1.0, BOX), ("T1-SEG1", 3.0, BOX), ("T7-SEG1", 4.5, NEAR))):
            rows.append({"appearance_id": f"APP-OCC-{i}", "search_id": "SRCH-OCC-1", "source_video_id": "FF-OCC",
                         "camera_id": "CAM-HOME-01", "frame_idx": int(t * 10), "timestamp_sec": t,
                         "object_class": "backpack", "confidence": 0.8, "bbox_json": json.dumps(box),
                         "tracking_id": seg.split("-")[0], "track_segment_id": seg, "is_last_appearance": int(i == 2)})
        db_manager.record_find_appearances(rows)
        G = FE.build_find_evidence_graph("SRCH-OCC-1")
        edges = [(u, v, d) for u, v, d in G.edges(data=True) if d.get("relation") == "POSSIBLY_CONTINUES"]
        self.assertEqual([(u, v) for u, v, _ in edges], [("app:APP-OCC-1", "app:APP-OCC-2")])
        self.assertEqual(edges[0][2]["epistemic"], "ESTIMATED")
        self.assertTrue(any(d.get("relation") == "APPEARED_AT" for _, _, d in G.edges(data=True)), "control")

        from streamlit.testing.v1 import AppTest

        at = AppTest.from_file(str(ROOT / "app.py"), default_timeout=180)
        at.session_state["find_env"] = "HOME"
        at.run()
        at.switch_page("ui/pages/find_workspace.py").run()
        self.assertEqual([e.value.split("\n")[0] for e in at.exception], [])
        self.assertIn("🔗 Module 5 · Tracking — Possible track continuations (1)", [h.value for h in at.subheader])
        table = next(f.value for f in at.dataframe if "Fragments" in f.value.columns)
        self.assertEqual(table["Fragments"].tolist(), ["T1-SEG1 → T7-SEG1"])


if __name__ == "__main__":
    unittest.main()
