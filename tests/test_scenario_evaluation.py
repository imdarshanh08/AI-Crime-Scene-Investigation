"""The scenario evaluation pipeline, end to end, on a small constructed case in a temporary database."""

import unittest

import numpy as np

from tests.helpers import TempDatabaseCase, obs
from evaluation import ground_truth as GT
from evaluation import scenario
from storage import db_manager


def _vec(*v):
    a = np.array(v, dtype=np.float32)
    return (a / np.linalg.norm(a)).tobytes()


class ScenarioEvaluationTests(TempDatabaseCase):
    def setUp(self):
        super().setUp()
        for sid, cam, start in (("s1", "CAM-01", "2026-01-01 10:00:00"), ("s2", "CAM-02", "2026-01-01 10:01:00")):
            db_manager.save_source_record(sid, f"{sid}.mp4", f"/tmp/{sid}.mp4", "CCTV", camera_id=cam, sha256_hash=sid * 32)
            db_manager.update_source_metadata(sid, recorded_start=start)
        rows = []
        for sid, cam, trk, ts in (("s1", "CAM-01", "T1-person", (10, 20)), ("s1", "CAM-01", "T2-person", (12, 25)),
                                  ("s1", "CAM-01", "T3-person", (40, 41)),
                                  ("s2", "CAM-02", "T7-person", (5, 15)), ("s2", "CAM-02", "T8-person", (6, 9))):
            for i, t in enumerate(ts):
                rows.append(obs(f"{sid}{trk}{i}", sid, cam, float(t), track=f"{cam}-{trk}"))
                rows[-1]["Bounding Box"] = f"[{i}, 0, {i + 10}, 20]"
        db_manager.save_observations_batch(rows)
        vectors = {"CAM-01-T1-person": (1, 0, 0), "CAM-01-T2-person": (0, 1, 0), "CAM-01-T3-person": (0, 0, 1),
                   "CAM-02-T7-person": (0.95, 0.2, 0), "CAM-02-T8-person": (0.2, 0.95, 0)}
        with db_manager.get_db_connection() as conn:
            for trk, v in vectors.items():
                sid = "s1" if trk.startswith("CAM-01") else "s2"
                conn.execute("INSERT INTO track_embeddings VALUES (?, ?, 'osnet', 2, 2, ?, 'now')", (sid, trk, _vec(*v)))
            # One correct, approved association on a verified clock, recorded by the association service.
            conn.execute("""INSERT INTO track_associations (association_id, source_a, track_a, camera_a, source_b, track_b,
                camera_b, object_class, appearance_similarity, time_order, time_gap_seconds, time_basis, transit_ok,
                band, review_status, reasoning, created_at, updated_at) VALUES ('A1', 's1', 'CAM-01-T1-person', 'CAM-01', 's2',
                'CAM-02-T7-person', 'CAM-02', 'person', 0.97, 'a_before_b', 45, 'VERIFIED_SYNCHRONIZED', 1, 'Strong candidate',
                'Approved', 'test', 'now', 'now')""")
        for sid, trk, ident in (("s1", "CAM-01-T1-person", "red bag carrier"), ("s1", "CAM-01-T2-person", "grey hoodie"),
                                ("s1", "CAM-01-T3-person", None),
                                ("s2", "CAM-02-T7-person", "red bag carrier"), ("s2", "CAM-02-T8-person", "grey hoodie")):
            GT.save_track_label(sid, trk, ident)
        import pandas as pd

        GT.save_appearances(pd.DataFrame([
            {"gt_identity": "red bag carrier", "camera_id": "CAM-01", "t_start": 9.0, "t_end": 21.0},
            {"gt_identity": "red bag carrier", "camera_id": "CAM-02", "t_start": 5.0, "t_end": 15.0},
            {"gt_identity": "grey hoodie", "camera_id": "CAM-01", "t_start": 12.0, "t_end": 25.0},
            {"gt_identity": "grey hoodie", "camera_id": "CAM-02", "t_start": 6.0, "t_end": 9.0},
        ]))

    def test_full_evaluation(self):
        r = scenario.run(save=False)
        self.assertEqual(r["status"], "measured")
        self.assertEqual(r["tracking"]["false_tracks"], 1)
        self.assertEqual(r["association"]["true_pairs"], 2)
        reid = r["association"]["methods"]["reid_any"]
        self.assertEqual((reid["tp"], reid["fp"], reid["fn"]), (2, 0, 0))
        base = r["association"]["methods"]["time_class"]
        self.assertGreater(base["fp"], 0)                      # time+class links the wrong people too
        links = r["graph"]["identity_links"]                   # only the one stored association is in the graph
        self.assertEqual((links["tp"], links["fn"]), (1, 1))
        self.assertEqual(r["graph"]["temporal_direction_accuracy"], 1.0)
        self.assertEqual(r["graph"]["provenance_completeness"], 1.0)
        ret = r["reconstruction"]["per_identity_retrieval"]["red bag carrier"]
        self.assertEqual((ret["precision"], ret["recall"]), (1.0, 1.0))
        self.assertEqual(r["reconstruction"]["timestamp_deviation"]["matched"], 4)

    def test_no_labels_reports_not_evaluated(self):
        with db_manager.get_db_connection() as conn:
            conn.execute("DELETE FROM gt_track_labels")
        self.assertEqual(scenario.run(save=False)["status"], "not evaluated")


if __name__ == "__main__":
    unittest.main()
