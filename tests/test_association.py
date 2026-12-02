"""Decision rules of the cross-camera association service (no model needed)."""

import unittest
from datetime import datetime

import numpy as np

from core.timebase import Timebase
from evaluation import metrics as M
from services.correlation import track_association as TA

TB = Timebase({"s1": datetime(2026, 1, 1, 10, 0, 0), "s2": datetime(2026, 1, 1, 10, 1, 0)})
DEFAULT = {"min_seconds": 0.0, "max_seconds": 120.0, "overlapping_views": 0, "configured": True}


def trk(src, tid, cam, t0, t1, cls="person"):
    return {"source_id": src, "track_id": tid, "camera_id": cam, "object_class": cls, "t_start": t0, "t_end": t1,
            "n_obs": 3, "best_obs": f"{tid}-best"}


class TimingTests(unittest.TestCase):
    def test_within_window(self):
        t = TA._timing(TB, trk("s1", "a", "C1", 10, 30), trk("s2", "b", "C2", 0, 5), DEFAULT)
        self.assertEqual((t["order"], t["gap"], t["ok"]), ("a_before_b", 30.0, True))

    def test_outside_window_and_unknown_clock(self):
        tight = dict(DEFAULT, max_seconds=20.0, configured=True)
        self.assertFalse(TA._timing(TB, trk("s1", "a", "C1", 10, 30), trk("s2", "b", "C2", 0, 5), tight)["ok"])
        self.assertIsNone(TA._timing(TB, trk("s1", "a", "C1", 0, 1), trk("sX", "b", "C2", 0, 1), DEFAULT)["ok"])

    def test_simultaneous_needs_overlapping_views(self):
        a, b = trk("s1", "a", "C1", 50, 70), trk("s2", "b", "C2", 0, 5)  # b = 10:01:00-10:01:05
        self.assertFalse(TA._timing(TB, a, b, DEFAULT)["ok"])
        self.assertTrue(TA._timing(TB, a, b, dict(DEFAULT, overlapping_views=1))["ok"])

    def test_unconfigured_window_is_unverified(self):
        unconf = dict(DEFAULT, configured=False)
        t_seq = TA._timing(TB, trk("s1", "a", "C1", 10, 30), trk("s2", "b", "C2", 0, 5), unconf)
        self.assertEqual((t_seq["order"], t_seq["ok"], t_seq["configured"]), ("a_before_b", None, False))
        t_ov = TA._timing(TB, trk("s1", "a", "C1", 50, 70), trk("s2", "b", "C2", 0, 5), dict(unconf, overlapping_views=1))
        self.assertEqual((t_ov["order"], t_ov["ok"], t_ov["configured"]), ("overlaps", None, False))


class BandTests(unittest.TestCase):
    ok = {"ok": True}

    def test_thresholds(self):
        self.assertEqual(TA._band(0.75, "person", self.ok), "Strong candidate")
        self.assertEqual(TA._band(0.65, "person", self.ok), "Needs review")
        self.assertIsNone(TA._band(0.55, "person", self.ok))

    def test_downgrades(self):
        self.assertEqual(TA._band(0.9, "backpack", self.ok), "Needs review")      # re-ID not validated
        self.assertEqual(TA._band(0.9, "person", {"ok": None}), "Needs review")   # timing unknown
        self.assertEqual(TA._band(0.9, "person", {"ok": False}), "Timing conflict")

    def test_class_or_time_alone_never_link(self):
        a, b = trk("s1", "a", "C1", 10, 30), trk("s2", "b", "C2", 0, 5)
        emb = {("s1", "a"): {"vector": np.array([1.0, 0.0], np.float32)},
               ("s2", "b"): {"vector": np.array([0.0, 1.0], np.float32)}}   # dissimilar appearance
        scored = TA.score_pairs(__import__("pandas").DataFrame([a, b]), emb, TB, {})
        self.assertEqual(len(scored), 1)
        self.assertEqual(TA.method_pairs(scored, "reid_any"), [])
        self.assertEqual(TA.method_pairs(scored, "time_class"), [("s1:a", "s2:b")])  # baseline would link


class EndToEndMetricTests(unittest.TestCase):
    def test_reid_beats_time_class_baseline_on_constructed_case(self):
        import pandas as pd

        tracks = pd.DataFrame([trk("s1", "p1", "C1", 10, 20), trk("s1", "p2", "C1", 12, 22),
                               trk("s2", "q1", "C2", 0, 5), trk("s2", "q2", "C2", 1, 6)])
        v = {"p1": [1, 0, 0], "p2": [0, 1, 0], "q1": [0.95, 0.31, 0], "q2": [0.1, 0.99, 0.1]}
        emb = {(src, t): {"vector": (np.array(v[t], np.float32) / np.linalg.norm(v[t]))}
               for src, t in (("s1", "p1"), ("s1", "p2"), ("s2", "q1"), ("s2", "q2"))}
        scored = TA.score_pairs(tracks, emb, TB, {})
        identity = {"s1:p1": "A", "s1:p2": "B", "s2:q1": "A", "s2:q2": "B"}
        camera = {"s1:p1": "C1", "s1:p2": "C1", "s2:q1": "C2", "s2:q2": "C2"}
        ours = M.association_metrics(TA.method_pairs(scored, "reid_any"), identity, camera)
        base = M.association_metrics(TA.method_pairs(scored, "time_class"), identity, camera)
        self.assertEqual((ours["precision"], ours["recall"]), (1.0, 1.0))
        self.assertEqual((base["precision"], base["recall"]), (0.5, 1.0))


if __name__ == "__main__":
    unittest.main()
