"""Hand-computed checks so that every reported metric is trustworthy."""

import unittest

import numpy as np

from evaluation import metrics as M


class BasicMetricTests(unittest.TestCase):
    def test_prf(self):
        r = M.prf(8, 2, 4)
        self.assertAlmostEqual(r["precision"], 0.8)
        self.assertAlmostEqual(r["recall"], 8 / 12)
        self.assertAlmostEqual(r["f1"], 2 * 0.8 * (2 / 3) / (0.8 + 2 / 3))
        self.assertIsNone(M.prf(0, 0, 0)["precision"])
        self.assertEqual(M.prf(0, 3, 2)["f1"], 0.0)

    def test_average_precision(self):
        # ranking: T F T  -> AP = (1/1 + 2/3) / 2
        self.assertAlmostEqual(M.average_precision([0.9, 0.8, 0.7], [True, False, True]), (1 + 2 / 3) / 2)
        self.assertIsNone(M.average_precision([0.1], [False]))

    def test_threshold_sweep(self):
        rows = M.threshold_sweep([0.9, 0.6, 0.3, 0.1], [True, False, True, False], [0.5])
        self.assertEqual((rows[0]["tp"], rows[0]["fp"], rows[0]["fn"]), (1, 1, 1))
        self.assertAlmostEqual(rows[0]["false_match_rate"], 0.5)


class AssociationTests(unittest.TestCase):
    def test_pairs_and_rates(self):
        identity = {"t1": "bag", "t2": "bag", "t3": "bag", "t4": "man", "t5": None}
        camera = {"t1": "C1", "t2": "C2", "t3": "C1", "t4": "C2", "t5": "C3"}
        truth = M.true_association_pairs(identity, camera)
        # t1-t3 share a camera -> not a cross-camera pair
        self.assertEqual(truth, {("t1", "t2"), ("t2", "t3")})
        r = M.association_metrics([("t2", "t1"), ("t1", "t4"), ("t1", "t9")], identity, camera)
        self.assertEqual((r["tp"], r["fp"], r["fn"], r["unscored_predictions"]), (1, 1, 1, 1))
        self.assertAlmostEqual(r["false_association_rate"], 0.5)
        self.assertAlmostEqual(r["missed_association_rate"], 0.5)


class ReidRankingTests(unittest.TestCase):
    def test_same_camera_matches_are_excluded(self):
        # query id 1 cam 1; gallery: same id same cam (excluded), other id, same id other cam
        dist = np.array([[0.0, 0.5, 0.7]])
        r = M.reid_ranking(dist, np.array([1]), np.array([1, 2, 1]), np.array([1]), np.array([1, 2, 2]), ranks=(1, 2))
        self.assertEqual(r["rank1"], 0.0)
        self.assertEqual(r["rank2"], 1.0)
        self.assertAlmostEqual(r["mAP"], 0.5)


class TrackingTests(unittest.TestCase):
    def test_track_labelling(self):
        identity = {"a": "p1", "b": "p1", "c": None, "d": "p2"}
        camera = {"a": "C1", "b": "C1", "c": "C1", "d": "C2"}
        r = M.track_labelling_metrics(identity, camera, gt_appearances=[("p1", "C1"), ("p2", "C2"), ("p3", "C1")])
        self.assertEqual(r["fragmentations"], 1)
        self.assertAlmostEqual(r["false_track_rate"], 0.25)
        self.assertAlmostEqual(r["appearance_recall"], 2 / 3)

    def test_frame_level_id_switch_and_idf1(self):
        box = [0, 0, 10, 10]
        gt = {f: [("g1", box)] for f in range(4)}
        pred = {0: [("p1", box)], 1: [("p1", box)], 2: [("p2", box)], 3: [("p2", box)]}
        r = M.tracking_metrics(gt, pred)
        self.assertEqual(r["id_switches"], 1)
        self.assertEqual((r["tp"], r["fp"], r["fn"]), (4, 0, 0))
        self.assertAlmostEqual(r["idf1"], 2 * 2 / 8)
        self.assertAlmostEqual(r["mota"], 1 - 1 / 4)


class OrderingTests(unittest.TestCase):
    def test_kendall_and_deviation(self):
        self.assertEqual(M.kendall_tau(["a", "b", "c"], ["a", "b", "c"]), 1.0)
        self.assertEqual(M.kendall_tau(["c", "b", "a"], ["a", "b", "c"]), -1.0)
        self.assertAlmostEqual(M.pairwise_order_accuracy(["a", "c", "b"], ["a", "b", "c"]), 2 / 3)
        d = M.timestamp_deviation({"x": 10.0, "y": 21.0}, {"x": 12.0, "y": 20.0, "z": 5.0})
        self.assertEqual(d["matched"], 2)
        self.assertAlmostEqual(d["mean_abs_s"], 1.5)


if __name__ == "__main__":
    unittest.main()
