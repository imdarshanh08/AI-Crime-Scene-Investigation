"""find_v2 (real images) benchmark: metric maths on hand-computed cases, manifest checksums, no-database guards.

Fast: no model is loaded. The manifest tests read the built dataset in outputs/benchmarks/find_v2 when it
exists (skipped otherwise); nothing is written outside a temporary folder and nothing touches a database.
"""
from __future__ import annotations

import os
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from tests.helpers import TempDatabaseCase  # noqa: E402  (must come before core.config users)

import numpy as np  # noqa: E402

from evaluation.find_benchmark.v2 import BENCHMARK_STATUS  # noqa: E402
from evaluation.find_benchmark.v2 import build_dataset as B  # noqa: E402
from evaluation.find_benchmark.v2 import common as C  # noqa: E402
from evaluation.find_benchmark.v2 import metrics as M  # noqa: E402
from evaluation.find_benchmark.v2 import score as S  # noqa: E402

HAVE_DATA = (C.DATA_DIR / "manifest.json").is_file()


class RetrievalMetricTests(unittest.TestCase):
    def test_hand_computed_ranking(self):
        # ranked a b c d; relevant a c e (e never returned)
        m = M.retrieval_metrics(["a", "b", "c", "d"], {"a", "c", "e"})
        self.assertEqual(m["P@1"], 1.0)
        self.assertAlmostEqual(m["P@5"], 2 / 5)
        self.assertAlmostEqual(m["P@10"], 2 / 10)
        self.assertAlmostEqual(m["R@5"], 2 / 3)
        self.assertAlmostEqual(m["AP"], (1 / 1 + 2 / 3) / 3)      # the unreturned positive contributes 0
        self.assertEqual(m["RR"], 1.0)
        self.assertEqual(m["FP@5"], 2)
        self.assertEqual(m["FP@10"], 2)
        self.assertEqual(m["n_relevant"], 3)

    def test_ignore_removes_items_before_scoring(self):
        m = M.retrieval_metrics(["a", "b", "c", "d"], {"a", "c", "e"}, ignore={"a"})
        self.assertAlmostEqual(m["AP"], (1 / 2) / 2)
        self.assertEqual(m["RR"], 0.5)
        self.assertEqual(m["P@1"], 0.0)
        self.assertEqual(M.rank_of(["a", "b", "c"], "c", ignore={"a"}), 2)
        self.assertIsNone(M.rank_of(["a", "b"], "z"))

    def test_nothing_returned_and_negative_control(self):
        m = M.retrieval_metrics([], {"a"})
        self.assertEqual((m["AP"], m["RR"], m["P@1"], m["R@10"]), (0.0, 0.0, 0.0, 0.0))
        n = M.retrieval_metrics(["x", "y", "z"], set())
        self.assertIsNone(n["AP"])
        self.assertIsNone(n["P@1"])
        self.assertEqual(n["FP@5"], 3)

    def test_perfect_ranking(self):
        m = M.retrieval_metrics(["a", "b", "c"], {"a", "b"})
        self.assertEqual((m["AP"], m["RR"], m["P@1"], m["R@5"]), (1.0, 1.0, 1.0, 1.0))
        self.assertEqual(M.ap_bootstrap_ci(["a", "b", "c"], {"a", "b"}, ["a", "b", "c"], n_boot=50), [1.0, 1.0])


class DetectionMetricTests(unittest.TestCase):
    def test_iou(self):
        self.assertAlmostEqual(M.iou([0, 0, 10, 10], [5, 0, 15, 10]), 50 / 150)
        self.assertEqual(M.iou([0, 0, 1, 1], [2, 2, 3, 3]), 0.0)

    def test_greedy_one_to_one_matching(self):
        gts = [[0, 0, 10, 10], [20, 0, 30, 10]]
        preds = [[0, 0, 10, 10], [1, 0, 11, 10], [50, 50, 60, 60]]   # duplicate on gt0, one far away
        gm, pm = M.match_detections(gts, preds, 0.5)
        self.assertEqual(gm, [True, False])
        self.assertEqual(pm, [True, False, False])

    def test_t2_scorer_counts(self):
        gt = {"i1": {"objects": [{"class": "cup", "bbox": [0, 0, 10, 10], "size_bucket": "small",
                                  "occlusion_bucket": "none_lt_0.05"},
                                 {"class": "cup", "bbox": [20, 0, 30, 10], "size_bucket": "small",
                                  "occlusion_bucket": "none_lt_0.05"}], "clutter_bucket": "2-4"}}
        dets = {"original": {"i1": [["cup", 0.9, 0, 0, 10, 10], ["bowl", 0.5, 20, 0, 30, 10]]}}
        o = S.score_t2(dets, gt)["original"]["overall"]
        self.assertEqual((o["tp"], o["fp"], o["fn"]), (1, 1, 1))
        self.assertEqual((o["precision"], o["recall"]), (0.5, 0.5))


class ReidMetricTests(unittest.TestCase):
    def test_adjusted_ranks_and_query_metrics(self):
        self.assertEqual(M.adjusted_positive_ranks([2, 5], [1, 3]), [1, 3])
        q = M.reid_query_metrics([1, 3])
        self.assertEqual((q["rank1"], q["rank5"], q["RR"]), (1, 1, 1.0))
        self.assertAlmostEqual(q["AP"], (1 / 1 + 2 / 3) / 2)
        self.assertIsNone(M.reid_query_metrics([]))

    def test_protocol_excludes_same_camera_and_junk(self):
        # gallery: 0 same id same cam (excluded), 1 junk (excluded), 2 distractor, 3 same id other cam
        g_ids = np.array([7, -1, 0, 7])
        g_cams = np.array([1, 2, 3, 4])
        scores = np.array([0.9, 0.8, 0.7, 0.6])
        e = M.reid_ranked_entry(scores, g_ids, 7)
        r = M.score_reid_entry(e, 1, g_cams)
        self.assertEqual(r["rank1"], 0)                 # the distractor outranks the only valid positive
        self.assertEqual(r["rank5"], 1)
        self.assertAlmostEqual(r["AP"], 0.5)
        self.assertAlmostEqual(r["RR"], 0.5)


class StatisticsTests(unittest.TestCase):
    def test_bootstrap_ci_and_insufficient_flag(self):
        self.assertEqual(M.bootstrap_ci([0.5] * 20), [0.5, 0.5])
        self.assertIsNone(M.bootstrap_ci([1.0]))
        a = M.cell([0.0, 1.0] * 10, "q")
        b = M.cell([0.0, 1.0] * 10, "q")
        self.assertEqual(a, b)                          # fixed seed: reproducible
        self.assertEqual((a["value"], a["n"], a["insufficient"]), (0.5, 20, False))
        self.assertLess(a["ci95"][0], 0.5)
        self.assertGreater(a["ci95"][1], 0.5)
        self.assertTrue(M.cell([1.0] * 9, "q")["insufficient"])


class LabelTests(unittest.TestCase):
    def test_buckets(self):
        self.assertEqual([C.size_bucket(a) for a in (1023, 1024, 9215, 9216)], ["small", "medium", "medium", "large"])
        self.assertEqual([C.occlusion_bucket(f) for f in (0.0, 0.05, 0.49, 0.5)],
                         ["none_lt_0.05", "partial_lt_0.5", "partial_lt_0.5", "heavy_ge_0.5"])
        self.assertEqual([C.clutter_bucket(n) for n in (0, 1, 4, 5, 10)], ["0", "1", "2-4", "5-9", "10+"])

    def test_occlusion_proxy_and_label_parsing(self):
        self.assertEqual(B.occlusion_proxy([[0, 0, 10, 10], [5, 0, 15, 10], [40, 40, 50, 50]]), [0.5, 0.5, 0.0])
        objs = B.parse_yolo_labels("41 0.5 0.5 0.5 0.25\n", 100, 200)
        self.assertEqual(objs[0]["class"], "cup")
        self.assertEqual(objs[0]["bbox"], [25.0, 75.0, 75.0, 125.0])

    def test_degraded_copies_are_deterministic(self):
        img = (np.arange(48 * 64 * 3) % 251).astype(np.uint8).reshape(48, 64, 3)
        before = img.copy()
        for cond in C.CONDITIONS[1:]:
            a, ext = B.degrade(img, cond, "000000000001")
            b, _ = B.degrade(img, cond, "000000000001")
            self.assertEqual(a, b, cond)
        self.assertTrue(np.array_equal(img, before), "the source array must never be modified")
        self.assertNotEqual(B.degrade(img, "low_light", "000000000001")[0], B.degrade(img, "low_light", "000000000002")[0])

    def test_t1_scorer_on_tiny_gallery(self):
        gt = {"i1": {"classes": ["cup"], "objects": [{"class": "cup", "area_px": 500.0, "size_bucket": "small",
                                                      "occlusion_proxy": 0.0, "occlusion_bucket": "none_lt_0.05"}],
                     "clutter_bucket": "1"},
              "i2": {"classes": ["bowl"], "objects": [{"class": "bowl", "area_px": 9e4, "size_bucket": "large",
                                                       "occlusion_proxy": 0.0, "occlusion_bucket": "none_lt_0.05"}],
                     "clutter_bucket": "1"}}
        q = {"query_id": "C-cup", "text": "cup", "kind": "class", "intended_classes": ["cup"]}
        r = S.score_t1_query(["i2", "i1"], q, gt)
        self.assertEqual(r["metrics"]["AP"], 0.5)
        self.assertEqual(r["group"]["sibling_FP@10"], 1)     # the bowl image is a same-group distractor
        self.assertEqual(r["buckets"]["size"]["small"]["AP"], 0.5)


@unittest.skipUnless(HAVE_DATA, "find_v2 dataset not built (python -m evaluation.find_benchmark.v2.build_dataset)")
class ManifestTests(unittest.TestCase):
    def setUp(self):
        self.m = C.load_manifest()

    def test_coco_files_labels_and_metadata_match_their_checksums(self):
        entries = self.m["coco128"]["files"] + self.m["coco128"]["label_files"] + [self.m["ground_truth"],
                                                                                    self.m["queries"]]
        self.assertEqual(C.verify_files(entries), [])
        self.assertEqual(len(self.m["coco128"]["files"]), self.m["coco128"]["images"] * len(C.CONDITIONS))

    def test_market_sample_matches_checksums(self):
        files = self.m["market1501"]["files"]
        rng = np.random.default_rng(1)
        sample = [files[i] for i in rng.choice(len(files), 200, replace=False)]
        self.assertEqual(C.verify_files(sample), [])

    def test_every_entry_has_provenance_and_degraded_copies_are_labelled(self):
        for e in self.m["coco128"]["files"]:
            self.assertTrue(e["sha256"] and e["original_path"] and e["licence"] and e["source_dataset"])
            if e["condition"] != "original":
                self.assertIn("synthetic degradation of real images", e["derivation"])
                self.assertTrue(e["path"].startswith("outputs/benchmarks/find_v2/"))
            else:
                self.assertTrue(e["path"].startswith("datasets/coco128/"))
        self.assertEqual(self.m["status"], BENCHMARK_STATUS)

    def test_tampering_is_detected(self):
        tmp = Path(tempfile.mkdtemp(prefix="find_v2_test_"))
        try:
            p = tmp / "x.bin"
            p.write_bytes(b"abc")
            entry = {"path": str(p), "sha256": C.sha256_file(p)}
            self.assertEqual(C.verify_files([entry]), [])
            p.write_bytes(b"abd")
            self.assertEqual(len(C.verify_files([entry])), 1)
            self.assertEqual(len(C.verify_files([{"path": str(tmp / "missing"), "sha256": "0"}])), 1)
        finally:
            shutil.rmtree(tmp, ignore_errors=True)


class NoDatabaseGuardTests(TempDatabaseCase):
    def test_v2_modules_import_no_project_module(self):
        code = ("import sys; import evaluation.find_benchmark.v2.score, evaluation.find_benchmark.v2.build_dataset, "
                "evaluation.find_benchmark.v2.backend_clip, evaluation.find_benchmark.v2.backend_find, "
                "evaluation.find_benchmark.v2.backend_reid_project; "
                "bad=[m for m in ('core.config','storage.db_manager','services.find.finder_engine') if m in sys.modules]; "
                "sys.exit(1 if bad else 0)")
        env = {k: v for k, v in os.environ.items() if not k.startswith("TRACE_AI_")}
        r = subprocess.run([sys.executable, "-c", code], cwd=str(ROOT), env=env, capture_output=True, text=True,
                           timeout=120)
        self.assertEqual(r.returncode, 0, r.stderr)

    def test_backends_refuse_the_project_case_database(self):
        from storage import db_manager

        from evaluation.find_benchmark.v2 import backend_find, backend_reid_project

        real = ROOT / "database" / "investigation_master.db"
        with mock.patch.object(db_manager, "MASTER_DB_PATH", real):
            with self.assertRaises(RuntimeError):
                backend_find.run()
            with self.assertRaises(RuntimeError):
                backend_reid_project.run()

    def test_clip_backend_refuses_inside_a_process_with_project_modules(self):
        from evaluation.find_benchmark.v2 import backend_clip

        import core.config  # noqa: F401  (already imported by the test helpers)
        with self.assertRaises(RuntimeError):
            backend_clip._guard()

    def test_output_guard(self):
        with self.assertRaises(ValueError):
            C.check_output_dir(ROOT / "database")
        with self.assertRaises(ValueError):
            C.check_output_dir(ROOT / "uploads" / "x")
        self.assertEqual(C.check_output_dir(C.DATA_DIR), C.DATA_DIR.resolve())


if __name__ == "__main__":
    unittest.main()
