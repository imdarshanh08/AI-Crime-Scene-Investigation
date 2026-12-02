"""Stage H: SYNTHETIC FIND benchmark (find_v1) - determinism, schema, evaluator maths, isolation.

Every clip is written to a temporary folder; nothing is registered in a case or database. The
isolation test runs the real FIND search (with a stand-in detector) through the benchmark runner and
checks that the caller's database gained no rows.
"""
from __future__ import annotations

import hashlib
import json
import shutil
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from tests.helpers import TempDatabaseCase  # noqa: E402  (must come before core.config)

from evaluation.find_benchmark import BENCHMARK_STATUS  # noqa: E402
from evaluation.find_benchmark import evaluate as EV  # noqa: E402
from evaluation.find_benchmark import generate as GEN  # noqa: E402

CLIPS = ["C04", "C06"]          # photo patch + passing occluder; drawn bottle placed then removed
MAX_S = 2.0                     # 24 frames each: enough to exercise every code path quickly


def _sha(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


class _TmpDirCase(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp(prefix="find_bench_test_"))

    def tearDown(self):
        shutil.rmtree(self.tmp, ignore_errors=True)


@unittest.skipIf(GEN.photo_source_path() is None, "ultralytics sample image bus.jpg not installed")
class GeneratorTests(_TmpDirCase):
    def test_same_seed_gives_identical_clips_and_ground_truth(self):
        a = GEN.generate_dataset(self.tmp / "a", clip_ids=CLIPS, max_duration_s=MAX_S)
        b = GEN.generate_dataset(self.tmp / "b", clip_ids=CLIPS, max_duration_s=MAX_S)
        self.assertEqual(a["content_fingerprint_sha256"], b["content_fingerprint_sha256"])
        for ca, cb in zip(a["clips"], b["clips"]):
            self.assertEqual((ca["sha256"], ca["gt_sha256"], ca["frames_sha256"]),
                             (cb["sha256"], cb["gt_sha256"], cb["frames_sha256"]))
        c = GEN.generate_dataset(self.tmp / "c", seed=GEN.DEFAULT_SEED + 1, clip_ids=CLIPS, max_duration_s=MAX_S)
        self.assertNotEqual(a["content_fingerprint_sha256"], c["content_fingerprint_sha256"], "seed must matter")

    def test_manifest_and_ground_truth_schema(self):
        out = self.tmp / "ds"
        m = GEN.generate_dataset(out, clip_ids=CLIPS, max_duration_s=MAX_S)
        disk = json.loads((out / "manifest.json").read_text(encoding="utf-8"))
        self.assertEqual(disk["content_fingerprint_sha256"], m["content_fingerprint_sha256"])
        self.assertEqual(disk["schema"], GEN.MANIFEST_SCHEMA)
        self.assertIn("SYNTHETIC", disk["status"])
        self.assertTrue(disk["not_case_evidence"])
        self.assertFalse(disk["registered_in_database"])
        self.assertTrue((out / "README.md").is_file())
        self.assertIn("SYNTHETIC", (out / "README.md").read_text(encoding="utf-8"))
        for clip in disk["clips"]:
            self.assertEqual(_sha(out / clip["file"]), clip["sha256"], "manifest sha256 per clip")
            gt = json.loads((out / clip["gt_file"]).read_text(encoding="utf-8"))
            self.assertEqual(gt["schema"], GEN.GT_SCHEMA)
            self.assertEqual(len(gt["frames_detail"]), gt["frames"])
            self.assertIn(gt["conditions"]["lighting"], ("normal", "low_light", "backlight"))
            for frame in gt["frames_detail"]:
                for e in frame["objects"]:
                    for key in ("object_id", "class", "bbox", "visible_bbox", "occlusion_fraction",
                                "visible_fraction", "visible", "size_bucket", "occlusion_bucket"):
                        self.assertIn(key, e)
                    self.assertEqual(e["visible"], e["visible_fraction"] >= GEN.VISIBLE_MIN_FRACTION)
                    self.assertEqual(e["occlusion_bucket"], GEN._bucket_occ(e["occlusion_fraction"]))
            for obj in gt["objects"]:
                vis = [f["frame_idx"] for f in gt["frames_detail"]
                       for e in f["objects"] if e["object_id"] == obj["object_id"] and e["visible"]]
                if vis:
                    self.assertAlmostEqual(obj["first_seen_s"], vis[0] / gt["fps"], places=3)
                    self.assertAlmostEqual(obj["last_seen_s"], vis[-1] / gt["fps"], places=3)
        bottle = json.loads((out / "gt" / "C06.json").read_text(encoding="utf-8"))
        self.assertEqual(bottle["objects"][0]["source_type"], "drawn")
        self.assertIsNone(bottle["objects"][0]["first_seen_s"], "bottle is placed at 3 s, after the 2 s cut")

    def test_output_guard_refuses_case_folders(self):
        for bad in (GEN.ROOT / "uploads" / "x", GEN.ROOT / "database" / "x", GEN.ROOT / "outputs" / "find_evidence"):
            with self.assertRaises(ValueError):
                GEN.check_output_dir(bad)
        self.assertEqual(GEN.check_output_dir(GEN.DEFAULT_OUT), GEN.DEFAULT_OUT.resolve())
        self.assertEqual(GEN.check_output_dir(self.tmp), self.tmp.resolve())


def _gt(fps=10, frames=10):
    """Hand-made ground truth: one person visible on frames 0-5 at [0,0,10,10], present-not-visible on 6."""
    detail = []
    for fi in range(frames):
        objs = []
        if fi <= 6:
            objs.append({"object_id": "O1", "class": "person", "bbox": [0, 0, 10, 10],
                         "visible_bbox": [0, 0, 10, 10] if fi <= 5 else [0, 0, 2, 10],
                         "occlusion_fraction": 0.0 if fi <= 5 else 0.8, "visible_fraction": 1.0 if fi <= 5 else 0.2,
                         "visible": fi <= 5, "size_bucket": "small",
                         "occlusion_bucket": "none" if fi <= 5 else "heavy"})
        detail.append({"frame_idx": fi, "timestamp_s": fi / fps, "objects": objs})
    return {"clip_id": "HAND", "fps": fps, "frames": frames, "conditions": {"lighting": "low_light"},
            "objects": [{"object_id": "O1", "class": "person", "motion": "static", "source_type": "drawn",
                         "visibility_intervals_s": [[0.0, 0.5]]}],
            "frames_detail": detail}


def _p(fi, box, cls="person", track="TRK-1"):
    return {"frame_idx": fi, "timestamp_sec": fi / 10, "bbox_json": json.dumps(box), "object_class": cls,
            "confidence": 0.9, "tracking_id": track, "track_segment_id": f"{track}-SEG1"}


class EvaluatorMathsTests(unittest.TestCase):
    def test_iou(self):
        self.assertAlmostEqual(EV.iou([0, 0, 10, 10], [5, 0, 15, 10]), 50 / 150)
        self.assertEqual(EV.iou([0, 0, 10, 10], [10, 0, 20, 10]), 0.0)
        self.assertEqual(EV.iou([0, 0, 10, 10], None), 0.0)
        self.assertAlmostEqual(EV.iou([0, 0, 10, 10], [0, 0, 10, 10]), 1.0)

    def test_hand_made_predictions(self):
        preds = [
            _p(0, [0, 0, 10, 10]),                 # TP
            _p(2, [6, 0, 16, 10]),                 # IoU 0.25 -> FP, and the object is a FN
            # frame 4: nothing -> FN
            _p(6, [0, 0, 10, 10]),                 # matches a present-but-not-visible object -> ignored
            _p(8, [0, 0, 10, 10]),                 # no object -> FP
            _p(8, [50, 50, 60, 60], cls="car"),    # other class: not scored for a person query
        ]
        ev = EV.evaluate_clip(_gt(), preds, sample_stride=2, query_classes=["person"])
        self.assertEqual(ev["frames_evaluated"], 5)
        pc = ev["per_class"]["person"]
        self.assertEqual((pc["tp"], pc["fp"], pc["fn"], pc["ignored"]), (1, 2, 2, 1))
        self.assertAlmostEqual(pc["precision"], round(1 / 3, 4))
        self.assertAlmostEqual(pc["recall"], round(1 / 3, 4))
        self.assertAlmostEqual(pc["f1"], round(1 / 3, 4))
        t = ev["timing"]["person"]
        self.assertEqual((t["gt_first_seen_s"], t["gt_last_seen_s"]), (0.0, 0.5))
        self.assertEqual(t["gt_last_seen_sampled_s"], 0.4)       # frame 5 is never sampled at stride 2
        self.assertEqual((t["pred_first_seen_s"], t["pred_last_seen_s"]), (0.0, 0.8))
        self.assertAlmostEqual(t["last_seen_error_s"], 0.3)
        self.assertAlmostEqual(t["last_seen_error_vs_sampled_s"], 0.4)
        self.assertFalse(t["missed_entirely"])
        self.assertEqual(ev["condition_recall"]["lighting"]["low_light"], {"tp": 1, "fn": 2, "recall": round(1 / 3, 4)})
        self.assertEqual(ev["condition_recall"]["occlusion"]["none"]["tp"], 1)
        self.assertEqual(ev["tracking"]["O1"]["distinct_track_ids"], 1)

        loose = EV.evaluate_clip(_gt(), preds, sample_stride=2, query_classes=["person"], iou_threshold=0.2)
        self.assertEqual(loose["per_class"]["person"]["tp"], 2, "IoU 0.25 counts at a 0.2 threshold")

    def test_unsupported_query_scores_nothing_and_empty_clip_flags_false_sightings(self):
        ev = EV.evaluate_clip(_gt(), [_p(0, [0, 0, 10, 10])], sample_stride=2, query_classes=[])
        self.assertEqual(ev["classes_evaluated"], [])
        self.assertEqual(ev["overall"]["tp"] + ev["overall"]["fp"] + ev["overall"]["fn"], 0)
        empty = {**_gt(), "frames_detail": [{"frame_idx": i, "objects": []} for i in range(10)], "objects": []}
        ev2 = EV.evaluate_clip(empty, [_p(4, [0, 0, 10, 10])], sample_stride=2, query_classes=["person"])
        self.assertTrue(ev2["timing"]["person"]["false_sighting_in_empty_clip"])
        self.assertEqual(ev2["per_class"]["person"]["fp"], 1)
        self.assertIsNone(ev2["per_class"]["person"]["recall"], "no ground truth: recall undefined, not 0")

    def test_aggregate_pools_counts_and_track_fragmentation(self):
        a = EV.evaluate_clip(_gt(), [_p(0, [0, 0, 10, 10], track="TRK-1"), _p(2, [0, 0, 10, 10], track="TRK-2")],
                             sample_stride=2, query_classes=["person"])
        b = EV.evaluate_clip(_gt(), [_p(4, [0, 0, 10, 10])], sample_stride=2, query_classes=["person"])
        agg = EV.aggregate([a, b])
        self.assertEqual(agg["status"], BENCHMARK_STATUS)
        self.assertEqual((agg["overall"]["tp"], agg["overall"]["fn"]), (3, 3))
        self.assertEqual(agg["tracking"]["extra_track_ids"], 1)
        self.assertEqual(agg["timing"]["person"]["searches"], 2)


@unittest.skipIf(GEN.photo_source_path() is None, "ultralytics sample image bus.jpg not installed")
class RunnerIsolationTests(TempDatabaseCase):
    def _counts(self):
        from storage import db_manager

        with db_manager.get_db_connection() as conn:
            return {t: conn.execute(f"SELECT COUNT(*) FROM {t}").fetchone()[0]
                    for t in ("evidence_sources", "find_footage", "find_sessions", "find_searches",
                              "find_appearances", "investigations")}

    def test_real_find_search_through_the_runner_creates_no_rows_in_the_callers_database(self):
        from services.find import finder_engine as FE

        data = Path(self._saved_env["tmp_root"]) / "bench"
        GEN.generate_dataset(data, clip_ids=["C04"], max_duration_s=1.0)
        before = self._counts()

        class _NoDetections:
            names = {0: "person"}

            def track(self, frame, **kwargs):
                return [SimpleNamespace(boxes=None)]

        with mock.patch.object(FE, "load_model", side_effect=lambda fresh=False: _NoDetections()):
            res = EV.run_benchmark(data, stride=5)
        self.assertEqual(self._counts(), before, "benchmark must not write to the caller's database")
        self.assertEqual(res["status"], BENCHMARK_STATUS)
        self.assertEqual(res["settings"]["tracker"], "bytetrack")
        self.assertEqual([r["query"] for r in res["runs"]], ["person", "gun"])
        person, gun = res["runs"]
        self.assertEqual((person["mapping_kind"], person["analysis_status"]), ("EXACT", "COMPLETED"))
        self.assertEqual(person["evaluation"]["overall"]["recall"], 0.0, "no detections -> every visible frame missed")
        self.assertEqual((gun["mapping_kind"], gun["total_appearances"]), ("UNSUPPORTED_CLASS", 0))
        self.assertTrue(all(m["correct"] for m in res["query_mapping_checks"]))
        self.assertGreater(res["isolation"]["throwaway_db_counts_after"]["find_searches"],
                           res["isolation"]["throwaway_db_counts_before"]["find_searches"])

    def test_tampered_clip_is_refused(self):
        data = Path(self._saved_env["tmp_root"]) / "bench"
        GEN.generate_dataset(data, clip_ids=["C06"], max_duration_s=0.5)
        with open(data / "clips" / "C06.mp4", "ab") as fh:
            fh.write(b"x")
        with self.assertRaises(ValueError):
            EV.run_benchmark(data, search_fn=lambda **kw: {"appearances": []})

    def test_refuses_the_project_case_database(self):
        from storage import db_manager

        with mock.patch.object(db_manager, "MASTER_DB_PATH", EV.ROOT / "database" / "investigation_master.db"):
            with self.assertRaises(RuntimeError):
                EV._assert_not_project_db()


if __name__ == "__main__":
    unittest.main()
