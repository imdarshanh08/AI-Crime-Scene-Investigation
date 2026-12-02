"""R3D-CLS / KI-08 re-verification: no reconstructed element claims OBSERVED, rejected detections are never drawn,
and a dense tracker run made from a different file version is not used."""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from tests.helpers import TempDatabaseCase, obs  # noqa: E402  (must come before core.config)

from services.reconstruction import scene_spec as SPEC  # noqa: E402
from storage import db_manager  # noqa: E402


def _det(oid, t, cx, status="Pending", track="CAM-A-T1-person"):
    r = obs(oid, "SRC-A", "CAM-A", t, obj="person", track=track, conf=0.8, status=status)
    r["Bounding Box"] = f"[{cx - 20}, 480, {cx + 20}, 600]"
    return r


class ReconstructionClassTests(TempDatabaseCase):
    def setUp(self):
        super().setUp()
        db_manager.save_source_record("SRC-A", "SRC-A.mp4", "/tmp/SRC-A.mp4", "CCTV", camera_id="CAM-A",
                                      sha256_hash="A" * 64, width=1280, height=720, fps=25.0)
        db_manager.save_observations_batch([_det("a0", 0.0, 200), _det("a1", 1.0, 300, status="Rejected"),
                                            _det("a2", 2.0, 400, status="Approved"), _det("a3", 3.0, 500)])

    def _add_dense_run(self, source_sha):
        with db_manager.get_db_connection() as conn:
            conn.execute("INSERT INTO trajectory_runs VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
                         ("TRJ-X", "SRC-A", source_sha, "m.pt", "bytetrack.yaml", 0.35, 25.0, 5, 100, 20, 1.0, 1, 1.0,
                          db_manager._now()))
            for f in range(0, 80, 5):
                conn.execute("INSERT INTO track_points VALUES (?,?,?,?,?,?,?,?,?,?,?)",
                             ("TRJ-X", "SRC-A", f, f / 25.0, "CAM-A-T1-person", "person", 0.8, 180 + f * 4, 480,
                              220 + f * 4, 600))

    def test_a_partly_rejected_track_never_draws_the_rejected_detection(self):
        e = next(e for e in SPEC.build_spec(["SRC-A"], quality="draft")["entities"])
        self.assertEqual(sorted(p["obs_id"] for p in e["samples"]), ["a0", "a2", "a3"])
        self.assertNotIn("Rejected", {p["review"] for p in e["samples"]})
        self.assertEqual((e["rejected_samples"], e["approved_samples"]), (1, 1))

    def test_nothing_in_the_spec_is_labelled_observed(self):
        self._add_dense_run("A" * 64)                       # same file version: the run may be used
        spec = SPEC.build_spec(["SRC-A"], quality="draft")
        e = spec["entities"][0]
        self.assertIn("dense tracker run", e["sample_source"], "control: dense samples without evidence are present")
        self.assertTrue(any(not p["obs_id"] for p in e["samples"]))
        self.assertEqual((e["presence"], e["position"]), ("ESTIMATED", "ESTIMATED"))
        text = json.dumps({k: spec[k] for k in ("entities", "events", "links", "markers") if k in spec})
        self.assertNotIn('"OBSERVED"', text)

    def test_a_dense_run_of_another_file_version_is_not_used(self):
        self._add_dense_run("B" * 64)                       # computed on a different file
        e = SPEC.build_spec(["SRC-A"], quality="draft")["entities"][0]
        self.assertIn("evidence records only", e["sample_source"])
        self.assertTrue(all(p["obs_id"] for p in e["samples"]))


if __name__ == "__main__":
    import unittest

    unittest.main()
