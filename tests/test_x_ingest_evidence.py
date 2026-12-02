"""Unified intake consolidation: one ``intake.ingest_evidence`` for every route.

Temporary databases and folders only (TempDatabaseCase); no real case data is touched.
"""
from __future__ import annotations

import hashlib
import io
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from tests.helpers import TempDatabaseCase  # noqa: E402  (must come before core.config)

import cv2  # noqa: E402
import numpy as np  # noqa: E402

from core import config  # noqa: E402
from services.gatekeeper.gatekeeper import get_lifecycle_state  # noqa: E402
from services.media import intake  # noqa: E402
from storage import db_manager  # noqa: E402

NOT_A_VIDEO = b"this is plain text pretending to be a video file " * 40


class _Upload(io.BytesIO):
    def __init__(self, data: bytes, name: str):
        super().__init__(data)
        self.name, self.size = name, len(data)


def _video_bytes(folder: Path, seed: int) -> bytes:
    path = folder / f"v{seed}.mp4"
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), 10.0, (64, 48))
    rng = np.random.default_rng(seed)
    for _ in range(12):
        writer.write(rng.integers(0, 255, (48, 64, 3), dtype=np.uint8))
    writer.release()
    return path.read_bytes()


class IngestEvidenceTests(TempDatabaseCase):
    def setUp(self):
        super().setUp()
        self.tmp = Path(tempfile.mkdtemp(prefix="ingest_src_"))
        self.a = db_manager.create_investigation("Ingest A")["investigation_id"]
        self.b = db_manager.create_investigation("Ingest B")["investigation_id"]
        self.video = _video_bytes(self.tmp, 7)
        self.sha = hashlib.sha256(self.video).hexdigest()

    def _events(self, **where):
        q = "SELECT action, case_id, source_id, details FROM chain_of_custody_events WHERE 1=1"
        args = []
        for k, v in where.items():
            q += f" AND {k} = ?"
            args.append(v)
        with db_manager.get_db_connection() as conn:
            return [dict(r) for r in conn.execute(q + " ORDER BY rowid", tuple(args))]

    def _quarantined(self):
        folder = Path(config.OUTPUT_DIR) / "quarantine"
        return [p for p in folder.rglob("*") if p.is_file() and not p.name.endswith(".rejection.json")] \
            if folder.exists() else []

    def test_case_bound_intake_registers_source_lifecycle_and_intake_event(self):
        res = intake.ingest_evidence(_Upload(self.video, "gate cam.mp4"), "CCTV", "INVESTIGATE upload", self.a)
        self.assertEqual(res.status, "registered", res.message)
        self.assertEqual((res.sha256, res.source["source_id"], res.source["investigation_id"]),
                         (self.sha, self.sha[:12], self.a))
        self.assertEqual(Path(res.stored_path).read_bytes(), self.video, "stored copy is byte-identical")
        self.assertEqual(get_lifecycle_state(self.sha[:12])["state"], "REGISTERED")
        intake_ev = [e for e in self._events(source_id=self.sha[:12]) if e["action"] == "INTAKE"]
        self.assertEqual(len(intake_ev), 1)
        self.assertIn("route=INVESTIGATE upload", intake_ev[0]["details"])
        self.assertIn(f"case={self.a}", intake_ev[0]["details"])
        self.assertTrue(res.custody_event_id)

    def test_no_case_means_nothing_is_stored(self):
        before = sorted(p.name for p in intake.UPLOAD_DIR.iterdir())
        for case in ("", None, "INV-DOES-NOT-EXIST"):
            with self.subTest(case=case):
                res = intake.ingest_evidence(_Upload(self.video, "x.mp4"), "CCTV", "INVESTIGATE upload", case)
                self.assertEqual(res.status, "error")
        self.assertEqual(sorted(p.name for p in intake.UPLOAD_DIR.iterdir()), before)
        with self.assertRaises(ValueError):
            intake.ingest_evidence(_Upload(self.video, "x.mp4"), "CCTV", "FIND HOME upload", self.a, unassigned=True)

    def test_unassigned_intake_uses_the_callers_writer_and_registers_no_source(self):
        dest = Path(config.FIND_HOME_DIR) / "unassigned.mp4"
        res = intake.ingest_evidence(
            _Upload(self.video, "home.mp4"), "CCTV", "FIND HOME upload", unassigned=True, dest=dest,
            register_unassigned=lambda info: db_manager.save_find_footage("HOME", "home.mp4", str(info["path"]), 0.1),
            record_id_key="footage_id")
        self.assertEqual(res.status, "stored", res.message)
        fid = res.record["footage_id"]
        self.assertEqual(res.record["sha256_hash"], self.sha)
        self.assertEqual(db_manager.get_all_sources(), [], "no case evidence is registered")
        self.assertIsNone(get_lifecycle_state(fid))
        ev = self._events(source_id=fid)
        self.assertEqual([e["action"] for e in ev], ["INTAKE"])
        self.assertEqual(ev[0]["case_id"], "")
        self.assertIn("case=UNASSIGNED", ev[0]["details"])
        self.assertIn("route=FIND HOME upload", ev[0]["details"])

    def test_duplicate_in_the_same_case(self):
        first = intake.ingest_evidence(_Upload(self.video, "one.mp4"), "CCTV", "INVESTIGATE upload", self.a)
        again = intake.ingest_evidence(_Upload(self.video, "renamed.mp4"), "CCTV", "INVESTIGATE upload", self.a)
        self.assertEqual(again.status, "duplicate")
        self.assertEqual(again.source["source_id"], first.source["source_id"])
        self.assertIn(first.source["camera_id"], again.message)
        self.assertEqual(len(db_manager.get_all_sources()), 1)

    def test_duplicate_in_another_case_does_not_name_it(self):
        first = intake.ingest_evidence(_Upload(self.video, "alpha_secret.mp4"), "CCTV", "INVESTIGATE upload", self.a)
        again = intake.ingest_evidence(_Upload(self.video, "beta.mp4"), "CCTV", "INVESTIGATE upload", self.b,
                                       queue_examination=True)
        self.assertEqual((again.status, again.source, again.exam_id), ("duplicate", None, None))
        for secret in (self.a, "alpha_secret.mp4", first.source["camera_id"], first.source["source_id"]):
            self.assertNotIn(secret, again.message)
        self.assertEqual([s["investigation_id"] for s in db_manager.get_all_sources()], [self.a])
        # Wrapper keeps its old result type and message.
        wrapped = intake.register_upload(_Upload(self.video, "beta2.mp4"), "CCTV", investigation_id=self.b)
        self.assertIsInstance(wrapped, intake.IntakeResult)
        self.assertEqual((wrapped.status, wrapped.source, wrapped.exam_id), ("duplicate", None, None))
        self.assertNotIn(self.a, wrapped.message)

    def test_invalid_file_is_quarantined_with_an_intake_rejected_event(self):
        res = intake.ingest_evidence(_Upload(NOT_A_VIDEO, "cam.mp4"), "CCTV", "INVESTIGATE upload", self.a)
        self.assertEqual(res.status, "invalid")
        kept = self._quarantined()
        self.assertEqual(len(kept), 1)
        self.assertEqual(kept[0].read_bytes(), NOT_A_VIDEO, "kept byte-for-byte")
        self.assertIn(kept[0].name, res.message)
        self.assertEqual(db_manager.get_all_sources(), [])
        rejected = [e for e in self._events(case_id=self.a) if e["action"] == "INTAKE_REJECTED"]
        self.assertEqual(len(rejected), 1)
        self.assertIn("route=INVESTIGATE upload", rejected[0]["details"])
        self.assertIn(kept[0].name, rejected[0]["details"])
        # Photos are validated too (Gatekeeper), not only videos.
        photo = intake.ingest_evidence(_Upload(b"not an image at all, just text" * 4, "scene.png"), "Photo",
                                       "INVESTIGATE upload", self.a)
        self.assertEqual((photo.status, photo.rejected_by), ("invalid", "gatekeeper"))
        self.assertEqual(len(self._quarantined()), 2)

    def test_expected_hash_mismatch_is_refused(self):
        wrong = "0" * 64
        res = intake.ingest_evidence(_Upload(self.video, "cam.mp4"), "CCTV", "INVESTIGATE upload", self.a,
                                     expected_sha256=wrong)
        self.assertEqual(res.status, "hash_mismatch")
        self.assertEqual(db_manager.get_all_sources(), [])
        self.assertEqual(len(self._quarantined()), 1, "the copy this call wrote is kept in quarantine")
        self.assertTrue([e for e in self._events(case_id=self.a) if e["action"] == "INTAKE_REJECTED"])
        # A registered source whose own file fails the expected hash is escalated (lifecycle QUARANTINED);
        # the referenced file itself is never moved.
        reg = intake.ingest_evidence(_Upload(self.video, "cam2.mp4"), "CCTV", "INVESTIGATE upload", self.a)
        sid, path = reg.source["source_id"], Path(reg.source["file_path"])
        esc = intake.ingest_evidence(path, "CCTV", "re-check", self.a, store="reference", expected_sha256=wrong,
                                     registered_source_id=sid)
        self.assertEqual(esc.status, "hash_mismatch")
        self.assertTrue(path.is_file())
        self.assertEqual(get_lifecycle_state(sid)["state"], "QUARANTINED")
        self.assertIn("INTEGRITY_MISMATCH", [e["action"] for e in self._events(source_id=sid)])

    def test_path_copy_never_replaces_a_different_same_named_file(self):
        archive = self.tmp / "archive"
        archive.mkdir()
        sample = archive / "sample.mp4"
        sample.write_bytes(self.video)
        squatter = intake.UPLOAD_DIR / "sample.mp4"
        squatter.write_bytes(b"a different file with the same name")
        res = intake.ingest_evidence(sample, "CCTV", "Settings sample loader", self.a, target_dir=intake.UPLOAD_DIR,
                                     audit_action="Registered sample CCTV video")
        self.assertEqual(res.status, "registered", res.message)
        self.assertEqual(Path(res.stored_path).name, f"{self.sha[:12]}_sample.mp4")
        self.assertEqual(squatter.read_bytes(), b"a different file with the same name")
        self.assertEqual(sample.read_bytes(), self.video, "the archive original is untouched")
        again = intake.ingest_evidence(sample, "CCTV", "Settings sample loader", self.a, target_dir=intake.UPLOAD_DIR)
        self.assertEqual(again.status, "duplicate")


if __name__ == "__main__":
    import unittest

    unittest.main()
