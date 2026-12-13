"""Cross-case evidence reuse (link instead of a dead end) — 2026-12-06 presentation-readiness fix.

A file already registered in investigation A, uploaded into investigation B, is refused as a duplicate (nothing
is registered twice) but is marked linkable; ``intake.link_existing_evidence`` then gives B its own exhibit row
pointing at the same verified stored original, with a recorded link and a custody event. A's record is unchanged.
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

from services.media import intake  # noqa: E402
from storage import db_manager  # noqa: E402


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


class CaseEvidenceLinkTests(TempDatabaseCase):
    def setUp(self):
        super().setUp()
        self.tmp = Path(tempfile.mkdtemp(prefix="link_src_"))
        self.a = db_manager.create_investigation("Link A")["investigation_id"]
        self.b = db_manager.create_investigation("Link B")["investigation_id"]
        self.video = _video_bytes(self.tmp, 11)
        self.sha = hashlib.sha256(self.video).hexdigest()
        self.first = intake.ingest_evidence(_Upload(self.video, "alpha_secret.mp4"), "CCTV", "INVESTIGATE upload",
                                            self.a)
        self.assertEqual(self.first.status, "registered", self.first.message)

    def _events(self, source_id):
        with db_manager.get_db_connection() as conn:
            rows = [dict(r) for r in conn.execute(
                "SELECT action, case_id, details FROM chain_of_custody_events WHERE source_id = ? ORDER BY rowid",
                (source_id,))]
        return [r for r in rows if not r["action"].startswith("STATE:")]   # lifecycle state events are separate

    def test_cross_case_duplicate_is_linkable_and_leaves_no_stray_copy(self):
        before = sorted(p.name for p in intake.UPLOAD_DIR.iterdir())
        dup = intake.ingest_evidence(_Upload(self.video, "renamed_copy.mp4"), "CCTV", "INVESTIGATE upload", self.b)
        self.assertEqual((dup.status, dup.linkable, dup.sha256), ("duplicate", True, self.sha))
        for secret in (self.a, "alpha_secret.mp4", self.first.source["camera_id"]):
            self.assertNotIn(secret, dup.message)
        self.assertEqual(sorted(p.name for p in intake.UPLOAD_DIR.iterdir()), before,
                         "the refused upload's byte-identical copy is not left behind")
        wrapped = intake.register_upload(_Upload(self.video, "again.mp4"), "CCTV", investigation_id=self.b)
        self.assertTrue(wrapped.linkable)
        self.assertEqual(wrapped.sha256, self.sha)

    def test_same_case_duplicate_is_not_linkable(self):
        dup = intake.ingest_evidence(_Upload(self.video, "renamed.mp4"), "CCTV", "INVESTIGATE upload", self.a)
        self.assertEqual((dup.status, dup.linkable), ("duplicate", False))

    def test_link_gives_case_b_its_own_exhibit_and_leaves_case_a_unchanged(self):
        a_before = db_manager.get_source_by_id(self.sha[:12])
        res = intake.link_existing_evidence(self.sha, self.b, source_name="beta.mp4", queue_examination=False)
        self.assertEqual(res.status, "linked", res.message)
        link_id = res.source["source_id"]
        self.assertNotEqual(link_id, self.sha[:12])
        self.assertNotIn(self.sha[:12], link_id, "exhibit ID never contains the original's ID")
        self.assertEqual(res.source["investigation_id"], self.b)
        self.assertEqual(res.source["sha256_hash"], self.sha)
        self.assertEqual(res.source["file_path"], a_before["file_path"], "the original is shared, not copied")
        self.assertEqual(db_manager.get_source_by_id(self.sha[:12]), a_before, "case A's record is unchanged")
        self.assertEqual([s["source_id"] for s in db_manager.get_sources_for_case(self.b, exclude_test=False)],
                         [link_id])
        self.assertEqual([s["source_id"] for s in db_manager.get_sources_for_case(self.a, exclude_test=False)],
                         [self.sha[:12]])
        link = db_manager.get_case_evidence_link(link_id)
        self.assertEqual((link["investigation_id"], link["original_source_id"], link["sha256_hash"]),
                         (self.b, self.sha[:12], self.sha))
        ev = self._events(link_id)
        self.assertEqual([e["action"] for e in ev], ["LINKED_EXISTING_EVIDENCE"])
        self.assertEqual(ev[0]["case_id"], self.b)
        self.assertNotIn(self.a, ev[0]["details"])
        self.assertEqual([e["action"] for e in self._events(self.sha[:12])], ["INTAKE"],
                         "case A's custody chain gets no new event")

    def test_link_is_idempotent_and_upload_after_link_is_same_case_duplicate(self):
        first = intake.link_existing_evidence(self.sha, self.b, queue_examination=False)
        again = intake.link_existing_evidence(self.sha, self.b, queue_examination=False)
        self.assertEqual(again.status, "duplicate")
        self.assertEqual(again.source["source_id"], first.source["source_id"])
        up = intake.ingest_evidence(_Upload(self.video, "x.mp4"), "CCTV", "INVESTIGATE upload", self.b)
        self.assertEqual((up.status, up.linkable), ("duplicate", False))
        self.assertEqual(len(db_manager.get_case_evidence_links(self.b)), 1)
        self.assertEqual(len([e for e in self._events(first.source["source_id"])]), 1, "no repeated custody event")

    def test_link_refused_when_stored_original_changed(self):
        Path(self.first.stored_path).write_bytes(self.video + b"tamper")
        res = intake.link_existing_evidence(self.sha, self.b, queue_examination=False)
        self.assertEqual(res.status, "hash_mismatch")
        self.assertEqual(db_manager.get_sources_for_case(self.b, exclude_test=False), [])

    def test_link_requires_a_valid_case_and_an_existing_original(self):
        self.assertEqual(intake.link_existing_evidence(self.sha, "INV-NOPE").status, "error")
        self.assertEqual(intake.link_existing_evidence("0" * 64, self.b).status, "error")

    def test_analysis_rows_stay_in_their_own_case(self):
        link_id = intake.link_existing_evidence(self.sha, self.b, queue_examination=False).source["source_id"]
        obs = {"Observation ID": "OBS-LINK-1", "Modality": "CCTV", "Source ID": link_id, "Source Name": "beta.mp4",
               "Camera ID": "CAM-02", "Timestamp": "00:00:01", "Timestamp (seconds)": 1.0, "Object": "person",
               "Confidence": 0.9, "Bounding Box": "1,1,5,5", "Observation": "person detected"}
        db_manager.save_observations_batch([obs], investigation_id=self.b)
        self.assertEqual(len(db_manager.get_all_observations_df(investigation_id=self.b)), 1)
        self.assertEqual(len(db_manager.get_all_observations_df(investigation_id=self.a)), 0)
        with self.assertRaises(ValueError):
            db_manager.save_observations_batch([{**obs, "Observation ID": "OBS-LINK-2"}], investigation_id=self.a)

    def test_examination_of_shared_file_is_visible_to_both_linked_cases_only(self):
        from storage import forensic_store
        from ui import case_scope

        link_id = intake.link_existing_evidence(self.sha, self.b, queue_examination=False).source["source_id"]
        c = db_manager.create_investigation("Unrelated C")["investigation_id"]
        forensic_store.create_examination({
            "exam_id": "FX-LINKTEST-1", "batch_id": "", "context": "INVESTIGATE", "context_ref": "CAM-PATHONLY",
            "is_simulation": 0, "file_name": "alpha_secret.mp4", "file_path": self.first.stored_path,
            "file_size_bytes": len(self.video), "sha256_at_intake": self.sha, "status": "QUEUED", "stage": "Queued",
            "progress": 0.0, "engine_version": "test"})
        self.assertTrue(case_scope.examination_in_case("FX-LINKTEST-1", self.a))
        self.assertTrue(case_scope.examination_in_case("FX-LINKTEST-1", self.b))
        self.assertFalse(case_scope.examination_in_case("FX-LINKTEST-1", c))
        self.assertTrue(link_id)


    def test_evidence_upload_page_link_button_links_the_file(self):
        """The offer the page shows after a cross-case duplicate really links the file (no success-only button)."""
        from streamlit.testing.v1 import AppTest

        at = AppTest.from_file(str(ROOT / "app.py"), default_timeout=180)
        at.session_state["active_investigation_id"] = self.b
        at.session_state[f"link_offers_{self.b}"] = {self.sha: {"name": "beta.mp4", "modality": "CCTV"}}
        at.run()
        at.switch_page("ui/pages/evidence_upload.py").run()
        self.assertEqual([e.value.split("\n")[0] for e in at.exception], [])
        at.button(key=f"btn_link_{self.b}_{self.sha[:16]}").click().run()
        self.assertEqual([e.value.split("\n")[0] for e in at.exception], [])
        b_sources = db_manager.get_sources_for_case(self.b, exclude_test=False)
        self.assertEqual([s["sha256_hash"] for s in b_sources], [self.sha])
        self.assertEqual(len(db_manager.get_case_evidence_links(self.b)), 1)
        self.assertFalse(at.session_state[f"link_offers_{self.b}"], "the offer is cleared once linked")


if __name__ == "__main__":
    import unittest

    unittest.main()
