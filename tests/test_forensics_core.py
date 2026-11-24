"""Digital Forensics Core: known manipulations on synthetic videos, edge cases, queue and reports."""

import shutil
import tempfile
import unittest
from fractions import Fraction
from pathlib import Path

import av
import numpy as np

from tests.helpers import TempDatabaseCase
from services.forensics import examination as FX
from services.forensics.findings import HIGH_CONCERN, INCONCLUSIVE, NO_ANOMALY, POTENTIAL_TAMPERING, SKIPPED
from storage import forensic_store as store

FPS, W, H = 25, 320, 180
TB = Fraction(1, 90000)


def _scene(i: int, seed: int = 0) -> np.ndarray:
    """Textured background with two moving objects; deterministic per frame index."""
    rng = np.random.default_rng(seed)
    bg = (rng.random((H, W)) * 60 + 80).astype(np.uint8)
    img = np.stack([bg, bg, bg], axis=2).copy()
    x = int(20 + (i * 4) % (W - 60))
    y = int(40 + 30 * np.sin(i / 6))
    img[y:y + 40, x:x + 30] = (30, 30, 200)
    x2 = int(W - 50 - (i * 3) % (W - 80))
    img[100:130, x2:x2 + 25] = (200, 180, 40)
    noise = np.random.default_rng(1000 + i).integers(0, 6, img.shape, dtype=np.uint8)
    return np.clip(img.astype(np.int16) + noise, 0, 255).astype(np.uint8)


def _write(path: Path, frame_ids, times=None, audio=None):
    c = av.open(str(path), mode="w")
    v = c.add_stream("libx264", rate=FPS)
    v.width, v.height, v.pix_fmt = W, H, "yuv420p"
    v.time_base = TB
    v.options = {"crf": "18", "preset": "veryfast"}
    a = None
    if audio is not None:
        a = c.add_stream("aac", rate=32000)
        a.layout = "mono"
    times = times or [k / FPS for k in range(len(frame_ids))]
    for fid, t in zip(frame_ids, times):
        fr = av.VideoFrame.from_ndarray(_scene(fid), format="bgr24")
        fr.pts, fr.time_base = int(round(t / TB)), TB
        for p in v.encode(fr):
            c.mux(p)
    for p in v.encode(None):
        c.mux(p)
    if a is not None:
        step = 1024
        for k in range(0, len(audio), step):
            chunk = audio[k:k + step]
            if len(chunk) < step:
                chunk = np.pad(chunk, (0, step - len(chunk)))
            af = av.AudioFrame.from_ndarray(chunk.reshape(1, -1).astype(np.float32), format="fltp", layout="mono")
            af.sample_rate, af.pts, af.time_base = 32000, k, Fraction(1, 32000)
            for p in a.encode(af):
                c.mux(p)
        for p in a.encode(None):
            c.mux(p)
    c.close()


class SyntheticManipulationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.dir = Path(tempfile.mkdtemp(prefix="fx_"))
        n = FPS * 8
        cls.clean = cls.dir / "clean.mp4"
        _write(cls.clean, list(range(n)))
        cls.gap = cls.dir / "gap.mp4"
        idx = list(range(100)) + list(range(150, n))
        _write(cls.gap, idx, [k / FPS for k in idx])
        cls.dup = cls.dir / "dup.mp4"
        _write(cls.dup, list(range(120)) + list(range(20, 50)) + list(range(150, n)))
        cls.freeze = cls.dir / "freeze.mp4"
        _write(cls.freeze, list(range(90)) + [90] * 50 + list(range(140, n)))
        cls.static = cls.dir / "static.mp4"
        _write(cls.static, [0] * n)
        t = np.arange(32000 * 8) / 32000
        tone = (0.2 * np.sin(2 * np.pi * 300 * t) + 0.02 * np.random.default_rng(3).normal(size=len(t))).astype(np.float32)
        cls.audio_ok = cls.dir / "audio_ok.mp4"
        _write(cls.audio_ok, list(range(n)), audio=tone)
        cut = tone.copy()
        cut[32000 * 4: 32000 * 4 + 16000] = 0.0
        cls.audio_drop = cls.dir / "audio_drop.mp4"
        _write(cls.audio_drop, list(range(n)), audio=cut)
        cls.corrupt = cls.dir / "corrupt.mp4"
        cls.corrupt.write_bytes(cls.clean.read_bytes()[: len(cls.clean.read_bytes()) // 3])
        cls.not_video = cls.dir / "notes.mp4"
        cls.not_video.write_text("this is not a video")

    @classmethod
    def tearDownClass(cls):
        shutil.rmtree(cls.dir, ignore_errors=True)

    def run_exam(self, path):
        return FX.examine_now(path, out_dir=self.dir / f"out_{path.stem}", classify_audio=False)

    def kinds(self, res):
        return {f.kind for t in res["tests"] for f in t.findings if f.strength in ("moderate", "strong")}

    def test_clean_video_has_no_anomaly(self):
        r = self.run_exam(self.clean)
        self.assertEqual(r["assessment"], NO_ANOMALY, r["reason"])
        audio = next(t for t in r["tests"] if t.test_key == "T08_audio")
        self.assertEqual(audio.status, SKIPPED)        # no audio stream: reported, not silently ignored

    def test_reencoded_static_scene_is_not_tampering(self):
        r = self.run_exam(self.static)
        self.assertEqual(r["assessment"], NO_ANOMALY, r["reason"])

    def test_timestamp_gap_detected_and_localised(self):
        r = self.run_exam(self.gap)
        self.assertIn(r["assessment"], (POTENTIAL_TAMPERING, HIGH_CONCERN))
        gaps = [f for t in r["tests"] for f in t.findings if f.kind == "PRESENTATION_GAP"]
        self.assertEqual(len(gaps), 1)
        self.assertAlmostEqual(gaps[0].t_start, 99 / FPS, places=2)
        self.assertAlmostEqual(gaps[0].metric_value, 51 / FPS, places=2)

    def test_repeated_sequence_detected(self):
        r = self.run_exam(self.dup)
        self.assertIn("REPEATED_SEQUENCE", self.kinds(r))
        self.assertIn(r["assessment"], (POTENTIAL_TAMPERING, HIGH_CONCERN))

    def test_freeze_in_motion_detected(self):
        r = self.run_exam(self.freeze)
        self.assertIn("FROZEN_SEGMENT_IN_MOTION", self.kinds(r))

    def test_audio_dropout_detected_but_clean_audio_is_not(self):
        ok = self.run_exam(self.audio_ok)
        self.assertNotIn("AUDIO_DROPOUT", self.kinds(ok))
        drop = self.run_exam(self.audio_drop)
        hits = [f for t in drop["tests"] for f in t.findings if f.kind == "AUDIO_DROPOUT"]
        self.assertTrue(hits)
        self.assertTrue(any(3.8 <= f.t_start <= 4.2 for f in hits))

    def test_corrupt_and_unsupported_files_are_inconclusive_not_crashes(self):
        for p in (self.corrupt, self.not_video):
            r = self.run_exam(p)
            self.assertIn(r["assessment"], (INCONCLUSIVE, NO_ANOMALY, POTENTIAL_TAMPERING))
            if p == self.not_video:
                self.assertEqual(r["assessment"], INCONCLUSIVE)

    def test_original_file_is_never_modified(self):
        before = FX.sha256_file(self.dup)
        r = self.run_exam(self.dup)
        self.assertEqual(FX.sha256_file(self.dup), before)
        self.assertEqual(r["hash_status"], "MATCH")


class QueueAndReportTests(TempDatabaseCase):
    def test_queue_hash_mismatch_review_and_pdfs(self):
        src_dir = Path(tempfile.mkdtemp(prefix="fxq_"))
        try:
            a, b = src_dir / "a.mp4", src_dir / "b.mp4"
            _write(a, list(range(FPS * 4)))
            idx = list(range(40)) + list(range(80, FPS * 4))
            _write(b, idx, [k / FPS for k in idx])
            batch, ids = FX.submit_files([(str(a), "A"), (str(b), "B")], "INVESTIGATE")
            FX.wait_for(ids, timeout=300)
            exams = {e: store.get_examination(e) for e in ids}
            self.assertTrue(all(x["status"] == "COMPLETED" for x in exams.values()))
            self.assertEqual(exams[ids[0]]["assessment"], NO_ANOMALY)
            self.assertIn(exams[ids[1]]["assessment"], (POTENTIAL_TAMPERING, HIGH_CONCERN))
            self.assertEqual(len(store.get_tests(ids[0])), 11)          # all 11 tests recorded
            # Chain of custody: modifying the file after intake is detected as a hash mismatch.
            a.write_bytes(a.read_bytes() + b"\x00")
            self.assertEqual(FX.verify_hash(ids[0]), "MISMATCH")
            self.assertEqual(store.get_examination(ids[0])["hash_status"], "MISMATCH")
            store.set_review(ids[1], "Flagged", "check 1.6 s")
            self.assertEqual(store.get_examination(ids[1])["review_status"], "Flagged")
            from services.forensics.report import batch_pdf, exam_pdf

            self.assertGreater(Path(exam_pdf(ids[1])).stat().st_size, 3000)
            self.assertGreater(Path(batch_pdf(batch)).stat().st_size, 3000)
        finally:
            shutil.rmtree(src_dir, ignore_errors=True)


if __name__ == "__main__":
    unittest.main()


class FrameExaminerTests(TempDatabaseCase):
    def test_enhancement_is_on_a_copy_and_recorded(self):
        from services.forensics import frame_examiner as FE

        d = Path(tempfile.mkdtemp(prefix="fe_"))
        try:
            v = d / "v.mp4"
            _write(v, list(range(FPS * 2)))
            before = FX.sha256_file(v)
            frame = FE.get_frame(str(v), 1.0)
            self.assertEqual(frame.shape, (H, W, 3))
            a = FE.Adjustments(brightness=30, contrast=1.5, sharpen=1.0, zoom=2.0)
            out = FE.enhance(frame, a)
            self.assertEqual(out.shape[:2], (H, W))          # region enlarged back to frame size
            self.assertFalse(np.array_equal(out, frame))
            rec = FE.save_enhanced(str(v), "FX-TEST", 1.0, a, out, before)
            self.assertTrue(Path(rec["enhanced_path"]).is_file())
            self.assertEqual(len(rec["enhanced_sha256"]), 64)
            self.assertEqual(FX.sha256_file(v), before)       # evidence untouched
            Path(rec["enhanced_path"]).unlink()
            Path(rec["enhanced_path"]).with_suffix(".json").unlink()
        finally:
            shutil.rmtree(d, ignore_errors=True)
