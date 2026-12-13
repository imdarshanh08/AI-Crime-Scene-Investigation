"""Focused tests for services.forensics.demo_lab and ui.pages.forensics_demo_lab.

Strictly isolated via TempDatabaseCase and temporary TRACE_AI_DEMO_LAB_DIR;
never writes to production SQLite databases or the real Desktop folder.
"""

from __future__ import annotations

import os
import tempfile
import unittest
import wave
from fractions import Fraction
from pathlib import Path

import av
import numpy as np
from PIL import Image

from tests.helpers import TempDatabaseCase


def _make_video(path: Path, n_frames: int = 36, fps: int = 12, size=(160, 120), shift_after: int | None = None) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tb = Fraction(1, 90000)
    c = av.open(str(path), mode="w")
    st = c.add_stream("libx264", rate=fps)
    st.width, st.height = size
    st.pix_fmt = "yuv420p"
    st.time_base = tb
    for i in range(n_frames):
        frame_arr = np.zeros((size[1], size[0], 3), dtype=np.uint8)
        x = (i * 4) % max(10, size[0] - 24)
        frame_arr[20:60, x : x + 20] = (0, 220, 255)
        vf = av.VideoFrame.from_ndarray(frame_arr, format="bgr24")
        t = (i / fps) + (2.0 if shift_after is not None and i >= shift_after else 0.0)
        vf.pts = int(round(t / tb))
        vf.time_base = tb
        for pkt in st.encode(vf):
            c.mux(pkt)
    for pkt in st.encode(None):
        c.mux(pkt)
    c.close()


def _make_wav(path: Path, dur_s: float = 3.0, sr: int = 16000, zero_window: tuple[float, float] | None = None) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(7)
    n = int(dur_s * sr)
    t = np.linspace(0.0, dur_s, n, endpoint=False)
    sig = 0.15 * np.sin(2.0 * np.pi * 220.0 * t) + 0.02 * rng.normal(size=n)
    if zero_window is not None:
        a, b = int(zero_window[0] * sr), int(zero_window[1] * sr)
        sig[a:b] = 0.0
    pcm = (np.clip(sig, -1.0, 1.0) * 32767).astype(np.int16)
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(pcm.tobytes())


def _make_jpeg(path: Path, software: str | None = None, fill: tuple[int, int, int] = (80, 120, 180), quality: int = 92) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    arr = np.full((128, 160, 3), fill, dtype=np.uint8)
    arr[30:90, 40:120] = (200, 90, 40)
    im = Image.fromarray(arr)
    exif = Image.Exif()
    exif[0x010F] = "TestCam"
    exif[0x0110] = "ModelX"
    if software:
        exif[0x0131] = software
    im.save(path, format="JPEG", quality=quality, exif=exif.tobytes())


class TestForensicsDemoLab(TempDatabaseCase):
    def setUp(self) -> None:
        super().setUp()
        self._demo_tmp = tempfile.TemporaryDirectory(prefix="trace_demo_lab_")
        self._prev_demo_env = os.environ.get("TRACE_AI_DEMO_LAB_DIR")
        os.environ["TRACE_AI_DEMO_LAB_DIR"] = self._demo_tmp.name

    def tearDown(self) -> None:
        if self._prev_demo_env is None:
            os.environ.pop("TRACE_AI_DEMO_LAB_DIR", None)
        else:
            os.environ["TRACE_AI_DEMO_LAB_DIR"] = self._prev_demo_env
        self._demo_tmp.cleanup()
        super().tearDown()

    def test_structure_and_env_override(self) -> None:
        from services.forensics import demo_lab

        info = demo_lab.ensure_demo_lab_structure()
        root = Path(info["root"])
        self.assertEqual(root, Path(self._demo_tmp.name))
        self.assertEqual(len(info["cases"]), 10)
        self.assertTrue((root / demo_lab.LICENCES_DIR_NAME).is_dir())
        for spec in demo_lab.list_demo_cases():
            cdir = demo_lab.case_dir_path(spec)
            for sub in ("Original_Evidence", "Altered_Evidence", "Results", "Manifest"):
                self.assertTrue((cdir / sub).is_dir(), f"Missing {sub} in {spec.folder_name}")
            self.assertTrue((cdir / "Manifest" / "case_manifest.json").is_file())

    def test_idempotent_import_and_video_comparison_with_pdf(self) -> None:
        from services.forensics import demo_lab
        from storage import db_manager

        demo_lab.ensure_demo_lab_structure()
        spec = demo_lab.get_case_spec("CASE_04_TIMESTAMP_MANIPULATION")
        cdir = demo_lab.case_dir_path(spec)
        _make_video(cdir / "Original_Evidence" / "orig_street.mp4")
        _make_video(cdir / "Altered_Evidence" / "alt_street_gap.mp4", shift_after=18)

        imp1 = demo_lab.import_case_evidence(spec.case_id, actor="UnitTester")
        imp2 = demo_lab.import_case_evidence(spec.case_id, actor="UnitTester")
        self.assertEqual(imp1["original"]["status"], "registered")
        self.assertEqual(imp2["original"]["status"], "duplicate")
        self.assertEqual(imp2["altered"]["status"], "duplicate")
        sources = db_manager.get_sources_for_case(spec.case_id, exclude_test=True)
        self.assertEqual(len(sources), 2)

        comp = demo_lab.run_case_comparison(
            spec.case_id, actor="UnitTester", classify_audio=False, use_vad=False, export_pdf=True, seal_custody=True
        )
        self.assertEqual(comp["original"]["assessment"], "NO_ANOMALY")
        self.assertEqual(comp["altered"]["assessment"], "POTENTIAL_TAMPERING")
        self.assertTrue((cdir / "Results" / "comparison_result.json").is_file())
        self.assertTrue(Path(comp["comparison_pdf"]).is_file())
        coc = demo_lab.get_case_custody_summary(spec.case_id)
        self.assertEqual(coc["seal"]["status"], "INTACT")

    def test_audio_case_comparison(self) -> None:
        from services.forensics import demo_lab

        demo_lab.ensure_demo_lab_structure()
        spec = demo_lab.get_case_spec("CASE_05_AUDIO_REMOVAL")
        cdir = demo_lab.case_dir_path(spec)
        _make_wav(cdir / "Original_Evidence" / "room_orig.wav", dur_s=3.5)
        _make_wav(cdir / "Altered_Evidence" / "room_muted.wav", dur_s=3.5, zero_window=(1.2, 2.0))

        comp = demo_lab.run_case_comparison(spec.case_id, use_vad=False, export_pdf=True)
        self.assertEqual(comp["original"]["assessment"], "NO_ANOMALY")
        self.assertIn(comp["altered"]["assessment"], ("POTENTIAL_TAMPERING", "HIGH_CONCERN"))
        self.assertTrue(Path(comp["altered"]["waveform_path"]).is_file())
        self.assertTrue(Path(comp["altered"]["spectrogram_path"]).is_file())
        self.assertTrue(Path(comp["comparison_pdf"]).is_file())

    def test_image_case_comparison_and_apptest_smoke(self) -> None:
        from streamlit.testing.v1 import AppTest
        from services.forensics import demo_lab

        demo_lab.ensure_demo_lab_structure()
        spec = demo_lab.get_case_spec("CASE_09_METADATA_MANIPULATION")
        cdir = demo_lab.case_dir_path(spec)
        _make_jpeg(cdir / "Original_Evidence" / "cam_orig.jpg", quality=92)
        _make_jpeg(cdir / "Altered_Evidence" / "cam_exif.jpg", software="DemoEditor 1.0", quality=85)

        comp = demo_lab.run_case_comparison(spec.case_id, export_pdf=True)
        self.assertEqual(comp["altered"]["assessment"], "POTENTIAL_TAMPERING")
        self.assertTrue(Path(comp["altered"]["ela_heatmap_path"]).is_file())
        self.assertTrue(Path(comp["comparison_pdf"]).is_file())

        ui_path = Path(__file__).resolve().parent.parent / "ui" / "pages" / "forensics_demo_lab.py"
        at = AppTest.from_file(str(ui_path), default_timeout=20).run()
        self.assertFalse(at.exception, f"AppTest raised exception: {at.exception}")

    def test_gatekeeper_quarantined_audio_and_image_fail_closed(self) -> None:
        from services.forensics import demo_lab
        from services.gatekeeper.gatekeeper import transition_lifecycle

        demo_lab.ensure_demo_lab_structure()
        sp_img = demo_lab.get_case_spec("CASE_08_IMAGE_EDITING")
        c_img = demo_lab.case_dir_path(sp_img)
        _make_jpeg(c_img / "Original_Evidence" / "i1.jpg")
        _make_jpeg(c_img / "Altered_Evidence" / "i2.jpg", software="EditApp")
        imp_i = demo_lab.import_case_evidence(sp_img.case_id)
        transition_lifecycle(imp_i["altered"]["source"]["source_id"], "QUARANTINED", "Simulated quarantine")
        comp_i = demo_lab.run_case_comparison(sp_img.case_id, export_pdf=False)
        self.assertEqual(comp_i["altered"]["assessment"], "INCONCLUSIVE")

        sp_aud = demo_lab.get_case_spec("CASE_07_NOISE_MANIPULATION")
        c_aud = demo_lab.case_dir_path(sp_aud)
        _make_wav(c_aud / "Original_Evidence" / "a1.wav", dur_s=3.0)
        _make_wav(c_aud / "Altered_Evidence" / "a2.wav", dur_s=3.0, zero_window=(0.8, 1.4))
        imp_a = demo_lab.import_case_evidence(sp_aud.case_id)
        transition_lifecycle(imp_a["altered"]["source"]["source_id"], "QUARANTINED", "Simulated audio quarantine")
        comp_a = demo_lab.run_case_comparison(sp_aud.case_id, use_vad=False, export_pdf=False)
        self.assertEqual(comp_a["altered"]["assessment"], "INCONCLUSIVE")

    def test_audio_reference_diff_and_localized_noise_in_impulsive_signal(self) -> None:
        from services.forensics import audio_examination as AX

        rng = np.random.default_rng(42)
        sr = 16000
        dur = 5.0
        n = int(dur * sr)
        t_axis = np.arange(n, dtype=np.float32) / sr
        # Colored ambient room/hum background + periodic footstep-like impulse bursts every 0.5 s
        orig = (0.008 * np.sin(2.0 * np.pi * 120.0 * t_axis) + 0.004 * np.sin(2.0 * np.pi * 240.0 * t_axis)).astype(np.float32)
        for t0 in np.arange(0.3, 4.9, 0.5):
            idx = int(t0 * sr)
            t_loc = np.arange(800) / sr
            orig[idx: idx + 800] += (0.28 * np.exp(-35.0 * t_loc) * np.sin(2.0 * np.pi * 160.0 * t_loc)).astype(np.float32)

        alt = orig.copy()
        a, b = int(1.6 * sr), int(3.4 * sr)
        alt[a:b] = np.clip(alt[a:b] + 0.08 * rng.normal(size=(b - a)).astype(np.float32), -0.99, 0.99)

        tmp_root = Path(self._demo_tmp.name)
        p_orig = tmp_root / "impulsive_orig.wav"
        p_alt = tmp_root / "impulsive_alt.wav"
        for p, arr in ((p_orig, orig), (p_alt, alt)):
            with wave.open(str(p), "wb") as wf:
                wf.setnchannels(1)
                wf.setsampwidth(2)
                wf.setframerate(sr)
                wf.writeframes((np.clip(arr, -1.0, 1.0) * 32767).astype(np.int16).tobytes())

        res_orig = AX.analyse_file(p_orig, use_vad=False)
        res_alt = AX.analyse_file(p_alt, use_vad=False)
        self.assertEqual(res_orig["assessment"], "NO_ANOMALY")
        self.assertIn(res_alt["assessment"], ("POTENTIAL_TAMPERING", "HIGH_CONCERN"))
        diff_png = tmp_root / "ref_diff.png"
        ref_diff = AX.compare_audio_to_reference(p_orig, p_alt, out_diff_png=diff_png)
        self.assertTrue(ref_diff["available"])
        self.assertTrue(diff_png.is_file())
        self.assertTrue(any(iv["t_start"] <= 1.8 and iv["t_end"] >= 3.2 for iv in ref_diff["altered_intervals"]))


if __name__ == "__main__":
    unittest.main()
