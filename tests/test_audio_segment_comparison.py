"""Alerted audio segment inspection and comparison (services/audio/segment_comparison.py, Acoustic Forensics page).

Real recordings, read-only (each file's SHA-256 is checked before and after the module runs):
  - CASE_06 jury-demo pair (AMI room audio, 16 kHz mono PCM): [6.0, 9.0] s replaced by LibriSpeech speech and
    [1.5, 3.2] s copied to [15.5, 17.2] s  -> the two copies are sample-identical; the replaced window differs from
    the original; untouched windows are identical to the original;
  - CASE_05 (16 kHz): [8.0, 9.2] s muted to digital zeros       -> digital-zero share 1.0 there;
  - CASE_07 (ESC-50, 44.1 kHz): noise added on [1.6, 3.4] s      -> RMS about +21 dB; elsewhere 1-LSB requantisation
    only, so "not identical" is not the same as "edited here";
  - LibriSpeech FLAC (16 kHz), a 60.5 s LibriSpeech WAV (end-of-file truncation), Opus 48 kHz in WebM and AAC
    44.1 kHz in MP4 (lossy: duration within tolerance, not sample-exact);
  - a synthetic stereo WAV written in a temporary folder (no stereo recording exists locally).
Database and page tests run in TempDatabaseCase (temporary databases, uploads and outputs). Real files are
registered there by path only; nothing is copied into or written to the real uploads/ or database/ folders.
"""
from __future__ import annotations

import hashlib
import shutil
import sys
import tempfile
import unittest
import wave
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from tests.helpers import TempDatabaseCase  # noqa: E402  (must come before core.config)

from services.audio import segment_comparison as SC  # noqa: E402

DEMO = Path(r"C:\Users\Misthi\Desktop\TRACE_AI_FORENSICS_JURY_DEMO\02_AUDIO_FORENSICS")
UPLOADS = ROOT / "uploads"


def _first(*paths: Path) -> Path:
    return next((p for p in paths if p.is_file()), paths[0])


C6_ALT = _first(DEMO / "CASE_06_AUDIO_SPLICE" / "Altered_Evidence" / "ami_sdm_row1_librispeech_spliced.wav",
                UPLOADS / "ami_sdm_row1_librispeech_spliced.wav")
C6_ORIG = _first(DEMO / "CASE_06_AUDIO_SPLICE" / "Original_Evidence" / "ami_sdm_row1_room_audio.wav",
                 UPLOADS / "ami_sdm_row1_room_audio.wav")
C5_ALT = _first(DEMO / "CASE_05_AUDIO_REMOVAL" / "Altered_Evidence" / "ami_sdm_row0_muted_segment.wav",
                UPLOADS / "ami_sdm_row0_muted_segment.wav")
C5_ORIG = _first(DEMO / "CASE_05_AUDIO_REMOVAL" / "Original_Evidence" / "ami_sdm_row0_room_audio.wav",
                 UPLOADS / "ami_sdm_row0_room_audio.wav")
C7_ALT = _first(DEMO / "CASE_07_NOISE_MANIPULATION" / "Altered_Evidence" / "esc50_footsteps_localized_noise.wav",
                UPLOADS / "esc50_footsteps_localized_noise.wav")
C7_ORIG = _first(DEMO / "CASE_07_NOISE_MANIPULATION" / "Original_Evidence" / "1-155858-A-25.wav",
                 UPLOADS / "1-155858-A-25.wav")
FLAC = ROOT / "datasets" / "realworld" / "librispeech" / "LibriSpeech" / "test-clean" / "1089" / "134686" / \
    "1089-134686-0000.flac"
LONG = ROOT / "datasets" / "realworld" / "librispeech" / "e2e" / "librispeech_121_121726_10utt.wav"
OPUS = UPLOADS / "Crosswalk_SJ_airport.webm"
AAC = UPLOADS / "Crosswalk_SJ_airport_av_edited.mp4"
REAL = [C6_ALT, C6_ORIG, C5_ALT, C5_ORIG, C7_ALT, C7_ORIG, FLAC, LONG, OPUS, AAC]


def _sha(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _need(*paths: Path):
    missing = [p.name for p in paths if not p.is_file()]
    return unittest.skipIf(bool(missing), f"real audio file(s) not present: {', '.join(missing)}")


def _wav_int16(path: Path) -> np.ndarray:
    with wave.open(str(path)) as w:
        ch = w.getnchannels()
        return np.frombuffer(w.readframes(w.getnframes()), "<i2").reshape(-1, ch).T.astype(np.float32) / 32768.0


_HASHES: dict = {}


def setUpModule():
    for p in REAL:
        if p.is_file():
            _HASHES[p] = _sha(p)


def tearDownModule():
    for p, h in _HASHES.items():
        assert _sha(p) == h, f"real file changed: {p}"


# =========================================================================================================
# Pure functions on real recordings (no database)
# =========================================================================================================
class RealRecordingTests(unittest.TestCase):
    def tearDown(self):
        for p, h in _HASHES.items():
            self.assertEqual(_sha(p), h, f"{p.name} must never be modified")

    @_need(C6_ALT)
    def test_case06_duplicate_copies_are_sample_identical_and_bit_exact(self):
        a = SC.load_segment(C6_ALT, 1.5, 3.2)
        b = SC.load_segment(C6_ALT, 15.5, 17.2)
        self.assertEqual((a["sample_rate"], a["native_sample_rate"], a["channels"]), (16000, 16000, 1))
        self.assertFalse(a["resampled"])
        self.assertEqual(a["resample_method"], "")
        self.assertEqual((a["first_sample"], b["first_sample"]), (24000, 248000))
        self.assertEqual(a["n_samples"], 27200)
        raw = _wav_int16(C6_ALT)[0]
        np.testing.assert_array_equal(a["samples"][0], raw[24000:51200])     # native decode == stored PCM
        comp = SC.compare_pair(a, b)
        self.assertTrue(comp["sample_rate_match"] and comp["channel_match"] and comp["length_match"])
        self.assertTrue(comp["sample_difference"][0]["identical"])
        self.assertEqual(comp["sample_difference"][0]["differing_samples"], 0)
        self.assertEqual(comp["levels"][0]["rms_delta_db"], 0.0)
        self.assertEqual(SC.segment_stats(a["samples"], 16000), SC.segment_stats(b["samples"], 16000))

    @_need(C6_ALT, C6_ORIG)
    def test_case06_replaced_window_differs_untouched_window_identical(self):
        o, x = SC.load_segment(C6_ORIG, 6.0, 9.0), SC.load_segment(C6_ALT, 6.0, 9.0)
        comp = SC.compare_pair(o, x)
        self.assertFalse(comp["sample_difference"][0]["identical"])
        self.assertGreater(abs(comp["levels"][0]["rms_delta_db"]), 10.0)
        self.assertIn("not proof of editing", comp["note"])
        self.assertIn("same source or speaker", comp["note"])
        same = SC.compare_pair(SC.load_segment(C6_ORIG, 10.0, 15.0), SC.load_segment(C6_ALT, 10.0, 15.0))
        self.assertTrue(same["sample_difference"][0]["identical"])

    @_need(C5_ALT, C5_ORIG)
    def test_case05_muted_interval_is_digital_zero(self):
        alt = SC.load_segment(C5_ALT, 8.0, 9.2)
        orig = SC.load_segment(C5_ORIG, 8.0, 9.2)
        self.assertEqual(SC.segment_stats(alt["samples"], 16000)[0]["digital_zero_share"], 1.0)
        self.assertLess(SC.segment_stats(orig["samples"], 16000)[0]["digital_zero_share"], 0.1)
        # A boundary at 8.0 s with 1 s of context: level before vs after, measured separately.
        seg = SC.manual_segment({"source_id": "X", "source_name": C5_ALT.name, "file_path": str(C5_ALT)}, "C", 8.0, 8.0)
        self.assertTrue(seg["is_boundary"])
        t0, t1 = SC.window_for(seg, 1.0)
        parts = {p["part"]: p for p in SC.region_stats(SC.load_segment(C5_ALT, t0, t1), seg)}
        self.assertEqual(parts["After the boundary"]["stats"][0]["digital_zero_share"], 1.0)
        self.assertLess(parts["Before the boundary"]["stats"][0]["digital_zero_share"], 0.1)
        self.assertEqual(parts["Whole loaded window"]["stats"][0]["n_samples"], 32000)

    @_need(C7_ALT, C7_ORIG, C6_ALT)
    def test_case07_44k_noise_and_explicit_resampling(self):
        o, a = SC.load_segment(C7_ORIG, 1.6, 3.4), SC.load_segment(C7_ALT, 1.6, 3.4)
        self.assertEqual((o["sample_rate"], o["n_samples"]), (44100, 79380))
        self.assertGreater(SC.compare_pair(o, a)["levels"][0]["rms_delta_db"], 15.0)
        # Outside the noise only 1-LSB requantisation: not identical, but the difference is at -90 dBFS.
        rest = SC.compare_pair(SC.load_segment(C7_ORIG, 0.2, 1.4), SC.load_segment(C7_ALT, 0.2, 1.4))
        self.assertFalse(rest["sample_difference"][0]["identical"])
        self.assertLessEqual(rest["sample_difference"][0]["max_abs_difference"], 2.0 / 32768)
        # Different rates: no sample-wise difference, no silent resampling.
        s16 = SC.load_segment(C6_ALT, 1.0, 2.0)
        refused = SC.compare_pair(SC.load_segment(C7_ORIG, 1.0, 2.0), s16)
        self.assertIsNone(refused["sample_difference"])
        self.assertIn("sample rates differ (44100 Hz vs 16000 Hz)", refused["sample_difference_refused"])
        self.assertFalse(s16["resampled"])
        # Explicitly requested resampling is performed and recorded.
        up = SC.load_segment(C6_ALT, 1.0, 2.0, target_rate=44100)
        self.assertTrue(up["resampled"])
        self.assertEqual((up["sample_rate"], up["native_sample_rate"], up["n_samples"]), (44100, 16000, 44100))
        self.assertIn("16000 Hz -> 44100 Hz", up["resample_method"])
        allowed = SC.compare_pair(SC.load_segment(C7_ORIG, 1.0, 2.0), up)
        self.assertIsNotNone(allowed["sample_difference"])
        self.assertEqual(allowed["resampled"], {"a": False, "b": True})

    @_need(FLAC)
    def test_flac_native_rate_lossless(self):
        s = SC.load_segment(FLAC, 0.5, 4.0)
        self.assertEqual((s["codec"], s["sample_rate"], s["channels"], s["n_samples"]), ("flac", 16000, 1, 56000))
        self.assertTrue(s["lossless"])
        self.assertEqual(s["decode_errors"], [])
        self.assertLess(SC.segment_stats(s["samples"], 16000)[0]["peak"], 1.0)

    @_need(LONG)
    def test_long_file_end_truncation_and_limits(self):
        s = SC.load_segment(LONG, 55.0, 62.0)
        self.assertTrue(s["truncated"])
        self.assertAlmostEqual(s["end_s"], 60.545, places=3)
        self.assertEqual(s["n_samples"], int(round(60.545 * 16000)) - 55 * 16000)
        with self.assertRaises(ValueError):
            SC.load_segment(LONG, 70.0, 71.0)                   # entirely after the end
        with self.assertRaises(ValueError):
            SC.load_segment(LONG, 0.0, SC.MAX_SEGMENT_S + 1)    # window too long
        with self.assertRaises(ValueError):
            SC.load_segment(LONG, 3.0, 3.0)                     # no length

    @_need(OPUS, AAC)
    def test_lossy_codecs_duration_within_tolerance(self):
        for path, codec, rate in ((OPUS, "opus", 48000), (AAC, "aac", 44100)):
            meta = SC.probe(path)
            self.assertEqual((meta["codec"], meta["sample_rate"]), (codec, rate))
            inner = SC.load_segment(path, 1.0, 3.0)
            self.assertFalse(inner["lossless"])
            self.assertEqual(inner["n_samples"], 2 * rate)
            whole = SC.load_segment(path, 0.0, 10.0)
            self.assertTrue(whole["truncated"])
            # Decoded length + the stream's first-frame time ~ container duration (lossy: tolerance, not exactness).
            self.assertAlmostEqual(whole["end_s"] + (whole["stream_first_frame_time_s"] or 0.0),
                                   meta["container_duration_s"], delta=0.1)

    @_need(C6_ALT)
    def test_envelope_buckets_are_true_min_max_of_raw_samples(self):
        s = SC.load_segment(C6_ALT, 0.0, 22.0)
        x = s["samples"]
        env = SC.envelope(x, 16000, start_s=s["start_s"], max_points=1000)[0]
        k = env["bucket_samples"]
        self.assertEqual(k, 352)
        self.assertFalse(env["raw"])
        self.assertEqual(int(env["end_index"][-1]), x.shape[1])          # the remainder is kept
        for i, (lo, hi) in enumerate(zip(env["first_index"], env["end_index"])):
            self.assertEqual(env["min"][i], float(x[0, lo:hi].min()))
            self.assertEqual(env["max"][i], float(x[0, lo:hi].max()))
        self.assertAlmostEqual(env["t_start"][10], 10 * k / 16000)
        small = SC.envelope(x[:, :500], 16000, start_s=2.0, max_points=1000)[0]
        self.assertTrue(small["raw"])
        np.testing.assert_array_equal(small["min"], x[0, :500].astype(np.float64))
        # Display normalisation is explicit and does not touch the measurements.
        before = SC.segment_stats(x, 16000)
        shown, factor, note = SC.normalise_for_display(x, "peak")
        self.assertAlmostEqual(float(np.max(np.abs(shown))), 1.0, places=6)
        self.assertIn("Display only", note)
        self.assertEqual(SC.segment_stats(x, 16000), before)
        same, f1, _ = SC.normalise_for_display(x, None)
        self.assertIs(same, x)
        self.assertEqual(f1, 1.0)


# =========================================================================================================
# Pure functions on synthetic input (temporary folder)
# =========================================================================================================
class SyntheticTests(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp(prefix="trace_segcmp_"))

    def tearDown(self):
        shutil.rmtree(self.tmp, ignore_errors=True)

    def test_stereo_channels_kept_apart(self):
        sr, n = 16000, 32000
        t = np.arange(n) / sr
        left = (0.5 * np.sin(2 * np.pi * 440 * t) * 32767).astype(np.int16)
        right = np.zeros(n, np.int16)
        right[16000:16400] = 20000
        path = self.tmp / "stereo.wav"
        with wave.open(str(path), "wb") as w:
            w.setnchannels(2)
            w.setsampwidth(2)
            w.setframerate(sr)
            w.writeframes(np.stack([left, right], axis=1).tobytes())
        s = SC.load_segment(path, 0.5, 1.5)
        self.assertEqual((s["channels"], s["n_samples"]), (2, 16000))
        np.testing.assert_array_equal(s["samples"][0], left[8000:24000].astype(np.float32) / 32768)
        np.testing.assert_array_equal(s["samples"][1], right[8000:24000].astype(np.float32) / 32768)
        st = SC.segment_stats(s["samples"], sr)
        self.assertEqual([c["channel"] for c in st], [1, 2])
        self.assertGreater(st[1]["digital_zero_share"], 0.9)
        self.assertLess(st[0]["digital_zero_share"], 0.01)
        self.assertEqual(len(SC.envelope(s["samples"], sr)), 2)
        mono = s.copy()
        mono.update(samples=s["samples"][:1], channels=1)
        refused = SC.compare_pair(s, mono)
        self.assertIsNone(refused["sample_difference"])
        self.assertIn("channel counts differ (2 vs 1)", refused["sample_difference_refused"])

    def test_spectrogram_scale_and_max_pooling(self):
        sr = 16000
        x = np.sin(2 * np.pi * 1000 * np.arange(sr) / sr)
        spec = SC.spectrogram(x, sr)
        self.assertAlmostEqual(float(spec["db"].max()), 0.0, delta=0.1)     # full-scale sine at a bin centre
        cells = SC.spectrogram_cells(spec, max_time_bins=20, max_freq_bins=16)
        self.assertLessEqual(len(cells), 20 * 16)
        self.assertAlmostEqual(max(c["db"] for c in cells), float(spec["db"].max()), places=4)
        short = SC.spectrogram(x[:300], sr)
        self.assertTrue(short["zero_padded"])

    def test_collect_flagged_segments_scope_and_pairs(self):
        src = {"source_id": "S1", "source_name": "rec.wav", "file_path": "x", "sha256_hash": "h"}
        events = [
            {"event_id": "AC-S1-AMB", "source_id": "S1", "investigation_id": "C1", "start_sec": 0, "end_sec": 9,
             "event_label": "AMBIENT_NOISE_FLOOR"},
            {"event_id": "AC-S1-001", "source_id": "S1", "investigation_id": "C1", "start_sec": 2.0, "end_sec": 2.2,
             "event_label": "IMPACT_OR_PERCUSSIVE_STRIKE", "is_impulse": 1, "review_status": "Pending"},
            {"event_id": "AC-S1-002", "source_id": "S1", "investigation_id": "OTHER", "start_sec": 3, "end_sec": 4,
             "event_label": "X"},
            {"event_id": "AC-S2-001", "source_id": "S2", "investigation_id": "C1", "start_sec": 3, "end_sec": 4,
             "event_label": "X"},
        ]
        report = {"source_id": "S1", "case_id": "C1", "report_path": "/o/S1_1.json", "sha256_after": "h",
                  "suspicious_intervals": [{"t_start": 6.0, "t_end": 6.0, "max_strength": "strong",
                                            "description": "WAVEFORM_JUMP", "checks": ["discontinuity"]}],
                  "checks": [{"key": "duplicate", "findings": [
                      {"kind": "DUPLICATED_SEGMENT", "strength": "strong", "t_start": 1.5, "t_end": 3.2,
                       "pair": {"first": [1.5, 3.2], "second": [15.5, 17.2]}, "sample_identical": True}]},
                             {"key": "metadata", "findings": [{"kind": "LOSSY_CODEC", "strength": "info",
                                                               "t_start": None}]}]}
        segs = SC.collect_flagged_segments(src, "C1", events, [report])
        ids = [s["segment_id"] for s in segs]
        self.assertIn("acoustic_event:AC-S1-001", ids)
        self.assertNotIn("acoustic_event:AC-S1-AMB", ids)          # whole-recording baseline is not a flag
        self.assertNotIn("acoustic_event:AC-S1-002", ids)          # other case
        self.assertNotIn("acoustic_event:AC-S2-001", ids)          # other source
        first = next(s for s in segs if s["segment_id"].endswith(":first"))
        second = next(s for s in segs if s["segment_id"].endswith(":second"))
        self.assertEqual((first["t_start"], first["t_end"], second["t_start"]), (1.5, 3.2, 15.5))
        self.assertEqual(first["partner_segment_id"], second["segment_id"])
        interval = next(s for s in segs if s["origin"] == "integrity_interval")
        self.assertTrue(interval["is_boundary"])
        self.assertEqual(interval["report_file"], "S1_1.json")
        self.assertEqual(SC.collect_flagged_segments(src, "C2", [], [report]), [])   # report of another case
        with self.assertRaises(ValueError):
            SC.window_for(interval, 0.0)                             # a boundary needs context

    def test_wording(self):
        self.assertEqual(SC.MODES, ("Single segment inspection", "Same-recording segment comparison",
                                    "Comparison with another case source (not a trusted reference)"))
        text = " ".join(SC.LIMITATIONS)
        self.assertIn("not proof of editing", text)
        self.assertIn("not a trusted reference", text)
        self.assertIn("identifies a person", text)


# =========================================================================================================
# Gatekeeper, record and page (temporary databases; real files registered by path, read-only)
# =========================================================================================================
@_need(C6_ALT, C6_ORIG)
class SegmentComparisonPageTests(TempDatabaseCase):
    def setUp(self):
        super().setUp()
        from core import config
        from storage import db_manager

        self.db = db_manager
        self.assertTrue(str(config.OUTPUT_DIR).startswith(str(self._saved_env["tmp_root"])))
        self.assertNotEqual(Path(config.UPLOAD_DIR).resolve(), UPLOADS.resolve())
        self.case = db_manager.create_investigation("Segment Comparison Case")["investigation_id"]
        self.alt_sid = self._register("SEG-ALT", C6_ALT)
        self.orig_sid = self._register("SEG-ORIG", C6_ORIG)

    def tearDown(self):
        try:
            for p in (C6_ALT, C6_ORIG):
                self.assertEqual(_sha(p), _HASHES[p], f"{p.name} must never be modified")
        finally:
            super().tearDown()

    def _register(self, sid: str, path: Path, sha: str = "") -> str:
        self.db.save_source_record(sid, path.name, str(path), "Audio", camera_id=f"MIC-{sid}",
                                   file_size_bytes=path.stat().st_size, sha256_hash=sha or _HASHES[path],
                                   duration_seconds=22.0, investigation_id=self.case)
        return sid

    def _app(self):
        from streamlit.testing.v1 import AppTest

        at = AppTest.from_file(str(ROOT / "app.py"), default_timeout=300)
        at.session_state["active_investigation_id"] = self.case
        at.run()
        at.switch_page("ui/pages/acoustic_forensics.py").run()
        self.assertEqual([e.value.splitlines()[0] for e in at.exception], [])
        label = next(o for o in at.selectbox(key=f"ac_source_pick_{self.case}").options if o.endswith("SEG-ALT)"))
        at.selectbox(key=f"ac_source_pick_{self.case}").set_value(label).run()
        return at

    def _ok(self, at):
        self.assertEqual([e.value.splitlines()[0] for e in at.exception], [])
        self.assertEqual([e.value for e in at.error], [])

    def test_gatekeeper_on_acoustic_audit_is_opt_in_and_refuses_bad_hash(self):
        from services.audio.acoustic_forensics import run_acoustic_forensic_audit

        res = run_acoustic_forensic_audit(str(C6_ALT), self.alt_sid, investigation_id=self.case,
                                          check_gatekeeper=True)
        self.assertTrue(res["has_audio"])
        bad = self._register("SEG-BAD", C6_ALT, sha="0" * 64)
        with self.assertRaises(PermissionError):
            run_acoustic_forensic_audit(str(C6_ALT), bad, investigation_id=self.case, check_gatekeeper=True)
        self.assertEqual(self.db.get_acoustic_events(source_id=bad), [], "nothing saved after a refusal")

    def test_same_recording_duplicate_pair_on_page(self):
        from services.forensics import audio_examination as AX

        rep = AX.examine_audio(self.alt_sid, self.case, use_vad=False)
        self.assertEqual(rep["status"], "COMPLETED")
        src = self.db.get_source_by_id(self.alt_sid)
        segs = SC.collect_flagged_segments(src, self.case, [], AX.list_reports(self.alt_sid, self.case))
        first = next(s for s in segs if s["origin"] == "duplicate_copy" and s["segment_id"].endswith(":first"))

        at = self._app()
        sid, case = self.alt_sid, self.case
        at.radio(key=f"sc_mode_{case}_{sid}").set_value(SC.MODE_SAME).run()
        at.selectbox(key=f"sc_a_{case}_{sid}").set_value(first["segment_id"]).run()
        self.assertEqual(at.selectbox(key=f"sc_b_{case}_{sid}").value, first["partner_segment_id"])
        at.number_input(key=f"sc_ctx_{case}_{sid}").set_value(0.0).run()
        at.button(key=f"sc_run_{case}_{sid}").click().run()
        self._ok(at)
        frames = [d.value for d in at.dataframe]
        ident = [f for f in frames if "Differing samples" in f.columns]
        self.assertEqual(list(ident[0]["Sample-identical"]), ["identical"])
        self.assertTrue(any("Original file" in f.columns and set(f["Original file"]) == {"unchanged (SHA-256 before = after)"}
                            for f in frames))
        self.assertGreaterEqual(len(at.get("vega_lite_chart")), 2)      # one waveform panel per segment
        res = at.session_state[f"sc_result_{case}_{sid}"]
        self.assertEqual(res["record"]["mode"], SC.MODE_SAME)
        self.assertTrue(all(r["original_unchanged"] for r in res["record"]["segments"]))
        # Display options apply without reloading; normalisation never changes the measurements.
        stats_before = [f for f in frames if "RMS dBFS" in f.columns][0]
        at.selectbox(key=f"sc_norm_{case}_{sid}").set_value("Peak-normalised for display only").run()
        at.toggle(key=f"sc_spec_{case}_{sid}").set_value(True).run()
        self._ok(at)
        stats_after = [d.value for d in at.dataframe if "RMS dBFS" in d.value.columns][0]
        self.assertTrue(stats_before.equals(stats_after))
        self.assertGreaterEqual(len(at.get("vega_lite_chart")), 4)      # + one spectrogram per segment

    def test_other_case_source_manual_ranges_on_page(self):
        at = self._app()
        sid, case = self.alt_sid, self.case
        at.radio(key=f"sc_mode_{case}_{sid}").set_value(SC.MODE_OTHER).run()
        self.assertTrue(any("not a trusted reference" in c.value for c in at.caption))
        at.selectbox(key=f"sc_a_{case}_{sid}").set_value("__manual__").run()
        at.number_input(key=f"sc_a_{case}_{sid}_from").set_value(6.0).run()
        at.number_input(key=f"sc_a_{case}_{sid}_to").set_value(9.0).run()
        bkey = f"sc_b_{case}_{sid}_{self.orig_sid}"
        at.selectbox(key=bkey).set_value("__manual__").run()
        at.number_input(key=f"{bkey}_from").set_value(6.0).run()
        at.number_input(key=f"{bkey}_to").set_value(9.0).run()
        at.number_input(key=f"sc_ctx_{case}_{sid}").set_value(0.0).run()
        at.button(key=f"sc_run_{case}_{sid}").click().run()
        self._ok(at)
        ident = [d.value for d in at.dataframe if "Differing samples" in d.value.columns]
        self.assertEqual(list(ident[0]["Sample-identical"]), ["not identical"])
        rec = at.session_state[f"sc_result_{case}_{sid}"]["record"]
        self.assertEqual([r["source_id"] for r in rec["segments"]], [self.alt_sid, self.orig_sid])
        self.assertEqual(rec["mode"], "Comparison with another case source (not a trusted reference)")

    def test_gatekeeper_refusal_is_shown_and_nothing_loaded(self):
        bad = self._register("SEG-BAD", C6_ALT, sha="0" * 64)
        at = self._app()
        label = next(o for o in at.selectbox(key=f"ac_source_pick_{self.case}").options if o.endswith("SEG-BAD)"))
        at.selectbox(key=f"ac_source_pick_{self.case}").set_value(label).run()
        at.selectbox(key=f"sc_a_{self.case}_{bad}").set_value("__manual__").run()
        at.button(key=f"sc_run_{self.case}_{bad}").click().run()
        self.assertEqual([e.value.splitlines()[0] for e in at.exception], [])
        self.assertTrue(any("Gatekeeper refused" in e.value for e in at.error))
        self.assertNotIn("items", at.session_state[f"sc_result_{self.case}_{bad}"])


if __name__ == "__main__":
    unittest.main()
