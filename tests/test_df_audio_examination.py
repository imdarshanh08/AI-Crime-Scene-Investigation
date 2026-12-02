"""DF audio integrity examination with suspicious-interval localisation (services/forensics/audio_examination.py).

Synthetic WAV recordings with known answers only, in temporary databases and folders (TempDatabaseCase):
  - clean noise + tone                              -> NO_ANOMALY
  - a 2 s segment from "another recording" (different noise floor and bandwidth, phase-flipped tone, so a hard
    waveform discontinuity) spliced in at 4.0-6.0 s -> POTENTIAL_TAMPERING or HIGH_CONCERN, boundaries within 0.25 s
  - 2.0-3.0 s copied to 6.0-7.0 s                   -> duplicated segment reported with both times
  - telephone-like 8 kHz, 300-3400 Hz, mu-law quantised, no edits -> not flagged as manipulation
  - 1 s long / all digital zero                     -> INCONCLUSIVE
  - the original's SHA-256 never changes; a file whose hash no longer matches is refused by the Gatekeeper.
"""
from __future__ import annotations

import hashlib
import json
import sys
import wave
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from tests.helpers import TempDatabaseCase  # noqa: E402  (must come before core.config)

from core import config  # noqa: E402
from services.forensics import audio_examination as AX  # noqa: E402
from services.forensics.findings import ASSESSMENT_LABELS  # noqa: E402
from services.gatekeeper import gatekeeper as GK  # noqa: E402
from storage import db_manager  # noqa: E402

SR = 16000
FLAGGED = ("POTENTIAL_TAMPERING", "HIGH_CONCERN")


def _write(path: Path, x: np.ndarray, sr: int) -> Path:
    pcm = (np.clip(x, -1.0, 1.0) * 32767).astype(np.int16)
    with wave.open(str(path), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(sr)
        w.writeframes(pcm.tobytes())
    return path


def _bandpass(x: np.ndarray, sr: int, lo: float, hi: float) -> np.ndarray:
    spec = np.fft.rfft(x)
    f = np.fft.rfftfreq(len(x), 1.0 / sr)
    spec[(f < lo) | (f > hi)] = 0
    return np.fft.irfft(spec, len(x))


def _clean(rng, seconds=10.0):
    t = np.arange(int(seconds * SR)) / SR
    return 0.01 * rng.standard_normal(len(t)) + 0.2 * np.cos(2 * np.pi * 220 * t), t


def _sha(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


class AudioExaminationTests(TempDatabaseCase):
    def setUp(self):
        super().setUp()
        self.assertTrue(str(config.OUTPUT_DIR).startswith(str(self._saved_env["tmp_root"])))
        self.media = Path(self._saved_env["tmp_root"]) / "media"
        self.media.mkdir(parents=True, exist_ok=True)
        self.case = db_manager.create_investigation("Audio Examination Case")["investigation_id"]
        self.rng = np.random.default_rng(7)

    def _register(self, name: str, x: np.ndarray, sr: int = SR, case: str = "", sha: str = ""):
        p = _write(self.media / f"{name}.wav", x, sr)
        sid = f"AUD-{name.upper()}"
        db_manager.save_source_record(sid, p.name, str(p), "Audio", camera_id=f"MIC-{name}",
                                      file_size_bytes=p.stat().st_size, sha256_hash=sha or _sha(p),
                                      duration_seconds=len(x) / sr, investigation_id=case or self.case)
        return sid, p

    def _examine(self, name, x, sr=SR):
        sid, p = self._register(name, x, sr)
        before = _sha(p)
        rep = AX.examine_audio(sid, self.case)
        self.assertEqual(_sha(p), before, "the original is never modified")
        self.assertEqual(rep["status"], "COMPLETED")
        self.assertEqual(rep["hash_status"], "MATCH")
        self.assertEqual(rep["sha256_before"], before)
        return sid, p, rep

    # ---------------------------------------------------------------------------------------------------
    def test_clean_recording_no_significant_anomaly_and_full_record(self):
        x, _ = _clean(self.rng)
        sid, p, rep = self._examine("clean", x)
        self.assertEqual(rep["assessment"], "NO_ANOMALY", rep["assessment_reasons"])
        self.assertEqual(rep["assessment_label"], ASSESSMENT_LABELS["NO_ANOMALY"])
        self.assertEqual(rep["suspicious_intervals"], [])
        # persisted derived report under <outputs>/audio_examinations
        path = Path(rep["report_path"])
        self.assertEqual(path.parent, Path(config.OUTPUT_DIR) / "audio_examinations")
        self.assertTrue(path.name.startswith(f"{sid}_") and path.suffix == ".json")
        stored = json.loads(path.read_text(encoding="utf-8"))
        self.assertEqual(stored["sha256_after"], _sha(p))
        self.assertEqual(stored["engine_version"], AX.ENGINE_VERSION)
        self.assertIn("not original authenticity", stored["hash_note"])
        status = {c["key"]: c["status"] for c in stored["checks"]}
        for key in ("metadata", "discontinuity", "noise_floor", "spectral", "digital_silence", "duplicate"):
            self.assertEqual(status[key], "COMPLETED", key)
        self.assertEqual(status["enf"], "NOT_IMPLEMENTED")
        self.assertEqual(status["spoofing"], "NOT_EXAMINED")
        self.assertEqual(status["av_sync"], "NOT_EXAMINED")
        for c in stored["checks"]:
            self.assertTrue(c["method"] and isinstance(c["limitations"], list), c["key"])
        not_examined = {n["check"] for n in stored["not_examined"]}
        self.assertIn(AX.FAMILY_TITLES["spoofing"], not_examined)
        self.assertIn(AX.FAMILY_TITLES["enf"], not_examined)
        text = json.dumps(stored).lower()
        for banned in ("integrity score", "authenticity score", "verified", "court-admissible"):
            self.assertNotIn(banned, text)
        spoof = next(c for c in stored["checks"] if c["key"] == "spoofing")
        self.assertEqual(spoof["findings"], [])
        self.assertEqual(spoof["measurements"], {}, "no score is ever produced for spoofing")
        # custody event and audit entry
        events = [e for e in GK.get_chain_of_custody(source_id=sid) if e["action"] == AX.CUSTODY_ACTION]
        self.assertEqual(len(events), 1)
        self.assertEqual(events[0]["sha256_before"], events[0]["sha256_after"])
        self.assertIn(path.name, events[0]["details"])
        logs = db_manager.get_audit_logs(limit=None)
        self.assertEqual(int((logs["action"] == "Audio integrity examination").sum()), 1)

    def test_spliced_segment_is_flagged_and_located(self):
        x, t = _clean(self.rng)
        a, b = int(4.0 * SR), int(6.0 * SR)
        x[a:b] = (_bandpass(0.04 * self.rng.standard_normal(b - a), SR, 0, 4000)
                  + 0.2 * np.cos(2 * np.pi * 220 * t[a:b] + np.pi))
        _, _, rep = self._examine("spliced", x)
        self.assertIn(rep["assessment"], FLAGGED, rep["assessment_reasons"])
        starts = [iv["t_start"] for iv in rep["suspicious_intervals"]]
        for boundary in (4.0, 6.0):
            self.assertTrue(any(abs(s - boundary) <= 0.25 for s in starts), (boundary, starts))
        kinds = {f["kind"] for c in rep["checks"] for f in c["findings"]}
        self.assertIn("NOISE_FLOOR_STEP", kinds)
        self.assertIn("WAVEFORM_JUMP", kinds)

    def test_duplicated_segment_reported_with_both_times(self):
        t = np.arange(10 * SR) / SR
        x = 0.02 * self.rng.standard_normal(len(t)) + 0.05 * np.sin(2 * np.pi * 150 * t)
        x[int(6.0 * SR):int(7.0 * SR)] = x[int(2.0 * SR):int(3.0 * SR)]
        _, _, rep = self._examine("dup", x)
        self.assertIn(rep["assessment"], FLAGGED)
        pairs = rep["duplicate_pairs"]
        self.assertEqual(len(pairs), 1, pairs)
        self.assertAlmostEqual(pairs[0]["first"][0], 2.0, delta=0.25)
        self.assertAlmostEqual(pairs[0]["first"][1], 3.0, delta=0.25)
        self.assertAlmostEqual(pairs[0]["second"][0], 6.0, delta=0.25)
        self.assertAlmostEqual(pairs[0]["second"][1], 7.0, delta=0.25)
        self.assertTrue(pairs[0]["sample_identical"])

    def test_band_limited_telephone_audio_is_not_manipulation(self):
        sr = 8000
        t = np.arange(12 * sr) / sr
        x = _bandpass(0.03 * self.rng.standard_normal(len(t)), sr, 300, 3400) + 0.1 * np.sin(2 * np.pi * 440 * t)
        mu = 255.0                                                   # G.711-style mu-law quantisation noise
        q = np.round(np.sign(x) * np.log1p(mu * np.abs(np.clip(x, -1, 1))) / np.log1p(mu) * 127) / 127
        x = np.sign(q) * ((1 + mu) ** np.abs(q) - 1) / mu
        _, _, rep = self._examine("telephone", x, sr)
        self.assertNotIn(rep["assessment"], FLAGGED, rep["assessment_reasons"])
        graded = [f for c in rep["checks"] for f in c["findings"] if f["strength"] in ("moderate", "strong")]
        self.assertEqual(graded, [])
        spectral = next(c for c in rep["checks"] if c["key"] == "spectral")
        self.assertLess(spectral["measurements"]["recording_cutoff_hz"], 3700)
        self.assertTrue(any(f["kind"] == "TELEPHONY_FORMAT" for c in rep["checks"] for f in c["findings"]))

    def test_too_short_or_silent_is_inconclusive(self):
        _, _, short = self._examine("short", 0.01 * self.rng.standard_normal(SR))
        self.assertEqual(short["assessment"], "INCONCLUSIVE")
        _, _, silent = self._examine("silent", np.zeros(5 * SR))
        self.assertEqual(silent["assessment"], "INCONCLUSIVE")
        self.assertEqual(silent["suspicious_intervals"], [])

    def test_gatekeeper_refuses_mismatched_hash_and_other_case(self):
        x, _ = _clean(self.rng, 4.0)
        sid, p = self._register("tampered", x, sha="0" * 64)
        before = _sha(p)
        rep = AX.examine_audio(sid, self.case)
        self.assertEqual(rep["status"], "REFUSED")
        self.assertIsNone(rep["assessment"])
        self.assertEqual(_sha(p), before)
        self.assertEqual(GK.get_lifecycle_state(sid)["state"], "QUARANTINED")
        self.assertEqual(AX.list_reports(sid, self.case), [])
        self.assertFalse([e for e in GK.get_chain_of_custody(source_id=sid) if e["action"] == AX.CUSTODY_ACTION])
        other = db_manager.create_investigation("Other Case")["investigation_id"]
        sid2, _ = self._register("othercase", x, case=other)
        rep2 = AX.examine_audio(sid2, self.case)
        self.assertEqual(rep2["status"], "REFUSED")
        self.assertEqual(rep2["gatekeeper_state"], "WRONG_CASE")

    def test_reviewer_notes_are_append_only_and_case_scoped(self):
        x, _ = _clean(self.rng, 4.0)
        sid, _, rep = self._examine("notes", x)
        AX.add_reviewer_note(rep["report_path"], self.case, "Examiner A", "Listened 0-4 s.")
        first = Path(rep["report_path"]).with_name(Path(rep["report_path"]).stem + ".reviewer_notes.jsonl").read_text(
            encoding="utf-8")
        AX.add_reviewer_note(rep["report_path"], self.case, "Examiner B", "Agree.")
        notes = AX.read_reviewer_notes(rep["report_path"])
        self.assertEqual([n["note"] for n in notes], ["Listened 0-4 s.", "Agree."])
        self.assertTrue(all("not authenticated" in n["reviewer_identity"] for n in notes))
        self.assertTrue(Path(rep["report_path"]).with_name(Path(rep["report_path"]).stem + ".reviewer_notes.jsonl")
                        .read_text(encoding="utf-8").startswith(first))
        other = db_manager.create_investigation("Other Case")["investigation_id"]
        with self.assertRaises(PermissionError):
            AX.add_reviewer_note(rep["report_path"], other, "X", "y")
        self.assertEqual(len(AX.list_reports(sid, self.case)), 1)
        self.assertEqual(AX.list_reports(sid, other), [])

    def test_acoustic_page_runs_the_examination(self):
        from streamlit.testing.v1 import AppTest

        x, _ = _clean(self.rng, 4.0)
        sid, _ = self._register("page", x)
        at = AppTest.from_file(str(ROOT / "app.py"), default_timeout=300)
        at.session_state["active_investigation_id"] = self.case
        at.run()
        at.switch_page("ui/pages/acoustic_forensics.py").run()
        self.assertEqual([e.value.splitlines()[0] for e in at.exception], [])
        at.button(key=f"ax_run_{self.case}_{sid}").click().run()
        self.assertEqual([e.value.splitlines()[0] for e in at.exception], [])
        self.assertEqual([e.value for e in at.error], [])
        self.assertTrue(any("Strength" in d.value.columns for d in at.dataframe) or
                        any("No findings" in c.value for c in at.caption))
        self.assertEqual(len(AX.list_reports(sid, self.case)), 1)


if __name__ == "__main__":
    import unittest

    unittest.main()
