"""Investigative call analysis end to end on synthetic recordings with Whisper replaced by a stub."""
from __future__ import annotations

import hashlib
import json
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from tests.helpers import TempDatabaseCase  # noqa: E402  (must come before core.config)

from services.audio import call_analysis as CA  # noqa: E402
from services.audio import speaker_segments as SS  # noqa: E402
from services.audio import whisper_transcriber as WT  # noqa: E402
from storage import db_manager  # noqa: E402
from tests.test_aud_speaker_segments import two_channel_call, two_voice_mono  # noqa: E402


def _seg(start, end, text):
    return SimpleNamespace(start=start, end=end, text=" " + text,
                           words=[SimpleNamespace(word=" " + w, start=start, end=end, probability=0.8)
                                  for w in text.split()])


class _Whisper:
    """Stub: channel 1 / channel 2 / mono Hindi recordings get fixed segments; counts calls."""

    def __init__(self):
        self.calls = 0

    def transcribe(self, path, task="transcribe", **kw):
        self.calls += 1
        name = Path(path).name
        if "_ch1_" in name:
            return iter([_seg(0.2, 1.8, "I talked to Ravi Kumar near Majestic Bus Stand."),
                         _seg(4.1, 5.8, "Call me on 98450 12345.")]), SimpleNamespace(language="en", language_probability=0.97)
        if "_ch2_" in name:
            return iter([_seg(2.1, 3.9, "He said bring the cash at nine o'clock tonight, don't tell anyone."),
                         _seg(6.1, 7.9, "The white van will be there.")]), SimpleNamespace(language="en", language_probability=0.95)
        if task == "translate":
            return iter([_seg(0.1, 2.9, "Ravi Kumar waits at Majestic Bus Stand."),
                         _seg(3.7, 6.0, "Bring the money tomorrow morning.")]), SimpleNamespace(language="hi")
        return iter([_seg(0.1, 2.9, "रवि कुमार मैजेस्टिक बस स्टैंड पर इंतजार कर रहा है"),
                     _seg(3.7, 6.0, "कल सुबह पैसे लाओ")]), SimpleNamespace(language="hi", language_probability=0.88)


def _sha(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


class CallAnalysisTests(TempDatabaseCase):
    def setUp(self):
        super().setUp()
        self.tmp = Path(self._saved_env["tmp_root"])
        self.case = db_manager.create_investigation("Call Case")["investigation_id"]
        self.other = db_manager.create_investigation("Other Case")["investigation_id"]
        self.whisper = _Whisper()
        patcher = mock.patch.object(WT, "load_whisper_engine", return_value=self.whisper)
        patcher.start()
        self.addCleanup(patcher.stop)

    def _register(self, sid, path, case=None, camera="AUD-01"):
        db_manager.save_source_record(sid, path.name, str(path), "Audio", camera_id=camera, sha256_hash=_sha(path),
                                      investigation_id=case or self.case)

    def test_dual_channel_call_end_to_end(self):
        wav = two_channel_call(self.tmp / "call.wav")
        before = _sha(wav)
        self._register("SRC-CALL", wav)
        steps = []
        rep = CA.run_call_analysis("SRC-CALL", self.case, vad="energy", progress=lambda m, f: steps.append(f))
        self.assertEqual(_sha(wav), before, "original unchanged")
        self.assertTrue(rep["original"]["unchanged"] and rep["original"]["hash_matches_registered"])
        self.assertEqual([p["step"] for p in rep["processing"]],
                         ["case scope", "gatekeeper", "hash check", "channel analysis", "transcription",
                          "speaker segmentation", "conversation intelligence", "summary"])
        self.assertTrue(all(p["status"] == "done" for p in rep["processing"]), rep["processing"])
        self.assertEqual(steps[-1], 1.0)
        self.assertEqual(rep["transcription"]["mode"], "per-channel")
        segs = rep["transcription"]["segments"]
        self.assertEqual(len(segs), 4)
        self.assertEqual({s["speaker"] for s in segs}, {"Channel 1", "Channel 2"})
        self.assertTrue(all(s["speaker"] == f"Channel {s['channel']}" for s in segs))
        self.assertEqual(rep["speakers"]["mode"], "channel")
        self.assertTrue(Path(rep["speakers"]["path"]).is_file())
        values = {(e["kind"], e["value"]) for e in rep["intel"]["entities"]}
        self.assertIn(("person name (mentioned)", "Ravi Kumar"), values)
        self.assertIn(("phone number", "98450 12345"), values)
        self.assertEqual(rep["intel"]["statements"][0]["start"], 2.1)
        self.assertEqual(rep["intel"]["statements"][0]["speaker"], "Channel 2")
        # summary: every line from findings, all but the "nothing found" kind cite segments with times
        self.assertTrue(rep["summary"])
        for line in rep["summary"]:
            self.assertTrue(line["refs"], line["text"])
        self.assertTrue(any("[00:02.10-00:03.90]" in l["text"] for l in rep["summary"]))
        saved = json.loads(Path(rep["path"]).read_text(encoding="utf-8"))
        self.assertEqual(Path(rep["path"]).parent.name, "call_analysis")
        self.assertTrue(Path(rep["path"]).name.startswith("SRC-CALL_"))
        for key in ("processing", "uncertainty", "limitations", "summary", "intel", "gatekeeper", "original"):
            self.assertIn(key, saved)
        # transcripts saved as case observations; audit and gatekeeper decision written
        obs = db_manager.get_all_observations_df(modality="Audio", investigation_id=self.case)
        self.assertEqual(len(obs), 4)
        logs = db_manager.get_audit_logs(limit=None)
        self.assertTrue((logs["action"] == "Ran investigative call analysis").any())
        with db_manager.get_db_connection() as conn:
            ops = [r[0] for r in conn.execute("SELECT operation FROM gatekeeper_decisions WHERE source_id='SRC-CALL'")]
        self.assertIn("CALL_ANALYSIS", ops)
        # second run reuses the saved transcript (Whisper not called again) and writes a new report
        calls = self.whisper.calls
        rep2 = CA.run_call_analysis("SRC-CALL", self.case, vad="energy")
        self.assertEqual(self.whisper.calls, calls)
        self.assertTrue(rep2["transcription"]["reused"])
        self.assertNotEqual(rep2["path"], rep["path"])
        self.assertEqual(len(CA.list_reports("SRC-CALL", case_id=self.case)), 2)
        self.assertEqual(CA.list_reports("SRC-CALL", case_id=self.other), [])

    def test_mono_non_english_keeps_original_and_clusters_speakers(self):
        wav, _ = two_voice_mono(self.tmp / "mono.wav")
        self._register("SRC-MONO", wav)
        rep = CA.run_call_analysis("SRC-MONO", self.case, vad="energy")
        self.assertEqual(rep["transcription"]["mode"], "mono")
        seg = rep["transcription"]["segments"][0]
        self.assertEqual(seg["language"], "hi")
        self.assertTrue(seg["original"].startswith("रवि"))
        self.assertEqual(seg["translation"], "Ravi Kumar waits at Majestic Bus Stand.")
        self.assertEqual(rep["speakers"]["mode"], "cluster")
        self.assertEqual(sorted(s["label"] for s in rep["speakers"]["speakers"]), ["Speaker A", "Speaker B"])
        self.assertEqual([s["speaker"] for s in rep["transcription"]["segments"]], ["Speaker A", "Speaker B"])
        loc = next(e for e in rep["intel"]["entities"] if e["value"] == "Majestic Bus Stand")
        self.assertEqual(loc["text_field"], "translation")
        self.assertTrue(loc["original_text"].startswith("रवि"))
        saved = SS.read_speaker_segments("SRC-MONO")
        self.assertEqual(saved["case_id"], self.case)
        self.assertTrue(all(s["confidence"] is None for s in saved["segments"]))

    def test_repeated_entities_stay_inside_the_case(self):
        wav, _ = two_voice_mono(self.tmp / "mono.wav")
        self._register("SRC-MONO", wav)
        for sid, case, cam in (("SRC-A2", self.case, "AUD-02"), ("SRC-B1", self.other, "AUD-09")):
            p = self.tmp / f"{sid}.wav"
            p.write_bytes(wav.read_bytes() + sid.encode())
            self._register(sid, p, case=case, camera=cam)
            db_manager.save_observation({"Observation ID": f"OBS-{sid}", "Modality": "Audio", "Source": p.name,
                                         "Source ID": sid, "Camera ID": cam, "Timestamp": "00:01",
                                         "Timestamp (seconds)": 1.0, "Segment End (seconds)": 2.0, "Object": "Speech",
                                         "Confidence": 0.5, "Observation": "speech",
                                         "Original Transcript": "Meet at Majestic Bus Stand with Ravi Kumar.",
                                         "English Translation": "Meet at Majestic Bus Stand with Ravi Kumar.",
                                         "Detected Language": "en", "Review Status": "Pending"}, investigation_id=case)
        rep = CA.run_call_analysis("SRC-MONO", self.case, vad="energy")
        rep_sources = {s for r in rep["intel"]["repeated_entities"] for s in r["sources"]}
        self.assertEqual(rep_sources, {"SRC-MONO", "SRC-A2"})
        self.assertNotIn("SRC-B1", json.dumps(rep))

    def test_audio_page_shows_the_report_and_seeks_the_player(self):
        from streamlit.testing.v1 import AppTest

        wav = two_channel_call(self.tmp / "call.wav")
        self._register("SRC-CALL", wav)
        CA.run_call_analysis("SRC-CALL", self.case, vad="energy")
        at = AppTest.from_file(str(ROOT / "app.py"), default_timeout=180)
        at.session_state["active_investigation_id"] = self.case
        at.run()
        at.switch_page("ui/pages/audio_analysis.py").run()
        self.assertEqual([e.value.splitlines()[0] for e in at.exception], [])
        self.assertTrue(any(e.label.startswith("Investigative call analysis") for e in at.expander))
        self.assertTrue(any("Ravi Kumar" in m.value for m in at.markdown))
        at.button(key="audio_call_SRC-CALL_stmt_play_0").click().run()
        self.assertEqual([e.value.splitlines()[0] for e in at.exception], [])
        self.assertEqual(at.session_state["audio_call_SRC-CALL_start"], 2.1)

    def test_refusals_write_no_report(self):
        wav, _ = two_voice_mono(self.tmp / "x.wav")
        self._register("SRC-X", wav, case=self.other)
        with self.assertRaises(ValueError):
            CA.run_call_analysis("SRC-X", self.case, vad="energy")          # another case's recording
        db_manager.save_source_record("SRC-BAD", "x.wav", str(wav), "Audio", camera_id="AUD-B", sha256_hash="1" * 64,
                                      investigation_id=self.case)
        with self.assertRaises(PermissionError):
            CA.run_call_analysis("SRC-BAD", self.case, vad="energy")        # hash no longer matches
        self.assertEqual(CA.list_reports(case_id=self.case), [])
        self.assertEqual(self.whisper.calls, 0)


if __name__ == "__main__":
    unittest.main()
