"""Anonymous speaker turns (baseline MFCC clustering or channel separation) and case-scoped voice similarity.

Synthetic "voices": harmonic series with different pitch and formant envelopes. They only test that the code
does what it says on signals with a known answer; they say nothing about accuracy on real speech.
"""
from __future__ import annotations

import hashlib
import json
import sys
import unittest
import wave
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from tests.helpers import TempDatabaseCase  # noqa: E402  (must come before core.config)

from services.audio import speaker_segments as SS  # noqa: E402
from storage import db_manager  # noqa: E402

SR = 16000


def voice(dur: float, f0: float, formants, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    t = np.arange(int(dur * SR)) / SR
    phase = 2 * np.pi * np.cumsum(f0 * (1 + 0.04 * np.sin(2 * np.pi * 0.7 * t + seed))) / SR
    sig = np.zeros_like(t)
    for h in range(1, int(4000 / f0)):
        amp = sum(1 / (1 + ((h * f0 - f) / 80.0) ** 2) for f in formants) + 0.02
        sig += amp * np.sin(h * phase) / h ** 0.5
    sig *= 0.55 + 0.45 * np.sin(2 * np.pi * 3.5 * t + seed) ** 2
    return 0.25 * sig / np.max(np.abs(sig)) + 0.003 * rng.standard_normal(len(t))


def voice_a(dur, seed):
    return voice(dur, 115, (700, 1200, 2600), seed)


def voice_b(dur, seed):
    return voice(dur, 225, (320, 2300, 3000), seed)


def quiet(dur, seed=9):
    return 0.003 * np.random.default_rng(seed).standard_normal(int(dur * SR))


def write_wav(path: Path, channels) -> Path:
    data = np.stack(channels).T if len(channels) > 1 else np.asarray(channels[0])[:, None]
    with wave.open(str(path), "wb") as w:
        w.setnchannels(data.shape[1])
        w.setsampwidth(2)
        w.setframerate(SR)
        w.writeframes((np.clip(data, -1, 1) * 32000).astype(np.int16).tobytes())
    return path


def two_voice_mono(path: Path):
    """A 3.0 s, B 2.5 s, A 2.0 s, B 3.0 s with 0.6 s pauses. Returns the file and the true turns."""
    plan = [("A", 3.0), (None, 0.6), ("B", 2.5), (None, 0.6), ("A", 2.0), (None, 0.6), ("B", 3.0)]
    parts, truth, t = [], [], 0.0
    for i, (who, d) in enumerate(plan):
        parts.append(voice_a(d, i) if who == "A" else voice_b(d, i) if who == "B" else quiet(d, i))
        if who:
            truth.append((t, t + d, who))
        t += d
    return write_wav(path, [np.concatenate(parts)]), truth


def two_channel_call(path: Path):
    """Channel 1 speaks at 0-2 s and 4-6 s, channel 2 at 2-4 s and 6-8 s (one party per channel)."""
    left = np.concatenate([voice_a(2, 1), quiet(2, 2) * 0.1, voice_a(2, 3), quiet(2, 4) * 0.1])
    right = np.concatenate([quiet(2, 5) * 0.1, voice_b(2, 6), quiet(2, 7) * 0.1, voice_b(2, 8)])
    return write_wav(path, [left, right])


def sha(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


class SpeakerSegmentTests(TempDatabaseCase):
    def setUp(self):
        super().setUp()
        self.tmp = Path(self._saved_env["tmp_root"])

    def test_two_voices_give_two_anonymous_labels_and_the_saved_contract(self):
        wav, truth = two_voice_mono(self.tmp / "two.wav")
        before = sha(wav)
        rec = SS.segment_recording("SRC-TWO", wav, case_id="CASE-X", vad="energy")
        self.assertEqual(sha(wav), before, "original unchanged")
        self.assertEqual(rec["mode"], "cluster")
        self.assertIn("unvalidated, not a diarization model", rec["method"])
        self.assertIn("overlapping speech not resolved", rec["method"])
        self.assertEqual(sorted(s["label"] for s in rec["speakers"]), ["Speaker A", "Speaker B"])
        # each true turn is covered by one label; A-turns and B-turns get different labels
        label_of = {}
        for a, b, who in truth:
            overl = {}
            for s in rec["segments"]:
                overl[s["speaker"]] = overl.get(s["speaker"], 0) + max(0.0, min(b, s["end"]) - max(a, s["start"]))
            best = max(overl, key=overl.get)
            self.assertGreater(overl[best] / (b - a), 0.9)
            label_of.setdefault(who, set()).add(best)
        self.assertEqual(len(label_of["A"]), 1)
        self.assertEqual(len(label_of["B"]), 1)
        self.assertNotEqual(label_of["A"], label_of["B"])
        saved = json.loads(SS.speakers_path("SRC-TWO").read_text(encoding="utf-8"))
        for key in ("source_id", "sha256", "method", "version", "created_at", "segments", "speakers", "limitations"):
            self.assertIn(key, saved)
        self.assertEqual(saved["sha256"], before)
        self.assertEqual(Path(rec["path"]).parent.name, "audio_speakers")
        for s in saved["segments"]:
            self.assertEqual(set(s), {"start", "end", "speaker", "channel", "confidence"})
            self.assertIsNone(s["confidence"])
            self.assertIsNone(s["channel"])
        for sp in saved["speakers"]:
            self.assertEqual(len(sp["mean_embedding"]), saved["embedding"]["dims"])
            self.assertGreater(sp["total_s"], 0)

    def test_one_voice_stays_one_speaker(self):
        wav = write_wav(self.tmp / "one.wav", [np.concatenate([voice_a(3, 1), quiet(0.6), voice_a(3, 2), quiet(0.6),
                                                               voice_a(3, 3)])])
        rec = SS.segment_recording("SRC-ONE", wav, vad="energy", save=False)
        self.assertEqual([s["label"] for s in rec["speakers"]], ["Speaker A"])
        self.assertEqual(rec["clustering"]["k"], 1)
        self.assertNotIn("path", rec, "save=False writes nothing")

    def test_separate_channels_become_channel_labels_not_people(self):
        wav = two_channel_call(self.tmp / "call.wav")
        rec = SS.segment_recording("SRC-CALL", wav, vad="energy")
        self.assertEqual(rec["mode"], "channel")
        self.assertEqual([s["label"] for s in rec["speakers"]], ["Channel 1", "Channel 2"])
        self.assertTrue(all(s["speaker"] == f"Channel {s['channel']}" for s in rec["segments"]))
        ch1 = [(round(s["start"]), round(s["end"])) for s in rec["segments"] if s["channel"] == 1]
        ch2 = [(round(s["start"]), round(s["end"])) for s in rec["segments"] if s["channel"] == 2]
        self.assertEqual(ch1, [(0, 2), (4, 6)])
        self.assertEqual(ch2, [(2, 4), (6, 8)])
        self.assertTrue(any("never a person" in line for line in rec["limitations"]))
        # without channel use the same file is clustered on its mono mix
        self.assertEqual(SS.segment_recording("SRC-CALL", wav, vad="energy", use_channels=False, save=False)["mode"],
                         "cluster")

    def test_speaker_at_prefers_overlap_and_channel(self):
        rec = {"mode": "cluster", "segments": [{"start": 0, "end": 2, "speaker": "Speaker A"},
                                               {"start": 2, "end": 5, "speaker": "Speaker B"}]}
        self.assertEqual(SS.speaker_at(rec, 1.5, 4.0), "Speaker B")
        self.assertIsNone(SS.speaker_at(rec, 10, 11))
        self.assertEqual(SS.speaker_at({"mode": "channel", "segments": []}, 0, 1, channel=2), "Channel 2")

    def test_similarity_is_case_scoped_and_never_identity(self):
        case = db_manager.create_investigation("Voices")["investigation_id"]
        other = db_manager.create_investigation("Elsewhere")["investigation_id"]
        files = {"SRC-V1": (case, [np.concatenate([voice_a(3, 1), quiet(0.5), voice_a(3, 2)])]),
                 "SRC-V2": (case, [np.concatenate([voice_a(3, 4), quiet(0.5), voice_a(3, 5)])]),
                 "SRC-V3": (case, [np.concatenate([voice_b(3, 6), quiet(0.5), voice_b(3, 7)])]),
                 "SRC-VX": (other, [np.concatenate([voice_a(3, 8), quiet(0.5), voice_a(3, 9)])])}
        for sid, (c, chans) in files.items():
            wav = write_wav(self.tmp / f"{sid}.wav", chans)
            db_manager.save_source_record(sid, f"{sid}.wav", str(wav), "Audio", camera_id=f"AUD-{sid[-2:]}",
                                          sha256_hash=sha(wav), investigation_id=c)
            SS.segment_recording(sid, wav, case_id=c, vad="energy")
        res = SS.compare_speakers(case)
        involved = {p["source_a"] for p in res["pairs"]} | {p["source_b"] for p in res["pairs"]}
        self.assertEqual(involved, {"SRC-V1", "SRC-V2", "SRC-V3"}, "the other case is never compared")
        self.assertEqual(len(res["pairs"]), 3)
        same = next(p for p in res["pairs"] if {p["source_a"], p["source_b"]} == {"SRC-V1", "SRC-V2"})
        diff = next(p for p in res["pairs"] if {p["source_a"], p["source_b"]} == {"SRC-V1", "SRC-V3"})
        self.assertGreater(same["cosine_similarity"], diff["cosine_similarity"])
        self.assertEqual(same["flag"], "high similarity, needs review")
        self.assertEqual(diff["flag"], "")
        self.assertTrue(all(p["kind"] == "similarity measurement, not identity" for p in res["pairs"]))
        self.assertNotIn("same person", json.dumps(res["pairs"]).lower())
        with self.assertRaises(ValueError):
            SS.compare_speakers("")
        # a speaker file made for another case is skipped, not compared
        path = SS.speakers_path("SRC-V3")
        data = json.loads(path.read_text(encoding="utf-8"))
        data["case_id"] = other
        path.write_text(json.dumps(data), encoding="utf-8")
        res = SS.compare_speakers(case)
        self.assertEqual(len(res["pairs"]), 1)
        self.assertEqual(res["skipped"][0]["source_id"], "SRC-V3")

    def test_gatekeeper_blocks_a_registered_recording_whose_hash_changed(self):
        case = db_manager.create_investigation("Tamper")["investigation_id"]
        wav, _ = two_voice_mono(self.tmp / "t.wav")
        db_manager.save_source_record("SRC-TAMP", "t.wav", str(wav), "Audio", camera_id="AUD-T", sha256_hash="0" * 64,
                                      investigation_id=case)
        with self.assertRaises(PermissionError):
            SS.segment_recording("SRC-TAMP", wav, case_id=case, vad="energy")
        self.assertIsNone(SS.read_speaker_segments("SRC-TAMP"))


if __name__ == "__main__":
    unittest.main()
