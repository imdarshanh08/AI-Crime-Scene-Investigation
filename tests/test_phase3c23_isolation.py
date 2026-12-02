"""Phase 3C.2.3: complete investigation isolation across Areas A-H and Migration 20."""

from __future__ import annotations

import hashlib
import io
import json
import sys
import unittest
import wave
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from tests.helpers import TempDatabaseCase  # noqa: E402
from storage import db_manager  # noqa: E402
from services.audio import acoustic_forensics  # noqa: E402
from services.correlation import track_association as TA  # noqa: E402
from services.events import event_reconstruction  # noqa: E402
from services.forensics import authenticity, coverage_analyzer, enhancement_studio  # noqa: E402
from ui import case_scope  # noqa: E402
from ui.pages import (  # noqa: E402
    acoustic_forensics as ui_acoustic,
    audio_analysis as ui_audio,
    coverage_analysis as ui_coverage,
    enhancement_studio as ui_enhance,
    image_evidence as ui_image,
    media_authenticity as ui_auth,
    settings as ui_settings,
)
from ui.views import association_view as ui_assoc  # noqa: E402


class _FakeCol:
    def __enter__(self):
        return self

    def __exit__(self, *args):
        return False


def _make_video(path: Path, shade: int = 80) -> str:
    w = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), 10.0, (64, 48))
    for i in range(6):
        w.write(np.full((48, 64, 3), (shade + i * 5) % 255, dtype=np.uint8))
    w.release()
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _make_image(path: Path, shade: int = 120) -> str:
    cv2.imwrite(str(path), np.full((48, 64, 3), shade, dtype=np.uint8))
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _make_wav(path: Path, freq: int = 440) -> str:
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(16000)
        tone = (np.sin(np.arange(8000) * 2 * np.pi * freq / 16000) * 8000).astype(np.int16)
        wf.writeframes(tone.tobytes())
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _seed_three_cases(tmp: Path):
    case_a = db_manager.create_investigation("Case Alpha", investigation_id="INV-A")["investigation_id"]
    case_b = db_manager.create_investigation("Case Beta", investigation_id="INV-B")["investigation_id"]
    case_c = db_manager.create_investigation("Case Empty", investigation_id="INV-C")["investigation_id"]

    # Case A media (CAM-01, CAM-02)
    a_v1 = tmp / "a_cam1.mp4"
    a_v2 = tmp / "a_cam2.mp4"
    a_p1 = tmp / "a_photo.png"
    a_a1 = tmp / "a_audio.wav"
    a_kf = tmp / "a_keyframe.jpg"
    h_av1 = _make_video(a_v1, 40)
    h_av2 = _make_video(a_v2, 60)
    h_ap1 = _make_image(a_p1, 90)
    h_aa1 = _make_wav(a_a1, 440)
    _make_image(a_kf, 110)

    db_manager.save_source_record("SRC-A-C1", "a_cam1.mp4", str(a_v1), "CCTV", "CAM-01", sha256_hash=h_av1, duration_seconds=10.0, investigation_id=case_a)
    db_manager.update_source_metadata("SRC-A-C1", recorded_start="2026-11-01 10:00:00")
    db_manager.save_source_record("SRC-A-C2", "a_cam2.mp4", str(a_v2), "CCTV", "CAM-02", sha256_hash=h_av2, duration_seconds=10.0, investigation_id=case_a)
    db_manager.update_source_metadata("SRC-A-C2", recorded_start="2026-11-01 10:01:00")
    db_manager.save_source_record("SRC-A-P1", "a_photo.png", str(a_p1), "Photo", "PHOTO-A1", sha256_hash=h_ap1, investigation_id=case_a)
    db_manager.save_source_record("SRC-A-A1", "a_audio.wav", str(a_a1), "Audio", "MIC-A1", sha256_hash=h_aa1, duration_seconds=0.5, investigation_id=case_a)

    # Case B media (overlapping CAM-01, CAM-02!)
    b_v1 = tmp / "b_cam1.mp4"
    b_v2 = tmp / "b_cam2.mp4"
    b_p1 = tmp / "b_photo.png"
    b_a1 = tmp / "b_audio.wav"
    b_kf = tmp / "b_keyframe.jpg"
    h_bv1 = _make_video(b_v1, 140)
    h_bv2 = _make_video(b_v2, 160)
    h_bp1 = _make_image(b_p1, 190)
    h_ba1 = _make_wav(b_a1, 660)
    _make_image(b_kf, 210)

    db_manager.save_source_record("SRC-B-C1", "b_cam1.mp4", str(b_v1), "CCTV", "CAM-01", sha256_hash=h_bv1, duration_seconds=10.0, investigation_id=case_b)
    db_manager.update_source_metadata("SRC-B-C1", recorded_start="2026-11-02 12:00:00")
    db_manager.save_source_record("SRC-B-C2", "b_cam2.mp4", str(b_v2), "CCTV", "CAM-02", sha256_hash=h_bv2, duration_seconds=10.0, investigation_id=case_b)
    db_manager.update_source_metadata("SRC-B-C2", recorded_start="2026-11-02 12:02:00")
    db_manager.save_source_record("SRC-B-P1", "b_photo.png", str(b_p1), "Photo", "PHOTO-B1", sha256_hash=h_bp1, investigation_id=case_b)
    db_manager.save_source_record("SRC-B-A1", "b_audio.wav", str(b_a1), "Audio", "MIC-B1", sha256_hash=h_ba1, duration_seconds=0.5, investigation_id=case_b)

    # Observations (explicitly testing save_observations_batch derives investigation_id from source!)
    db_manager.save_observations_batch([
        {
            "Observation ID": "OBS-A-C1", "Modality": "CCTV", "Source ID": "SRC-A-C1", "Source": "a_cam1.mp4",
            "Camera ID": "CAM-01", "Timestamp": "00:01", "Timestamp (seconds)": 1.0, "Object": "person",
            "Track ID": "T1", "Confidence": 0.9, "Bounding Box": "[1,1,10,10]", "Evidence Path": str(a_kf),
            "Review Status": "Approved",
        },
        {
            "Observation ID": "OBS-A-P1", "Modality": "Photo", "Source ID": "SRC-A-P1", "Source": "a_photo.png",
            "Camera ID": "PHOTO-A1", "Timestamp": "00:00", "Timestamp (seconds)": 0.0, "Object": "backpack",
            "Track ID": "Untracked", "Confidence": 0.85, "Bounding Box": "[2,2,12,12]",
        },
        {
            "Observation ID": "OBS-A-A1", "Modality": "Audio", "Source ID": "SRC-A-A1", "Source": "a_audio.wav",
            "Camera ID": "MIC-A1", "Timestamp": "00:00", "Timestamp (seconds)": 0.0, "Object": "Speech",
            "Original Transcript": "Alpha transcript", "English Translation": "Alpha transcript",
        },
        {
            "Observation ID": "OBS-B-C1", "Modality": "CCTV", "Source ID": "SRC-B-C1", "Source": "b_cam1.mp4",
            "Camera ID": "CAM-01", "Timestamp": "00:01", "Timestamp (seconds)": 1.0, "Object": "car",
            "Track ID": "T2", "Confidence": 0.88, "Bounding Box": "[3,3,15,15]", "Evidence Path": str(b_kf),
            "Review Status": "Pending",
        },
        {
            "Observation ID": "OBS-B-P1", "Modality": "Photo", "Source ID": "SRC-B-P1", "Source": "b_photo.png",
            "Camera ID": "PHOTO-B1", "Timestamp": "00:00", "Timestamp (seconds)": 0.0, "Object": "suitcase",
            "Track ID": "Untracked", "Confidence": 0.81, "Bounding Box": "[4,4,14,14]",
        },
        {
            "Observation ID": "OBS-B-A1", "Modality": "Audio", "Source ID": "SRC-B-A1", "Source": "b_audio.wav",
            "Camera ID": "MIC-B1", "Timestamp": "00:00", "Timestamp (seconds)": 0.0, "Object": "Speech",
            "Original Transcript": "Beta transcript", "English Translation": "Beta transcript",
        },
    ])

    # Acoustic events
    db_manager.save_acoustic_events([
        {"event_id": "ACE-A1", "investigation_id": case_a, "source_id": "SRC-A-A1", "start_sec": 0.1, "end_sec": 0.4, "event_label": "DOOR_SLAM", "confidence": 0.8},
        {"event_id": "ACE-B1", "investigation_id": case_b, "source_id": "SRC-B-A1", "start_sec": 0.1, "end_sec": 0.4, "event_label": "ALARM", "confidence": 0.75},
    ])

    return {
        "A": case_a, "B": case_b, "C": case_c,
        "a_v1": a_v1, "a_p1": a_p1, "a_a1": a_a1, "a_kf": a_kf, "h_av1": h_av1,
        "b_v1": b_v1, "b_p1": b_p1, "b_a1": b_a1, "b_kf": b_kf, "h_bv1": h_bv1,
    }


class Phase3C23IsolationTests(TempDatabaseCase):
    def test_01_migration_20_apply_preserve_legacy_and_rollback(self):
        # Legacy camera_transitions has seeded row
        with db_manager.get_db_connection() as conn:
            conn.execute(
                "INSERT OR REPLACE INTO camera_transitions (camera_a, camera_b, min_seconds, max_seconds, overlapping_views, notes) "
                "VALUES ('CAM-01', 'CAM-02', 5.0, 45.0, 0, 'legacy')"
            )
        db_manager.apply_migration_20()
        self.assertEqual(db_manager.get_schema_version(), 20)
        with db_manager.get_db_connection() as conn:
            legacy = conn.execute("SELECT * FROM camera_transitions WHERE camera_a='CAM-01' AND camera_b='CAM-02'").fetchone()
            self.assertIsNotNone(legacy)
            self.assertEqual(legacy["notes"], "legacy")
            tbl = conn.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name='case_camera_transitions'").fetchone()
            self.assertIsNotNone(tbl)

        # Rollback drops case_camera_transitions but keeps legacy camera_transitions intact
        db_manager.rollback_migration_20()
        self.assertEqual(db_manager.get_schema_version(), 19)
        with db_manager.get_db_connection() as conn:
            legacy = conn.execute("SELECT * FROM camera_transitions WHERE camera_a='CAM-01' AND camera_b='CAM-02'").fetchone()
            self.assertIsNotNone(legacy)
            tbl = conn.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name='case_camera_transitions'").fetchone()
            self.assertIsNone(tbl)

    def test_02_area_a_transitions_isolated_and_shared_cam_ids_do_not_leak(self):
        db_manager.apply_migration_20()
        ctx = _seed_three_cases(self._saved_env["tmp_root"])

        # Legacy global row must not automatically leak into Case A or Case B
        with db_manager.get_db_connection() as conn:
            conn.execute(
                "INSERT OR REPLACE INTO camera_transitions (camera_a, camera_b, min_seconds, max_seconds, overlapping_views, notes) "
                "VALUES ('CAM-01', 'CAM-02', 5.0, 45.0, 0, 'legacy')"
            )
        self.assertTrue(TA.get_transitions(investigation_id=ctx["A"]).empty)
        self.assertTrue(TA.get_transitions(investigation_id=None).empty)

        # Save distinct transit windows for shared CAM-01 <-> CAM-02 in Case A vs Case B
        TA.save_transition("CAM-01", "CAM-02", 10.0, 30.0, False, "Alpha corridor", investigation_id=ctx["A"])
        TA.save_transition("CAM-01", "CAM-02", 2.0, 8.0, True, "Beta doorway", investigation_id=ctx["B"])

        ta_a = TA.get_transitions(investigation_id=ctx["A"])
        ta_b = TA.get_transitions(investigation_id=ctx["B"])
        self.assertEqual(len(ta_a), 1)
        self.assertEqual(float(ta_a.iloc[0]["max_seconds"]), 30.0)
        self.assertEqual(len(ta_b), 1)
        self.assertEqual(float(ta_b.iloc[0]["max_seconds"]), 8.0)
        self.assertTrue(TA.get_transitions(investigation_id=ctx["C"]).empty)

        # Foreign camera or missing investigation fails closed
        with self.assertRaises(ValueError):
            TA.save_transition("CAM-01", "CAM-FOREIGN", 0.0, 10.0, False, investigation_id=ctx["A"])
        with self.assertRaises(ValueError):
            TA.save_transition("CAM-01", "CAM-02", 0.0, 10.0, False, investigation_id=None)

    def test_03_area_b_acoustic_isolation_and_review_guard(self):
        ctx = _seed_three_cases(self._saved_env["tmp_root"])

        # Positive control: Case A can review ACE-A1
        db_manager.update_acoustic_event_review("ACE-A1", "Approved", "Verified in A", investigation_id=ctx["A"])
        ev_a = db_manager.get_acoustic_events(source_id="SRC-A-A1", investigation_id=ctx["A"])
        self.assertEqual(ev_a[0]["review_status"], "Approved")

        # Case B cannot review ACE-A1 or audit SRC-A-A1
        with self.assertRaises(ValueError):
            db_manager.update_acoustic_event_review("ACE-A1", "Rejected / False Alarm", "Tamper", investigation_id=ctx["B"])
        with self.assertRaises(ValueError):
            acoustic_forensics.run_acoustic_forensic_audit(str(ctx["a_a1"]), "SRC-A-A1", investigation_id=ctx["B"])

        # UI page shows only active case sources
        fake_st = MagicMock()
        fake_st.session_state = {"active_investigation_id": ctx["B"]}
        fake_st.columns.side_effect = lambda s, **kw: [_FakeCol() for _ in range(s if isinstance(s, int) else len(s))]
        fake_st.selectbox.side_effect = lambda lbl, opts, **kw: opts[0]
        fake_st.button.return_value = False
        with patch.object(ui_acoustic, "st", fake_st), \
             patch.object(ui_acoustic, "active_investigation_id", return_value=ctx["B"]):
            ui_acoustic.render()
        first_sb_call = fake_st.selectbox.call_args_list[0][0][1]
        self.assertTrue(any("b_audio.wav" in x for x in first_sb_call))
        self.assertFalse(any("a_audio.wav" in x for x in first_sb_call))

    def test_04_area_c_audio_observations_inherit_source_case_and_reject_conflicts(self):
        ctx = _seed_three_cases(self._saved_env["tmp_root"])

        # Positive control: observations seeded without explicit investigation_id inherited source's case
        obs_a = db_manager.get_all_observations_df(modality="Audio", investigation_id=ctx["A"])
        obs_b = db_manager.get_all_observations_df(modality="Audio", investigation_id=ctx["B"])
        self.assertEqual(list(obs_a["Observation ID"]), ["OBS-A-A1"])
        self.assertEqual(list(obs_b["Observation ID"]), ["OBS-B-A1"])

        # Contradictory investigation_id or unregistered source fails closed
        with self.assertRaises(ValueError):
            db_manager.save_observations_batch(
                [{"Observation ID": "OBS-BAD", "Modality": "Audio", "Source ID": "SRC-A-A1"}],
                investigation_id=ctx["B"],
            )
        with self.assertRaises(ValueError):
            db_manager.save_observations_batch(
                [{"Observation ID": "OBS-UNREG", "Modality": "Audio", "Source ID": "NO-SUCH-SRC"}],
            )

        # Processing status guard rejects foreign case
        with self.assertRaises(ValueError):
            db_manager.set_processing_status("SRC-A-A1", "Processed", investigation_id=ctx["B"])

    def test_05_area_d_coverage_audit_isolation_and_no_hq_fallback(self):
        ctx = _seed_three_cases(self._saved_env["tmp_root"])

        with self.assertRaises(ValueError):
            coverage_analyzer.run_coverage_gap_audit()
        with self.assertRaises(ValueError):
            coverage_analyzer.run_coverage_gap_audit("INV-INVALID")

        res_a = coverage_analyzer.run_coverage_gap_audit(investigation_id=ctx["A"])
        self.assertEqual(set(res_a["included_sources"]), {"SRC-A-C1", "SRC-A-C2", "SRC-A-P1", "SRC-A-A1"})
        res_b = coverage_analyzer.run_coverage_gap_audit(investigation_id=ctx["B"])
        self.assertEqual(set(res_b["included_sources"]), {"SRC-B-C1", "SRC-B-C2", "SRC-B-P1", "SRC-B-A1"})

        # Case C has 0 sources
        res_c = coverage_analyzer.run_coverage_gap_audit(investigation_id=ctx["C"])
        self.assertEqual(res_c["total_sources"], 0)
        self.assertEqual(res_c["total_gaps"], 0)

    def test_06_area_e_enhancement_frame_ownership_and_provenance(self):
        ctx = _seed_three_cases(self._saved_env["tmp_root"])

        # Unregistered frame in EVIDENCE_FRAMES_DIR is hidden by case_frames()
        unreg = self._saved_env["tmp_root"] / "unregistered_stray.jpg"
        _make_image(unreg, 55)
        frames_a = case_scope.case_frames(ctx["A"])
        self.assertEqual([f["path"] for f in frames_a], [str(ctx["a_kf"])])
        self.assertNotIn(str(ctx["b_kf"]), [f["path"] for f in frames_a])
        self.assertNotIn(str(unreg), [f["path"] for f in frames_a])

        # Positive control: Case A enhances its own keyframe
        enh = enhancement_studio.apply_forensic_enhancement(
            source_path=str(ctx["a_kf"]),
            source_id="SRC-A-C1",
            method="LOW_LIGHT",
            investigation_id=ctx["A"],
        )
        recs_a = db_manager.get_enhanced_media(investigation_id=ctx["A"])
        self.assertEqual(len(recs_a), 1)
        self.assertEqual(recs_a[0]["enhancement_id"], enh["enhancement_id"])
        self.assertEqual(recs_a[0]["original_sha256"], enh["original_sha256"])
        self.assertEqual(db_manager.get_enhanced_media(investigation_id=ctx["B"]), [])

        # Foreign case or mismatched path fails closed
        with self.assertRaises(ValueError):
            enhancement_studio.apply_forensic_enhancement(
                source_path=str(ctx["a_kf"]),
                source_id="SRC-A-C1",
                method="LOW_LIGHT",
                investigation_id=ctx["B"],
            )
        with self.assertRaises(ValueError):
            enhancement_studio.apply_forensic_enhancement(
                source_path=str(ctx["b_kf"]),
                source_id="SRC-A-C1",
                method="LOW_LIGHT",
                investigation_id=ctx["A"],
            )

    def test_07_area_f_g_image_and_authenticity_scoping_plus_expected_sha(self):
        ctx = _seed_three_cases(self._saved_env["tmp_root"])

        # Image UI shows only Case A photos when Case A active
        fake_st = MagicMock()
        fake_st.__enter__ = lambda s: s
        fake_st.__exit__ = lambda s, *a: False
        fake_st.session_state = {"active_investigation_id": ctx["A"]}
        fake_st.columns.side_effect = lambda s, **kw: [fake_st for _ in range(s if isinstance(s, int) else len(s))]
        fake_st.multiselect.return_value = []
        fake_st.slider.return_value = 0.35
        fake_st.button.return_value = False
        with patch.object(ui_image, "st", fake_st), \
             patch.object(ui_image, "active_investigation_id", return_value=ctx["A"]):
            ui_image.render()
        photo_opts = fake_st.multiselect.call_args[0][1]
        self.assertEqual(photo_opts, ["PHOTO-A1 · a_photo.png"])

        # Authenticity API supports expected_sha256 (orchestrator compatibility) & validates ownership
        with self.assertRaises(ValueError):
            authenticity.run_authenticity_audit(str(ctx["a_v1"]), "SRC-A-C1", investigation_id=ctx["B"], expected_sha256=ctx["h_av1"])
        with self.assertRaises(ValueError):
            authenticity.run_authenticity_audit(str(ctx["b_v1"]), "SRC-A-C1", investigation_id=ctx["A"])

        with patch("services.forensics.examination.submit_file", return_value="FX-MOCK-1") as m_sub, \
             patch("services.forensics.examination.wait_for"), \
             patch("storage.forensic_store.get_examination", return_value={"sha256_at_intake": ctx["h_av1"], "assessment": "NO_ANOMALY", "assessment_reason": "ok", "hash_status": "MATCH", "summary": {}}), \
             patch("storage.forensic_store.get_findings", return_value=case_scope.pd.DataFrame()):
            rep = authenticity.run_authenticity_audit(str(ctx["a_v1"]), "SRC-A-C1", investigation_id=ctx["A"], expected_sha256=ctx["h_av1"])
        m_sub.assert_called_once()
        self.assertEqual(rep["hash_status"], "MATCH")
        self.assertEqual(rep["total_anomalies"], 0)

    def test_08_area_h_settings_reset_and_metadata_preserve_other_cases_and_history(self):
        ctx = _seed_three_cases(self._saved_env["tmp_root"])

        # Metadata update rejects foreign case
        with self.assertRaises(ValueError):
            db_manager.update_source_metadata("SRC-A-C1", location="Wrong", investigation_id=ctx["B"])

        # Unscoped global wipe/deactivation fail closed
        with self.assertRaises(ValueError):
            db_manager.clear_all_observations()
        with self.assertRaises(ValueError):
            event_reconstruction.deactivate_all_events()

        # Reset Case B only: Case A observations, sources, and preserved_review_history remain intact
        removed = db_manager.clear_case_observations(ctx["B"])
        self.assertEqual(removed, 3)  # OBS-B-C1, OBS-B-P1, OBS-B-A1
        self.assertEqual(len(db_manager.get_all_observations_df(investigation_id=ctx["A"])), 3)
        self.assertTrue(db_manager.get_all_observations_df(investigation_id=ctx["B"]).empty)
        # Original Case B sources remain preserved
        self.assertEqual(len(db_manager.get_sources_for_case(ctx["B"], exclude_test=False)), 4)
        # Case A's approved review was never deleted
        obs_a = db_manager.get_all_observations_df(investigation_id=ctx["A"])
        self.assertEqual(obs_a[obs_a["Observation ID"] == "OBS-A-C1"].iloc[0]["Review Status"], "Approved")


if __name__ == "__main__":
    unittest.main()
