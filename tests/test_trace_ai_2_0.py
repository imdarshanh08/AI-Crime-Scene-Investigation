"""Comprehensive verification test suite for TRACE-AI 2.0.

Validates the implementation of all six investigative forensics modules:
1. Media Authenticity & Tampering Detection
2. Advanced Acoustic Forensics
3. Camera Blind-Spot & Evidence Gap Analyzer
4. Investigative Hypothesis Lab
5. Forensic Media Enhancement Studio
6. Document & Digital Artifact Forensics
And verifies single-video isolation in the Evidence Graph.
"""

import json
import os
import unittest
from pathlib import Path

import numpy as np

from tests.helpers import isolate_real_database, restore_real_database  # noqa: E402

from services.audio.acoustic_forensics import (
    detect_sound_events,
    extract_audio_waveform,
    render_spectrogram_image,
)
from services.evidence_graph.engine import load_case_data
from services.forensics.authenticity import (
    analyze_video_frames,
    compute_sha256,
    run_authenticity_audit,
)
from services.forensics.coverage_analyzer import (
    audit_cross_camera_transit_gaps,
    audit_source_continuity,
    run_coverage_gap_audit,
)
from services.forensics.document_forensics import (
    classify_document_type,
    extract_forensic_entities,
    process_document_artifact,
)
from services.forensics.enhancement_studio import (
    apply_forensic_enhancement,
    compute_file_sha256,
    enhance_low_light_image,
    sharpen_and_deblur_image,
)
from services.forensics.hypothesis_lab import (
    add_and_evaluate_hypothesis,
    compute_hypothesis_metrics,
    evaluate_evidence_for_hypothesis,
)
from storage import db_manager


def setUpModule():
    # These tests rely on existing case records; run them on a copy so the real case is never modified.
    isolate_real_database()


def tearDownModule():
    restore_real_database()


class TestTraceAI20(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        db_manager.init_database()
        cls.sources = db_manager.get_all_sources()
        cls.test_source_id = cls.sources[0]["source_id"] if cls.sources else "d1b5c159282f"

    def test_01_media_authenticity(self):
        """Verify Media Authenticity engine computes SHA-256 and detects stream continuity."""
        # Find any video file
        video_path = None
        for s in self.sources:
            if s.get("file_path") and Path(s["file_path"]).exists():
                video_path = s["file_path"]
                break

        if video_path:
            h = compute_sha256(video_path)
            self.assertEqual(len(h), 64)

            # Test frame analysis
            anomalies, stats = analyze_video_frames(video_path, self.test_source_id, max_frames_to_sample=50)
            self.assertIn("total_frames", stats)
            self.assertIsInstance(anomalies, list)

    def test_02_acoustic_forensics(self):
        """Verify Mel-spectrogram rendering and transient detection."""
        # Synthesize a 1-second 16kHz test tone with an impulse
        sr = 16000
        t = np.linspace(0, 1.0, sr, dtype=np.float32)
        # Background hum + sharp impulse at 0.5s
        wave = 0.05 * np.sin(2 * np.pi * 440 * t)
        wave[int(sr * 0.5) : int(sr * 0.5) + 80] += 0.85

        events = detect_sound_events(wave, sr, self.test_source_id)
        self.assertGreaterEqual(len(events), 1)
        self.assertEqual(events[0]["event_label"], "AMBIENT_NOISE_FLOOR")

        # Check impulse detection
        impulse_events = [e for e in events if e.get("is_impulse") == 1]
        self.assertTrue(len(impulse_events) > 0 or len(events) >= 2)

    def test_03_coverage_gaps(self):
        """Verify camera coverage gap auditing and inter-camera transit detection."""
        with self.assertRaises(ValueError):
            run_coverage_gap_audit()
        inv_id = self.sources[0].get("investigation_id") if self.sources else None
        if not inv_id:
            invs = db_manager.get_all_investigations()
            inv_id = invs[0]["investigation_id"] if invs else None
        self.assertIsNotNone(inv_id)
        res = run_coverage_gap_audit(investigation_id=inv_id)
        self.assertIn("total_gaps", res)
        self.assertIn("camera_stats", res)
        self.assertIsInstance(res["gaps"], list)

    def test_04_hypothesis_lab(self):
        """Verify hypothesis formulation, stance evaluation and consistency scoring."""
        hyp_id = "TEST-HYP-99"
        res = add_and_evaluate_hypothesis(
            hypothesis_id=hyp_id,
            title="Suspect entered premises carrying backpack",
            description="Person entered through camera monitored entrance with backpack",
            investigation_id=db_manager.get_investigations()[0]["investigation_id"],  # a case is now required
        )
        self.assertIn("hypothesis", res)
        self.assertIn("metrics", res)
        self.assertGreaterEqual(res["metrics"]["consistency_score"], 0.0)
        self.assertLessEqual(res["metrics"]["consistency_score"], 100.0)

        # Cleanup
        db_manager.delete_hypothesis(hyp_id)
        hyps_after = db_manager.get_hypotheses()
        self.assertFalse(any(h["hypothesis_id"] == hyp_id for h in hyps_after))

    def test_05_enhancement_studio(self):
        """Verify low-light CLAHE/Retinex and unsharp masking math."""
        # Create synthetic dark image
        img = np.full((120, 160, 3), 30, dtype=np.uint8)
        # Add high-contrast feature
        img[40:80, 50:110] = 70

        enhanced_ll = enhance_low_light_image(img, clip_limit=3.0, retinex_weight=0.3)
        self.assertEqual(enhanced_ll.shape, img.shape)
        # Low light enhancement should increase mean luminance
        self.assertGreater(np.mean(enhanced_ll), np.mean(img))

        sharpened = sharpen_and_deblur_image(img, strength=1.5)
        self.assertEqual(sharpened.shape, img.shape)

    def test_06_document_forensics(self):
        """Verify regex entity extraction and document typology classification."""
        sample_doc = "METRO ACCESS BADGE ID-8849. Date: 2026-11-19 Time: 15:45:00. Fee: $25.00 USD. Call: +1-800-555-0199."
        entities = extract_forensic_entities(sample_doc)
        self.assertIn("2026-11-19", entities["dates"])
        self.assertIn("15:45:00", entities["times"])
        self.assertIn("ID-8849", entities["identification_codes"])

        doc_type = classify_document_type(sample_doc, entities, {})
        self.assertIn(doc_type, ["IDENTIFICATION_BADGE_OR_PERMIT", "FINANCIAL_RECEIPT_OR_INVOICE"])

    def test_07_single_video_evidence_graph_isolation(self):
        """Verify ONE SELECTED VIDEO = ONE INDEPENDENT EVIDENCE GRAPH."""
        # 1. Load full case data
        full_case = load_case_data(source_id=None)
        # 2. Load isolated single video data
        isolated_case = load_case_data(source_id=self.test_source_id)

        # In isolated mode, sources must contain only that source
        self.assertEqual(len(isolated_case.sources), 1)
        self.assertEqual(isolated_case.sources[0]["source_id"], self.test_source_id)
        # Cross-camera multi-video links must be suppressed
        self.assertTrue(isolated_case.cross_camera_links.empty)


if __name__ == "__main__":
    unittest.main()

