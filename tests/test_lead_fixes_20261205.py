"""Lead fixes 2026-12-05: acoustic re-analysis must not erase investigator review verdicts."""
from __future__ import annotations

import unittest

from tests.helpers import TempDatabaseCase


class AcousticReviewPreservedOnReanalysis(TempDatabaseCase):
    def setUp(self):
        super().setUp()
        from storage import db_manager as D
        self.D = D
        self.case = D.create_investigation("Acoustic review case")["investigation_id"]
        D.save_source_record("SRC-AC1", "a.wav", "a.wav", "Audio", sha256_hash="ab" * 32, investigation_id=self.case)

    def _ev(self, start=1.0, end=1.5, label="impulse"):
        return {"event_id": "AC-SRC-AC-001", "investigation_id": self.case, "source_id": "SRC-AC1",
                "start_sec": start, "end_sec": end, "event_label": label, "confidence": None}

    def _row(self):
        return [e for e in self.D.get_acoustic_events(source_id="SRC-AC1")][0]

    def test_same_event_keeps_review(self):
        self.D.save_acoustic_events([self._ev()])
        self.D.update_acoustic_event_review("AC-SRC-AC-001", "Approved", "checked by ear", investigation_id=self.case)
        self.D.save_acoustic_events([self._ev()])  # re-analysis detects the same event
        r = self._row()
        self.assertEqual(r["review_status"], "Approved")
        self.assertEqual(r["reviewer_notes"], "checked by ear")

    def test_changed_event_returns_to_pending(self):
        self.D.save_acoustic_events([self._ev()])
        self.D.update_acoustic_event_review("AC-SRC-AC-001", "Approved", "x", investigation_id=self.case)
        self.D.save_acoustic_events([self._ev(start=4.0, end=4.6)])  # a different detection under the same id
        r = self._row()
        self.assertEqual(r["review_status"], "Pending")
        self.assertEqual(float(r["start_sec"]), 4.0)


if __name__ == "__main__":
    unittest.main()
