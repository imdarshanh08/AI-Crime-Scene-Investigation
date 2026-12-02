"""PROTECT -> INVESTIGATE import: custody event with the hash, incident link, no silent failure, honest operator label."""
from __future__ import annotations

import hashlib
import sys
from pathlib import Path
from unittest.mock import patch

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from tests.helpers import TempDatabaseCase  # noqa: E402  (must come before core.config)

import cv2  # noqa: E402
import numpy as np  # noqa: E402

from services.gatekeeper.gatekeeper import get_chain_of_custody  # noqa: E402
from services.protect import protect_engine as PE  # noqa: E402
from storage import db_manager  # noqa: E402


class ProtectImportCustodyTests(TempDatabaseCase):
    def setUp(self):
        super().setUp()
        self.case = db_manager.create_investigation("PROTECT Import Case")["investigation_id"]
        self.snap = Path(self._saved_env["tmp_root"]) / "ALT-C-1.png"
        cv2.imwrite(str(self.snap), np.full((24, 24, 3), 90, np.uint8))
        db_manager.create_protect_alert(alert_id="ALT-C-1", event_id="EVT-C-1", camera_id="CAM-SIM-01", rule_id="RULE-01",
                                        priority="HIGH", title="Zone intrusion", description="seeded",
                                        timestamp_str="2026-11-28 10:00:00", timestamp_sec=3.0,
                                        snapshot_path=str(self.snap), ai_confidence=0.0, incident_id="INC-CAM-SIM-42")

    def test_custody_event_with_hash_and_incident_link(self):
        res = PE.import_protect_alert_to_investigate("ALT-C-1", self.case)
        events = get_chain_of_custody(source_id=res["source_id"], case_id=self.case)
        imported = [e for e in events if e["action"] == "IMPORTED_FROM_PROTECT"]
        self.assertEqual(len(imported), 1)
        self.assertEqual(imported[0]["sha256_after"], hashlib.sha256(self.snap.read_bytes()).hexdigest())
        self.assertIn("INC-CAM-SIM-42", imported[0]["details"])
        self.assertIn("not authenticated", imported[0]["actor"])
        self.assertEqual((res["incident_id"], res["observation_saved"]), ("INC-CAM-SIM-42", True))
        obs = db_manager.get_all_observations_df(investigation_id=self.case)
        self.assertIn("INC-CAM-SIM-42", obs.iloc[0]["Observation"])
        with db_manager.get_db_connection() as conn:
            row = conn.execute("SELECT reviewer_name, reviewer_role FROM protect_review_history WHERE alert_id = ?",
                               ("ALT-C-1",)).fetchone()
        self.assertEqual((row["reviewer_name"], row["reviewer_role"]), (PE.OPERATOR_LABEL, "not authenticated"))

    def test_a_failed_observation_save_is_reported_not_hidden(self):
        with patch.object(PE, "save_observation", side_effect=RuntimeError("disk full")):
            res = PE.import_protect_alert_to_investigate("ALT-C-1", self.case)
        self.assertFalse(res["observation_saved"])
        self.assertIn("could not be saved", res["message"])
        logs = db_manager.get_audit_logs(limit=None)
        self.assertTrue(logs[logs["entity_id"] == res["source_id"]]["details"].str.contains("NOT saved").any())


if __name__ == "__main__":
    import unittest

    unittest.main()
