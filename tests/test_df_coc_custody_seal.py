"""DF-COC: sealing the chain of custody makes later changes detectable (no schema change)."""
from __future__ import annotations

import base64
import json
import re
import sys
import unittest
import zlib
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from tests.helpers import TempDatabaseCase  # noqa: E402  (must come before core.config)

from services.forensics import custody_seal as CS  # noqa: E402
from services.gatekeeper.gatekeeper import record_custody_event  # noqa: E402
from storage import db_manager  # noqa: E402


def _pdf_text(path: str) -> str:
    raw = Path(path).read_bytes()
    parts = [raw.decode("latin-1")]
    for m in re.finditer(rb"stream\r?\n(.*?)endstream", raw, flags=re.S):
        data = m.group(1).strip()
        try:
            if data.endswith(b"~>"):                          # ReportLab: /ASCII85Decode, then /FlateDecode
                data = base64.a85decode(data[:-2])
            parts.append(zlib.decompress(data).decode("latin-1"))
        except (ValueError, zlib.error):
            pass
    return "\n".join(parts)


class CustodySealTests(TempDatabaseCase):
    def setUp(self):
        super().setUp()
        self.a = db_manager.create_investigation("Seal Case A")["investigation_id"]
        self.b = db_manager.create_investigation("Seal Case B")["investigation_id"]
        for n in range(3):
            record_custody_event(self.a, "SRC-S1", "EvidenceGatekeeper", f"STATE:STEP{n}", sha256_after="ab" * 32)
        record_custody_event(self.b, "SRC-S9", "EvidenceGatekeeper", "STATE:OTHER")

    def _sql(self, sql, *args):
        with db_manager.get_db_connection() as conn:
            conn.execute(sql, args)

    def test_unsealed_then_sealed_then_new_events_are_reported_as_not_yet_sealed(self):
        self.assertEqual(CS.verify_case(self.a)["status"], "NO_SEAL")
        seal = CS.seal_case(self.a)
        self.assertEqual(seal["event_count"], 3)
        self.assertEqual((CS.verify_case(self.a)["status"], CS.verify_case(self.a)["unsealed_events"]), ("INTACT", 0))
        record_custody_event(self.a, "SRC-S1", "EvidenceGatekeeper", "STATE:LATER")
        later = CS.verify_case(self.a)
        self.assertEqual((later["status"], later["unsealed_events"]), ("INTACT", 1))
        CS.seal_case(self.a)
        self.assertEqual([s["status"] for s in CS.verify_case(self.a)["seals"]], ["OK", "OK"])
        self.assertEqual(CS.verify_case(self.b)["status"], "NO_SEAL", "another case is sealed separately")

    def test_editing_or_deleting_a_sealed_event_is_detected(self):
        for n, change in enumerate(("UPDATE chain_of_custody_events SET details = 'edited' WHERE action = 'STATE:STEP1'",
                                    "DELETE FROM chain_of_custody_events WHERE action = 'STATE:STEP0'")):
            with self.subTest(change=change.split()[0]):
                case = db_manager.create_investigation(f"Seal Tamper {n}")["investigation_id"]   # one case each
                for k in range(3):
                    record_custody_event(case, "SRC-T", "EvidenceGatekeeper", f"STATE:STEP{k}")
                CS.seal_case(case)
                self.assertEqual(CS.verify_case(case)["status"], "INTACT", "control")
                self._sql(change + " AND case_id = ?", case)
                res = CS.verify_case(case)
                self.assertEqual(res["status"], "ALTERED")
                self.assertIn("ALTERED", [s["status"] for s in res["seals"]])

    def test_editing_the_seal_file_is_detected(self):
        CS.seal_case(self.a)
        CS.seal_case(self.a)
        path = CS._seal_file(self.a)
        lines = path.read_text(encoding="utf-8").splitlines()
        first = json.loads(lines[0])
        first["event_count"] = 2                                   # pretend fewer events were sealed
        path.write_text(json.dumps(first, sort_keys=True) + "\n" + lines[1] + "\n", encoding="utf-8")
        res = CS.verify_case(self.a)
        self.assertEqual(res["status"], "ALTERED")
        self.assertTrue(any("sequence" in s["detail"] or "changed" in s["detail"] for s in res["seals"]))

    def test_seal_needs_a_real_case_and_is_audited(self):
        with self.assertRaises(ValueError):
            CS.seal_case("INV-DOES-NOT-EXIST")
        CS.seal_case(self.a)
        logs = db_manager.get_audit_logs(limit=None)
        self.assertIn("Custody record sealed", logs[logs["entity_id"] == self.a]["action"].tolist())

    def test_custody_tab_and_pdf_report_show_the_seal(self):
        from streamlit.testing.v1 import AppTest

        at = AppTest.from_file(str(ROOT / "app.py"), default_timeout=180)
        at.session_state["active_investigation_id"] = self.a
        at.run()
        at.switch_page("ui/pages/forensic_integrity.py").run()
        self.assertEqual([e.value.split("\n")[0] for e in at.exception], [])
        at.button(key=f"btn_seal_custody_{self.a}").click().run()
        self.assertEqual([e.value.split("\n")[0] for e in at.exception], [])
        self.assertTrue(any("Sealed custody record unchanged" in i.value for i in at.info))
        self.assertTrue(any("STATE:STEP2" in f.value.to_csv(index=False) for f in at.dataframe), "events listed")
        self.assertFalse(any("STATE:OTHER" in f.value.to_csv(index=False) for f in at.dataframe), "other case hidden")

        from services.reports.report_generator import generate_pdf_report

        pdf = generate_pdf_report(case_title="Seal Case A", case_id=self.a, sources=[])
        text = _pdf_text(pdf)
        self.assertIn("Custody record seal: INTACT", text)
        self.assertIn(CS.verify_case(self.a)["latest"]["chain_hash"], text)


if __name__ == "__main__":
    unittest.main()
