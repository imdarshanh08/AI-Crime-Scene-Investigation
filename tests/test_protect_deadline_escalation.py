"""PROTECT response deadlines: several alerts going overdue must never crash or lose records (2026-12-11).

The timeout review ID was built from the first 8 characters of the alert ID, which all alerts share, so the second
overdue alert violated the primary key, rolled the whole cycle back and crashed the page on every reload.
All records here are synthetic and live in a temporary database.
"""
from __future__ import annotations

import sys
import threading
from datetime import datetime, timedelta
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from tests.helpers import TempDatabaseCase  # noqa: E402  (must come before core.config)

from streamlit.testing.v1 import AppTest  # noqa: E402

from storage import db_manager  # noqa: E402

TIMEOUT = "ESCALATED_TO_SUPERVISOR_TIMEOUT"
# Real ID shapes from protect_engine: every pair below shares its first 8 characters.
IDS = ["ALT-SIM-CAM-SIM-01-21111597", "ALT-SIM-CAM-SIM-01-21113298", "ALT-CAM-SI-10000001",
       "ALT-CAM-SI-10000002", "ALT-SIM-CAM-SIM-CASE-12300619"]
A, B, C = IDS[0], IDS[1], IDS[2]


def _alert(aid, overdue=True, camera="CAM-SIM-01", priority="HIGH"):
    db_manager.create_protect_alert(
        alert_id=aid, event_id=f"EVT-{aid}", camera_id=camera, rule_id="RULE-DL", priority=priority,
        title="[SIMULATION] Deadline test", description="synthetic", timestamp_str="2026-12-11 10:00:00",
        timestamp_sec=1.0, escalation_deadline_sec=600)
    if overdue:
        _expire(aid)


def _expire(aid):
    past = (datetime.now() - timedelta(seconds=30)).strftime("%Y-%m-%d %H:%M:%S")
    with db_manager.get_db_connection() as conn:
        conn.execute("UPDATE protect_escalations SET deadline_timestamp = ? WHERE escalation_id = ?",
                     (past, f"ESC-{aid}"))


def _timeouts(aid=None):
    return [h for h in db_manager.get_protect_review_history(aid) if h["action"] == TIMEOUT]


def _escalation(aid):
    with db_manager.get_db_connection() as conn:
        return dict(conn.execute("SELECT * FROM protect_escalations WHERE escalation_id = ?",
                                 (f"ESC-{aid}",)).fetchone())


def _escalation_notices(aid):
    return [n for n in db_manager.get_protect_notifications(aid) if n["notification_id"] == f"NOTIF-ESC-{aid}"]


class DeadlineProcessingTests(TempDatabaseCase):
    def _assert_escalated_once(self, aid):
        alert = db_manager.get_protect_alert_by_id(aid)
        self.assertEqual((alert["status"], alert["escalation_level"], alert["escalated_by"]),
                         ("ESCALATED", "LEVEL_2_SUPERVISOR", "SYSTEM_TIMEOUT_ENGINE"), aid)
        self.assertEqual(_escalation(aid)["status"], "ESCALATED", aid)
        self.assertEqual(len(_timeouts(aid)), 1, aid)
        notices = _escalation_notices(aid)
        self.assertEqual(len(notices), 1, aid)
        self.assertNotEqual(notices[0]["delivery_status"], "DELIVERED")

    def test_1_one_overdue_alert(self):
        _alert(A)
        _alert(B, overdue=False)
        self.assertEqual(db_manager.check_and_process_escalation_deadlines(), 1)
        self._assert_escalated_once(A)
        self.assertEqual(_escalation(B)["status"], "PENDING", "a future deadline is left alone")
        self.assertEqual(_timeouts(B), [])

    def test_2_second_overdue_alert_in_a_later_cycle(self):
        _alert(A)
        self.assertEqual(db_manager.check_and_process_escalation_deadlines(), 1)
        first = _timeouts(A)
        _alert(B)
        self.assertEqual(db_manager.check_and_process_escalation_deadlines(), 1)
        self._assert_escalated_once(A)
        self._assert_escalated_once(B)
        self.assertEqual(_timeouts(A), first, "the first alert's history row is untouched")

    def test_3_many_overdue_alerts_in_one_cycle(self):
        for aid in IDS:
            _alert(aid)
        self.assertEqual(db_manager.check_and_process_escalation_deadlines(), len(IDS))
        for aid in IDS:
            self._assert_escalated_once(aid)
        self.assertEqual(len({h["review_id"] for h in _timeouts()}), len(IDS))

    def test_3b_history_written_by_the_old_code_is_kept(self):
        _alert(A, overdue=False)
        with db_manager.get_db_connection() as conn:
            conn.execute("INSERT INTO protect_review_history (review_id, alert_id, reviewer_name, reviewer_role, "
                         "action, reason, timestamp) VALUES ('REV-TIMEOUT-ALT-SIM-', ?, 'SYSTEM_TIMEOUT_ENGINE', "
                         "'Automated Escalation Daemon', ?, 'old row', '2026-12-07 12:00:00')", (A, TIMEOUT))
            conn.execute("UPDATE protect_escalations SET status = 'ESCALATED' WHERE escalation_id = ?", (f"ESC-{A}",))
        _alert(B)
        self.assertEqual(db_manager.check_and_process_escalation_deadlines(), 1)
        self.assertEqual([h["review_id"] for h in _timeouts(A)], ["REV-TIMEOUT-ALT-SIM-"])
        self.assertEqual(len(_timeouts(B)), 1)

    def test_4_repeated_cycles_add_nothing(self):
        for aid in (A, B, C):
            _alert(aid)
        self.assertEqual(db_manager.check_and_process_escalation_deadlines(), 3)
        history = db_manager.get_protect_review_history()
        notices = db_manager.get_protect_notifications()
        for _ in range(5):
            self.assertEqual(db_manager.check_and_process_escalation_deadlines(), 0)
        self.assertEqual(db_manager.get_protect_review_history(), history)
        self.assertEqual(db_manager.get_protect_notifications(), notices)

    def test_5_alerts_a_person_already_handled_are_not_overwritten(self):
        handled = {
            IDS[0]: lambda a: db_manager.record_protect_acknowledgement(a, operator_id="R"),
            IDS[1]: lambda a: db_manager.update_protect_alert_status(a, "RESOLVED", operator_id="R"),
            IDS[2]: lambda a: db_manager.update_protect_alert_status(a, "FALSE_POSITIVE", operator_id="R"),
            IDS[3]: lambda a: db_manager.update_protect_alert_status(a, "ESCALATED", operator_id="R"),
            IDS[4]: lambda a: db_manager.approve_emergency_escalation(a, operator_id="R", reason="seen",
                                                                      is_simulation=True),
        }
        for aid, act in handled.items():
            _alert(aid, overdue=False)
            act(aid)
        for aid in handled:
            _expire(aid)          # acknowledging already cancelled its timer; expiring it again changes nothing
        before = {a: db_manager.get_protect_alert_by_id(a) for a in handled}
        self.assertEqual(db_manager.check_and_process_escalation_deadlines(), 0)
        for aid in handled:
            self.assertEqual(db_manager.get_protect_alert_by_id(aid), before[aid], aid)
            self.assertEqual(_timeouts(aid), [], aid)
            self.assertEqual(_escalation_notices(aid), [], aid)
            self.assertNotEqual(_escalation(aid)["status"], "PENDING", aid)

    def test_5b_read_or_under_review_is_still_unacknowledged(self):
        _alert(A)
        _alert(B)
        db_manager.update_protect_alert_read_status(A)
        db_manager.update_protect_alert_status(B, "UNDER_REVIEW", operator_id="R")
        self.assertEqual(db_manager.check_and_process_escalation_deadlines(), 2)

    def test_6_concurrent_processing_escalates_each_alert_once(self):
        for aid in IDS:
            _alert(aid)
        counts, errors = [], []
        gate = threading.Barrier(6)

        def run():
            try:
                gate.wait()
                counts.append(db_manager.check_and_process_escalation_deadlines())
            except Exception as exc:  # collected and asserted below
                errors.append(exc)

        threads = [threading.Thread(target=run) for _ in range(6)]
        for t in threads:
            t.start()
        for t in threads:
            t.join(timeout=60)
        self.assertEqual(errors, [])
        self.assertEqual(sum(counts), len(IDS))
        for aid in IDS:
            self._assert_escalated_once(aid)

    def test_6b_alert_handled_between_the_scan_and_the_write(self):
        """A reviewer resolves B after the cycle listed it as overdue, before the cycle reaches it."""
        _alert(A)
        _alert(B)
        real = db_manager.get_db_connection
        calls = {"n": 0}

        def interleaved():
            calls["n"] += 1
            if calls["n"] == 2:       # after the scan, before the first alert is processed
                with real() as conn:
                    conn.execute("UPDATE protect_alerts SET status = 'RESOLVED' WHERE alert_id = ?", (B,))
            return real()

        with mock.patch.object(db_manager, "get_db_connection", interleaved):
            self.assertEqual(db_manager.check_and_process_escalation_deadlines(), 1)
        self.assertEqual(db_manager.get_protect_alert_by_id(B)["status"], "RESOLVED")
        self.assertEqual(_timeouts(B), [])

    def test_6c_duplicate_human_actions_are_recorded_once(self):
        for aid in (A, B):
            _alert(aid, overdue=False)
        # Two different alerts acknowledged or escalated back to back used to collide on the review ID.
        for aid in (A, B):
            db_manager.record_protect_acknowledgement(aid, operator_id="R", notes="seen")
            db_manager.record_protect_acknowledgement(aid, operator_id="R", notes="seen")
        for aid in (A, B):
            first = db_manager.approve_emergency_escalation(aid, operator_id="R", reason="armed", is_simulation=True)
            again = db_manager.approve_emergency_escalation(aid, operator_id="Q", reason="other", is_simulation=True)
            self.assertEqual(again["emergency_approved_by"], "R", "the first decision stands")
            self.assertEqual(again["dispatch_reference"], first["dispatch_reference"])
            actions = sorted(h["action"] for h in db_manager.get_protect_review_history(aid))
            self.assertEqual(actions, ["ACKNOWLEDGED", "EMERGENCY_DISPATCH_APPROVED"], aid)
        db_manager.record_protect_acknowledgement(A, operator_id="R", notes="looked again")
        self.assertEqual(len([h for h in db_manager.get_protect_review_history(A) if h["action"] == "ACKNOWLEDGED"]),
                         2, "a new note is a new entry")

    def test_6d_missing_alerts_are_ignored_without_writing(self):
        self.assertIsNone(db_manager.update_protect_alert_status("ALT-NOT-THERE", "RESOLVED"))
        self.assertEqual(db_manager.record_protect_acknowledgement("ALT-NOT-THERE"), {})
        self.assertEqual(db_manager.approve_emergency_escalation("ALT-NOT-THERE", reason="x"), {})
        self.assertEqual(db_manager.get_protect_review_history("ALT-NOT-THERE"), [])

    def test_7_a_failing_alert_rolls_back_completely_and_is_reported(self):
        for aid in (A, B, C):
            _alert(aid)
        before = db_manager.get_protect_alert_by_id(B)
        with db_manager.get_db_connection() as conn:       # fail on the last write of B's transaction
            conn.execute("CREATE TRIGGER fail_b BEFORE INSERT ON protect_review_history "
                         f"WHEN NEW.alert_id = '{B}' BEGIN SELECT RAISE(ABORT, 'injected failure'); END")
        with self.assertRaises(db_manager.EscalationProcessingError) as caught:
            db_manager.check_and_process_escalation_deadlines()
        self.assertEqual(caught.exception.escalated, 2)
        self.assertIn(B, str(caught.exception))
        self.assertIn("injected failure", str(caught.exception))
        self._assert_escalated_once(A)
        self._assert_escalated_once(C)
        self.assertEqual(db_manager.get_protect_alert_by_id(B), before)
        self.assertEqual(_escalation(B)["status"], "PENDING")
        self.assertEqual(_escalation_notices(B), [])
        with db_manager.get_db_connection() as conn:
            conn.execute("DROP TRIGGER fail_b")
        self.assertEqual(db_manager.check_and_process_escalation_deadlines(), 1)
        self._assert_escalated_once(B)


def _page():
    at = AppTest.from_file(str(ROOT / "app.py"), default_timeout=180)
    at.run()
    at.switch_page("ui/pages/protect_workspace.py").run()
    return at


class ProtectPageTests(TempDatabaseCase):
    def _no_exceptions(self, at):
        self.assertEqual([e.value.splitlines()[0] for e in at.exception], [])

    def _metric(self, at, label):
        return next(int(m.value) for m in at.metric if m.label == label)

    def test_8_page_stays_usable_after_several_deadlines(self):
        db_manager.save_protect_camera("CAM-SIM-01", "Sim", "Sim", "")
        for aid in IDS:
            _alert(aid)
        at = _page()
        self._no_exceptions(at)
        self.assertTrue(any(f"{len(IDS)} unacknowledged alert(s)" in w.value for w in at.warning))
        self.assertEqual(self._metric(at, "Under review / escalated"), len(IDS))

        at.run()
        self._no_exceptions(at)
        self.assertEqual(len(_timeouts()), len(IDS))

        for aid in (A, B):          # the actions still work, one after another
            at.button(key=f"ack_{aid}_all").click().run()
            self._no_exceptions(at)
        self.assertEqual(self._metric(at, "Acknowledged"), 2)

        _alert("ALT-SIM-CAM-SIM-01-99999999")      # another goes overdue while the page is open
        at.run()
        self._no_exceptions(at)
        self.assertEqual(len(_timeouts()), len(IDS) + 1)

    def test_8b_processing_failure_is_shown_and_alerts_stay_listed(self):
        db_manager.save_protect_camera("CAM-SIM-01", "Sim", "Sim", "")
        _alert(A)
        _alert(B)
        with db_manager.get_db_connection() as conn:
            conn.execute("CREATE TRIGGER fail_b BEFORE INSERT ON protect_review_history "
                         f"WHEN NEW.alert_id = '{B}' BEGIN SELECT RAISE(ABORT, 'injected failure'); END")
        at = _page()
        self._no_exceptions(at)
        shown = " ".join(e.value for e in at.error)
        self.assertIn("injected failure", shown)
        self.assertIn(B, shown)
        self.assertTrue(any(btn.key == f"ack_{B}_all" for btn in at.button), "the failed alert can still be acted on")


if __name__ == "__main__":
    import unittest

    unittest.main()
