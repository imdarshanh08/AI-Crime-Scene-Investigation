"""PROTECT command centre (Stage C): four areas with MONITOR first, a guided LIVE add-camera flow that never
shows the password, conservative connection-status classification, RECORDED listing only the active case's
CCTV, alert actions, and the opened-alert card from the Evidence Graph.

No external network is used: the only real connection attempts go to a closed port on 127.0.0.1.
"""
from __future__ import annotations

import sys
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from tests.helpers import TempDatabaseCase  # noqa: E402  (must come before core.config)

import cv2  # noqa: E402
import numpy as np  # noqa: E402
from streamlit.testing.v1 import AppTest  # noqa: E402

from services.protect import protect_engine as PE  # noqa: E402
from storage import db_manager  # noqa: E402

PAGE = "ui/pages/protect_workspace.py"
AREAS = ["MONITOR", "CONFIGURE", "ALERTS & RESPONSE", "INTELLIGENCE"]
LIVE = "📡 LIVE — RTSP / IP camera monitoring"
SECRET = "S3cr#t@Pw"


def _page(session=None):
    at = AppTest.from_file(str(ROOT / "app.py"), default_timeout=180)
    for k, v in (session or {}).items():
        at.session_state[k] = v
    at.run()
    at.switch_page(PAGE).run()
    return at


def _shown_text(at, skip_keys=()):
    """Everything the page displays as text (widget values included, except the listed widget keys)."""
    parts = []
    for group in (at.markdown, at.caption, at.success, at.warning, at.error, at.info, at.code, at.json, at.metric):
        parts += [str(getattr(e, "value", "")) for e in group]
    for w in list(at.text_input) + list(at.text_area):
        if getattr(w, "key", None) not in skip_keys:
            parts.append(str(w.value or ""))
    for s in at.selectbox:
        parts += [str(o) for o in s.options]
    return "\n".join(parts)


def _no_exceptions(tc, at):
    tc.assertEqual([e.value.splitlines()[0] for e in at.exception], [])


class AreasTests(TempDatabaseCase):
    def test_four_areas_present_and_monitor_first(self):
        at = _page()
        _no_exceptions(self, at)
        labels = [t.label for t in at.tabs]
        self.assertEqual([lb for lb in labels if lb in AREAS], AREAS, "exactly the four areas, MONITOR first")
        src = (ROOT / PAGE).read_text(encoding="utf-8")
        self.assertIn('default="MONITOR"', src)
        mode = next(r for r in at.radio if r.label == "Select Surveillance Ingestion Mode")
        self.assertTrue(str(mode.value).startswith("🎞️ RECORDED"), "RECORDED is the default mode")
        self.assertEqual(len(mode.options), 2)
        # Every existing capability is still reachable somewhere on the page.
        self.assertTrue(any(s.label == "Rule Trigger Type" for s in at.selectbox))
        self.assertTrue(any(b.label == "Scan & Correlate Alerts" for b in at.button))
        self.assertTrue(any(s.label == "Graph Scope Isolation" for s in at.selectbox))
        self.assertIn("Camera wall", [h.value for h in at.subheader])

    def test_intelligence_audio_follows_the_mode(self):
        at = _page()
        self.assertTrue(any("Live audio not implemented" in i.value for i in at.info))
        mode = next(r for r in at.radio if r.label == "Select Surveillance Ingestion Mode")
        mode.set_value(LIVE).run()
        _no_exceptions(self, at)
        self.assertTrue(any("Switch to RECORDED to review acoustic impulses" in c.value for c in at.caption))


class LiveFlowTests(TempDatabaseCase):
    def _fill(self, at):
        at.text_input(key="protect_add_cam_id").set_value("CAM-GATE-9")
        at.text_input(key="protect_add_cam_name").set_value("Gate")
        at.text_input(key="protect_add_cam_host").set_value("127.0.0.1")
        at.number_input(key="protect_add_cam_port").set_value(9)
        at.text_input(key="protect_add_cam_path").set_value("/live")
        at.text_input(key="protect_add_cam_user").set_value("admin")
        at.text_input(key="protect_add_cam_pw").set_value(SECRET)
        return at.run()

    def test_add_camera_flow_never_shows_the_password(self):
        at = _page()
        next(r for r in at.radio if r.label == "Select Surveillance Ingestion Mode").set_value(LIVE).run()
        at = self._fill(at)
        _no_exceptions(self, at)
        pw = at.text_input(key="protect_add_cam_pw")
        self.assertEqual(pw.proto.type, pw.proto.PASSWORD, "the password field hides what is typed")
        encoded = "S3cr%23t%40Pw"
        shown = _shown_text(at, skip_keys={"protect_add_cam_pw"})
        self.assertNotIn(SECRET, shown)
        self.assertNotIn(encoded, shown)
        self.assertIn("rtsp://admin:******@127.0.0.1:9/live", shown)

        at.button(key="btn_add_cam_test").click().run()
        _no_exceptions(self, at)
        shown = _shown_text(at, skip_keys={"protect_add_cam_pw"})
        self.assertIn(PE.CONN_DISCONNECTED, shown, "a closed local port is classified as Disconnected")
        self.assertNotIn(SECRET, shown)
        self.assertNotIn(encoded, shown)

        at.button(key="btn_add_cam_save").click().run()
        _no_exceptions(self, at)
        cam = next(c for c in db_manager.get_protect_cameras() if c["camera_id"] == "CAM-GATE-9")
        self.assertIn(encoded, cam["rtsp_url"], "stored for the connection (percent-encoded)")
        self.assertEqual(cam["health_status"], f"OFFLINE ({PE.CONN_DISCONNECTED})")
        self.assertEqual(at.text_input(key="protect_add_cam_pw").value, "", "the password field is cleared")
        shown = _shown_text(at)
        self.assertNotIn(SECRET, shown)
        self.assertNotIn(encoded, shown)
        self.assertTrue(any(o.startswith("CAM-GATE-9") for o in at.selectbox(key="sel_rtsp_cam").options))

    def test_duplicate_or_simulation_ids_are_refused(self):
        db_manager.save_protect_camera("CAM-DUP-1", "Gate", "Gate", "rtsp://10.0.0.1/live")
        at = _page()
        next(r for r in at.radio if r.label == "Select Surveillance Ingestion Mode").set_value(LIVE).run()
        at.text_input(key="protect_add_cam_id").set_value("CAM-DUP-1")
        at.text_input(key="protect_add_cam_host").set_value("10.0.0.2").run()
        at.button(key="btn_add_cam_save").click().run()
        self.assertTrue(any("already exists" in e.value for e in at.error))
        at.text_input(key="protect_add_cam_id").set_value("CAM-SIM-77").run()
        at.button(key="btn_add_cam_save").click().run()
        self.assertTrue(any("reserved for simulation" in e.value for e in at.error))
        self.assertFalse(any(c["camera_id"] == "CAM-SIM-77" for c in db_manager.get_protect_cameras()))


class ClassificationTests(TempDatabaseCase):
    URL = "rtsp://u:p@cam.example/live"

    def test_conservative_statuses(self):
        cls = PE.classify_connection
        self.assertEqual(cls("C:/videos/a.mp4", False)[0], PE.CONN_UNSUPPORTED)
        self.assertEqual(cls("ftp://h/x", False)[0], PE.CONN_UNSUPPORTED)
        self.assertEqual(cls(self.URL, True)[0], PE.CONN_CONNECTED)
        self.assertIn("not been validated", cls(self.URL, True)[1])
        self.assertEqual(cls(self.URL, False, "", False)[0], PE.CONN_DISCONNECTED)
        self.assertEqual(cls(self.URL, False, "method DESCRIBE failed: 401 Unauthorized", True)[0], PE.CONN_AUTH_FAILED)
        self.assertEqual(cls(self.URL, False, "Connected but failed to receive video frames.", True, "no_frame")[0],
                         PE.CONN_STREAM_UNAVAILABLE)
        # OpenCV cannot tell a wrong password, wrong path or unsupported codec apart: never guessed.
        self.assertEqual(cls(self.URL, False, "Failed to connect to stream.", True, "open_failed")[0], PE.CONN_UNKNOWN)
        self.assertEqual(cls("udp://239.0.0.1:5000", False, "Failed", None, "open_failed")[0], PE.CONN_UNKNOWN)
        self.assertEqual(PE.health_from_connection(PE.CONN_CONNECTED), "ONLINE")
        self.assertEqual(PE.health_from_connection(PE.CONN_UNKNOWN), "OFFLINE (Unavailable (cause unknown))")

    def test_probe_is_bounded_and_masked(self):
        res = PE.probe_camera_connection("rtsp://user:Hidden9@127.0.0.1:9/none", timeout_sec=1.0)
        self.assertEqual(res["status"], PE.CONN_DISCONNECTED)
        self.assertNotIn("Hidden9", str(res))
        with mock.patch.object(PE, "tcp_reachable", return_value=True), \
                mock.patch.object(PE, "test_camera_connection",
                                  return_value=(False, "Connected but failed to receive video frames.",
                                                {"stage": "no_frame"})):
            self.assertEqual(PE.probe_camera_connection(self.URL)["status"], PE.CONN_STREAM_UNAVAILABLE)
        frame = np.full((40, 60, 3), 90, np.uint8)
        with mock.patch.object(PE, "tcp_reachable", return_value=True), \
                mock.patch.object(PE, "test_camera_connection",
                                  return_value=(True, "ok", {"stage": "ok", "resolution": "60x40", "fps": 25.0,
                                                             "preview_rgb": frame})):
            res = PE.probe_camera_connection(self.URL, keep_frame=True)
        self.assertEqual(res["status"], PE.CONN_CONNECTED)
        self.assertNotIn(":p@", res["masked_url"])

    def test_wall_status_prefers_session_evidence_and_never_upgrades_stored_text(self):
        from ui.views.protect import common as C

        cam = {"camera_id": "CAM-W1", "rtsp_url": "rtsp://h/x", "health_status": "DEMO (Unverified)"}
        self.assertEqual(C.wall_status(cam, {}, {})[0], C.NOT_TESTED)
        self.assertEqual(C.wall_status(dict(cam, health_status="OFFLINE (Unreachable)"), {}, {})[0], PE.CONN_DISCONNECTED)
        self.assertEqual(C.wall_status(cam, {"CAM-W1": {"connected": False}}, {})[0], PE.CONN_DISCONNECTED)
        self.assertEqual(C.wall_status(cam, {}, {"CAM-W1": {"status": PE.CONN_AUTH_FAILED}})[0], PE.CONN_AUTH_FAILED)
        self.assertEqual(C.wall_status(cam, {}, {}, {"active": True, "cam": "CAM-W1", "done": 0})[0], PE.CONN_CONNECTING)
        self.assertEqual(C.wall_status({"camera_id": "CAM-SIM-01", "rtsp_url": "sim://x"}, {}, {})[0], "Simulation channel")


class RecordedTests(TempDatabaseCase):
    def _source(self, sid, case, modality="CCTV"):
        p = self._saved_env["tmp_root"] / f"{sid}.mp4"
        p.write_bytes(b"\x00" * 64)
        db_manager.save_source_record(sid, f"{sid}.mp4", str(p), modality, camera_id="CAM-01", investigation_id=case)

    def test_recorded_lists_only_the_active_cases_cctv(self):
        for case in ("INV-CC-A", "INV-CC-B"):
            db_manager.create_investigation(f"Case {case}", investigation_id=case)
        self._source("SRC-CC-A1", "INV-CC-A")
        self._source("SRC-CC-A2", "INV-CC-A", modality="AUDIO")
        self._source("SRC-CC-B1", "INV-CC-B")
        from ui.views.protect import monitor

        with mock.patch.object(monitor, "_gate_case_source", return_value=True), \
                mock.patch.object(monitor, "_replay_player", lambda *a, **k: None):
            at = _page({"active_investigation_id": "INV-CC-A"})
        _no_exceptions(self, at)
        opts = list(at.selectbox(key="select_sim_feed").options)
        self.assertTrue(any("SRC-CC-A1" in o and o.startswith("CASE EVIDENCE") for o in opts))
        self.assertFalse(any("SRC-CC-B1" in o for o in opts), "another case's CCTV is never listed")
        self.assertFalse(any("SRC-CC-A2" in o for o in opts), "only CCTV")

    def test_no_case_means_no_case_evidence(self):
        db_manager.create_investigation("Case B", investigation_id="INV-CC-B")
        self._source("SRC-CC-B1", "INV-CC-B")
        at = _page()
        _no_exceptions(self, at)
        self.assertEqual(len([s for s in at.selectbox if s.key == "select_sim_feed"]), 0)
        self.assertTrue(any("No recorded footage available" in i.value for i in at.info))


class AlertTests(TempDatabaseCase):
    AID = "ALT-CC-0001"

    def _alert(self, cam="CAM-CC-1", aid=None):
        snap = self._saved_env["tmp_root"] / "snap.jpg"
        cv2.imwrite(str(snap), np.full((48, 64, 3), 120, np.uint8))
        db_manager.save_protect_camera(cam, "Gate", "Gate", "rtsp://admin:AlertPw1@10.0.0.9/live")
        db_manager.create_protect_alert(
            alert_id=aid or self.AID, event_id=f"EVT-{aid or self.AID}", camera_id=cam, rule_id="RULE-CC",
            priority="HIGH", title="Restricted Zone Intrusion (PERSON)", description="Person inside the zone.",
            timestamp_str="2026-11-30 10:00:00", timestamp_sec=4.0, snapshot_path=str(snap), category="ZONE_INTRUSION",
            ai_confidence=0.0, incident_risk_score=70.0, risk_factors_json='{"NO_MODEL_CONFIDENCE": true}')

    def _get(self):
        return db_manager.get_protect_alert_by_id(self.AID)

    def test_alert_actions_still_work(self):
        db_manager.create_investigation("Case A", investigation_id="INV-CC-A")
        self._alert()
        at = _page({"active_investigation_id": "INV-CC-A", "protect_reviewer_name": "R. Tester"})
        _no_exceptions(self, at)
        captions = " ".join(c.value for c in at.caption)
        self.assertIn("PROTECT pass wall clock, unverified", captions)
        self.assertIn("2026-11-30 10:00:00", captions)
        self.assertTrue(any("none (rule-based alert; no model confidence)" in m.value for m in at.markdown))
        self.assertNotIn("AlertPw1", _shown_text(at))

        at.button(key=f"ack_{self.AID}_all").click().run()
        _no_exceptions(self, at)
        a = self._get()
        self.assertEqual(a["status"], "ACKNOWLEDGED")
        self.assertIn("self-declared", a["acknowledged_by"])

        at.text_area(key=f"note_{self.AID}_all").set_value("Checked the snapshot.")
        at.button(key=f"btn_note_{self.AID}_all").click().run()
        self.assertEqual(self._get()["reviewer_notes"], "Checked the snapshot.")

        at.button(key=f"esc_{self.AID}_all").click().run()
        self.assertEqual(self._get()["status"], "ESCALATED")
        hist = db_manager.get_protect_review_history(self.AID)
        self.assertTrue(any(h["action_taken"] == "ESCALATED" and "R. Tester" in h["performed_by"] for h in hist))

        at.button(key=f"imp_{self.AID}_all").click().run()
        _no_exceptions(self, at)
        self.assertFalse([e.value for e in at.error])
        self.assertEqual(self._get()["investigation_id"], "INV-CC-A")
        # Since the C2 storage fix (2026-11-30) a live alert's notification is stored as LOGGED_LOCAL, never
        # DELIVERED; older rows stored as DELIVERED are still displayed as "nothing was sent".
        cells = [str(v) for df in at.dataframe for v in df.value.to_numpy().ravel()]
        self.assertNotIn("DELIVERED", cells)
        self.assertTrue(any("LOGGED_LOCAL" in v for v in cells))

    def test_opened_alert_card_still_works(self):
        self._alert()
        at = _page({"protect_open_alert": self.AID})
        _no_exceptions(self, at)
        self.assertTrue(any("not a confirmed incident" in c.value and "10:00:00" in c.value for c in at.caption))
        at.button(key="protect_close_opened_alert").click().run()
        _no_exceptions(self, at)
        self.assertNotIn("protect_open_alert", at.session_state)


class SettingsTests(TempDatabaseCase):
    def test_groups_and_preferences_round_trip_in_the_protect_output_folder(self):
        from core import config
        from ui.views.protect import common as C

        self.assertEqual(C.settings_path().parent, Path(config.PROTECT_DIR))
        self.assertEqual(C.load_settings()["alert_preferences"], C.DEFAULT_PREFS)
        s = C.load_settings()
        s["camera_groups"] = {"Perimeter": ["CAM-1", "CAM-2"]}
        s["alert_preferences"]["banner_min_priority"] = "CRITICAL"
        C.save_settings(s)
        back = C.load_settings()
        self.assertEqual(back["camera_groups"], {"Perimeter": ["CAM-1", "CAM-2"]})
        self.assertEqual(back["alert_preferences"]["banner_min_priority"], "CRITICAL")
        self.assertTrue(C.at_least("CRITICAL", "HIGH") and not C.at_least("MEDIUM", "HIGH"))


if __name__ == "__main__":
    import unittest

    unittest.main()
