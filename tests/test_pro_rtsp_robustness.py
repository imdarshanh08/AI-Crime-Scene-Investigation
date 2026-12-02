"""PRO-RTSP robustness without camera hardware: masking, bounded connection attempts, disconnection
reported once per outage (a health event, not a security alert), and a live stream that stops
part-way reported as interrupted. No external network is used: the one real connection attempt goes
to a closed port on this machine; everything else uses a fake capture object and a stub detector.
"""
from __future__ import annotations

import sys
import time
from pathlib import Path
from unittest import mock

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from tests.helpers import TempDatabaseCase  # noqa: E402  (must come before core.config)

import cv2  # noqa: E402

from services.protect import protect_engine as PE  # noqa: E402
from storage import db_manager  # noqa: E402


class _FakeCapture:
    def __init__(self, frames: int):
        self.left = frames

    def isOpened(self):
        return True

    def read(self):
        if self.left <= 0:
            return False, None
        self.left -= 1
        return True, np.zeros((48, 64, 3), dtype=np.uint8)

    def get(self, prop):
        return 10.0

    def release(self):
        pass


class _NoDetections:
    names = {}

    def track(self, *a, **k):
        return []


class MaskingTests(TempDatabaseCase):
    def test_a_password_containing_at_signs_is_fully_masked(self):
        masked = PE.mask_rtsp_credentials("rtsp://admin:p@ss@word@10.0.0.5:554/stream1")
        self.assertEqual(masked, "rtsp://admin:******@10.0.0.5:554/stream1")

    def test_query_string_secrets_are_masked_and_the_rest_kept(self):
        masked = PE.mask_rtsp_credentials("rtsp://10.0.0.5/cam?user=admin&password=s3cret&channel=1;token=abc")
        self.assertNotIn("s3cret", masked)
        self.assertNotIn("abc", masked)
        self.assertIn("user=admin", masked)
        self.assertIn("channel=1", masked)

    def test_urls_without_secrets_are_unchanged(self):
        for url in ("rtsp://viewer@10.0.0.5/s", "rtsp://10.0.0.5:554/live", "C:/videos/cam.mp4", ""):
            with self.subTest(url=url):
                self.assertEqual(PE.mask_rtsp_credentials(url), url)

    def test_the_stored_url_is_used_only_when_the_masked_text_is_unchanged(self):
        stored = "rtsp://admin:Secret1@10.0.0.5:554/live"
        shown = PE.mask_rtsp_credentials(stored)
        self.assertEqual(PE.unmask_with_stored(shown, stored), stored)
        self.assertEqual(PE.unmask_with_stored("rtsp://u:new@10.0.0.6/live", stored), "rtsp://u:new@10.0.0.6/live")
        other_host = shown.replace("10.0.0.5", "10.0.0.99")
        self.assertEqual(PE.unmask_with_stored(other_host, stored), other_host,
                         "the stored password is never sent to a different host")


class ConnectionTests(TempDatabaseCase):
    def test_network_streams_are_opened_with_timeouts_files_without(self):
        calls = []
        with mock.patch.object(PE.cv2, "VideoCapture", side_effect=lambda *a: calls.append(a) or _FakeCapture(0)):
            PE.open_stream("rtsp://u:p@10.0.0.5/live", 2.0, 3.0)
            PE.open_stream("C:/videos/cam.mp4")
        self.assertEqual(calls[0][1], cv2.CAP_FFMPEG)
        params = dict(zip(calls[0][2][::2], calls[0][2][1::2]))
        self.assertEqual(params[cv2.CAP_PROP_OPEN_TIMEOUT_MSEC], 2000)
        self.assertEqual(params[cv2.CAP_PROP_READ_TIMEOUT_MSEC], 3000)
        self.assertEqual(calls[1], ("C:/videos/cam.mp4",))

    def test_an_unreachable_camera_fails_within_the_timeout(self):
        t0 = time.perf_counter()
        ok, msg, meta = PE.test_camera_connection("rtsp://user:Hidden9@127.0.0.1:9/none", timeout_sec=2.0)
        elapsed = time.perf_counter() - t0
        self.assertFalse(ok)
        self.assertNotIn("Hidden9", msg)
        self.assertLess(elapsed, 15.0, f"took {elapsed:.1f} s")


class DisconnectionTests(TempDatabaseCase):
    def _health(self, cam):
        with db_manager.get_db_connection() as conn:
            return conn.execute("SELECT title, description, priority FROM protect_alerts WHERE camera_id = ? AND "
                                "rule_id = 'SYS-CONN' ORDER BY rowid", (cam,)).fetchall()

    def _pass(self, cam, source, frames=None):
        kwargs = dict(stream_source=source, camera_id=cam, camera_name="Gate", location="Gate",
                      max_frames_to_sample=30, is_simulation_mode=False)
        with mock.patch.object(PE, "load_model", side_effect=lambda fresh=False: _NoDetections()):
            if frames is None:
                return PE.process_protect_stream_sample(**kwargs)
            with mock.patch.object(PE, "open_stream", side_effect=lambda *a, **k: _FakeCapture(frames)):
                return PE.process_protect_stream_sample(**kwargs)

    def test_one_health_record_per_outage_not_per_pass(self):
        cam = "CAM-RTSP-DEBOUNCE"
        missing = str(Path(self._saved_env["tmp_root"]) / "gone.mp4")
        first, second = self._pass(cam, missing), self._pass(cam, missing)
        self.assertEqual((first["status"], first["alerts_created"]), ("STREAM_DISCONNECTED", 1))
        self.assertEqual((second["status"], second["alerts_created"]), ("STREAM_DISCONNECTED", 0))
        self.assertIn("already reported", second["health_alert"])
        self.assertEqual(len(self._health(cam)), 1)
        back = self._pass(cam, "C:/fake/recording.mp4", frames=40)        # the camera comes back
        self.assertEqual(back["status"], "OK")
        self.assertEqual(back["stream_health"]["reconnect_count"], 1)
        self._pass(cam, missing)                                          # a new outage: a new record
        rows = self._health(cam)
        self.assertEqual(len(rows), 2)
        self.assertTrue(all(r[2] == "INFORMATIONAL" and r[0].startswith("[SYSTEM HEALTH]") for r in rows))

    def test_a_live_stream_that_stops_part_way_is_reported_interrupted(self):
        cam = "CAM-RTSP-CUT"
        res = self._pass(cam, "rtsp://admin:Cut99@10.9.9.9/live", frames=12)
        self.assertEqual(res["status"], "STREAM_INTERRUPTED")
        self.assertEqual(res["frames_sampled"], 2, "frames 5 and 10 of 12")
        (row,) = self._health(cam)
        self.assertIn("Interrupted", row[0])
        self.assertNotIn("Cut99", row[1], "the URL is masked in the record")
        self.assertFalse(PE.get_live_monitor_registry().get(cam).connected)

    def test_a_file_that_ends_early_is_not_an_interruption(self):
        res = self._pass("CAM-RTSP-FILE", "C:/fake/short.mp4", frames=12)
        self.assertEqual(res["status"], "OK")
        self.assertEqual(self._health("CAM-RTSP-FILE"), [])


class PageTests(TempDatabaseCase):
    def test_the_rtsp_panel_never_shows_the_stored_password(self):
        from streamlit.testing.v1 import AppTest

        db_manager.save_protect_camera("CAM-RTSP-PAGE", "Gate", "Gate", "rtsp://admin:PagePw7@10.0.0.5:554/live")
        at = AppTest.from_file(str(ROOT / "app.py"), default_timeout=180)
        at.run()
        at.switch_page("ui/pages/protect_workspace.py").run()
        mode = next(r for r in at.radio if r.label == "Select Surveillance Ingestion Mode")
        mode.set_value("📡 LIVE — RTSP / IP camera monitoring").run()
        cam = at.selectbox(key="sel_rtsp_cam")
        cam.set_value(next(o for o in cam.options if o.startswith("CAM-RTSP-PAGE"))).run()
        self.assertEqual([e.value.splitlines()[0] for e in at.exception], [])
        box = at.text_input(key="custom_rtsp_input_CAM-RTSP-PAGE")
        self.assertEqual(box.value, "rtsp://admin:******@10.0.0.5:554/live")
        shown = " ".join(str(getattr(e, "value", "")) for e in list(at.text_input) + list(at.caption) + list(at.markdown))
        self.assertNotIn("PagePw7", shown)


if __name__ == "__main__":
    import unittest

    unittest.main()
