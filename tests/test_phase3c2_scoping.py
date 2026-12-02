"""Phase 3C.2 investigation scoping, tested through the real app with Streamlit's AppTest.

`st` is never faked: each test drives app.py and its pages, switches investigations inside one
session and inspects what is actually rendered (element contents, dataframes and the decoded
evidence-graph HTML).

Positive controls: before asserting that case A's data is absent under case B, every leak test
first asserts that the same detector finds that data while case A is selected. Otherwise a
detector that sees nothing would "pass".

All four databases and the upload/output folders are temporary (TempDatabaseCase).
"""

from __future__ import annotations

import base64
import re
import sys
import unittest
from pathlib import Path
from unittest.mock import patch

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

# tests.helpers must be imported before anything that imports core.config.
from tests.helpers import TempDatabaseCase  # noqa: E402

import cv2  # noqa: E402
import numpy as np  # noqa: E402
import streamlit as st  # noqa: E402
from streamlit.testing.v1 import AppTest  # noqa: E402

from core import config  # noqa: E402
from services.detection import yolo_detector  # noqa: E402
from services.evidence_graph import engine as graph_engine  # noqa: E402
from services.evidence_graph import visualization  # noqa: E402
from services.media import media_processor  # noqa: E402
from storage import db_manager  # noqa: E402
from ui.views import workstation_view  # noqa: E402

# Imported up front on purpose: TempDatabaseCase can only redirect the output folders of
# modules that are already loaded when a test starts.
_MODULES_WITH_REDIRECTED_PATHS = (visualization, media_processor, yolo_detector)

CCTV_PAGE = "ui/pages/cctv_analysis.py"
UPLOAD_PAGE = "ui/pages/evidence_upload.py"
WORKSTATION_PAGE = "ui/pages/workstation.py"
RECONSTRUCTION_PAGE = "ui/pages/incident_reconstruction.py"
INVALID_IDS = ("INV-DOES-NOT-EXIST", "", "   ")

# Strings that identify one case's evidence. Case titles and case IDs are deliberately not
# included: the case selector lists every case by design.
ALPHA_DATA = ("SRC-A-CCTV1", "alpha_cam1.mp4", "CAM-A1")
BETA_DATA = ("SRC-B-CCTV1", "beta_cam1.mp4", "CAM-B1")


def _seed_two_cases(tmp_root: Path):
    case_a = db_manager.create_investigation("Case Alpha")["investigation_id"]
    case_b = db_manager.create_investigation("Case Beta")["investigation_id"]
    rows = [  # source_id, name, modality, camera, case
        ("SRC-A-CCTV1", "alpha_cam1.mp4", "CCTV", "CAM-A1", case_a),
        ("SRC-A-CCTV2", "alpha_cam2.mp4", "CCTV", "CAM-A2", case_a),
        ("SRC-A-PHOTO1", "alpha_photo.jpg", "Photo", "CAM-AP", case_a),
        ("SRC-B-CCTV1", "beta_cam1.mp4", "CCTV", "CAM-B1", case_b),
        ("SRC-B-AUD1", "beta_audio1.wav", "Audio", "MIC-B1", case_b),
        ("SRC-B-AUD2", "beta_audio2.wav", "Audio", "MIC-B2", case_b),
    ]
    for source_id, name, modality, camera, case_id in rows:
        db_manager.save_source_record(source_id=source_id, source_name=name, file_path=str(tmp_root / name),
                                      modality=modality, camera_id=camera, sha256_hash=f"hash-{source_id}",
                                      investigation_id=case_id)
    for oid, source_id, name, camera, obj in (("OBS-A1", "SRC-A-CCTV1", "alpha_cam1.mp4", "CAM-A1", "person"),
                                              ("OBS-B1", "SRC-B-CCTV1", "beta_cam1.mp4", "CAM-B1", "backpack")):
        db_manager.save_observation({
            "Observation ID": oid, "Modality": "CCTV", "Source": name, "Source ID": source_id, "Camera ID": camera,
            "Timestamp": "00:01", "Timestamp (seconds)": 1.0, "Object": obj, "Track ID": "T1", "Confidence": 0.9,
            "Bounding Box": "[10, 10, 50, 50]", "Observation": f"{obj} in {camera}", "Review Status": "Pending",
        })
    return case_a, case_b


def _screen(at: AppTest) -> str:
    """Everything rendered in the page body: element contents, dataframes and decoded iframe HTML."""
    parts = []
    for element in at.main:
        proto = getattr(element, "proto", None)
        if proto is None:
            continue
        text = str(proto)
        parts.append(text)
        for blob in re.findall(r"data:text/html;base64,([A-Za-z0-9+/=]+)", text):
            parts.append(base64.b64decode(blob).decode("utf-8", "replace"))
    parts += [frame.value.to_csv(index=False) for frame in at.dataframe]
    return "\n".join(parts)


def _html(block) -> str:
    return "\n".join(e.proto.body for e in block.get("html"))


def _sidebar_card(at: AppTest):
    """(case reference, counts text) from the sidebar's case card."""
    card = next(e.proto.body for e in at.sidebar.get("html") if "ACTIVE CASE DOSSIER" in e.proto.body)
    ref = card.split("CASE REF:", 1)[1].split("<", 1)[0].strip()
    plain = re.sub(r"<[^>]+>|&nbsp;", " ", card)
    counts = {kind: int(n) for n, kind in re.findall(r"(\d+)\s+(CCTV|Photo|Audio)", plain)}
    return ref, counts or " ".join(plain.split())


def _header_ref(at: AppTest) -> str:
    banner = next(e.proto.body for e in at.main.get("html") if "forensic-hud-bar" in e.proto.body)
    return re.search(r"CASE REF: <span[^>]*>([^<]*)</span>", banner).group(1)


def _keyframe_captions(at: AppTest):
    return [image.caption for element in list(at.get("image")) + list(at.get("imgs")) for image in element.proto.imgs]


def _make_video(path: Path) -> None:
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), 10.0, (64, 48))
    for _ in range(5):
        writer.write(np.zeros((48, 64, 3), dtype=np.uint8))
    writer.release()


def _fake_detection(**kwargs):
    """Stands in for YOLO only: returns what a real run returns (rows, annotated video, previews)."""
    source_id = kwargs["video_id"]
    tag = "ALPHA" if source_id.startswith("SRC-A") else "BETA"
    video = config.ANNOTATED_VIDEOS_DIR / f"{source_id}_annotated.mp4"
    _make_video(video)
    preview = {"image": np.zeros((48, 64, 3), dtype=np.uint8), "caption": f"KEYFRAME-{tag} {source_id}"}
    return [], str(video), [preview]


class _ScopingCase(TempDatabaseCase):
    def setUp(self):
        super().setUp()
        tmp = Path(self._saved_env["tmp_root"]).resolve()
        for path in (db_manager.MASTER_DB_PATH, config.EVENTS_DB_PATH, config.CROSS_CAMERA_DB_PATH,
                     config.CROSS_MODAL_DB_PATH, config.ANNOTATED_VIDEOS_DIR):
            self.assertIn(tmp, Path(path).resolve().parents, f"not isolated: {path}")
        st.cache_resource.clear()
        self.case_a, self.case_b = _seed_two_cases(tmp)
        # The workstation view keeps its own folder constants; point them at the temporary tree.
        self._patch(workstation_view, "ANNOTATED_VIDEOS_DIR", config.ANNOTATED_VIDEOS_DIR)
        self._patch(workstation_view, "EVIDENCE_FRAMES_DIR", config.EVIDENCE_FRAMES_DIR)
        self.queries = []
        self._spy(db_manager, "get_all_sources", lambda a, k: "GLOBAL")
        self._spy(db_manager, "get_all_observations_df",
                  lambda a, k: k.get("investigation_id") or (a[1] if len(a) > 1 else None) or "GLOBAL")
        self._spy(db_manager, "get_sources_for_case", lambda a, k: a[0] if a else k.get("investigation_id"))
        self._spy(graph_engine, "load_case_data",
                  lambda a, k: k.get("investigation_id") or k.get("source_id") or "GLOBAL")

    def _patch(self, target, name, value):
        patcher = patch.object(target, name, value)
        patcher.start()
        self.addCleanup(patcher.stop)

    def _spy(self, module, name, scope_of):
        real = getattr(module, name)

        def wrapper(*args, **kwargs):
            self.queries.append((name, scope_of(args, kwargs)))
            return real(*args, **kwargs)

        self._patch(module, name, wrapper)

    # -- app driving -------------------------------------------------------
    def assert_clean(self, at):
        self.assertEqual([e.value for e in at.exception], [])

    def open_app(self, active=None, page=None):
        at = AppTest.from_file(str(ROOT / "app.py"), default_timeout=120)
        if active is not None:
            at.session_state["active_investigation_id"] = active
        at.run()
        if page:
            at.switch_page(page).run()
        self.assert_clean(at)
        return at

    def set_case(self, at, case_id):
        at.session_state["active_investigation_id"] = case_id
        at.run()
        self.assert_clean(at)

    def choose(self, at, key, case_id):
        """Pick a case in a real selector: exactly one rerun."""
        selector = at.selectbox(key=key)
        selector.select(next(o for o in selector.options if o.startswith(case_id))).run()
        self.assert_clean(at)

    # -- assertions --------------------------------------------------------
    def assert_shows(self, text, markers):
        for marker in markers:
            self.assertIn(marker, text, f"positive control: {marker!r} should be visible")

    def assert_hides(self, text, markers):
        for marker in markers:
            self.assertNotIn(marker, text, f"leak: {marker!r} from the other investigation is visible")

    def assert_case_shown(self, at, case_id, counts):
        self.assertEqual(_sidebar_card(at), (case_id, counts))
        self.assertEqual(_header_ref(at), case_id)

    def alpha_counts(self):
        return {"CCTV": 2, "Photo": 1, "Audio": 0}

    def beta_counts(self):
        return {"CCTV": 1, "Photo": 0, "Audio": 2}


class StartupTests(_ScopingCase):
    def test_startup_reads_no_case_data_without_a_valid_selection(self):
        for active in (None,) + INVALID_IDS:
            with self.subTest(active=active):
                self.queries.clear()
                at = self.open_app(active)
                self.assertEqual(self.queries, [])
                self.assertEqual(at.session_state["video_records"], {})
                self.assertEqual(at.session_state["detection_rows"], [])

    def test_control_the_query_spy_sees_scoped_and_global_reads(self):
        self.open_app(self.case_a)
        self.assertIn(("get_sources_for_case", self.case_a), self.queries)
        self.assertEqual({scope for _, scope in self.queries}, {self.case_a})
        self.queries.clear()
        db_manager.get_all_sources()
        db_manager.get_all_observations_df()
        db_manager.get_all_observations_df(investigation_id="")      # an empty ID means "everything"
        self.assertEqual([scope for _, scope in self.queries], ["GLOBAL"] * 3)


class SidebarTests(_ScopingCase):
    def test_card_and_header_for_valid_missing_and_invalid_ids(self):
        self.assert_case_shown(self.open_app(self.case_a), self.case_a, self.alpha_counts())
        self.assert_case_shown(self.open_app(self.case_b), self.case_b, self.beta_counts())
        none = self.open_app(None)
        self.assertEqual(_sidebar_card(none)[0], "NO ACTIVE CASE")
        self.assertIn("No investigation selected", _sidebar_card(none)[1])
        bad = self.open_app("INV-DOES-NOT-EXIST")
        self.assertEqual(_sidebar_card(bad)[0], "NO ACTIVE CASE")
        self.assertIn("Selected investigation not found", _sidebar_card(bad)[1])
        self.assertNotIn("INV-DOES-NOT-EXIST", _html(bad.sidebar) + _html(bad.main))

    def test_upload_selector_updates_sidebar_in_the_same_rerun_both_directions(self):
        at = self.open_app(None, UPLOAD_PAGE)
        self.choose(at, "ev_lib_case_pick", self.case_a)
        self.assert_case_shown(at, self.case_a, self.alpha_counts())
        self.assert_shows(_screen(at), ALPHA_DATA)
        self.assert_hides(_screen(at), BETA_DATA)

        self.choose(at, "ev_lib_case_pick", self.case_b)          # A -> B
        self.assert_case_shown(at, self.case_b, self.beta_counts())
        self.assert_shows(_screen(at), BETA_DATA)
        self.assert_hides(_screen(at), ALPHA_DATA)

        self.choose(at, "ev_lib_case_pick", self.case_a)          # B -> A
        self.assert_case_shown(at, self.case_a, self.alpha_counts())
        self.assert_shows(_screen(at), ALPHA_DATA)
        self.assert_hides(_screen(at), BETA_DATA)

    def test_sidebar_follows_the_incident_reconstruction_selector_in_the_same_rerun(self):
        # That selector is outside this phase and has no callback; app.py redraws after the page.
        at = self.open_app(self.case_a, RECONSTRUCTION_PAGE)
        self.assert_case_shown(at, self.case_a, self.alpha_counts())
        self.choose(at, "h3d_case_pick", self.case_b)
        self.assert_case_shown(at, self.case_b, self.beta_counts())
        self.choose(at, "h3d_case_pick", self.case_a)
        self.assert_case_shown(at, self.case_a, self.alpha_counts())


class EvidenceUploadTests(_ScopingCase):
    def test_fresh_session_selects_nothing_and_offers_no_upload(self):
        at = self.open_app(None, UPLOAD_PAGE)
        selector = at.selectbox(key="ev_lib_case_pick")
        # control: the former hardcoded default exists and could have been preselected
        self.assertTrue(any(o.startswith("INV-2026-HQ-0941") for o in selector.options))
        self.assertIsNone(selector.value)
        self.assertNotIn("active_investigation_id", at.session_state)
        self.assertEqual(len(at.get("file_uploader")), 0)
        self.assertEqual(self.queries, [])
        self.assertEqual(_sidebar_card(at)[0], "NO ACTIVE CASE")

        self.choose(at, "ev_lib_case_pick", self.case_a)          # control: a choice unlocks the page
        # The three EVIDENCE uploaders unlock only with a case. (Since 2026-11-30 the page also has a reference-profile
        # uploader for the Standard CCTV Export check, which is not an evidence intake, so the total is no longer 3.)
        labels = [u.proto.label for u in at.get("file_uploader")]
        self.assertEqual(sorted(lb for lb in labels if lb in ("CCTV recordings", "Scene photographs", "Audio recordings")),
                         ["Audio recordings", "CCTV recordings", "Scene photographs"])
        self.assert_shows(_screen(at), ALPHA_DATA)

    def test_invalid_stored_id_selects_nothing_and_queries_nothing(self):
        for bad in INVALID_IDS:
            with self.subTest(bad=bad):
                self.queries.clear()
                at = self.open_app(bad, UPLOAD_PAGE)
                self.assertIsNone(at.selectbox(key="ev_lib_case_pick").value)
                self.assertEqual(len(at.get("file_uploader")), 0)
                self.assertEqual(self.queries, [])

    def test_selector_shows_a_case_chosen_elsewhere(self):
        at = self.open_app(self.case_b, UPLOAD_PAGE)
        self.assertTrue(at.selectbox(key="ev_lib_case_pick").value.startswith(self.case_b))
        self.set_case(at, self.case_a)
        self.assertTrue(at.selectbox(key="ev_lib_case_pick").value.startswith(self.case_a))
        self.assertEqual(at.session_state["active_investigation_id"], self.case_a)

    def test_newly_created_case_becomes_the_selection(self):
        at = self.open_app(self.case_a, UPLOAD_PAGE)
        before = {i["investigation_id"] for i in db_manager.get_investigations()}
        at.text_input(key="ev_new_case_title").input("Case Gamma")
        at.button(key="btn_create_case").click().run()
        self.assert_clean(at)
        (new_id,) = {i["investigation_id"] for i in db_manager.get_investigations()} - before
        self.assertEqual(at.session_state["active_investigation_id"], new_id)
        self.assertTrue(at.selectbox(key="ev_lib_case_pick").value.startswith(new_id))
        self.assert_case_shown(at, new_id, {"CCTV": 0, "Photo": 0, "Audio": 0})
        self.assert_hides(_screen(at), ALPHA_DATA + BETA_DATA)


class CctvTests(_ScopingCase):
    def setUp(self):
        super().setUp()
        self._patch(yolo_detector, "run_cctv_detection_tracking", _fake_detection)

    def run_detection(self, at):
        # Analyse every recording of the case. The default selection is the first unprocessed one
        # by upload time, which depends on whether the seeded rows fell in the same second.
        picker = next(m for m in at.multiselect if m.label == "Recordings to analyse")
        picker.set_value(list(picker.options))
        at.button(key="btn_run_yolo").click().run()
        self.assert_clean(at)

    def recordings(self, at):
        return next(m.options for m in at.multiselect if m.label == "Recordings to analyse")

    def detections(self, at):
        return [v for frame in at.dataframe for v in frame.value.get("Observation ID", [])]

    def test_recordings_and_detections_are_isolated_both_directions(self):
        at = self.open_app(self.case_a, CCTV_PAGE)
        for case_id, cameras, observations in ((self.case_a, ["CAM-A1", "CAM-A2"], ["OBS-A1"]),
                                               (self.case_b, ["CAM-B1"], ["OBS-B1"]),
                                               (self.case_a, ["CAM-A1", "CAM-A2"], ["OBS-A1"])):
            self.set_case(at, case_id)
            self.assertEqual(sorted(o.split(" - ")[0] for o in self.recordings(at)), cameras)
            self.assertEqual(self.detections(at), observations)
        self.assertNotIn("GLOBAL", {scope for _, scope in self.queries})

    def test_previews_and_annotated_video_are_cleared_when_the_case_changes_both_directions(self):
        at = self.open_app(self.case_a, CCTV_PAGE)
        self.run_detection(at)
        alpha_run = ("KEYFRAME-ALPHA", "SRC-A-CCTV")
        self.assert_shows(_screen(at), ("KEYFRAME-ALPHA", "_annotated.mp4", "SRC-A-CCTV"))          # control
        # control: one keyframe per analysed recording of case A (it has two), none from another case
        self.assertEqual([c.split()[0] for c in _keyframe_captions(at)], ["KEYFRAME-ALPHA"] * 2)
        self.assertIn("SRC-A-CCTV", at.session_state["active_annotated_video"])
        records = at.session_state["video_records"]                      # refreshed after the run, scoped
        self.assertTrue(records and all(k.startswith("SRC-A") for k in records), list(records))

        self.set_case(at, self.case_b)                                     # A -> B
        self.assert_hides(_screen(at), alpha_run)
        self.assertEqual(_keyframe_captions(at), [])
        self.assertEqual(at.session_state["preview_images"], [])
        self.assertEqual(at.session_state["active_annotated_video"], "")

        self.run_detection(at)
        self.assert_shows(_screen(at), ("KEYFRAME-BETA", "SRC-B-CCTV1"))                           # control
        self.assertIn("SRC-B-CCTV1", at.session_state["active_annotated_video"])

        self.set_case(at, self.case_a)                                     # B -> A
        self.assert_hides(_screen(at), ("KEYFRAME-BETA", "SRC-B-CCTV1"))
        self.assertEqual(_keyframe_captions(at), [])                       # A's old previews are not revived
        self.assertEqual(at.session_state["preview_images"], [])
        self.assertEqual(at.session_state["active_annotated_video"], "")

    def test_switching_with_the_real_selector_clears_previews(self):
        # What the CCTV page shows of a case (source IDs appear only once a run has produced a video).
        alpha_on_page = ("KEYFRAME-ALPHA", "SRC-A-CCTV", "CAM-A1", "alpha_cam1.mp4", "OBS-A1")
        at = self.open_app(self.case_a, CCTV_PAGE)
        self.run_detection(at)
        self.assert_shows(_screen(at), alpha_on_page)                                              # control
        at.switch_page(UPLOAD_PAGE).run()
        self.choose(at, "ev_lib_case_pick", self.case_b)
        self.assertEqual(at.session_state["preview_images"], [])
        self.assertEqual(at.session_state["active_annotated_video"], "")
        at.switch_page(CCTV_PAGE).run()
        self.assert_clean(at)
        self.assert_shows(_screen(at), ("CAM-B1", "beta_cam1.mp4", "OBS-B1"))                     # control
        self.assert_hides(_screen(at), alpha_on_page)

    def test_missing_or_invalid_ids_show_nothing_and_query_nothing(self):
        at = self.open_app(self.case_a, CCTV_PAGE)
        self.run_detection(at)
        self.assert_shows(_screen(at), ("KEYFRAME-ALPHA",) + ALPHA_DATA)                           # control
        for bad in INVALID_IDS:
            with self.subTest(bad=bad):
                self.queries.clear()
                self.set_case(at, bad)
                self.assertEqual(self.queries, [])
                self.assert_hides(_screen(at), ("KEYFRAME-ALPHA",) + ALPHA_DATA + BETA_DATA)
                self.assertTrue(any("No active investigation selected" in i.value for i in at.info))
        self.queries.clear()
        fresh = self.open_app(None, CCTV_PAGE)
        self.assertEqual(self.queries, [])
        self.assert_hides(_screen(fresh), ALPHA_DATA + BETA_DATA)


class WorkstationTests(_ScopingCase):
    def review_options(self, at):
        return [o for box in at.selectbox if box.label == "Target Observation" for o in box.options]

    def assert_workstation_shows(self, at, own, own_obs, other, other_obs):
        text = _screen(at)
        # control: src: node IDs exist only inside the decoded evidence-graph HTML
        self.assert_shows(text, own + (f"src:{own[0]}", own_obs))
        self.assert_hides(text, other + (f"src:{other[0]}", other_obs))
        options = self.review_options(at)
        self.assertEqual(len(options), 1, options)
        self.assertIn(own_obs, options[0])

    def test_graph_and_quick_review_follow_the_case_both_directions(self):
        at = self.open_app(self.case_a, WORKSTATION_PAGE)
        self.assert_workstation_shows(at, ALPHA_DATA, "OBS-A1", BETA_DATA, "OBS-B1")
        self.set_case(at, self.case_b)                                     # A -> B
        self.assert_workstation_shows(at, BETA_DATA, "OBS-B1", ALPHA_DATA, "OBS-A1")
        self.set_case(at, self.case_a)                                     # B -> A
        self.assert_workstation_shows(at, ALPHA_DATA, "OBS-A1", BETA_DATA, "OBS-B1")
        graph_scopes = [scope for name, scope in self.queries if name == "load_case_data"]
        self.assertTrue(graph_scopes)
        self.assertNotIn("GLOBAL", graph_scopes)

    def test_quick_review_acts_only_on_the_current_case_after_a_switch(self):
        def status(oid):
            frame = db_manager.get_all_observations_df(investigation_id=self.case_a if "-A" in oid else self.case_b)
            return frame.set_index("Observation ID").loc[oid, "Review Status"]

        at = self.open_app(self.case_a, WORKSTATION_PAGE)
        self.set_case(at, self.case_b)
        self.assertEqual([b.key for b in at.button if (b.key or "").startswith("ws_btn_confirm_")],
                         ["ws_btn_confirm_OBS-B1"])
        at.button(key="ws_btn_confirm_OBS-B1").click().run()
        self.assert_clean(at)
        self.assertEqual(status("OBS-B1"), "Approved")
        self.assertEqual(status("OBS-A1"), "Pending")

    def test_missing_or_invalid_ids_render_no_graph_and_query_nothing(self):
        at = self.open_app(self.case_a, WORKSTATION_PAGE)
        self.assert_shows(_screen(at), ("src:SRC-A-CCTV1", "OBS-A1"))                              # control
        for bad in INVALID_IDS:
            with self.subTest(bad=bad):
                self.queries.clear()
                self.set_case(at, bad)
                self.assertEqual(self.queries, [])
                self.assert_hides(_screen(at), ALPHA_DATA + BETA_DATA + ("OBS-A1", "OBS-B1", "data:text/html"))
                self.assertEqual(self.review_options(at), [])
                self.assertTrue(any("No active investigation selected" in i.value for i in at.info))


if __name__ == "__main__":
    unittest.main()
