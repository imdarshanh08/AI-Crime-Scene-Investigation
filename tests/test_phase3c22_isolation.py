"""Phase 3C.2.2: no investigation may see or change another investigation's records.

Three investigations: One and Two hold different evidence, Three holds none. Pages are driven
through app.py with Streamlit's AppTest, using the real intake, query, save and review code.
Only three things are substituted: the choice of files (AppTest cannot operate an uploader),
Blender compilation, and model embeddings (stored vectors are seeded instead).

Positive controls: before asserting that one case's data is absent, a test first finds that
data while its own case is selected, so a detector that sees nothing cannot pass.

All four databases and every upload/output folder are temporary (TempDatabaseCase).
"""

from __future__ import annotations

import hashlib
import io
import json
import re
import sys
import unittest
import wave
from pathlib import Path
from unittest.mock import patch

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

# tests.helpers must be imported before anything that imports core.config.
from tests.helpers import TempDatabaseCase  # noqa: E402
from tests.test_phase3c2_scoping import _screen, _sidebar_card  # noqa: E402

import cv2  # noqa: E402
import numpy as np  # noqa: E402
import streamlit as st  # noqa: E402
from reportlab import rl_config  # noqa: E402
from streamlit.delta_generator import DeltaGenerator  # noqa: E402
from streamlit.testing.v1 import AppTest  # noqa: E402

import ui.components  # noqa: E402
import ui.state  # noqa: E402
from services.audio import acoustic_forensics, whisper_transcriber  # noqa: E402,F401
from services.correlation import cross_camera_linking, cross_modal_correlation, reid  # noqa: E402
from services.correlation import track_association as TA  # noqa: E402
from services.detection import yolo_detector  # noqa: E402,F401
from services.events import event_reconstruction  # noqa: E402
from services.evidence_graph import visualization  # noqa: E402,F401
from services.forensics import examination as FX  # noqa: E402
from services.forensics import image_forensics, report as forensic_report  # noqa: E402,F401
from services.media import intake, media_processor  # noqa: E402,F401
from services.reconstruction import blender_scene_compiler as BSC  # noqa: E402
from services.reconstruction import calibration, scene_spec, voice_input  # noqa: E402,F401
from services.reports import report_generator  # noqa: E402
from storage import db_manager, forensic_store  # noqa: E402

UPLOAD = "ui/pages/evidence_upload.py"
INTEGRITY = "ui/pages/forensic_integrity.py"
RECON = "ui/pages/incident_reconstruction.py"
REPORTS = "ui/pages/reports.py"
DASHBOARD = "ui/pages/dashboard.py"
PAGES = (UPLOAD, INTEGRITY, RECON, REPORTS, DASHBOARD)
HQ = "INV-2026-HQ-0941"

# Strings that identify one case's records. Case titles and IDs are not included because the
# case selectors list every case by design. File markers name the seeded files: a bare
# "alpha_" also occurs inside the Three.js shader code that the 3D viewer embeds.
def _marks(x: str, word: str):
    files = tuple(f"{word}_{kind}" for kind in ("cam", "photo", "audio", "uploaded", "again", "known", "unexamined"))
    return files + (f"SRC-{x}-", f"CAM-{x}", f"MIC-{x}", f"OBS-{x}", f"{word.upper()}-", f"FX-TEST-{x}",
                    f"RECON-{word.upper()}", f"EVT-{x}", f"ASSOC-{x}")


MARKS = {"A": _marks("A", "alpha"), "B": _marks("B", "beta")}


class Upload(io.BytesIO):
    def __init__(self, name: str, data: bytes, file_id: str):
        super().__init__(data)
        self.name, self.file_id, self.size = name, file_id, len(data)


def video_bytes(folder: Path, name: str, shade: int) -> bytes:
    path = folder / name
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), 10.0, (64, 48))
    for i in range(6):
        writer.write(np.full((48, 64, 3), (shade + i * 3) % 255, dtype=np.uint8))
    writer.release()
    return path.read_bytes()


def png_bytes(shade: int) -> bytes:
    return cv2.imencode(".png", np.full((32, 32, 3), shade, dtype=np.uint8))[1].tobytes()


def pdf_text(pdf: bytes) -> bytes:
    """The strings drawn in an uncompressed ReportLab PDF, in order, without any line breaks or spaces."""
    drawn = re.findall(rb"\(((?:\.|[^\()])*)\)\s*Tj", pdf)
    return re.sub(rb"\s+", b"", b"".join(drawn))


def wav_bytes(pitch: int) -> bytes:
    buffer = io.BytesIO()
    with wave.open(buffer, "wb") as out:
        out.setnchannels(1)
        out.setsampwidth(2)
        out.setframerate(16000)
        tone = (np.sin(np.arange(8000) * 2 * np.pi * pitch / 16000) * 8000).astype(np.int16)
        out.writeframes(tone.tobytes())
    return buffer.getvalue()


class _Cases(TempDatabaseCase):
    def setUp(self):
        super().setUp()
        self.tmp = self._saved_env["tmp_root"]
        for path in (db_manager.MASTER_DB_PATH, event_reconstruction.DATABASE_PATH, cross_camera_linking.DATABASE,
                     cross_modal_correlation.GRAPH_DB_PATH, intake.UPLOAD_DIR, report_generator.REPORTS_DIR,
                     BSC.SCENES_DIR, voice_input.AUDIO_EVIDENCE_DIR):
            self.assertTrue(str(path).startswith(str(self.tmp)), f"not isolated: {path}")
        self.addCleanup(FX.drain)  # runs before the temporary folders are removed

        self.compression = rl_config.pageCompression
        rl_config.pageCompression = 0  # keep PDF text searchable (no PDF reader is installed)
        self.addCleanup(setattr, rl_config, "pageCompression", self.compression)

        self.queue, self.downloads, self.messages = {}, [], []
        self._patch(ui.state, "unprocessed_uploads", self._unprocessed)
        self._patch_downloads()
        self._patch_messages()
        stub = patch("ui.views.hybrid_3d_view.compile_reconstruction_to_glb",
                     lambda recon_id, *a, **k: BSC.get_compiled_scene_path(recon_id))
        stub.start()
        self.addCleanup(stub.stop)

        self.a = db_manager.create_investigation("Incident One")["investigation_id"]
        self.b = db_manager.create_investigation("Incident Two")["investigation_id"]
        self.c = db_manager.create_investigation("Incident Three")["investigation_id"]
        self._seed("A", "alpha", self.a)
        self._seed("B", "beta", self.b)
        # A pending cross-case proposal left over from before isolation.
        self._association("ASSOC-CROSS", ("SRC-A-CCTV1", "T1", "CAM-A1"), ("SRC-B-CCTV1", "T1", "CAM-B1"))

    # ------------------------------------------------------------ seeding
    def _seed(self, x: str, word: str, case: str):
        upper = word.upper()
        files = {
            f"SRC-{x}-CCTV1": (f"{word}_cam1.mp4", "CCTV", f"CAM-{x}1", video_bytes(self.tmp, f"{word}_cam1.mp4", 20 if x == "A" else 120)),
            f"SRC-{x}-CCTV2": (f"{word}_cam2.mp4", "CCTV", f"CAM-{x}2", video_bytes(self.tmp, f"{word}_cam2.mp4", 60 if x == "A" else 160)),
            f"SRC-{x}-PHOTO1": (f"{word}_photo.png", "Photo", f"CAM-{x}P", png_bytes(40 if x == "A" else 200)),
            f"SRC-{x}-AUD1": (f"{word}_audio.wav", "Audio", f"MIC-{x}1", wav_bytes(300 if x == "A" else 700)),
        }
        for sid, (name, modality, camera, data) in files.items():
            (self.tmp / name).write_bytes(data)
            db_manager.save_source_record(sid, name, str(self.tmp / name), modality, camera_id=camera,
                                          sha256_hash=hashlib.sha256(data).hexdigest(), investigation_id=case)
        with db_manager.get_db_connection() as conn:
            conn.execute("UPDATE evidence_sources SET recorded_start = '2026-11-01T10:00:00', "
                         "processing_status = 'Processed' WHERE investigation_id = ? AND modality = 'CCTV'", (case,))
        rows = ((f"OBS-{x}1", "CCTV", f"SRC-{x}-CCTV1", f"CAM-{x}1", 1.0, "person", "T1", ""),
                (f"OBS-{x}2", "CCTV", f"SRC-{x}-CCTV2", f"CAM-{x}2", 3.0, "person", "T2", ""),
                (f"OBS-{x}3", "Audio", f"SRC-{x}-AUD1", f"MIC-{x}1", 2.0, "speech", "",
                 f"{upper}-SECRET-TRANSCRIPT a person with a backpack"))
        for oid, modality, sid, camera, t, obj, track, text in rows:
            db_manager.save_observation({
                "Observation ID": oid, "Modality": modality, "Source": files[sid][0], "Source ID": sid,
                "Camera ID": camera, "Timestamp": f"00:0{int(t)}", "Timestamp (seconds)": t, "Object": obj,
                "Track ID": track or "Not applicable", "Confidence": 0.9, "Bounding Box": "[1, 1, 20, 20]",
                "Observation": f"{upper}-OBSERVATION {obj} {camera}", "Original Transcript": text,
                "English Translation": text, "Review Status": "Pending"})

        forensic_store.create_examination({
            "exam_id": f"FX-TEST-{x}", "batch_id": f"BATCH-{x}", "context": "INVESTIGATE",
            "context_ref": f"SRC-{x}-CCTV1", "is_simulation": 0, "file_name": f"{word}_cam1.mp4",
            "file_path": str(self.tmp / f"{word}_cam1.mp4"), "file_size_bytes": 1,
            "sha256_at_intake": hashlib.sha256(files[f"SRC-{x}-CCTV1"][3]).hexdigest(), "status": "COMPLETED",
            "stage": "Done", "progress": 1.0, "engine_version": "test"})
        with db_manager.get_db_connection() as conn:
            conn.execute("UPDATE forensic_examinations SET assessment = 'NO_ANOMALY', hash_status = 'MATCH', "
                         "findings_count = 0 WHERE exam_id = ?", (f"FX-TEST-{x}",))

        db_manager.log_investigator_action(f"{upper}-AUDIT-ACTION", "Observation", f"OBS-{x}1", f"{upper}-AUDIT-DETAIL")
        db_manager.save_hybrid_reconstruction(
            {"recon_id": f"RECON-{upper}", "investigation_id": case, "title": f"{upper}-RECON-TITLE", "mode": "TEXT",
             "scene_type": "Room", "scene_config": {}, "narrative_text": f"{upper}-STORED-NARRATIVE"},
            [{"event_id": f"EV-{upper}-1", "evidence_id": f"OBS-{x}1", "action": f"{upper}-ACTION",
              "entity_label": "Person", "camera_id": f"CAM-{x}1", "timestamp_sec": 2.0, "time_label": "00:02"}])
        self._association(f"ASSOC-{x}", (f"SRC-{x}-CCTV1", "T1", f"CAM-{x}1"), (f"SRC-{x}-CCTV2", "T2", f"CAM-{x}2"))
        vector = np.zeros(512, dtype=np.float32)
        vector[0] = 1.0
        with db_manager.get_db_connection() as conn:
            for sid, track in ((f"SRC-{x}-CCTV1", "T1"), (f"SRC-{x}-CCTV2", "T2")):
                conn.execute("INSERT INTO track_embeddings (source_id, track_id, backbone, n_crops, raw_crops, vector, "
                             "created_at) VALUES (?, ?, ?, 1, 1, ?, 'now')", (sid, track, reid.DEFAULT_BACKBONE, vector.tobytes()))
        event_reconstruction.initialise_database()
        with event_reconstruction.get_connection() as conn:
            for n in (1, 2):
                conn.execute(
                    "INSERT INTO reconstructed_events (event_id, event_title, event_type, source, source_id, modality, "
                    "object_category, start_seconds, end_seconds, observation_count, average_confidence, "
                    "event_explanation, review_status, reviewer_notes, created_at, reviewed_at, active) "
                    "VALUES (?, ?, 'appearance', ?, ?, 'CCTV', 'person', 1.0, 2.0, 1, 0.9, ?, 'Pending', '', 'now', '', 1)",
                    (f"EVT-{x}{n}", f"{upper}-EVENT-{n}", f"{word}_cam{n}.mp4", f"SRC-{x}-CCTV{n}", f"{upper}-EVENT-WHY"))
        cross_modal_correlation.initialise_correlation_database()
        cross_modal_correlation.save_cross_modal_candidates([{
            "source_observation": f"OBS-{x}1", "target_observation": f"OBS-{x}3",
            "relationship_type": cross_modal_correlation.RELATIONSHIP_TYPES[0],
            "explanation": f"{upper}-RELATIONSHIP", "confidence": 0.5}])

    def _association(self, association_id, end_a, end_b):
        with db_manager.get_db_connection() as conn:
            conn.execute(
                "INSERT INTO track_associations (association_id, source_a, track_a, camera_a, source_b, track_b, "
                "camera_b, object_class, appearance_similarity, colour_similarity, backbone, time_order, "
                "time_gap_seconds, time_basis, transit_ok, band, reasoning, created_at, updated_at) "
                "VALUES (?, ?, ?, ?, ?, ?, ?, 'person', 0.9, NULL, 'test', 'unknown', NULL, 'none', NULL, "
                "'Needs review', 'seeded', 'now', 'now')", (association_id, *end_a, *end_b))

    # ------------------------------------------------------------ substitutes and recorders
    def _patch(self, target, name, value):
        patcher = patch.object(target, name, value)
        patcher.start()
        self.addCleanup(patcher.stop)

    def _unprocessed(self, files, state_key):
        seen = st.session_state.setdefault(state_key, set())
        return [f for f in self.queue.get(state_key, []) if f.file_id not in seen], seen

    def _patch_downloads(self):
        test, plain, method = self, st.download_button, DeltaGenerator.download_button

        def record_plain(label, data, *args, **kwargs):
            test.downloads.append((label, data, kwargs.get("file_name")))
            return plain(label, data, *args, **kwargs)

        def record_method(self_dg, label, data, *args, **kwargs):
            test.downloads.append((label, data, kwargs.get("file_name")))
            return method(self_dg, label, data, *args, **kwargs)

        self._patch(st, "download_button", record_plain)
        self._patch(DeltaGenerator, "download_button", record_method)

    def _patch_messages(self):
        """Record messages as they are drawn: a later rerun can erase them from the final screen."""
        test = self
        for level in ("warning", "error", "info"):
            original = getattr(st, level)

            def record(body, *args, _original=original, **kwargs):
                test.messages.append(str(body))
                return _original(body, *args, **kwargs)

            self._patch(st, level, record)

    # ------------------------------------------------------------ driving the app
    def open(self, page, case=None) -> AppTest:
        at = AppTest.from_file(str(ROOT / "app.py"), default_timeout=180)
        if case is not None:
            at.session_state["active_investigation_id"] = case
        at.run()
        at.switch_page(page).run()
        return at

    def select(self, at, case):
        at.session_state["active_investigation_id"] = case
        at.run()

    def choose(self, at, selector_key, case):
        box = at.selectbox(key=selector_key)
        box.set_value(next(o for o in box.options if o.startswith(case))).run()

    def active(self, at):
        return at.session_state["active_investigation_id"] if "active_investigation_id" in at.session_state else None

    @staticmethod
    def widget(seq, prefix):
        found = [w for w in seq if str(getattr(w, "key", "")).startswith(prefix)]
        if not found:
            raise AssertionError(f"no widget whose key starts with {prefix!r}")
        return found[0]

    @staticmethod
    def buttons(at, label):
        return [b for b in at.button if b.label == label]

    def no_errors(self, at):
        self.assertEqual([e.value.split("\n")[0] for e in at.exception], [])

    def shows(self, text, x, *needles):
        for needle in needles or (MARKS[x][0],):
            self.assertIn(needle, text, f"control: {needle!r} should be visible")

    def hides(self, text, *cases):
        for x in cases:
            for mark in MARKS[x]:
                self.assertNotIn(mark, text, f"leak: {mark!r} from case {x}")

    def rows(self, table, where="", args=()):
        with db_manager.get_db_connection() as conn:
            return [dict(r) for r in conn.execute(f"SELECT * FROM {table} {where}", args)]

    def source_cases(self, name):
        return [s["investigation_id"] for s in db_manager.get_all_sources() if s["source_name"] == name]


# ====================================================================== acceptance 1, 2, 3, 10, 13, 14
class SelectionStateTests(_Cases):
    # What each page must show for the selected case, so that "hidden" assertions mean something.
    CONTROL = {UPLOAD: "cam1.mp4", INTEGRITY: "cam1.mp4", RECON: "-RECON-TITLE", REPORTS: "_cam1.mp4",
               DASHBOARD: "_cam1.mp4"}

    def test_every_page_follows_the_case_a_to_b_and_back(self):
        for page in PAGES:
            with self.subTest(page=page):
                at = self.open(page, self.a)
                for case, mine, other in ((self.a, "A", "B"), (self.b, "B", "A"), (self.a, "A", "B")):
                    self.select(at, case)
                    self.no_errors(at)
                    screen = _screen(at)
                    word = "alpha" if mine == "A" else "beta"
                    control = self.CONTROL[page]
                    needle = (word.upper() if control.startswith("-") else word) + (
                        control if control.startswith(("-", "_")) else "_" + control)
                    self.shows(screen, mine, needle)
                    self.hides(screen, other)

    def test_empty_investigation_shows_no_other_evidence(self):
        for page in PAGES:
            with self.subTest(page=page):
                at = self.open(page, self.c)
                self.no_errors(at)
                self.hides(_screen(at), "A", "B")
                self.assertEqual(self.active(at), self.c)
        self.assertEqual([d for d in self.downloads if "observations" in d[0].lower() or "PDF" in d[0]], [])

    def test_no_selection_and_invalid_and_deleted_ids_show_nothing_and_pick_nothing(self):
        deleted = db_manager.create_investigation("Incident Deleted")["investigation_id"]
        with db_manager.get_db_connection() as conn:
            conn.execute("DELETE FROM investigations WHERE investigation_id = ?", (deleted,))
        before = (len(db_manager.get_all_sources()), len(self.rows("hybrid_reconstructions")))
        for page in PAGES:
            for state in (None, "INV-DOES-NOT-EXIST", "", "   ", deleted):
                with self.subTest(page=page, selection=state):
                    self.downloads.clear()
                    at = self.open(page, state)
                    self.no_errors(at)
                    self.hides(_screen(at), "A", "B")
                    self.assertEqual(_sidebar_card(at)[0], "NO ACTIVE CASE")
                    self.assertEqual(self.active(at), state, "the page must not choose an investigation")
                    self.assertEqual(len(at.get("file_uploader")), 0, "no upload without a valid case")
                    self.assertEqual([d for d in self.downloads if "observations" in d[0].lower() or "PDF" in d[0]], [])
        self.assertEqual((len(db_manager.get_all_sources()), len(self.rows("hybrid_reconstructions"))), before)

    def test_incident_selector_starts_empty_and_never_falls_back(self):
        self.assertIsNotNone(db_manager.get_investigation(HQ), "control: the old default case exists")
        at = self.open(RECON)
        box = at.selectbox(key="h3d_case_pick")
        self.assertTrue(any(o.startswith(HQ) for o in box.options), "control: it could have been preselected")
        self.assertIsNone(box.value)
        self.assertIsNone(self.active(at))
        self.choose(at, "h3d_case_pick", self.a)           # control: a real choice unlocks the page
        self.assertEqual(self.active(at), self.a)
        self.shows(_screen(at), "A", "ALPHA-RECON-TITLE")

    def test_one_rerun_after_changing_the_incident_selector_shows_one_case_only(self):
        at = self.open(RECON, self.a)
        self.shows(_screen(at), "A", "CAM-A1", "ALPHA-RECON-TITLE")
        self.choose(at, "h3d_case_pick", self.b)            # exactly one run
        self.no_errors(at)
        screen = _screen(at)
        self.shows(screen, "B", "CAM-B1", "BETA-RECON-TITLE")
        self.hides(screen, "A")
        self.assertEqual(_sidebar_card(at)[0], self.b)


# ====================================================================== acceptance 4, 5, 6
class EvidenceUploadAndExamTests(_Cases):
    def upload(self, at, state_key, *uploads):
        self.queue[state_key] = list(uploads)
        at.run()
        self.queue.clear()
        FX.drain()
        at.run()

    def upload_under_a(self):
        data = video_bytes(self.tmp, "make.mp4", 90)
        at = self.open(UPLOAD, self.a)
        self.upload(at, "_seen_cctv_uploads", Upload("alpha_uploaded.mp4", data, "f1"))
        self.no_errors(at)
        source = next(s for s in db_manager.get_all_sources() if s["source_name"] == "alpha_uploaded.mp4")
        exam = self.rows("forensic_examinations", "WHERE context_ref = ?", (source["source_id"],))[0]
        return at, data, source, exam

    def test_exam_panel_does_not_follow_you_to_another_case(self):
        at, _, source, exam = self.upload_under_a()
        self.shows(_screen(at), "A", "alpha_uploaded.mp4", exam["exam_id"])
        self.assertTrue(self.buttons(at, "Save review"), "control: review controls exist under the owning case")
        self.choose(at, "ev_lib_case_pick", self.b)
        screen = _screen(at)
        self.assertNotIn(exam["exam_id"], screen)
        self.assertNotIn("alpha_uploaded.mp4", screen)
        for label in ("Save review", "Re-verify SHA-256 now", "Create PDF report"):
            self.assertEqual(self.buttons(at, label), [], label)
        self.choose(at, "ev_lib_case_pick", self.a)
        self.shows(_screen(at), "A", exam["exam_id"])

    def test_a_review_button_drawn_for_one_case_cannot_write_after_switching(self):
        at, data, _, exam = self.upload_under_a()
        before = forensic_store.get_examination(exam["exam_id"])
        for n, label in enumerate(("Save review", "Re-verify SHA-256 now", "Create PDF report")):
            with self.subTest(button=label):
                at = self.open(UPLOAD, self.a)
                self.upload(at, "_seen_cctv_uploads", Upload(f"alpha_again{n}.mp4", data, f"s{n}"))
                button = self.buttons(at, label)[0]      # drawn while case A was selected
                at.session_state["active_investigation_id"] = self.b
                self.downloads.clear()
                button.click().run()
                self.assertEqual(forensic_store.get_examination(exam["exam_id"]), before)
                self.assertEqual([d for d in self.downloads if "PDF" in d[0]], [])
                self.assertNotIn(exam["exam_id"], _screen(at))

    def test_duplicate_from_another_case_reveals_nothing_and_changes_nothing(self):
        _, data, source, exam = self.upload_under_a()
        exams_before = len(self.rows("forensic_examinations"))
        sources_before = len(db_manager.get_all_sources())
        self.messages.clear()
        at = self.open(UPLOAD, self.b)
        self.upload(at, "_seen_cctv_uploads", Upload("beta_renamed_copy.mp4", data, "f2"))
        said = [m for m in self.messages if "already registered" in m]
        self.assertTrue(said, "control: the duplicate was reported")
        for secret in (self.a, "alpha_uploaded.mp4", source["camera_id"], source["source_id"], exam["exam_id"]):
            self.assertFalse(any(secret in m for m in said), f"duplicate message discloses {secret}")
        screen = _screen(at)
        self.assertNotIn(exam["exam_id"], screen)
        self.assertNotIn("alpha_uploaded.mp4", screen)
        self.assertEqual(self.buttons(at, "Save review"), [])
        self.assertEqual(len(self.rows("forensic_examinations")), exams_before, "no exam queued on the other case")
        self.assertEqual(len(db_manager.get_all_sources()), sources_before)

    def test_duplicate_from_another_case_never_queues_an_exam_there(self):
        data = video_bytes(self.tmp, "make2.mp4", 33)
        sha = hashlib.sha256(data).hexdigest()
        db_manager.save_source_record(sha[:12], "alpha_unexamined.mp4", str(self.tmp / "make2.mp4"), "CCTV",
                                      camera_id="CAM-A9", sha256_hash=sha, investigation_id=self.a)
        before = len(self.rows("forensic_examinations"))
        result = intake.register_upload(Upload("again.mp4", data, "f9"), "CCTV", investigation_id=self.b)
        FX.drain()
        self.assertEqual((result.status, result.exam_id, result.source), ("duplicate", None, None))
        self.assertEqual(len(self.rows("forensic_examinations")), before)

    def test_duplicate_inside_the_same_case_still_shows_its_examination(self):
        at, data, _, exam = self.upload_under_a()
        again = self.open(UPLOAD, self.a)
        self.upload(again, "_seen_cctv_uploads", Upload("alpha_again.mp4", data, "f3"))
        self.shows(_screen(again), "A", exam["exam_id"])

    def test_intake_registers_nothing_without_a_valid_case(self):
        before = (len(db_manager.get_all_sources()), len(list(intake.UPLOAD_DIR.iterdir())))
        for n, kwargs in enumerate(({}, {"investigation_id": ""}, {"investigation_id": "INV-DOES-NOT-EXIST"})):
            for modality, data in (("CCTV", video_bytes(self.tmp, "m3.mp4", 70)), ("Photo", png_bytes(91)),
                                   ("Audio", wav_bytes(440))):
                with self.subTest(kwargs=kwargs, modality=modality):
                    result = intake.register_upload(Upload(f"orphan{n}.{modality}", data, "o"), modality, **kwargs)
                    self.assertEqual(result.status, "error")
        FX.drain()
        self.assertEqual((len(db_manager.get_all_sources()), len(list(intake.UPLOAD_DIR.iterdir()))), before)

    def _assert_all_three_filed_under(self, names, case):
        for name in names:
            self.assertEqual(self.source_cases(name), [case], name)
        photo = next(s for s in db_manager.get_all_sources() if s["source_name"] == names[1])
        for report in db_manager.get_image_forensic_reports(source_id=photo["source_id"]):
            self.assertEqual(report["investigation_id"], case)
        audio = next(s for s in db_manager.get_all_sources() if s["source_name"] == names[2])
        for event in (e for e in db_manager.get_acoustic_events() if e.get("source_id") == audio["source_id"]):
            self.assertEqual(event["investigation_id"], case)

    def test_forensic_integrity_uploads_go_to_the_selected_case(self):
        names = ("beta_new.mp4", "beta_new.png", "beta_new.wav")
        at = self.open(INTEGRITY, self.b)
        self.queue = {"_seen_fx_uploads": [Upload(names[0], video_bytes(self.tmp, "n.mp4", 11), "u1")],
                      "_seen_fx_img_uploads": [Upload(names[1], png_bytes(17), "u2")],
                      "_seen_fx_aud_uploads": [Upload(names[2], wav_bytes(523), "u3")]}
        for _ in range(3):           # each tab registers its file and reruns the page
            at.run()
        self.queue = {}
        FX.drain()
        at.run()
        self.no_errors(at)
        self._assert_all_three_filed_under(names, self.b)
        photo = next(s for s in db_manager.get_all_sources() if s["source_name"] == names[1])
        self.assertTrue(db_manager.get_image_forensic_reports(source_id=photo["source_id"]),
                        "control: the image audit ran")

    def test_evidence_upload_uploads_go_to_the_selected_case(self):
        names = ("beta_ev.mp4", "beta_ev.png", "beta_ev.wav")
        at = self.open(UPLOAD, self.b)
        for key, upload in (("_seen_cctv_uploads", Upload(names[0], video_bytes(self.tmp, "e.mp4", 13), "v1")),
                            ("_seen_photo_uploads", Upload(names[1], png_bytes(19), "v2")),
                            ("_seen_audio_uploads", Upload(names[2], wav_bytes(587), "v3"))):
            self.upload(at, key, upload)
        self._assert_all_three_filed_under(names, self.b)

    def test_per_source_audits_are_filed_under_the_sources_case(self):
        at = self.open(UPLOAD, self.b)
        at.button(key="btn_img_fx_SRC-B-PHOTO1").click().run()
        reports = db_manager.get_image_forensic_reports(source_id="SRC-B-PHOTO1")
        self.assertEqual([r["investigation_id"] for r in reports], [self.b])
        # Callers that pass no case at all (the Acoustic Forensics page) also get the source's case.
        image_forensics.run_image_forensic_audit(str(self.tmp / "alpha_photo.png"), "SRC-A-PHOTO1")
        self.assertEqual({r["investigation_id"] for r in db_manager.get_image_forensic_reports(source_id="SRC-A-PHOTO1")},
                         {self.a})
        acoustic_forensics.run_acoustic_forensic_audit(str(self.tmp / "beta_audio.wav"), "SRC-B-AUD1")
        filed = {e["investigation_id"] for e in db_manager.get_acoustic_events() if e.get("source_id") == "SRC-B-AUD1"}
        self.assertTrue(filed, "control: acoustic events were produced")
        self.assertEqual(filed, {self.b})


# ====================================================================== acceptance 7, 12
class NarrativeAndCreateCaseTests(_Cases):
    def saved_narratives(self):
        logs = db_manager.get_audit_logs(limit=None)
        return [(r.entity_id, r.details) for r in logs[logs["action"] == "Saved Written Narrative"].itertuples()]

    def box(self, at, prefix):
        return self.widget(at.text_area, prefix)

    def test_drafts_stay_with_their_case_and_return(self):
        for save_first in (True, False):
            with self.subTest(saved_before_switching=save_first):
                text = f"ALPHA-NARRATIVE saved={save_first}"
                at = self.open(UPLOAD, self.a)
                self.box(at, "ev_narr_txt").set_value(text).run()
                if save_first:
                    at.button(key="btn_save_ev_narr").click().run()
                self.choose(at, "ev_lib_case_pick", self.b)
                self.assertEqual(self.box(at, "ev_narr_txt").value, "")
                at.button(key="btn_save_ev_narr").click().run()
                self.assertEqual({case for case, d in self.saved_narratives() if d == text},
                                 {self.a} if save_first else set())
                self.choose(at, "ev_lib_case_pick", self.a)
                self.assertEqual(self.box(at, "ev_narr_txt").value, text, "the draft returns with its case")

    def test_saved_narrative_reaches_only_its_own_3d_box_and_is_saved_there(self):
        at = self.open(UPLOAD, self.a)
        self.box(at, "ev_narr_txt").set_value("ALPHA-NARRATIVE a person entered").run()
        at.button(key="btn_save_ev_narr").click().run()
        self.choose(at, "ev_lib_case_pick", self.b)
        at.switch_page(RECON).run()
        self.assertEqual(self.box(at, "h3d_text_input").value, "")
        self.assertNotIn("ALPHA-NARRATIVE", _screen(at))
        self.choose(at, "h3d_case_pick", self.a)
        self.assertEqual(self.box(at, "h3d_text_input").value, "ALPHA-NARRATIVE a person entered")

    def test_example_story_is_never_stored_or_carried(self):
        at = self.open(RECON, self.b)
        self.assertEqual(self.box(at, "h3d_text_input").value, "")
        for key in ("h3d_narrative_text", "case_narratives", "case_drafts", f"h3d_text_input_{self.b}"):
            if key in at.session_state:
                self.assertNotIn("10:30 PM", str(at.session_state[key]), key)
        at.switch_page(UPLOAD).run()
        self.assertEqual(self.box(at, "ev_narr_txt").value, "")
        before = len(self.rows("hybrid_reconstructions"))
        at.switch_page(RECON).run()
        at.button(key="h3d_btn_generate").click().run()
        self.assertEqual(len(self.rows("hybrid_reconstructions")), before, "an empty form creates nothing")

    def test_incident_question_stays_with_its_case(self):
        at = self.open(RECON, self.a)
        self.widget(at.text_input, "ir_question").set_value("ALPHA-QUESTION person")
        self.buttons(at, "Reconstruct")[0].click().run()
        self.assertIn("How the question was interpreted", _screen(at), "control: the question was answered")
        self.choose(at, "h3d_case_pick", self.b)
        self.assertEqual(self.widget(at.text_input, "ir_question").value, "")
        self.assertNotIn("How the question was interpreted", _screen(at), "A's answer must not carry over")
        self.assertNotIn("ALPHA-QUESTION", _screen(at))
        self.choose(at, "h3d_case_pick", self.a)
        self.assertEqual(self.widget(at.text_input, "ir_question").value, "ALPHA-QUESTION person")

    def test_create_case_stores_every_field(self):
        at = self.open(UPLOAD)
        at.text_input(key="ev_new_case_title").set_value("Storefront Break-In")
        at.text_input(key="ev_new_case_num").set_value("CR-2026-1002")
        before = {i["investigation_id"] for i in db_manager.get_investigations()}
        at.button(key="btn_create_case").click().run()
        new = [i for i in db_manager.get_investigations() if i["investigation_id"] not in before]
        self.assertEqual(len(new), 1)
        row = new[0]
        self.assertRegex(row["investigation_id"], r"^INV-\d{8}-\d{6}-[0-9A-F]{4}$")
        self.assertEqual((row["title"], row["case_number"], row["lead_investigator"], row["description"], row["status"]),
                         ("Storefront Break-In", "CR-2026-1002", "Senior Digital Forensics Detective", "", "Active"))
        self.assertEqual(self.active(at), row["investigation_id"])
        logged = db_manager.get_audit_logs(limit=None)
        created = logged[(logged["action"] == "Created Investigation Case") & (logged["entity_id"] == row["investigation_id"])]
        self.assertEqual(list(created["details"]), ["Title: Storefront Break-In (CR-2026-1002)"])


# ====================================================================== acceptance 8
class ReportIsolationTests(_Cases):
    FORM = (("txt_rep_title", "ALPHA-TITLE"), ("txt_rep_id", "ALPHA-REFERENCE"), ("txt_rep_officer", "ALPHA-OFFICER"),
            ("txt_rep_notes", "ALPHA-SUMMARY"))

    def field(self, at, prefix):
        return self.widget(list(at.text_input) + list(at.text_area), prefix)

    def fill(self, at, values):
        for prefix, value in values:
            self.field(at, prefix).set_value(value)
        at.run()

    def generate(self, at):
        captured = []
        real = report_generator.generate_pdf_report

        def spy(**kwargs):
            captured.append(kwargs)
            kwargs["_path"] = real(**{k: v for k, v in kwargs.items() if not k.startswith("_")})
            return kwargs["_path"]

        with patch.object(report_generator, "generate_pdf_report", spy):
            at.button(key="btn_gen_pdf_report").click().run()
        self.no_errors(at)
        self.assertEqual(len(captured), 1, "control: a report was generated")
        return captured[0]

    def offered(self, label_start):
        return [d for d in self.downloads if d[0].startswith(label_start)]

    def test_pdf_form_export_and_summaries_stay_with_their_case(self):
        db_manager.record_graph_relationship("OBS-A1", "OBS-A2", "SAME_ENTITY_CANDIDATE", "ALPHA-GRAPH-LINK", 0.5, "Approved")
        at = self.open(REPORTS, self.a)
        self.fill(at, self.FORM)
        sent_a = self.generate(at)
        pdf_a = Path(sent_a["_path"]).read_bytes()
        self.assertIn(b"ALPHA-AUDIT-DETAIL", pdf_a, "control: the case's own audit entry is in its report")
        csv_a = self.offered("Export")[-1][1]
        self.assertIn(b"ALPHA-SECRET-TRANSCRIPT", csv_a, "control")
        for foreign in (b"BETA-", b"OBS-B", b"CAM-B", b"beta_cam", b"SRC-B-", self.b.encode()):
            self.assertNotIn(foreign, pdf_a)
            self.assertNotIn(foreign, csv_a)

        self.downloads.clear()
        self.select(at, self.b)
        self.assertEqual(self.offered("Download PDF"), [], "case A's PDF must not be offered under B")
        for prefix, _ in self.FORM:
            self.assertEqual(self.field(at, prefix).value, "", prefix)
        csv_b = self.offered("Export")[-1][1]
        self.assertIn(b"OBS-B1", csv_b, "control")
        for foreign in (b"OBS-A", b"ALPHA-", b"alpha_"):
            self.assertNotIn(foreign, csv_b)
        screen = _screen(at)
        self.shows(screen, "B", "beta_cam1.mp4")
        self.hides(screen, "A")

        self.fill(at, (("txt_rep_title", "BETA-TITLE"), ("txt_rep_id", "BETA-REFERENCE"), ("txt_rep_officer", "BETA-O")))
        sent_b = self.generate(at)
        pdf_b = Path(sent_b["_path"]).read_bytes()
        self.assertIn(b"BETA-AUDIT-DETAIL", pdf_b, "control")
        self.assertIn(b"maybeincomplete", pdf_text(pdf_b), "the PDF says the audit trail may be incomplete")
        for key in ("sources", "observations_df", "events_df", "audit_logs_df", "evidence_graph", "notes"):
            value = sent_b[key]
            text = str(list(value.graph.nodes(data=True)) + list(value.graph.edges(data=True))) if key == "evidence_graph" \
                else value.to_csv() if hasattr(value, "to_csv") else str(value)
            for foreign in ("ALPHA-", "OBS-A", "CAM-A", "alpha_", "SRC-A-", "EVT-A", self.a):
                self.assertNotIn(foreign, text, f"report input {key} contains {foreign}")
        for foreign in (b"ALPHA-", b"OBS-A", b"CAM-A", b"alpha_", b"SRC-A-", b"EVT-A", self.a.encode()):
            self.assertNotIn(foreign, pdf_b, f"case B PDF contains {foreign!r}")
            self.assertNotIn(foreign, pdf_text(pdf_b), f"case B PDF contains {foreign!r} across a line break")
        self.assertIn(b"BETA-AUDIT-DETAIL", pdf_text(pdf_b), "control for the wrapped-text search")

        self.downloads.clear()
        self.select(at, self.a)
        self.assertEqual([d[2] for d in self.offered("Download PDF")], [Path(sent_a["_path"]).name])
        self.assertEqual(self.field(at, "txt_rep_title").value, "ALPHA-TITLE", "the form returns with its case")

    def test_audit_input_leaves_out_unattributable_and_cross_referencing_entries(self):
        db_manager.log_investigator_action("Note", "Observation", "OBS-B1", f"BETA-NOTE copied from {self.a}")
        db_manager.log_investigator_action("Note", "Observation", "OBS-B2", "BETA-NOTE about SRC-A-CCTV1")
        db_manager.log_investigator_action("Generated PDF report", "Report", "CR-FREE-TEXT", "ALPHA-OLD-REPORT.pdf")
        db_manager.log_investigator_action("Cryptographic integrity audit", "EvidenceSource", "ALL", "ALPHA-GLOBAL")
        at = self.open(REPORTS, self.b)
        self.fill(at, (("txt_rep_title", "T"), ("txt_rep_id", "R"), ("txt_rep_officer", "O")))
        details = " | ".join(self.generate(at)["audit_logs_df"]["details"].astype(str))
        self.assertIn("BETA-AUDIT-DETAIL", details, "control")
        for excluded in ("BETA-NOTE", "ALPHA-OLD-REPORT", "ALPHA-GLOBAL", "ALPHA-AUDIT-DETAIL"):
            self.assertNotIn(excluded, details)


# ====================================================================== acceptance 9, 10
class ReconstructionTests(_Cases):
    def saved_since(self, before):
        return [r for r in self.rows("hybrid_reconstructions") if r["recon_id"] not in before]

    def ids(self):
        return {r["recon_id"] for r in self.rows("hybrid_reconstructions")}

    def test_sessions_events_transcripts_and_reviews_are_case_scoped(self):
        at = self.open(RECON, self.a)
        screen = _screen(at)
        self.shows(screen, "A", "ALPHA-RECON-TITLE", "ALPHA-ACTION", "ALPHA-SECRET-TRANSCRIPT")
        self.select(at, self.b)
        screen = _screen(at)
        self.shows(screen, "B", "BETA-RECON-TITLE", "BETA-ACTION", "BETA-SECRET-TRANSCRIPT")
        self.hides(screen, "A")
        options = self.widget(at.selectbox, "h3d_session_pick").options
        self.assertEqual(len(options), 1)
        self.widget(at.button, "h3d_app_EV-BETA-1").click().run()       # control: own review works
        self.assertEqual(db_manager.get_hybrid_events("RECON-BETA")[0]["review_status"], "Approved")
        self.assertEqual(db_manager.get_hybrid_events("RECON-ALPHA")[0]["review_status"], "Pending")

    def test_review_of_another_cases_event_is_refused(self):
        for event_id, recon_id in (("EV-ALPHA-1", "RECON-ALPHA"), ("EV-ALPHA-1", "RECON-BETA")):
            with self.assertRaises(ValueError):
                db_manager.review_hybrid_event(event_id, recon_id, "APPROVE", "x", investigation_id=self.b)
        self.assertEqual(db_manager.get_hybrid_events("RECON-ALPHA")[0]["review_status"], "Pending")
        self.assertEqual(db_manager.get_hybrid_event_reviews("RECON-ALPHA"), [])

    def test_generate_saves_to_the_selected_case(self):
        at = self.open(RECON, self.b)
        self.widget(at.text_area, "h3d_text_input").set_value("A person entered through the rear entrance.").run()
        before = self.ids()
        at.button(key="h3d_btn_generate").click().run()
        self.no_errors(at)
        self.assertEqual([r["investigation_id"] for r in self.saved_since(before)], [self.b])

    def test_demo_loader_saves_to_the_selected_case(self):
        at = self.open(RECON, self.b)
        before = self.ids()
        at.button(key="h3d_btn_load_demo").click().run()
        self.assertEqual([r["investigation_id"] for r in self.saved_since(before)], [self.b])

    def test_extracted_events_do_not_move_to_another_case(self):
        at = self.open(RECON, self.a)
        picker = self.widget(at.multiselect, f"h3d_cctv_pick_{self.a}")
        picker.set_value([next(o for o in picker.options if "SRC-A-CCTV1" in o)]).run()
        at.button(key="h3d_btn_cctv").click().run()
        self.assertTrue(self.widget(at.checkbox, "h3d_inc_cctv"), "control")
        self.assertIn("Extracted CCTV Events", " ".join(e.label for e in at.expander), "control")
        self.choose(at, "h3d_case_pick", self.b)
        self.assertNotIn("Extracted CCTV Events", " ".join(e.label for e in at.expander))
        self.widget(at.checkbox, "h3d_inc_cctv").check().run()
        self.widget(at.text_area, "h3d_text_input").set_value("A person walked to the table.").run()
        before = self.ids()
        at.button(key="h3d_btn_generate").click().run()
        new = self.saved_since(before)
        self.assertEqual([r["investigation_id"] for r in new], [self.b])
        for event in db_manager.get_hybrid_events(new[0]["recon_id"]):
            self.assertFalse(str(event["camera_id"]).startswith("CAM-A"), event)
            self.assertFalse(str(event["evidence_id"]).startswith("OBS-A"), event)

    def test_a_session_citing_another_cases_evidence_is_not_shown(self):
        with db_manager.get_db_connection() as conn:      # a record filed wrongly before isolation
            conn.execute("UPDATE hybrid_events SET evidence_id = 'OBS-A1' WHERE recon_id = 'RECON-BETA'")
        at = self.open(RECON, self.b)
        screen = _screen(at)
        self.assertIn("cites evidence from another investigation", screen)
        self.assertNotIn("BETA-ACTION", screen)
        self.assertEqual([b for b in at.button if str(b.key).startswith("h3d_app_")], [])

    def test_save_guards(self):
        event = [{"event_id": "EV-G1", "evidence_id": "OBS-B1", "timestamp_sec": 1.0}]
        for recon, events in (({"title": "no case"}, event),
                              ({"investigation_id": "INV-DOES-NOT-EXIST"}, event),
                              ({"investigation_id": self.a}, event),                          # cites B's evidence
                              ({"investigation_id": self.b, "recon_id": "RECON-ALPHA"}, [])):  # takes over A's
            with self.subTest(recon=recon):
                with self.assertRaises(ValueError):
                    db_manager.save_hybrid_reconstruction(recon, events)
        self.assertEqual(self.rows("hybrid_reconstructions", "WHERE recon_id = 'RECON-ALPHA'")[0]["investigation_id"], self.a)
        self.assertEqual(len(db_manager.get_hybrid_events("RECON-ALPHA")), 1)
        saved = db_manager.save_hybrid_reconstruction({"investigation_id": self.b}, event)      # control
        self.assertEqual(self.rows("hybrid_reconstructions", "WHERE recon_id = ?", (saved,))[0]["investigation_id"], self.b)

    def test_evidence_3d_never_lists_other_cases_recordings_or_scenes(self):
        for recon_id, sources in (("RECON3D-ALPHAONLY", ["SRC-A-CCTV1"]), ("RECON3D-MIXED", ["SRC-A-CCTV1", "SRC-B-CCTV1"]),
                                  ("RECON3D-UNKNOWN", [])):
            for suffix, text in ((".stats.json", "{}"), (".glb", "glb"),
                                 (".spec.json", '{"provenance": {"sources": %s}}' % str(sources).replace("'", '"'))):
                (BSC.SCENES_DIR / f"{recon_id}{suffix}").write_text(text, encoding="utf-8")
        from ui.views import reconstruction_3d_view as view

        listed = lambda case: sorted(c["recon_id"] for c in view._compiled_for_case(
            {s["source_id"] for s in db_manager.get_sources_for_case(case, exclude_test=False)}))
        self.assertEqual(len(BSC.list_compiled()), 3, "control")
        self.assertEqual(listed(self.a), ["RECON3D-ALPHAONLY"])
        self.assertEqual(listed(self.b), [])
        self.assertEqual(listed(self.c), [])

    def test_empty_case_offers_no_recordings_in_evidence_3d(self):
        at = self.open(RECON, self.b)
        control = self.widget(at.multiselect, "r3d_sources").options
        self.assertTrue(control and all("SRC-B-" in o for o in control), control)
        self.select(at, self.c)
        self.no_errors(at)
        self.assertEqual([m for m in at.multiselect if str(m.key).startswith("r3d_sources")], [])
        self.hides(_screen(at), "A", "B")

    def test_calibration_is_not_applied_through_a_shared_camera_id(self):
        with db_manager.get_db_connection() as conn:
            conn.execute("UPDATE evidence_sources SET camera_id = 'SHARED' WHERE source_id IN ('SRC-A-CCTV1', 'SRC-B-CCTV1')")
        square = [[0, 0], [10, 0], [10, 10], [0, 10]]
        calibration.save_calibration("SHARED", square, [[0, 0], [1, 0], [1, 1], [0, 1]], (64, 48), source_id="SRC-A-CCTV1")
        at = self.open(RECON, self.b)                       # what the page does, first
        camera = self.widget(at.selectbox, "r3d_cal_cam")
        camera.set_value(next(o for o in camera.options if o.startswith("SHARED"))).run()
        self.assertTrue(at.button(key="r3d_cal_save").disabled, "must not overwrite the other case's calibration")
        self.assertEqual([b for b in at.button if b.key == "r3d_cal_del"], [], "nor remove it")
        self.assertIn("recorded for another investigation", _screen(at))
        src = {x: [db_manager.get_source_by_id(f"SRC-{x}-CCTV1")] for x in "AB"}
        self.assertIn("SHARED", scene_spec.usable_calibrations(src["A"]), "control")
        self.assertNotIn("SHARED", scene_spec.usable_calibrations(src["B"]))

    def _compiled_scene_for_a(self):
        """A real spec for case A's recordings, with placeholder compile outputs (Blender is not run)."""
        spec = scene_spec.build_spec(["SRC-A-CCTV1", "SRC-A-CCTV2"], quality="draft", title="ALPHA-SCENE")
        base = BSC.SCENES_DIR / spec["recon_id"]
        Path(f"{base}.spec.json").write_text(json.dumps(spec, default=str), encoding="utf-8")
        Path(f"{base}.stats.json").write_text('{"title": "ALPHA-SCENE", "quality": "draft", "wall_s": 0}', encoding="utf-8")
        Path(f"{base}.glb").write_bytes(b"glTF-placeholder")
        return spec["recon_id"]

    def test_page_lists_a_compiled_3d_scene_only_under_its_own_case(self):
        recon_id = self._compiled_scene_for_a()
        scenes = lambda at: [o for w in at.selectbox if str(w.key).startswith("r3d_pick") for o in w.options]
        at = self.open(RECON, self.a)
        self.assertTrue(any(recon_id in o for o in scenes(at)), "control: listed under its own case")
        for case in (self.b, self.c):
            with self.subTest(case=case):
                at = self.open(RECON, case)
                self.assertEqual([o for o in scenes(at) if recon_id in o], [])
                self.assertNotIn(recon_id, _screen(at))

    def test_a_3d_review_button_drawn_for_one_case_cannot_write_after_switching(self):
        for label in ("h3d_app_", "h3d_rej_", "h3d_flg_", "h3d_req_"):
            with self.subTest(button=label):
                at = self.open(RECON, self.a)
                button = self.widget(at.button, label)
                at.session_state["active_investigation_id"] = self.b
                button.click().run()
                self.assertEqual(db_manager.get_hybrid_events("RECON-ALPHA")[0]["review_status"], "Pending")
                self.assertEqual(db_manager.get_hybrid_event_reviews("RECON-ALPHA"), [])
                self.assertEqual(self.active(at), self.b, "a stale widget must not change the selection back")

    def test_correlation_review_buttons_drawn_for_one_case_cannot_write_after_switching(self):
        relationship = lambda: next(r for r in cross_modal_correlation.get_cross_modal_relationships()
                                    if r["source_observation"] == "OBS-A1")
        at = self.open(RECON, self.a)
        save = self.buttons(at, "Save decision")[0]
        next(w for w in at.selectbox if w.label == "Decision").set_value("Rejected")
        at.session_state["active_investigation_id"] = self.b
        save.click().run()
        self.assertEqual(self.rows("track_associations", "WHERE association_id = 'ASSOC-A'")[0]["review_status"], "Pending")
        at = self.open(RECON, self.a)
        self.widget(at.text_input, "cross_modal_reviewer").set_value("Self-declared name")
        self.widget(at.selectbox, "cross_modal_decision").set_value("Rejected")
        save = self.widget(at.button, "save_cross_modal_review")
        at.session_state["active_investigation_id"] = self.b
        save.click().run()
        self.assertEqual(relationship()["status"], "Pending")


# ====================================================================== acceptance 11 and correlation tabs
class CrossCaseLinkTests(_Cases):
    def spans(self, pairs):
        return [p for p in pairs if db_manager.records_span_cases(*p)] if hasattr(db_manager, "records_span_cases") \
            else [p for p in pairs if len({re.search(r"-([AB])", str(i)).group(1) for i in p}) > 1]

    def master_links(self):
        return [(r["source_observation"], r["target_observation"]) for r in self.rows("graph_relationships")]

    def test_sighting_comparison_offers_and_records_one_case_only(self):
        at = self.open(RECON, self.b)
        for prefix in ("sb_choice_sighting_a", "sb_choice_sighting_b"):
            options = self.widget(at.selectbox, prefix).options
            self.assertTrue(any("CAM-B" in o for o in options), "control")
            self.assertFalse(any("CAM-A" in o for o in options), options)
        self.widget(at.button, "btn_save_sighting_link").click().run()
        links = self.master_links()
        self.assertEqual(len(links), 1, "control: an in-case link can be recorded")
        self.assertTrue(all(i.startswith("OBS-B") for i in links[0]), links)

    def test_cross_case_link_cannot_be_recorded(self):
        for status in ("Approved", "Pending", "Rejected"):
            with self.assertRaises(ValueError):
                db_manager.record_graph_relationship("OBS-A1", "OBS-B1", "SAME_ENTITY_CANDIDATE", status=status)
        self.assertEqual(self.master_links(), [])

    def test_find_associations_stays_inside_the_case_and_leaves_other_proposals_alone(self):
        before = {r["association_id"]: r for r in self.rows("track_associations")}
        at = self.open(RECON, self.b)
        at.button(key="btn_assoc_generate").click().run()
        self.no_errors(at)
        after = {r["association_id"]: r for r in self.rows("track_associations")}
        new = [r for k, r in after.items() if k not in before]
        self.assertTrue(new, "control: an in-case proposal was generated")
        for row in new:
            self.assertTrue(row["source_a"].startswith("SRC-B-") and row["source_b"].startswith("SRC-B-"), row)
        for key in ("ASSOC-A", "ASSOC-CROSS"):
            self.assertEqual(after.get(key), before[key], f"{key} must not be changed or removed from another case")

    def test_event_level_links_stay_inside_the_case(self):
        at = self.open(RECON, self.b)
        self.buttons(at, "Find potentially related events")[0].click().run()
        self.no_errors(at)
        links = cross_camera_linking.get_links(active_events_only=False, investigation_id=self.b)
        self.assertTrue(len(links), "control: an in-case link was generated")
        for row in links.itertuples():
            self.assertTrue(row.event_a.startswith("EVT-B") and row.event_b.startswith("EVT-B"), (row.event_a, row.event_b))

    def test_cross_modal_proposals_stay_inside_the_case(self):
        at = self.open(RECON, self.b)
        at.button(key="generate_cross_modal_relationships").click().run()
        self.no_errors(at)
        pairs = [(r["source_observation"], r["target_observation"])
                 for r in cross_modal_correlation.get_cross_modal_relationships()]
        self.assertTrue(any(a.startswith("OBS-B") for a, _ in pairs), "control")
        self.assertEqual(self.spans(pairs), [])
        self.hides(_screen(at), "A")

    def test_correlation_tabs_show_only_the_selected_case(self):
        db_manager.log_investigator_action("seed", "x", "x", "")
        for case, mine, other in ((self.a, "ASSOC-A", "ASSOC-B"), (self.b, "ASSOC-B", "ASSOC-A")):
            with self.subTest(case=case):
                at = self.open(RECON, case)
                proposals = self.widget(at.selectbox, "assoc_pick").options
                self.assertEqual(len(proposals), 1, proposals)
                links = self.widget(at.selectbox, "cross_modal_selected_relationship").options
                self.assertEqual(len(links), 1, links)
                self.assertIn(f"OBS-{mine[-1]}1", links[0])
                camera = self.widget(at.selectbox, "cross_camera_source").options
                self.assertTrue(camera and all(("alpha_" if mine[-1] == "A" else "beta_") in o for o in camera), camera)

    def test_entity_similarity_search_stays_inside_the_case(self):
        at = self.open(RECON, self.b)
        box = self.widget(at.selectbox, "ir_seq_pick")
        found = False
        for option in [o for o in box.options if "CAM-B" in o]:
            self.widget(at.selectbox, "ir_seq_pick").set_value(option).run()
            screen = _screen(at)
            found = found or "similarity 1.00" in screen
            self.hides(screen, "A")
        self.assertTrue(found, "control: the similarity search returned an in-case match")

    def test_approving_a_cross_case_proposal_is_refused(self):
        with self.assertRaises(ValueError):
            TA.review_association("ASSOC-CROSS", "Approved", "x")
        with cross_camera_linking.get_connection() as conn:
            cross_camera_linking.initialise_database()
        with cross_camera_linking.get_connection() as conn:
            conn.execute("INSERT INTO cross_camera_links (link_id, event_a, event_b, source_a, source_b, category, "
                         "event_a_time, event_b_time, time_gap_seconds, explanation, review_status, reviewer_notes, "
                         "created_at, updated_at) VALUES ('LINK-X', 'EVT-A1', 'EVT-B1', 'a', 'b', 'person', 't', 't', 0, "
                         "'x', 'Pending', '', 'now', 'now')")
        with self.assertRaises(ValueError):
            cross_camera_linking.review_link("LINK-X", "Approved", "x")
        with cross_modal_correlation.get_connection() as conn:
            conn.execute("INSERT INTO graph_relationships (relationship_id, source_observation, target_observation, "
                         "relationship_type, explanation, confidence, status, origin, reviewer_notes, reviewed_at) VALUES "
                         "('REL-X', 'OBS-A1', 'OBS-B1', ?, 'x', 0.5, 'Pending', 'seed', '', '')",
                         (cross_modal_correlation.RELATIONSHIP_TYPES[0],))
        with self.assertRaises(ValueError):
            cross_modal_correlation.review_cross_modal_relationship("REL-X", "Approved", "x")
        self.assertEqual(self.rows("track_associations", "WHERE association_id = 'ASSOC-CROSS'")[0]["review_status"], "Pending")
        with cross_camera_linking.get_connection() as conn:
            row = conn.execute("SELECT review_status FROM cross_camera_links WHERE link_id = 'LINK-X'").fetchone()
        self.assertEqual(row["review_status"], "Pending")

    def test_reviews_from_another_case_are_refused(self):
        relationship = next(r["relationship_id"] for r in cross_modal_correlation.get_cross_modal_relationships()
                            if r["source_observation"] == "OBS-A1")
        with self.assertRaises(ValueError):
            TA.review_association("ASSOC-A", "Rejected", "x", investigation_id=self.b)
        with self.assertRaises(ValueError):
            cross_modal_correlation.review_cross_modal_relationship(relationship, "Rejected", "x", investigation_id=self.b)
        TA.review_association("ASSOC-A", "Rejected", "own case", investigation_id=self.a)          # control
        self.assertTrue(cross_modal_correlation.review_cross_modal_relationship(
            relationship, "Rejected", "own case", investigation_id=self.a))


# ====================================================================== acceptance 8, 13, 14
class DashboardAndIntegrityTests(_Cases):
    def dashboard_steps(self, at_case):
        seen = []
        real = ui.components.workflow_strip
        with patch.object(ui.components, "workflow_strip", lambda steps: (seen.append(steps), real(steps))[1]):
            at = self.open(DASHBOARD, at_case)
        self.no_errors(at)
        return at, {name: value for name, value, *_ in seen[-1]}

    def test_dashboard_renders_with_case_specific_counts(self):
        db_manager.log_investigator_action("Generated PDF report", "Report", self.a, "ALPHA-REPORT.pdf")
        (report_generator.REPORTS_DIR / "someone_elses.pdf").write_bytes(b"%PDF")
        for case, expected_files, expected_reports, feeds in ((self.a, 4, 1, 2), (self.b, 4, 0, 2), (self.c, 0, 0, 0),
                                                             (None, 0, 0, 0), ("INV-DOES-NOT-EXIST", 0, 0, 0)):
            with self.subTest(case=case):
                at, steps = self.dashboard_steps(case)
                self.assertEqual((steps["Evidence"], steps["Reports"]), (expected_files, expected_reports))
                self.assertIn(f"({feeds} feed(s))", _screen(at))

    def test_dashboard_integrity_audit_does_not_follow_you(self):
        at = self.open(DASHBOARD, self.a)
        at.button(key="btn_run_integrity_audit").click().run()
        self.no_errors(at)
        self.assertIn("match registered hashes", _screen(at), "control")
        self.select(at, self.b)
        screen = _screen(at)
        self.assertNotIn("match registered hashes", screen)
        self.hides(screen, "A")
        logs = db_manager.get_audit_logs(limit=None)
        self.assertEqual(list(logs[logs["action"] == "Cryptographic integrity audit"]["entity_id"]), [self.a])
        self.select(at, self.a)
        self.assertIn("match registered hashes", _screen(at))

    def test_forensic_integrity_lists_history_and_audit_trail_are_case_scoped(self):
        for case, mine, other in ((self.a, "A", "B"), (self.b, "B", "A")):
            with self.subTest(case=case):
                at = self.open(INTEGRITY, case)
                self.no_errors(at)
                screen = _screen(at)
                word = "alpha" if mine == "A" else "beta"
                self.shows(screen, mine, f"{word}_cam1.mp4", f"FX-TEST-{mine}", f"{word.upper()}-AUDIT-DETAIL")
                self.hides(screen, other)
                for prefix in ("fx_existing_pick", "fx_img_pick", "fx_aud_pick", "ufx_pick"):
                    widgets = list(at.multiselect) + list(at.selectbox)
                    self.assertFalse(any(m in o for o in self.widget(widgets, prefix).options for m in MARKS[other]))

    def test_forensic_integrity_registers_nothing_without_a_valid_case(self):
        before = len(db_manager.get_all_sources())
        for state in (None, "INV-DOES-NOT-EXIST", ""):
            self.queue = {"_seen_fx_uploads": [Upload("n.mp4", video_bytes(self.tmp, "z.mp4", 77), "z1")],
                          "_seen_fx_img_uploads": [Upload("n.png", png_bytes(23), "z2")],
                          "_seen_fx_aud_uploads": [Upload("n.wav", wav_bytes(610), "z3")]}
            with self.subTest(selection=state):
                at = self.open(INTEGRITY, state)
                at.run()
                self.no_errors(at)
                self.assertEqual(len(db_manager.get_all_sources()), before)

    def test_forensic_integrity_other_case_duplicate_video_is_neutral(self):
        data = (self.tmp / "alpha_cam1.mp4").read_bytes()
        sha = hashlib.sha256(data).hexdigest()
        db_manager.save_source_record(sha[:12], "alpha_known.mp4", str(self.tmp / "alpha_cam1.mp4"), "CCTV",
                                      camera_id="CAM-A7", sha256_hash=sha, investigation_id=self.a)
        at = self.open(INTEGRITY, self.b)
        self.messages.clear()
        self.queue = {"_seen_fx_uploads": [Upload("mine.mp4", data, "d1")]}
        at.run()
        self.queue = {}
        FX.drain()
        self.assertTrue(any("another investigation" in m for m in self.messages), self.messages)
        self.assertFalse(any(self.a in m or "CAM-A7" in m or "alpha_known" in m for m in self.messages))
        self.hides(_screen(at), "A")


if __name__ == "__main__":
    unittest.main()
