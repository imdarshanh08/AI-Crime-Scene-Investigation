"""Stage H: task-oriented FIND page - the query interpretation is visible BEFORE a search runs, and the
existing flows (environment selector, footage, search controls, stored sightings, continuations) still render.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from tests.helpers import TempDatabaseCase  # noqa: E402  (must come before core.config)

from storage import db_manager  # noqa: E402

PAGE = "ui/pages/find_workspace.py"


class FindUiWorkflowTests(TempDatabaseCase):
    def setUp(self):
        super().setUp()
        import cv2
        import numpy as np

        self.tmp = Path(self._saved_env["tmp_root"])
        self.video = self.tmp / "ui_home.mp4"
        writer = cv2.VideoWriter(str(self.video), cv2.VideoWriter_fourcc(*"mp4v"), 10.0, (64, 48))
        for i in range(20):
            writer.write(np.full((48, 64, 3), i * 10, np.uint8))
        writer.release()
        self.footage = db_manager.save_find_footage("HOME", self.video.name, str(self.video), 0.01, 2.0, "CAM-HOME-07")

    def _page(self):
        from streamlit.testing.v1 import AppTest

        at = AppTest.from_file(str(ROOT / "app.py"), default_timeout=180)
        at.session_state["find_env"] = "HOME"
        at.run()
        at.switch_page(PAGE).run()
        self._no_exceptions(at)
        return at

    def _no_exceptions(self, at):
        self.assertEqual([e.value.splitlines()[0] for e in at.exception], [])

    @staticmethod
    def _interpretation(at):
        notes = [e.value for e in list(at.info) + list(at.warning)
                 if str(e.value).startswith("Query interpretation (before searching)")]
        return notes[0] if notes else ""

    def _type(self, at, text):
        at.text_input(key="query_input_HOME").input(text).run()
        self._no_exceptions(at)
        return self._interpretation(at)

    def _nothing_searched(self):
        from services.find import finder_engine as FE

        self.assertEqual(db_manager.get_find_searches(environment="HOME", exclude_test=False), [])
        self.assertIsNone(FE.get_active_find_job("HOME"))

    def test_step_layout_explainer_and_existing_controls_render(self):
        at = self._page()
        heads = [h.value for h in at.subheader]
        for step in ("Step 1 · Choose environment and footage — HOME", "Step 2 · Describe the object",
                     "Step 3 · Search and progress", "Step 4 · Review sightings"):
            self.assertIn(step, heads)
        self.assertIn("What FIND does, and what it does not do", [e.label for e in at.expander])
        explainer = " ".join(m.value for m in at.markdown)
        self.assertIn("Identity-level retrieval: not performed", explainer)
        self.assertIn("anonymous track continuity", explainer)
        keys = {w.key for w in list(at.button) + list(at.checkbox) + list(at.text_input) + list(at.selectbox)}
        for key in ("btn_switch_HOME", "btn_hub_HOME", "select_footage_HOME", "query_input_HOME",
                    "allow_proxy_HOME", "motion_gating_HOME", "btn_run_search_HOME", "chip_HOME_backpack",
                    "cam_id_input_HOME"):
            self.assertIn(key, keys)
        self.assertIn(self.footage["footage_id"], at.selectbox(key="select_footage_HOME").value)
        self.assertTrue(self._interpretation(at).find("`person`") > 0, "default query previewed too")

    def test_normalised_query_is_explained_before_any_search(self):
        at = self._page()
        note = self._type(at, "bagpack")
        self.assertIn("`backpack`", note)
        self.assertIn("EXACT", note)
        self.assertIn("Normalised: 'bagpack' is read as `backpack`", note)
        ready = " ".join(m.value for m in at.markdown)
        self.assertIn("for `backpack`", ready)
        self.assertIn("CAM-HOME-07", ready)
        self._nothing_searched()

    def test_unsupported_and_modifier_queries_are_flagged_before_searching(self):
        at = self._page()
        gun = self._type(at, "gun")
        self.assertIn("Not searchable", gun)
        self.assertIn("no substitute class is searched", gun)
        self.assertTrue(any("nothing (unsupported" in m.value for m in at.markdown))
        self.assertEqual([b for b in at.button if b.key == "find_preview_suggest_HOME"], [])

        keys = self._type(at, "car keys")
        self.assertIn("Describes the object, not searched on its own: 'car'", keys)
        self.assertIn("Opt-in proxy classes exist", keys)

        at.checkbox(key="allow_proxy_HOME").check().run()
        proxy = self._interpretation(at)
        self.assertIn("PROXY mode", proxy)
        self.assertIn("NOT 'car keys'", proxy)
        self._nothing_searched()

    def test_spelling_suggestion_fills_the_box_but_does_not_search(self):
        at = self._page()
        self.assertIn("Not searchable", self._type(at, "suitcsae"))
        at.button(key="find_preview_suggest_HOME").click().run()
        self._no_exceptions(at)
        self.assertEqual(at.text_input(key="query_input_HOME").value, "suitcase")
        self.assertIn("`suitcase`", self._interpretation(at))
        at.button(key="chip_HOME_laptop").click().run()          # a chip replaces whatever was typed
        self._no_exceptions(at)
        self.assertEqual(at.text_input(key="query_input_HOME").value, "laptop")
        self.assertIn("`laptop`", self._interpretation(at))
        self._nothing_searched()

    def test_stored_sightings_show_time_camera_source_confidence_and_crops(self):
        import cv2
        import numpy as np

        sess = db_manager.create_find_session("HOME", "HOME Search: backpack")
        db_manager.record_find_search(search_id="SRCH-UI-1", session_id=sess["session_id"], environment="HOME",
                                      target_object_query="backpack", source_video_id=self.footage["footage_id"],
                                      camera_id="CAM-HOME-07", total_appearances=3, first_seen_sec=0.5,
                                      last_seen_sec=1.5, recording_name=self.video.name,
                                      footage_id=self.footage["footage_id"], analysis_status="COMPLETED")
        rows = []
        for i, t in enumerate((0.5, 1.0, 1.5)):
            crop = ""
            if i != 1:
                crop = str(self.tmp / f"crop_{i}.jpg")
                cv2.imwrite(crop, np.full((20, 16, 3), 120, np.uint8))
            rows.append({"appearance_id": f"APP-UI-{i}", "search_id": "SRCH-UI-1",
                         "source_video_id": self.footage["footage_id"], "camera_id": "CAM-HOME-07",
                         "frame_idx": int(t * 10), "timestamp_sec": t, "object_class": "backpack",
                         "confidence": 0.81, "detector_confidence": 0.81, "bbox_json": json.dumps([10, 10, 26, 30]),
                         "tracking_id": "TRK-1", "track_segment_id": f"TRK-1-SEG{i + 1}", "crop_path": crop,
                         "candidate_type": "EXACT_CLASS", "is_last_appearance": int(i == 2)})
        db_manager.record_find_appearances(rows)

        at = self._page()
        table = next(f.value for f in at.dataframe if "Appearance ID" in f.value.columns)
        self.assertEqual(table["Timestamp"].tolist(), ["0.50s", "1.00s", "1.50s"])
        self.assertEqual(set(table["Camera"]), {"CAM-HOME-07"})
        self.assertEqual(set(table["Source"]), {self.video.name})
        self.assertEqual(set(table["Detector Conf."]), {"81.0%"})
        md = " ".join(m.value for m in at.markdown)
        self.assertIn("Sighting crops (2 keyframes of 3 sightings)", md)
        captions = " ".join(c.value for c in at.caption)
        self.assertIn("Evidence review (Pending: 3)", captions)
        self.assertIn("derived image", captions)
        heads = [h.value for h in at.subheader]
        self.assertTrue(any(h.startswith("🔗 Module 5 · Tracking — Possible track continuations") for h in heads))
        self.assertTrue(any(h.startswith("📥 Module 7") for h in heads))

    def test_environment_selector_still_renders(self):
        from streamlit.testing.v1 import AppTest

        at = AppTest.from_file(str(ROOT / "app.py"), default_timeout=180)
        at.run()
        at.switch_page(PAGE).run()
        self._no_exceptions(at)
        self.assertFalse(at.button(key="btn_enter_home").disabled)
        self.assertTrue(at.button(key="btn_enter_shop").disabled)


if __name__ == "__main__":
    import unittest

    unittest.main()
