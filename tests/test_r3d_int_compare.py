"""R3D-INT: compare two reconstructions of a case (what changed between two derived scenes)."""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from tests.helpers import TempDatabaseCase, obs  # noqa: E402  (must come before core.config)

from services.reconstruction import blender_scene_compiler as BSC  # noqa: E402
from services.reconstruction import scene_spec  # noqa: E402
from services.reconstruction.spec_compare import compare_specs  # noqa: E402
from storage import db_manager  # noqa: E402


class CompareTests(TempDatabaseCase):
    def setUp(self):
        super().setUp()
        self.case = db_manager.create_investigation("Compare Case")["investigation_id"]
        self.other = db_manager.create_investigation("Compare Other")["investigation_id"]
        rows = []
        for sid, cam, case in (("SRC-C1", "CAM-C1", self.case), ("SRC-C2", "CAM-C2", self.case),
                               ("SRC-X1", "CAM-X1", self.other)):
            db_manager.save_source_record(sid, f"{sid}.mp4", f"{sid}.mp4", "CCTV", camera_id=cam,
                                          sha256_hash=sid[-1] * 64, investigation_id=case)
            for i, t in enumerate((1.0, 2.0, 3.0)):
                o = obs(f"OBS-{sid}-{i}", sid, cam, t, track="T1")
                o["Bounding Box"] = f"[{10 + 5 * i}, 10, {30 + 5 * i}, 40]"
                rows.append(o)
        db_manager.save_observations_batch(rows)

    def _save(self, spec):
        base = BSC.SCENES_DIR / spec["recon_id"]
        Path(f"{base}.spec.json").write_text(json.dumps(spec, default=str), encoding="utf-8")
        Path(f"{base}.stats.json").write_text(json.dumps({"title": spec["title"], "quality": spec["quality"],
                                                          "wall_s": 0}), encoding="utf-8")
        Path(f"{base}.glb").write_bytes(b"glTF-placeholder")
        return spec["recon_id"]

    def test_a_review_decision_and_an_added_recording_show_up_as_differences(self):
        a = scene_spec.build_spec(["SRC-C1"], quality="draft", title="Before")
        db_manager.update_observation_review("OBS-SRC-C1-2", "Rejected", "not the object")
        b = scene_spec.build_spec(["SRC-C1", "SRC-C2"], quality="draft", title="After")
        res = compare_specs(a, b)
        self.assertFalse(res["identical_content"])
        self.assertEqual(res["sources"], {"only_in_a": [], "only_in_b": ["SRC-C2"], "both": ["SRC-C1"]})
        by = {r["entity_id"]: r for r in res["entities"]}
        self.assertEqual(by["SRC-C2:T1"]["change"], "only in B")
        self.assertEqual(by["SRC-C1:T1"]["change"], "changed")
        self.assertIn("rejected samples 0 → 1", by["SRC-C1:T1"]["details"])
        title = next(h for h in res["header"] if h["Item"] == "Title")
        self.assertEqual((title["A"], title["B"], title["Differs"]), ("Before", "After", True))
        self.assertEqual([c["camera_id"] for c in res["cameras"]], ["CAM-C1", "CAM-C2"])
        self.assertEqual(next(c for c in res["cameras"] if c["camera_id"] == "CAM-C2")["calibration A"],
                         "not in this scene")

    def test_identical_scenes_report_no_entity_change(self):
        a = scene_spec.build_spec(["SRC-C1"], quality="draft", title="Same")
        res = compare_specs(a, a)
        self.assertTrue(res["identical_content"])
        self.assertEqual(res["entity_counts"], {"only in A": 0, "only in B": 0, "changed": 0, "same": 1})
        self.assertEqual(res["links"], [])
        self.assertIn("not which one is correct", res["note"])

    def test_page_compares_two_scenes_of_the_case_only(self):
        from streamlit.testing.v1 import AppTest

        first = self._save(scene_spec.build_spec(["SRC-C1"], quality="draft", title="First"))
        second = self._save(scene_spec.build_spec(["SRC-C1", "SRC-C2"], quality="draft", title="Second"))
        foreign = self._save(scene_spec.build_spec(["SRC-X1"], quality="draft", title="Foreign"))
        at = AppTest.from_file(str(ROOT / "app.py"), default_timeout=180)
        at.session_state["active_investigation_id"] = self.case
        at.run()
        at.switch_page("ui/pages/incident_reconstruction.py").run()
        self.assertEqual([e.value.splitlines()[0] for e in at.exception], [])
        pick = at.selectbox(key=f"r3d_cmp_pick_{self.case}")
        shown = at.selectbox(key=f"r3d_pick_{self.case}").value
        self.assertEqual(len(pick.options), 1, "the other scene of this case only")
        self.assertNotIn(foreign, " ".join(pick.options))
        self.assertIn(first if second in shown else second, pick.options[0])
        self.assertTrue(any("Item" in d.value.columns for d in at.dataframe), "header comparison shown")
        self.assertTrue(any(m.value.startswith("**Entities:**") for m in at.markdown))
        at.checkbox(key=f"r3d_cmp_side_{self.case}").check().run()
        self.assertEqual([e.value.splitlines()[0] for e in at.exception], [])


if __name__ == "__main__":
    import unittest

    unittest.main()
