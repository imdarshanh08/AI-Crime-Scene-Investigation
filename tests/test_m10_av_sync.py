"""AV-SYNC: speech regions of a CCTV file's own audio track next to that file's detections (one clock)."""
from __future__ import annotations

import json
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from tests.helpers import TempDatabaseCase  # noqa: E402  (must come before core.config)

from streamlit.testing.v1 import AppTest  # noqa: E402

from services.audio import speech_regions as SR  # noqa: E402
from storage import db_manager  # noqa: E402

REGIONS = {"duration_s": 30.0, "speech_s": 7.0, "language_model": "tiny", "created_at": "now", "audio_sha256": "x",
           "regions": [{"start_s": 2.0, "end_s": 5.0, "duration_s": 3.0, "language": "en"},
                       {"start_s": 20.0, "end_s": 24.0, "duration_s": 4.0, "language": "en"}], "silences": []}
DETECTIONS = [{"t": 1.7, "object": "person", "id": "O1"}, {"t": 4.0, "object": "person", "id": "O2"},
              {"t": 4.5, "object": "backpack", "id": "O3"}, {"t": 12.0, "object": "car", "id": "O4"},
              {"t": None, "object": "person", "id": "O5"}]


class RegionDetectionTests(unittest.TestCase):
    def test_detections_inside_each_region_with_its_margin(self):
        rows = SR.regions_with_detections(REGIONS, DETECTIONS, margin_s=0.5)
        self.assertEqual([(r["detections"], r["objects"]) for r in rows],
                         [(3, {"backpack": 1, "person": 2}), (0, {})])
        self.assertEqual(rows[0]["observation_ids"], ["O1", "O2", "O3"], "1.7 s is inside the 0.5 s margin")
        self.assertEqual(SR.regions_with_detections(REGIONS, DETECTIONS, margin_s=0.0)[0]["detections"], 2)
        self.assertEqual(SR.regions_with_detections({"regions": []}, DETECTIONS), [])


class AudioPageCoOccurrenceTests(TempDatabaseCase):
    def test_audio_page_lists_what_the_camera_saw_during_speech(self):
        case = db_manager.create_investigation("AV Case")["investigation_id"]
        tmp = Path(self._saved_env["tmp_root"])
        for sid in ("SRC-AV-1", "SRC-AV-2"):
            db_manager.save_source_record(sid, f"{sid}.mp4", str(tmp / f"{sid}.mp4"), "CCTV", camera_id=f"CAM-{sid[-1]}",
                                          sha256_hash=sid[-1] * 64, investigation_id=case)
        for n, (sid, t, obj) in enumerate((("SRC-AV-1", 3.0, "person"), ("SRC-AV-1", 21.0, "bicycle"),
                                          ("SRC-AV-2", 3.0, "truck")), 1):
            db_manager.save_observation({"Observation ID": f"OBS-AV-{n}", "Modality": "CCTV", "Source": f"{sid}.mp4",
                                         "Source ID": sid, "Camera ID": f"CAM-{sid[-1]}", "Timestamp": "00:03",
                                         "Timestamp (seconds)": t, "Object": obj, "Track ID": "T1", "Confidence": 0.9,
                                         "Bounding Box": f"[{n}, 1, 9, 9]", "Observation": obj,
                                         "Review Status": "Pending"})
        path = SR.regions_path("SRC-AV-1")
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(REGIONS), encoding="utf-8")
        at = AppTest.from_file(str(ROOT / "app.py"), default_timeout=180)
        at.session_state["active_investigation_id"] = case
        at.run()
        at.switch_page("ui/pages/audio_analysis.py").run()
        pick = at.selectbox(key=f"select_audio_source_{case}")
        pick.set_value(next(o for o in pick.options if "SRC-AV-1" in o)).run()
        self.assertEqual([e.value.split("\n")[0] for e in at.exception], [])
        self.assertIn(SR.CO_OCCURRENCE_NOTE, [c.value for c in at.caption])
        table = next(f.value for f in at.dataframe if "Objects" in f.value.columns)
        self.assertEqual(table["Objects"].tolist(), ["person x1", "bicycle x1"])
        self.assertNotIn("truck", " ".join(table["Objects"]), "the other recording's detections are not mixed in")


if __name__ == "__main__":
    unittest.main()
