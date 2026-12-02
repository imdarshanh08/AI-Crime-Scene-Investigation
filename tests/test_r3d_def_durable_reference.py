"""R3D-DEF KI-14: a durable reference for 3D reconstructions, without a schema change.

A compiled scene's content ID (RECON3D-<spec hash>) changes with the title, quality, a review
decision or a calibration. The registry gives "the reconstruction of these recordings in this
case" a stable reference (R3D-...) and records every compiled scene as a numbered version with
the GLB's SHA-256, so a link survives rebuilds and a replaced file is detected.
"""
from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from tests.helpers import TempDatabaseCase, obs  # noqa: E402  (must come before core.config)

from services.reconstruction import blender_scene_compiler as BSC  # noqa: E402
from services.reconstruction import reconstruction_registry as REG  # noqa: E402
from services.reconstruction import scene_spec  # noqa: E402
from storage import db_manager  # noqa: E402


def _spec(content_id, sources, title="Scene", quality="draft"):
    return {"recon_id": content_id, "title": title, "quality": quality, "entities": [{"id": 1}],
            "time_basis": "single recording", "provenance": {"sources": list(sources), "generated_at": "x"}}


class DurableReferenceTests(TempDatabaseCase):
    def setUp(self):
        super().setUp()
        self.case = db_manager.create_investigation("R3D Case")["investigation_id"]
        self.other = db_manager.create_investigation("R3D Other")["investigation_id"]
        self.assertTrue(str(BSC.SCENES_DIR).startswith(str(self._saved_env["tmp_root"])), "scenes are isolated")

    def _glb(self, content_id, data=b"glTF-placeholder"):
        (BSC.SCENES_DIR / f"{content_id}.glb").write_bytes(data)
        return {"glb_sha256": hashlib.sha256(data).hexdigest()}

    def test_the_reference_ignores_title_quality_and_order_but_not_case_or_recordings(self):
        ref = REG.stable_id(self.case, ["SRC-2", "SRC-1"])
        self.assertEqual(ref, REG.stable_id(self.case, ["SRC-1", "SRC-2", "SRC-1"]))
        self.assertNotEqual(ref, REG.stable_id(self.other, ["SRC-1", "SRC-2"]), "another case: another reference")
        self.assertNotEqual(ref, REG.stable_id(self.case, ["SRC-1"]), "other recordings: another reconstruction")

    def test_rebuilds_become_versions_of_one_reference(self):
        v1 = REG.record_version(self.case, _spec("RECON3D-AAA", ["SRC-1"], "First"), self._glb("RECON3D-AAA"))
        v2 = REG.record_version(self.case, _spec("RECON3D-BBB", ["SRC-1"], "Renamed", "high"), self._glb("RECON3D-BBB"))
        self.assertEqual((v1["version"], v2["version"]), (1, 2))
        self.assertEqual(v1["stable_id"], v2["stable_id"])
        again = REG.record_version(self.case, _spec("RECON3D-AAA", ["SRC-1"], "First"), self._glb("RECON3D-AAA"))
        self.assertFalse(again["new"], "the same compiled file is recorded once")
        self.assertEqual(again["version"], 1)
        recompiled = REG.record_version(self.case, _spec("RECON3D-AAA", ["SRC-1"], "First"),
                                        self._glb("RECON3D-AAA", b"glTF-new-compiler"))
        self.assertEqual(recompiled["version"], 3, "same content, different file: a new version, never a silent swap")
        self.assertEqual(REG.resolve(self.case, v1["stable_id"])["content_id"], "RECON3D-AAA", "latest version")
        self.assertEqual(REG.resolve(self.case, v1["stable_id"], version=2)["content_id"], "RECON3D-BBB")
        self.assertEqual([v["version"] for v in REG.history(self.case, v1["stable_id"])], [1, 2, 3])
        rows = REG.reconstructions(self.case)
        self.assertEqual((len(rows), rows[0]["versions"], rows[0]["title"]), (1, 3, "First"))
        with db_manager.get_db_connection() as conn:
            n = conn.execute("SELECT COUNT(*) FROM audit_logs WHERE action = '3D reconstruction version recorded' "
                             "AND entity_id = ?", (v1["stable_id"],)).fetchone()[0]
        self.assertEqual(n, 3, "one audit entry per new version, none for the repeat")

    def test_the_file_check_detects_a_replaced_or_missing_scene(self):
        v = REG.record_version(self.case, _spec("RECON3D-CCC", ["SRC-1"]), self._glb("RECON3D-CCC"))
        self.assertEqual(REG.check_files(v)["status"], "MATCHES")
        (BSC.SCENES_DIR / "RECON3D-CCC.glb").write_bytes(b"something else")
        self.assertEqual(REG.check_files(v)["status"], "CHANGED")
        gone = REG.record_version(self.case, _spec("RECON3D-DDD", ["SRC-1"]), {"glb_sha256": "0" * 64})
        self.assertEqual(REG.check_files(gone)["status"], "MISSING")

    def test_versions_are_kept_per_case(self):
        v = REG.record_version(self.case, _spec("RECON3D-EEE", ["SRC-1"]), self._glb("RECON3D-EEE"))
        self.assertEqual(REG.read_versions(self.other), [])
        self.assertIsNone(REG.resolve(self.other, v["stable_id"]))
        self.assertIsNone(REG.resolve(self.other, "RECON3D-EEE"))
        with self.assertRaises(ValueError):
            REG.record_version(self.case, _spec("RECON3D-FFF", []), {})   # no recordings: refused, nothing written
        self.assertEqual(len(REG.read_versions(self.case)), 1)

    def test_page_records_and_shows_the_reference(self):
        from streamlit.testing.v1 import AppTest

        db_manager.save_source_record("SRC-R1", "r1.mp4", "r1.mp4", "CCTV", camera_id="CAM-R1", sha256_hash="b" * 64,
                                      investigation_id=self.case)
        rows = []
        for i, t in enumerate((1.0, 2.0, 3.0)):
            o = obs(f"OBS-R{i}", "SRC-R1", "CAM-R1", t, track="T1")
            o["Bounding Box"] = f"[{10 + i}, 10, {30 + i}, 40]"
            rows.append(o)
        db_manager.save_observations_batch(rows)
        spec = scene_spec.build_spec(["SRC-R1"], quality="draft", title="R-SCENE")
        base = BSC.SCENES_DIR / spec["recon_id"]
        Path(f"{base}.spec.json").write_text(json.dumps(spec, default=str), encoding="utf-8")
        stats = {"title": "R-SCENE", "quality": "draft", "wall_s": 0, **self._glb(spec["recon_id"])}
        Path(f"{base}.stats.json").write_text(json.dumps(stats), encoding="utf-8")

        def open_page(case):
            at = AppTest.from_file(str(ROOT / "app.py"), default_timeout=180)
            at.session_state["active_investigation_id"] = case
            at.run()
            at.switch_page("ui/pages/incident_reconstruction.py").run()
            self.assertEqual([e.value.splitlines()[0] for e in at.exception], [])
            return at

        options = lambda at: [o for w in at.selectbox if str(w.key).startswith("r3d_pick") for o in w.options]
        at = open_page(self.case)
        self.assertTrue(any("no durable reference" in o and spec["recon_id"] in o for o in options(at)))
        at.button(key=f"r3d_register_{self.case}").click().run()
        ref = REG.stable_id(self.case, ["SRC-R1"])
        self.assertTrue(any(o.startswith(f"{ref} v1") for o in options(at)), options(at))
        self.assertTrue(any(ref in c.value and "matches the recorded SHA-256" in c.value for c in at.caption))
        other = open_page(self.other)
        self.assertEqual([o for o in options(other) if spec["recon_id"] in o], [], "not listed under another case")


if __name__ == "__main__":
    import unittest

    unittest.main()
