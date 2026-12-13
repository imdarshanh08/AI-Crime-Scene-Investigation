"""DF-TC09: EXIF Software tag classification (firmware = INFO, editing/unknown tool = MODERATE).

Synthetic EXIF fixtures only; heatmap output and databases are redirected to temporary locations.
"""
from __future__ import annotations

import tempfile
import unittest
from pathlib import Path
from unittest import mock

from PIL import Image

from tests.helpers import TempDatabaseCase


def _jpeg(path: Path, **tags) -> Path:
    img = Image.new("RGB", (96, 96), (120, 130, 140))
    ex = Image.Exif()
    ids = {"Make": 271, "Model": 272, "Software": 305}
    for k, v in tags.items():
        ex[ids[k]] = v
    img.save(path, "JPEG", quality=90, exif=ex.tobytes())
    return path


class ClassifyTag(unittest.TestCase):
    def setUp(self):
        from services.forensics.image_forensics import classify_software_tag
        self.c = classify_software_tag

    def test_camera_firmware_is_info(self):
        for sw, make, model in [("Ver.1.01 ", "NIKON CORPORATION", "NIKON D3100"), ("17.1.2", "Apple", "iPhone 15"),
                                ("G998BXXU4BUI4", "samsung", "SM-G998B"), ("Firmware Version 1.0.2", "Canon", "EOS R")]:
            r = self.c(sw, make, model)
            self.assertEqual((r["category"], r["severity"]), ("ACQUISITION_FIRMWARE", "INFO"), sw)

    def test_editors_stay_moderate_even_with_device_tags(self):
        for sw in ("Adobe Photoshop 25.0", "GIMP 2.10", "ExifTool Spoof Demo 1.0", "Nikon Capture NX-D 1.6.2"):
            r = self.c(sw, "NIKON CORPORATION", "NIKON D3100")
            self.assertEqual((r["category"], r["severity"]), ("EDITING_APPLICATION", "MODERATE"), sw)

    def test_firmware_pattern_without_device_tags_is_not_downgraded(self):
        self.assertEqual(self.c("Ver.1.01", "", "")["severity"], "MODERATE")

    def test_unknown_tool_stays_moderate(self):
        r = self.c("MysteryApp", "SONY", "DSC-RX100M7")
        self.assertEqual((r["category"], r["severity"]), ("UNRECOGNISED", "MODERATE"))

    def test_named_tools_that_look_like_firmware_stay_moderate(self):
        for sw, make, model in [("Android Photo Resizer 2.0", "samsung", "SM-G998B"), ("Canon Photo Tool 1.2", "Canon", "EOS R")]:
            self.assertEqual(self.c(sw, make, model)["severity"], "MODERATE", sw)

    def test_empty_value_has_no_category(self):
        self.assertEqual(self.c("")["category"], "")


class AuditAssessment(TempDatabaseCase):
    def _kinds(self, path):
        import services.forensics.image_forensics as m
        with tempfile.TemporaryDirectory() as out, mock.patch.object(m, "AUTHENTICITY_DIR", Path(out)),                 mock.patch.object(m.db_manager, "save_image_forensic_report"),                 mock.patch.object(m.db_manager, "log_investigator_action", create=True):
            rep = m.run_image_forensic_audit(str(path), "SRC-SWTAG-TEST", investigation_id="CASE-SWTAG")
        ind = rep.get("indicators") or rep.get("findings") or []
        return {i["kind"]: i for i in ind}

    def test_firmware_tag_alone_does_not_raise_a_moderate_indicator(self):
        with tempfile.TemporaryDirectory() as d:
            k = self._kinds(_jpeg(Path(d) / "o.jpg", Make="NIKON CORPORATION", Model="NIKON D3100", Software="Ver.1.01 "))
        self.assertEqual(k["SOFTWARE_TAG_PRESENT"]["severity"], "INFO")
        self.assertEqual(k["SOFTWARE_TAG_PRESENT"]["software_value"], "Ver.1.01 ")  # raw value always kept

    def test_editor_tag_is_still_flagged(self):
        with tempfile.TemporaryDirectory() as d:
            k = self._kinds(_jpeg(Path(d) / "a.jpg", Make="SONY", Model="DSC-RX100M7", Software="ExifTool Spoof Demo 1.0"))
        self.assertEqual(k["SOFTWARE_TAG_PRESENT"]["severity"], "MODERATE")


if __name__ == "__main__":
    unittest.main()
