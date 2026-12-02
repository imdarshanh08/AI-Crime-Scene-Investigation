"""Browser video preview: codecs a browser cannot decode (MPEG-4 Part 2) are previewed from an H.264 copy under
outputs/web_previews/; the original is never modified; browser codecs play directly."""
from __future__ import annotations

import hashlib
import sys
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from tests.helpers import TempDatabaseCase  # noqa: E402  (must come before core.config)

from streamlit.testing.v1 import AppTest  # noqa: E402


def _mp4v(path: Path) -> Path:
    vw = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), 10.0, (160, 120))
    for i in range(12):
        vw.write(np.full((120, 160, 3), 40 + 10 * i, dtype=np.uint8))
    vw.release()
    return path


class VideoPreviewTests(TempDatabaseCase):
    def test_mpeg4_part2_is_previewed_from_an_h264_copy(self):
        src = _mp4v(Path(self._saved_env["tmp_root"]) / "cam.mp4")
        before = hashlib.sha256(src.read_bytes()).hexdigest()

        def page(path):
            from ui.components import video_preview

            video_preview(path)

        at = AppTest.from_function(page, args=(str(src),), default_timeout=120).run()
        self.assertEqual([e.value.splitlines()[0] for e in at.exception], [])
        self.assertEqual(hashlib.sha256(src.read_bytes()).hexdigest(), before, "original unchanged")
        from core.config import OUTPUT_DIR

        copies = list((Path(OUTPUT_DIR) / "web_previews").glob("*_cam_web.mp4"))
        self.assertEqual(len(copies), 1)
        import av

        with av.open(str(copies[0])) as c:
            self.assertEqual(c.streams.video[0].codec_context.name, "h264")
        self.assertTrue(any("H.264 copy of the original (mpeg4)" in c.value for c in at.caption))

    def test_missing_file_is_reported(self):
        def page():
            from ui.components import video_preview

            video_preview("C:/does/not/exist.mp4")

        at = AppTest.from_function(page, default_timeout=60).run()
        self.assertTrue(any("not available" in i.value for i in at.info))


if __name__ == "__main__":
    import unittest

    unittest.main()
