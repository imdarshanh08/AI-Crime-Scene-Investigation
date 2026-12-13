"""Unit tests for the offline PROTECT interactive visual boundary canvas component."""
from __future__ import annotations

import base64
import math
import re
import sys
import unittest
from pathlib import Path
from unittest import mock

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from services.protect.boundary_geometry import signed_side, tripwire_normal_arrow
import ui.components_boundary as boundary_editor


class TestProtectBoundaryEditorHelpers(unittest.TestCase):
    def test_frame_to_base64_jpeg_resizes_and_roundtrips(self) -> None:
        frame = np.zeros((720, 1280, 3), dtype=np.uint8)
        frame[:, :, 1] = 180

        b64, w, h = boundary_editor.frame_to_base64_jpeg(frame, max_width=640)
        self.assertEqual((w, h), (640, 360))
        self.assertIsInstance(b64, str)
        raw = base64.b64decode(b64)
        decoded = cv2.imdecode(np.frombuffer(raw, dtype=np.uint8), cv2.IMREAD_COLOR)
        self.assertIsNotNone(decoded)
        self.assertEqual(decoded.shape[:2], (360, 640))

    def test_frame_to_base64_jpeg_keeps_smaller_frame_and_validates(self) -> None:
        gray = np.full((180, 320), 90, dtype=np.uint8)
        b64, w, h = boundary_editor.frame_to_base64_jpeg(gray, max_width=960)
        self.assertEqual((w, h), (320, 180))
        self.assertGreater(len(b64), 100)

        with self.assertRaises(ValueError):
            boundary_editor.frame_to_base64_jpeg(np.array([], dtype=np.uint8))

    def test_make_fallback_preview_frame_dimensions_and_content(self) -> None:
        frame = boundary_editor.make_fallback_preview_frame(
            width=640,
            height=360,
            title="NO CAMERA FRAME YET",
            subtitle="Camera: cam_01",
        )
        self.assertEqual(frame.shape, (360, 640, 3))
        self.assertEqual(frame.dtype, np.uint8)
        # Ensure grid/reticle/title pixels differ from uniform background.
        self.assertGreater(int(frame.max() - frame.min()), 100)


class TestProtectBoundaryEditorFrontend(unittest.TestCase):
    def setUp(self) -> None:
        self.index_path = boundary_editor.FRONTEND_DIR / "index.html"
        self.assertTrue(self.index_path.is_file(), f"Missing {self.index_path}")
        self.html = self.index_path.read_text(encoding="utf-8")

    def test_offline_zero_external_cdn_links(self) -> None:
        self.assertNotRegex(self.html, re.compile(r"<script[^>]+src\s*=\s*['\"]https?://", re.IGNORECASE))
        self.assertNotRegex(self.html, re.compile(r"<link[^>]+href\s*=\s*['\"]https?://", re.IGNORECASE))
        self.assertNotIn("https://", self.html)
        self.assertNotIn("http://", self.html)

    def test_streamlit_protocol_and_accessibility_hooks(self) -> None:
        for token in (
            "streamlit:componentReady",
            "streamlit:render",
            "streamlit:setFrameHeight",
            "streamlit:setComponentValue",
            "POLYGON_ZONE",
            "VIRTUAL_TRIPWIRE",
            "DWELL_ZONE",
            "#38bdf8",
            "#f59e0b",
            "#a855f7",
            "Undo Point",
            "Clear",
            "Swap A",
            "Apply Drawing to Form",
            "aria-label",
        ):
            self.assertIn(token, self.html)

    def test_tripwire_normal_arrow_math_matches_boundary_geometry(self) -> None:
        # Verify the JS computeTripwireNormal formula matches boundary_geometry.tripwire_normal_arrow:
        # dx = bx - ax; dy = by - ay; nx = dy / segLen; ny = -dx / segLen.
        match = re.search(
            r"function\s+computeTripwireNormal\s*\(ax,\s*ay,\s*bx,\s*by\)\s*\{(?P<body>[^}]+)\}",
            self.html,
        )
        self.assertIsNotNone(match, "computeTripwireNormal helper missing from index.html")
        body = match.group("body")
        self.assertIn("dx = bx - ax", body)
        self.assertIn("dy = by - ay", body)
        self.assertIn("nx: dy / segLen", body)
        self.assertIn("ny: -dx / segLen", body)

        # Cross-check mathematically across multiple oriented segments against signed_side & tripwire_normal_arrow.
        segments = [
            ((100.0, 200.0), (500.0, 200.0)),  # horizontal left->right: A_TO_B points up (0, -1)
            ((400.0, 50.0), (400.0, 300.0)),   # vertical top->bottom: A_TO_B points right (+1, 0)
            ((120.0, 280.0), (460.0, 110.0)),  # diagonal
        ]
        for p1, p2 in segments:
            dx, dy = p2[0] - p1[0], p2[1] - p1[1]
            seg_len = max(1e-6, math.hypot(dx, dy))
            nx, ny = dy / seg_len, -dx / seg_len
            mx, my = (p1[0] + p2[0]) * 0.5, (p1[1] + p2[1]) * 0.5
            tip_js = (mx + nx * 28.0, my + ny * 28.0)

            mid_py, tip_py = tripwire_normal_arrow(p1, p2, length=28.0)
            self.assertEqual((int(round(mx)), int(round(my))), mid_py)
            self.assertAlmostEqual(tip_js[0], tip_py[0], delta=1.0)
            self.assertAlmostEqual(tip_js[1], tip_py[1], delta=1.0)
            # Moving along (nx, ny) transitions from signed_side > 0 to signed_side < 0 (A_TO_B).
            start_side = signed_side(p1, p2, (mx - nx * 10.0, my - ny * 10.0))
            end_side = signed_side(p1, p2, tip_js)
            self.assertGreater(start_side, 0.0)
            self.assertLess(end_side, 0.0)


class TestProtectBoundaryEditorContract(unittest.TestCase):
    def test_render_boundary_editor_contract_and_sanitization(self) -> None:
        captured = {}

        def fake_component(**kwargs):
            captured.update(kwargs)
            return {
                "geometry": [[-0.25, 0.4], [1.4, float("nan")], [0.75, 0.85]],
                "boundary_type": "POLYGON_ZONE",
                "direction_mode": "ENTER",
                "camera_id": "cam_front",
                "action": "apply",
                "revision": 4,
            }

        saved = [
            {
                "boundary_id": "bnd_1",
                "name": "Entry Zone",
                "boundary_type": "POLYGON_ZONE",
                "direction_mode": "ENTER",
                "geometry_json": "[[0.1, 0.1], [0.4, 0.1], [0.4, 0.4]]",
                "is_enabled": 1,
            },
            {
                "boundary_id": "bnd_2",
                "name": "Gate Line",
                "boundary_type": "VIRTUAL_TRIPWIRE",
                "direction_mode": "A_TO_B",
                "geometry": [[100, 180], [500, 180]],  # legacy pixel coords
                "is_enabled": 1,
            },
        ]

        with mock.patch.object(boundary_editor, "_component_func", fake_component):
            res = boundary_editor.render_boundary_editor(
                camera_id="cam_front",
                preview_bgr=None,
                boundary_type="POLYGON_ZONE",
                direction_mode="ENTER",
                active_geometry=[[-0.1, 0.2], [0.6, 1.3], [float("inf"), 0.5]],
                saved_boundaries=saved,
                dwell_threshold_sec=12.0,
                highlight_id="bnd_1",
                key="canvas_test",
            )

        self.assertEqual(captured["camera_id"], "cam_front")
        self.assertEqual(captured["image_width"], 640)
        self.assertEqual(captured["image_height"], 360)
        self.assertGreater(len(captured["image_b64"]), 100)
        self.assertEqual(captured["boundary_type"], "POLYGON_ZONE")
        self.assertEqual(captured["direction_mode"], "ENTER")
        self.assertEqual(captured["dwell_threshold_sec"], 12.0)
        self.assertEqual(captured["highlight_id"], "bnd_1")
        self.assertEqual(captured["key"], "canvas_test")
        # Active input geometry sanitized (inf dropped, values clamped to [0, 1])
        self.assertEqual(captured["active_geometry"], [[0.0, 0.2], [0.6, 1.0]])
        # Saved boundaries normalized to [0, 1]
        self.assertEqual(len(captured["saved_boundaries"]), 2)
        self.assertEqual(captured["saved_boundaries"][0]["geometry"], [[0.1, 0.1], [0.4, 0.1], [0.4, 0.4]])
        self.assertTrue(all(0.0 <= c <= 1.0 for pt in captured["saved_boundaries"][1]["geometry"] for c in pt))

        # Returned component geometry sanitized
        self.assertIsNotNone(res)
        self.assertEqual(res["geometry"], [[0.0, 0.4], [0.75, 0.85]])
        self.assertEqual(res["action"], "apply")
        self.assertEqual(res["revision"], 4)

    def test_tripwire_caps_at_two_endpoints_and_handles_component_exception(self) -> None:
        def fake_tripwire_component(**_kwargs):
            return {
                "geometry": [[0.1, 0.2], [0.8, 0.2], [0.9, 0.9]],
                "boundary_type": "VIRTUAL_TRIPWIRE",
                "direction_mode": "A_TO_B",
            }

        with mock.patch.object(boundary_editor, "_component_func", fake_tripwire_component):
            res = boundary_editor.render_boundary_editor(
                camera_id="cam_gate",
                preview_bgr=np.zeros((240, 320, 3), dtype=np.uint8),
                boundary_type="VIRTUAL_TRIPWIRE",
                direction_mode="A_TO_B",
                active_geometry=[],
                saved_boundaries=[],
            )
        self.assertEqual(res["geometry"], [[0.1, 0.2], [0.8, 0.2]])

        def broken_component(**_kwargs):
            raise RuntimeError("NoSessionContext")

        with mock.patch.object(boundary_editor, "_component_func", broken_component):
            res_none = boundary_editor.render_boundary_editor(
                camera_id="cam_gate",
                preview_bgr=None,
                boundary_type="POLYGON_ZONE",
                direction_mode="BOTH",
                active_geometry=[],
                saved_boundaries=[],
            )
        self.assertIsNone(res_none)


if __name__ == "__main__":
    unittest.main()
