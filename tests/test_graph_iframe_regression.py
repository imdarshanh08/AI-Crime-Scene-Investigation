"""Regression tests ensuring Evidence Graph HTML embeds without data-URI size truncation."""

from __future__ import annotations

import inspect
import unittest
from unittest.mock import patch

import pandas as pd

from tests.helpers import frame, obs
from tests.test_evidence_graph import association, scenario
from services.evidence_graph.engine import build_evidence_graph
from ui.components_graph.cytoscape_viewer import render_cytoscape_graph_html
from ui.pages import dashboard, evidence_graph
from ui.views import workstation_view


class GraphIframeRegressionTests(unittest.TestCase):
    def test_iframe_helpers_do_not_use_base64_data_uris(self):
        for fn in (evidence_graph._iframe, dashboard._iframe, workstation_view.render_trace_ai_workstation):
            src = inspect.getsource(fn)
            self.assertNotIn("data:text/html;base64", src)

    def test_large_html_payload_passed_directly_to_st_iframe(self):
        large_html = "<!DOCTYPE html><html><body>" + ("x" * (4 * 1024 * 1024)) + "</body></html>"
        with patch("streamlit.iframe") as mock_iframe:
            evidence_graph._iframe(large_html, 740)
            mock_iframe.assert_called_once()
            args, kwargs = mock_iframe.call_args
            self.assertEqual(args[0], large_html)
            self.assertEqual(kwargs.get("height"), 740)

    def test_cytoscape_html_valid_across_small_and_medium_graphs(self):
        for n_tracks in (3, 45):
            sc = scenario()
            extra_rows = [
                obs(
                    f"OBS-{i}", "srcA", "CAM-01", float(i + 1),
                    obj="person", track=f"CAM-01-T-{i}",
                    status="Approved" if i % 2 == 0 else "Pending",
                )
                for i in range(n_tracks)
            ]
            sc.observations = pd.concat([sc.observations, frame(extra_rows)], ignore_index=True)
            if n_tracks >= 2:
                sc.associations = [association("srcA", "CAM-01-T-0", "srcB", "CAM-02-T7-backpack", status="Approved")]
            eg = build_evidence_graph(sc)
            nodes = list(eg.graph.nodes)
            html = render_cytoscape_graph_html(eg, nodes)
            self.assertIn('id="cy"', html)
            self.assertIn("cytoscape(", html)
            self.assertIn("const ELEMENTS =", html)
            self.assertIn("CAM-01-T-0", html)
            self.assertIn("ESTIMATED", html)


if __name__ == "__main__":
    unittest.main()
