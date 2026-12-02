"""GRF-ENT / NLP-MEN: terms heard in transcripts become Evidence Graph nodes linked to their segments."""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from tests.helpers import TempDatabaseCase  # noqa: E402  (must come before core.config)

from core.provenance import classify_graph_node  # noqa: E402
from services.audio import whisper_transcriber as WT  # noqa: E402
from services.evidence_graph import analysis as A  # noqa: E402
from services.evidence_graph import schema as S  # noqa: E402
from services.evidence_graph.engine import build_evidence_graph, load_case_data  # noqa: E402
from storage import db_manager  # noqa: E402


class SpokenTermGraphTests(TempDatabaseCase):
    def setUp(self):
        super().setUp()
        tmp = Path(self._saved_env["tmp_root"])
        self.a = db_manager.create_investigation("Terms A")["investigation_id"]
        self.b = db_manager.create_investigation("Terms B")["investigation_id"]
        said = {("A", 1): "Meet at 10:30 near Gate 4", ("A", 2): "The van left at 10:30", ("B", 1): "Call me at 10:30"}
        for x, case in (("A", self.a), ("B", self.b)):
            db_manager.save_source_record(f"SRC-T{x}", f"{x}.wav", str(tmp / f"{x}.wav"), "Audio", camera_id=f"AUD-{x}",
                                          sha256_hash=x * 64, investigation_id=case)
        for (x, n), text in said.items():
            db_manager.save_observation({
                "Observation ID": f"OBS-T{x}{n}", "Modality": "Audio", "Source": f"{x}.wav", "Source ID": f"SRC-T{x}",
                "Camera ID": f"AUD-{x}", "Timestamp": f"00:0{n}", "Timestamp (seconds)": float(n * 5),
                "Object": "speech", "Confidence": 0.5, "Observation": text, "Original Transcript": text,
                "English Translation": text, "Detected Language": "en", "Review Status": "Pending"},
                investigation_id=self.a if x == "A" else self.b)
        timings = WT.word_timings_path("SRC-TA")            # vocabulary recorded with recording A's transcription
        timings.parent.mkdir(parents=True, exist_ok=True)
        timings.write_text(json.dumps({"vocabulary": ["Gate 4"], "segments": []}), encoding="utf-8")

    def _graph(self, case):
        return build_evidence_graph(load_case_data(investigation_id=case)).graph

    def test_terms_link_the_segments_that_mention_them(self):
        G = self._graph(self.a)
        time_node = "mention:time:10:30"
        self.assertEqual(G.nodes[time_node]["type"], S.MENTION)
        into = sorted(u for u, _, d in G.in_edges(time_node, data=True) if d["relation"] == "MENTIONS")
        self.assertEqual(into, ["obs:OBS-TA1", "obs:OBS-TA2"], "both segments of this case, not case B's")
        vocab = [u for u, _, d in G.in_edges("mention:vocabulary term:gate 4", data=True)]
        self.assertEqual(vocab, ["obs:OBS-TA1"])
        edge = next(d for u, _, d in G.in_edges(time_node, data=True) if u == "obs:OBS-TA1")
        self.assertEqual((edge["origin"], list(edge["provenance"])), (S.ORIGIN_RULE, ["OBS-TA1"]))
        self.assertEqual(classify_graph_node(G.nodes[time_node])["epistemic_class"], "ESTIMATED")

    def test_a_shared_term_gives_an_evidence_path_between_recordings_segments(self):
        G = self._graph(self.a)
        hops = A.evidence_path(G, "obs:OBS-TA1", "obs:OBS-TA2", include_structural=False)
        self.assertTrue(hops, "control: a path exists")
        self.assertIn("mention:time:10:30", {h["to"] for h in hops} | {h["from"] for h in hops})

    def test_other_case_and_no_name_without_vocabulary(self):
        G_b = self._graph(self.b)
        self.assertNotIn("obs:OBS-TA1", G_b)
        self.assertIn("mention:time:10:30", G_b, "case B has its own term node")
        self.assertFalse(any(n.startswith("mention:vocabulary term:") for n in G_b), "B had no vocabulary")

    def test_graph_page_renders_with_spoken_terms(self):
        from streamlit.testing.v1 import AppTest

        at = AppTest.from_file(str(ROOT / "app.py"), default_timeout=180)
        at.session_state["active_investigation_id"] = self.a
        at.run()
        at.switch_page("ui/pages/evidence_graph.py").run()
        self.assertEqual([e.value.split("\n")[0] for e in at.exception], [])
        self.assertIn(S.MENTION, at.multiselect(key="g_types").options)


if __name__ == "__main__":
    import unittest

    unittest.main()
