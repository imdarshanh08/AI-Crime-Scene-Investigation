"""GRF-COMMS (Stage F): anonymous speakers, heard entities, voice similarity and vocabulary suggestions in the graph.

Synthetic data only: speaker files and call-analysis reports are written into the temporary outputs folder in the
contract of ``speaker_segments.segment_recording`` and ``call_analysis.run_call_analysis`` (entities come from the
real ``conversation_intel`` rules over the synthetic transcripts).
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from tests.helpers import TempDatabaseCase  # noqa: E402  (must come before core.config)

import pandas as pd  # noqa: E402

from core.provenance import classify_graph_edge, classify_graph_node  # noqa: E402
from services.audio import call_analysis as CA  # noqa: E402
from services.audio import conversation_intel as CI  # noqa: E402
from services.audio import speaker_segments as SS  # noqa: E402
from services.audio import whisper_transcriber as WT  # noqa: E402
from services.evidence_graph import analysis as A  # noqa: E402
from services.evidence_graph import schema as S  # noqa: E402
from services.evidence_graph import vocabulary as VOC  # noqa: E402
from services.evidence_graph.engine import CaseData, build_evidence_graph, load_case_data  # noqa: E402
from storage import db_manager  # noqa: E402

E_A = [1.0] * 19 + [0.0] * 19                 # voice of CA1 "Speaker A"
E_A2 = [1.0] * 19 + [0.05] * 19               # near-identical features in CA2 (cosine 0.9988)
E_B = [0.0] * 19 + [1.0] * 19                 # a different voice (cosine 0 with E_A)
RAVI = "ent:person name (mentioned):ravi"

TRANSCRIPTS = {   # observation: (source, case key, start, end, text)
    "OBS-A1-1": ("SRC-CA1", "A", 1.0, 3.0, "I met Ravi near MG Road"),
    "OBS-A1-2": ("SRC-CA1", "A", 5.0, 7.0, "Bring the white van tomorrow"),
    "OBS-A2-1": ("SRC-CA2", "A", 2.0, 4.0, "Ravi said the van is ready"),
    "OBS-B1-1": ("SRC-CB1", "B", 1.0, 3.0, "I met Ravi at Koramangala Station"),
}


def speaker_record(sid, case, sha, segments, speakers):
    return {"source_id": sid, "case_id": case, "audio_file": f"{sid}.wav", "sha256": sha, "mode": "cluster",
            "method": SS.METHOD_CLUSTER.format(w=SS.WINDOW_S, t=SS.SILHOUETTE_THRESHOLD), "version": SS.VERSION,
            "parameters": {}, "created_at": "2026-11-30T12:00:00",
            "segments": [{"start": a, "end": b, "speaker": s, "channel": None, "confidence": None}
                         for a, b, s in segments],
            "speakers": [{"label": lab, "channel": None, "total_s": tot, "segments": n, "windows": 4,
                          "mean_embedding": emb} for lab, tot, n, emb in speakers],
            "embedding": {"type": "MFCC", "dims": 38}, "clustering": None, "skipped_regions": 0,
            "limitations": SS.LIMITATIONS}


class AnonymousCommsGraphTests(TempDatabaseCase):
    def setUp(self):
        super().setUp()
        self.tmp = Path(self._saved_env["tmp_root"])
        self.case = {"A": db_manager.create_investigation("Comms A")["investigation_id"],
                     "B": db_manager.create_investigation("Comms B")["investigation_id"]}
        self.sha = {"SRC-CA1": "a" * 64, "SRC-CA2": "b" * 64, "SRC-CB1": "c" * 64}
        for sid, key in (("SRC-CA1", "A"), ("SRC-CA2", "A"), ("SRC-CB1", "B")):
            db_manager.save_source_record(sid, f"{sid}.wav", str(self.tmp / f"{sid}.wav"), "Audio",
                                          camera_id=f"AUD-{sid[-3:]}", sha256_hash=self.sha[sid],
                                          investigation_id=self.case[key])
        self.rows = {}
        for oid, (sid, key, t0, t1, text) in TRANSCRIPTS.items():
            row = {"Observation ID": oid, "Modality": "Audio", "Source": f"{sid}.wav", "Source ID": sid,
                   "Camera ID": f"AUD-{sid[-3:]}", "Timestamp": f"00:0{int(t0)}", "Timestamp (seconds)": t0,
                   "Segment End (seconds)": t1, "Object": "speech", "Confidence": 0.5, "Observation": text,
                   "Original Transcript": text, "English Translation": text, "Detected Language": "en",
                   "Review Status": "Pending"}
            db_manager.save_observation(row, investigation_id=self.case[key])
            self.rows[oid] = row
        self.write_speakers("SRC-CA1", "A", [(0.0, 4.0, "Speaker A"), (4.5, 8.0, "Speaker B")],
                            [("Speaker A", 4.0, 1, E_A), ("Speaker B", 3.5, 1, E_B)])
        self.write_speakers("SRC-CA2", "A", [(1.5, 5.0, "Speaker A")], [("Speaker A", 3.5, 1, E_A2)])
        self.write_speakers("SRC-CB1", "B", [(0.0, 4.0, "Speaker A")], [("Speaker A", 4.0, 1, E_A)])
        self.write_report("SRC-CA1", "A")
        self.write_report("SRC-CA2", "A", extra=[{"kind": "location", "value": "Gone Street", "method": "test",
                                                   "source_id": "SRC-CA2", "observation_id": "OBS-GONE",
                                                   "start": 9.0, "end": 10.0, "timestamp": "00:09",
                                                   "excerpt": "Gone Street", "finding_id": "gone"}])
        self.write_report("SRC-CB1", "B")
        timings = WT.word_timings_path("SRC-CA1")        # vocabulary recorded with CA1's transcription
        timings.parent.mkdir(parents=True, exist_ok=True)
        timings.write_text(json.dumps({"vocabulary": ["MG Road"], "segments": []}), encoding="utf-8")

    # -- synthetic derived files in the producers' contracts ------------------------------------
    def write_speakers(self, sid, key, segments, speakers, case_override=None):
        rec = speaker_record(sid, case_override or self.case[key], self.sha[sid], segments, speakers)
        path = SS.speakers_path(sid)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(rec, indent=1), encoding="utf-8")
        return path

    def write_report(self, sid, key, extra=()):
        case_rows = [r for oid, r in self.rows.items() if TRANSCRIPTS[oid][1] == key]
        segs = CI.segments_from_observations(case_rows)
        intel = CI.analyse_conversation(segs, focus_source_id=sid)
        intel["entities"] = list(intel["entities"]) + list(extra)
        rep = {"report_type": "investigative_call_analysis", "version": CA.VERSION, "source_id": sid,
               "case_id": self.case[key], "source_name": f"{sid}.wav", "camera_id": f"AUD-{sid[-3:]}",
               "modality": "Audio", "created_at": "2026-11-30T12:00:00", "playback_path": None,
               "original": {}, "gatekeeper": {"allowed": True}, "processing": [], "channels": None,
               "transcription": {"mode": "mono", "model": "tiny", "reused": True, "languages": [], "segments": []},
               "speakers": None, "intel": intel, "summary": [], "uncertainty": CA.UNCERTAINTY,
               "limitations": CA.LIMITATIONS}
        folder = CA.reports_dir()
        folder.mkdir(parents=True, exist_ok=True)
        (folder / f"{sid}_20261130_120000.json").write_text(json.dumps(rep, indent=1), encoding="utf-8")

    def graph(self, key):
        return build_evidence_graph(load_case_data(investigation_id=self.case[key]))

    # -- tests --------------------------------------------------------------------------------------
    def test_speaker_nodes_and_segment_links_stay_in_their_case(self):
        G = self.graph("A").graph
        spk = sorted(n for n, d in G.nodes(data=True) if d["type"] == S.SPEAKER)
        self.assertEqual(spk, ["spk:SRC-CA1:Speaker A", "spk:SRC-CA1:Speaker B", "spk:SRC-CA2:Speaker A"])
        node = G.nodes["spk:SRC-CA1:Speaker A"]
        self.assertEqual(classify_graph_node(node)["epistemic_class"], "ESTIMATED")
        self.assertIn("not a person", node["note"])
        self.assertTrue(G.has_edge("spk:SRC-CA1:Speaker A", "src:SRC-CA1"))
        self.assertIn("SPOKEN_IN", A.STRUCTURAL_RELATIONS)
        spoken_by = {(u, v): d for u, v, d in G.edges(data=True) if d["relation"] == "SPOKEN_BY"}
        self.assertEqual(sorted(spoken_by), [("obs:OBS-A1-1", "spk:SRC-CA1:Speaker A"),
                                             ("obs:OBS-A1-2", "spk:SRC-CA1:Speaker B"),
                                             ("obs:OBS-A2-1", "spk:SRC-CA2:Speaker A")])
        for d in spoken_by.values():
            self.assertEqual((d["origin"], d["status"], d["confidence"]), (S.ORIGIN_AI, "Pending", None))
            self.assertEqual(classify_graph_edge({**d, "status": "Approved"})["epistemic_class"], "ESTIMATED",
                             "approval never changes the class")
        G_b = self.graph("B").graph
        self.assertIn("spk:SRC-CB1:Speaker A", G_b)
        self.assertFalse(any(n.startswith("spk:SRC-CA") or n.startswith("obs:OBS-A") for n in G_b))
        self.assertFalse(any(n.startswith("spk:SRC-CB") for n in G))

    def test_possibly_same_voice_is_a_pending_measurement_never_across_cases(self):
        G = self.graph("A").graph
        voice = [(u, v, d) for u, v, d in G.edges(data=True) if d["relation"] == "POSSIBLY_SAME_VOICE"]
        self.assertEqual([(u, v) for u, v, _ in voice], [("spk:SRC-CA1:Speaker A", "spk:SRC-CA2:Speaker A")])
        d = voice[0][2]
        measured = next(p["cosine_similarity"] for p in SS.compare_speakers(self.case["A"])["pairs"]
                        if {p["source_a"], p["source_b"]} == {"SRC-CA1", "SRC-CA2"} and p["speaker_a"] == "Speaker A"
                        and p["speaker_b"] == "Speaker A")
        self.assertAlmostEqual(d["confidence"], measured, places=3)
        self.assertGreaterEqual(d["confidence"], SS.HIGH_SIMILARITY_FLAG)
        self.assertEqual((d["origin"], d["status"], d["threshold"]), (S.ORIGIN_AI, "Pending", SS.HIGH_SIMILARITY_FLAG))
        self.assertIn("not identity", d["measure"])
        self.assertIn("not identity", d["note"])
        self.assertEqual(classify_graph_edge({**d, "status": "Approved"})["epistemic_class"], "INFERRED")
        G_b = self.graph("B").graph
        self.assertFalse(any(d["relation"] == "POSSIBLY_SAME_VOICE" for _, _, d in G_b.edges(data=True)),
                         "case B's identical voice features never link to case A")
        single = build_evidence_graph(load_case_data(source_id="SRC-CA1", investigation_id=self.case["A"])).graph
        self.assertFalse(any(d["relation"] == "POSSIBLY_SAME_VOICE" for _, _, d in single.edges(data=True)))

    def test_entities_are_heard_words_shared_across_recordings_of_one_case(self):
        eg = self.graph("A")
        G = eg.graph
        self.assertEqual(G.nodes[RAVI]["type"], S.MENTION)
        self.assertIn("not an identification", G.nodes[RAVI]["note"])
        into = sorted(u for u, _, d in G.in_edges(RAVI, data=True) if d["relation"] == "MENTIONS")
        self.assertEqual(into, ["obs:OBS-A1-1", "obs:OBS-A2-1"])
        self.assertEqual(G.nodes[RAVI]["recordings"], ["SRC-CA1", "SRC-CA2"])
        self.assertIn("ent:location:mg road", G)
        self.assertTrue(any(b["from_node"] == "obs:OBS-GONE" and b["relation"] == "MENTIONS"
                            for b in eg.broken_references), "a cited segment that is gone is reported")
        G_b = self.graph("B").graph
        self.assertEqual([u for u, _, _ in G_b.in_edges(RAVI, data=True)], ["obs:OBS-B1-1"])
        self.assertNotIn("ent:location:koramangala station", G)

    def test_speakers_and_entities_are_not_ranked_as_key_evidence(self):
        G = self.graph("A").graph
        key = A.key_evidence(G, top_n=100)
        self.assertTrue(key, "control: transcript segments are ranked")
        self.assertFalse({r["type"] for r in key} & set(S.NON_RANKED_TYPES))
        self.assertFalse(any(G.nodes[n]["type"] == S.SPEAKER for p in A.link_proposals(G, top_n=100)
                             for n in (p["a"], p["b"])))
        self.assertFalse(any(r["type"] in S.NON_RANKED_TYPES for r in A.isolated_evidence(G)))

    def test_fingerprint_follows_the_case_speaker_files_only(self):
        fp = load_case_data(investigation_id=self.case["A"]).fingerprint()
        self.write_speakers("SRC-CB1", "B", [(0.0, 2.0, "Speaker A")], [("Speaker A", 2.0, 1, E_B)])
        self.assertEqual(load_case_data(investigation_id=self.case["A"]).fingerprint(), fp, "case B's file")
        self.write_speakers("SRC-CA2", "A", [(1.5, 5.5, "Speaker A")], [("Speaker A", 4.0, 1, E_A2)])
        self.assertNotEqual(load_case_data(investigation_id=self.case["A"]).fingerprint(), fp)

    def test_a_speaker_file_of_another_case_is_reported_not_used(self):
        self.write_speakers("SRC-CA2", "A", [(1.5, 5.0, "Speaker A")], [("Speaker A", 3.5, 1, E_A2)],
                            case_override=self.case["B"])
        eg = self.graph("A")
        self.assertNotIn("spk:SRC-CA2:Speaker A", eg.graph)
        self.assertTrue(any("another case" in b["missing"] for b in eg.broken_references))

    def test_communication_network_summary(self):
        net = A.communication_network(self.graph("A").graph)
        by_rec = {r["source_id"]: r for r in net["recordings"]}
        self.assertEqual(sorted(by_rec), ["SRC-CA1", "SRC-CA2"])
        self.assertEqual([s["label"] for s in by_rec["SRC-CA1"]["speakers"]], ["Speaker A", "Speaker B"])
        self.assertIn("Ravi (name heard)", by_rec["SRC-CA1"]["speakers"][0]["terms_heard"])
        self.assertEqual(len(net["similarity_links"]), 1)
        self.assertEqual(net["similarity_links"][0]["status"], "Pending")
        shared = {r["node"]: r for r in net["shared_terms"]}
        self.assertEqual(shared[RAVI]["recording_count"], 2)
        self.assertEqual(sorted(o["speakers"][0] for o in shared[RAVI]["occurrences"]), ["Speaker A", "Speaker A"])
        self.assertIn("not identity", net["notes"]["similarity"])

    def test_suggest_terms_returns_case_terms_with_provenance(self):
        rows = {r["term"]: r for r in VOC.suggest_terms(self.case["A"], "SRC-CA1")}
        ravi = rows["Ravi"]
        self.assertIn("person name (mentioned)", ravi["kind"])
        self.assertEqual(ravi["recordings"], ["SRC-CA1", "SRC-CA2"])
        self.assertEqual(sorted(ravi["observation_ids"]), ["OBS-A1-1", "OBS-A2-1"])
        self.assertIn(RAVI, ravi["nodes"])
        self.assertTrue(ravi["heard_in_this_recording"])
        self.assertTrue(rows["MG Road"]["already_in_vocabulary"], "recorded vocabulary of CA1")
        self.assertFalse(any("Koramangala" in t for t in rows), "never a term from another case")
        self.assertEqual(VOC.suggest_terms(""), [])

    def test_chain_speaker_segment_visual_event(self):
        """RECORDING -> SPEAKER -> TRANSCRIPT SEGMENT -> ... -> EVENT on one recording's clock (synthetic CaseData)."""
        obs = pd.DataFrame([
            {"Observation ID": "V-1", "Source ID": "SRC-V", "Modality": "CCTV", "Object": "person",
             "Timestamp": "00:02", "Timestamp (seconds)": 2.0, "Confidence": 0.9, "Track ID": "CAM-V-T1-person",
             "Camera ID": "CAM-V", "Review Status": "Pending"},
            {"Observation ID": "V-S1", "Source ID": "SRC-V", "Modality": "Audio", "Object": "speech",
             "Timestamp": "00:01", "Timestamp (seconds)": 1.0, "Segment End (seconds)": 3.0, "Camera ID": "CAM-V",
             "Original Transcript": "over here", "English Translation": "over here", "Review Status": "Pending"}])
        data = CaseData(
            sources=[{"source_id": "SRC-V", "camera_id": "CAM-V", "modality": "CCTV", "source_name": "v.mp4"}],
            observations=obs,
            events=pd.DataFrame([{"event_id": "EV-1", "source_id": "SRC-V", "start_seconds": 1.5,
                                  "end_seconds": 2.5, "event_title": "Person", "object_category": "person"}]),
            event_members=pd.DataFrame([{"event_id": "EV-1", "observation_id": "V-1"}]),
            speakers=[{"source_id": "SRC-V", "file": "SRC-V.json", "digest": "x", "mode": "cluster", "method": "m",
                       "version": SS.VERSION, "sha256": "", "created_at": "",
                       "segments": [{"start": 0.5, "end": 3.5, "speaker": "Speaker A", "channel": None}],
                       "speakers": [{"label": "Speaker A", "channel": None, "total_s": 3.0}]}])
        G = build_evidence_graph(data).graph
        hops = A.evidence_path(G, "spk:SRC-V:Speaker A", "evt:EV-1", include_structural=False)
        rels = [h["relation"] for h in hops]
        self.assertEqual(rels[0], "SPOKEN_BY")
        self.assertIn("HEARD_DURING", rels)
        self.assertEqual(hops[0]["status"], "Pending", "the AI step stays visible on the path")

    def test_audio_page_vocabulary_control_adds_only_on_request(self):
        from streamlit.testing.v1 import AppTest

        case = self.case["A"]
        at = AppTest.from_file(str(ROOT / "app.py"), default_timeout=180)
        at.session_state["active_investigation_id"] = case
        at.run()
        at.switch_page("ui/pages/audio_analysis.py").run()
        self.assertEqual([e.value.split("\n")[0] for e in at.exception], [])
        at.toggle(key=f"audio_vocab_suggest_{case}").set_value(True).run()
        self.assertEqual([e.value.split("\n")[0] for e in at.exception], [])
        pick = at.multiselect(key=f"audio_vocab_pick_{case}")
        self.assertIn("Ravi", pick.options)
        self.assertNotIn("Ravi", at.session_state[f"audio_vocabulary_{case}"], "never auto-applied")
        pick.set_value(["Ravi"]).run()
        at.button(key=f"btn_audio_vocab_add_{case}").click().run()
        self.assertIn("Ravi", at.session_state[f"audio_vocabulary_{case}"])
        self.assertEqual([e.value.split("\n")[0] for e in at.exception], [])

    def test_graph_page_renders_speaker_inspector_and_network_tab(self):
        from streamlit.testing.v1 import AppTest

        at = AppTest.from_file(str(ROOT / "app.py"), default_timeout=180)
        at.session_state["active_investigation_id"] = self.case["A"]
        at.session_state["g_focus_override"] = "spk:SRC-CA1:Speaker A"
        at.run()
        at.switch_page("ui/pages/evidence_graph.py").run()
        self.assertEqual([e.value.split("\n")[0] for e in at.exception], [])
        self.assertIn(S.SPEAKER, at.multiselect(key="g_types").options)
        self.assertTrue(any(t.label == "Communication network" for t in at.tabs))
        self.assertTrue(any(b.key == "g_to_audio_spk:SRC-CA1:Speaker A" for b in at.button))


if __name__ == "__main__":
    import unittest

    unittest.main()
