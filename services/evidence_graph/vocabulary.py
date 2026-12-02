"""Graph -> audio: investigator-reviewable vocabulary suggestions from the case evidence graph.

``suggest_terms`` lists words the case graph already holds that may help Whisper recognise speech in the case's
recordings (passed as hotwords in the Audio page's vocabulary box). Nothing is applied automatically: the Audio page
shows the suggestions with their provenance and the investigator chooses which to ADD. The transcription keeps
recording which vocabulary it used (``whisper_transcriber`` word-timings file), so every later transcript states the
terms it was biased toward. A vocabulary term can also make Whisper "hear" a listed word that was not said; that is
why each suggestion says where it came from.

Sources (all from the case graph, so already scoped to one investigation):
  - Spoken term nodes heard in the case's transcripts (names after a cue, places, organisations, vehicles,
    registration-like and reference codes, earlier vocabulary terms). Numeric kinds (dates, times, amounts, phone
    numbers) and generic place words are left out: Whisper already transcribes them and they bias nothing useful;
  - Location nodes (camera locations entered by the investigator);
  - Camera nodes (camera identifiers in the evidence registry).
"""
from __future__ import annotations

from typing import Any, Dict, List, Optional

from services.evidence_graph import schema as S

# Spoken-term kinds that are useful hotwords (words, names and codes, not numbers).
SUGGESTED_KINDS = ("person name (mentioned)", "location", "organisation", "vehicle", "registration-like code",
                   "reference code", "vocabulary term")
MAX_TERM_LEN = 60
NOTE = ("Suggestions only: add a term only if it may be spoken in this recording. A vocabulary term biases Whisper "
        "toward that word and can make it 'hear' a listed word that was not said; check transcripts against the "
        "audio. The vocabulary used is recorded with each transcription.")


def _ok(term: str) -> bool:
    return bool(term) and len(term) <= MAX_TERM_LEN and "," not in term


def terms_from_graph(G, used: Optional[List[str]] = None, source_id: Optional[str] = None) -> List[Dict[str, Any]]:
    """Suggestions from an already built graph (see ``suggest_terms``)."""
    used_l = {u.lower() for u in used or []}
    found: Dict[str, Dict[str, Any]] = {}

    def add(term: str, kind: str, origin: str, node: str, recordings=(), observation_ids=(), cameras=()):
        term = " ".join(str(term or "").split())
        if not _ok(term):
            return
        row = found.setdefault(term.lower(), {
            "term": term, "kinds": [], "origins": [], "nodes": [], "recordings": [], "observation_ids": [],
            "cameras": [], "already_in_vocabulary": term.lower() in used_l, "heard_in_this_recording": False})
        for key, values in (("kinds", [kind]), ("origins", [origin]), ("nodes", [node]),
                            ("recordings", recordings), ("observation_ids", observation_ids), ("cameras", cameras)):
            for v in values:
                if v and v not in row[key]:
                    row[key].append(v)
        if source_id and source_id in recordings:
            row["heard_in_this_recording"] = True

    for n, d in G.nodes(data=True):
        t = d.get("type")
        if t == S.MENTION and d.get("kind") in SUGGESTED_KINDS:
            segs = [u for u, _, e in G.in_edges(n, data=True) if e.get("relation") == "MENTIONS"]
            recs = sorted({str(G.nodes[u].get("source_id") or "") for u in segs} - {""})
            add(d.get("value") or d.get("label"), str(d.get("kind")),
                "heard in the case's transcripts (rule-based; model-made text)", n, recs,
                [G.nodes[u].get("observation_id", "") for u in segs])
        elif t == S.LOCATION:
            cams = sorted({G.nodes[u].get("camera_id", "") for u, _, e in G.in_edges(n, data=True)
                           if e.get("relation") == "LOCATED_NEAR"} - {""})
            add(d.get("label"), "camera location", "investigator-entered camera location (evidence registry)", n,
                cameras=cams)
        elif t == S.CAMERA and d.get("camera_id") not in (None, "", "UNASSIGNED"):
            add(d.get("camera_id"), "camera identifier", "camera identifier in the evidence registry", n,
                cameras=[d.get("camera_id")])
    rows = []
    for r in found.values():
        r["kind"] = ", ".join(r["kinds"])
        r["origin"] = "; ".join(r["origins"])
        r["occurrences"] = len(r["observation_ids"])
        rows.append(r)
    spoken = {k: i for i, k in enumerate(SUGGESTED_KINDS)}
    rows.sort(key=lambda r: (r["already_in_vocabulary"], min(spoken.get(k, 99) for k in r["kinds"]),
                             -len(r["recordings"]), -r["occurrences"], r["term"].lower()))
    return rows


def suggest_terms(case_id: str, source_id: Optional[str] = None, graph=None) -> List[Dict[str, Any]]:
    """Vocabulary suggestions for one investigation, each with its provenance.

    Every row: ``term``, ``kind``, ``origin`` (where it comes from), ``nodes`` (graph node IDs), ``recordings``
    (source IDs whose transcripts contain it), ``observation_ids`` (the transcript segments), ``cameras``,
    ``occurrences``, ``already_in_vocabulary`` (used by an earlier transcription of ``source_id``) and
    ``heard_in_this_recording``. The suggestions come from the WHOLE case graph (terms heard in other recordings are
    the useful ones); ``source_id`` only marks what that recording already used or contains. ``graph``: an already
    built case graph (``EvidenceGraph`` or networkx graph) to avoid rebuilding it. An empty case returns [].
    """
    if not case_id:
        return []
    if graph is None:
        from services.evidence_graph.engine import build_evidence_graph, load_case_data

        graph = build_evidence_graph(load_case_data(investigation_id=case_id))
    G = getattr(graph, "graph", graph)
    if source_id and f"src:{source_id}" not in G:
        source_id = None                   # not a recording of this case: nothing to mark
    used: List[str] = []
    if source_id:
        try:
            from services.audio import whisper_transcriber as WT

            used = WT.read_vocabulary(source_id)
        except Exception:
            used = []
    return terms_from_graph(G, used, source_id)
