"""Graph analysis over the evidence graph.

All functions are read-only and operate on `EvidenceGraph.graph` (a MultiDiGraph).
Structural registry edges (file -> camera, observation -> file) are useful for
navigation but say nothing about the incident, so the investigative analyses
(paths, communities, centrality) can exclude them.
"""

from __future__ import annotations

from datetime import datetime
from typing import Any, Dict, Iterable, List, Optional, Set, Tuple

import networkx as nx

from services.evidence_graph import schema as S

# VISUALISED_IN links a recording to a derived 3D reconstruction; EXAMINED_BY, IMPORTED_AS and IMPORTED_FROM_FIND
# link it to records about the file or its route into the case. Navigation only, never analysed.
# SPOKEN_IN links an anonymous speaker turn group to the recording its speaker file was made from.
STRUCTURAL_RELATIONS = {"CAPTURED_BY", "DETECTED_IN", "LOCATED_NEAR", "VISUALISED_IN",
                        "EXAMINED_BY", "IMPORTED_AS", "IMPORTED_FROM_FIND", "SPOKEN_IN"}


def _simple_undirected(G: nx.MultiDiGraph, relations: Optional[Set[str]] = None,
                       exclude: Optional[Set[str]] = None) -> nx.Graph:
    """Collapse parallel edges; weight = strongest confidence between the pair."""
    H = nx.Graph()
    H.add_nodes_from(G.nodes(data=True))
    for u, v, d in G.edges(data=True):
        rel = d["relation"]
        if relations is not None and rel not in relations:
            continue
        if exclude and rel in exclude:
            continue
        conf = float(d.get("confidence") or 0.0)
        if H.has_edge(u, v):
            if conf > H[u][v]["confidence"]:
                H[u][v].update(confidence=conf, relation=rel)
        else:
            H.add_edge(u, v, confidence=conf, relation=rel)
    for u, v, d in H.edges(data=True):
        # Strong evidence = short distance.
        d["distance"] = 1.0 / (d["confidence"] + 0.05)
    return H


# ---------------------------------------------------------------------------
# Traversal
# ---------------------------------------------------------------------------
def neighbourhood(G: nx.MultiDiGraph, center: str, depth: int = 1,
                  relations: Optional[Iterable[str]] = None) -> Set[str]:
    """Nodes reachable from `center` within `depth` hops (edges in either direction)."""
    if center not in G:
        return set()
    allowed = set(relations) if relations else None
    seen = {center}
    frontier = {center}
    for _ in range(max(0, depth)):
        nxt = set()
        for n in frontier:
            for _, m, d in G.out_edges(n, data=True):
                if allowed is None or d["relation"] in allowed:
                    nxt.add(m)
            for m, _, d in G.in_edges(n, data=True):
                if allowed is None or d["relation"] in allowed:
                    nxt.add(m)
        nxt -= seen
        seen |= nxt
        frontier = nxt
    return seen


def connected_evidence(G: nx.MultiDiGraph, center: str, depth: int = 2) -> List[Dict[str, Any]]:
    """Everything linked to `center`, with the hop distance, for an evidence listing."""
    if center not in G:
        return []
    H = _simple_undirected(G)
    lengths = nx.single_source_shortest_path_length(H, center, cutoff=depth)
    out = []
    for n, hops in sorted(lengths.items(), key=lambda kv: kv[1]):
        if n == center:
            continue
        d = G.nodes[n]
        out.append({"node": n, "hops": hops, "type": d["type"], "label": d.get("label", n),
                    "t_start": d.get("t_start"), "abs_start": d.get("abs_start", ""), "status": d.get("status", "")})
    return out


# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
def evidence_path(G: nx.MultiDiGraph, a: str, b: str, include_structural: bool = True) -> List[Dict[str, Any]]:
    """Shortest chain of recorded relationships between two nodes (fewest links).

    Each relationship counts as one link (see ``WEIGHTING_NOTE``): weighting by confidence made an
    unreviewed AI proposal look like a stronger link than a rule-based fact, which carries no
    confidence. Each hop reports its relation, origin and review status, so a proposal on the path
    stays visible as one. Returns one dict per hop, or [] if the nodes are not connected.
    """
    if a not in G or b not in G:
        return []
    H = _evidential(G) if not include_structural else _memo(G, "all_links", (), lambda: _simple_undirected(G))
    try:
        nodes = nx.shortest_path(H, a, b)
    except nx.NetworkXNoPath:
        return []
    hops = []
    for u, v in zip(nodes, nodes[1:]):
        # Report the actual directed edge (either direction). Prefer a recorded fact (rule, registry, investigator)
        # over an AI proposal, and only then the higher confidence: rules carry no confidence.
        candidates = [(u, v, d) for d in (G.get_edge_data(u, v) or {}).values()] + \
                     [(v, u, d) for d in (G.get_edge_data(v, u) or {}).values()]
        src, dst, data = max(candidates, key=lambda c: (c[2].get("origin") != S.ORIGIN_AI, c[2].get("confidence") or 0))
        hops.append({"from": src, "to": dst, "relation": data["relation"], "confidence": data["confidence"],
                     "reasoning": data["reasoning"], "origin": data["origin"], "status": data["status"]})
    return hops


# ---------------------------------------------------------------------------
# Communities and centrality
# ---------------------------------------------------------------------------
#
# Weighting (GRF-SCALE, 2026-11-29): each recorded relationship counts as one link. Most evidential
# relations come from deterministic rules and carry no confidence ("not applicable"); only AI
# proposals and investigator links carry a number. Weighting by confidence put unreviewed AI
# proposals ahead of rule-based facts (rule edges got the largest distance) and made Louvain divide
# by zero when no edge had a number. Counting links avoids mixing model scores with rules, and the
# unweighted algorithms (breadth-first search) are much faster on large cases.
#
# Results are memoised on the graph object itself (``G.graph``), keyed by the function, its
# parameters and the graph's size: the page's graph is cached by input fingerprint and never
# modified after it is built, so a rerun of the page does not recompute anything.
BETWEENNESS_SAMPLE = 200
WEIGHTING_NOTE = ("Each recorded relationship counts as one link; model scores are not used, so rule-based facts "
                  "and AI proposals are never put on one scale.")
_MEMO = "_trace_analysis_memo"


def _memo(G: nx.MultiDiGraph, name: str, params: Tuple, compute):
    store = G.graph.setdefault(_MEMO, {})
    key = (name, params, G.number_of_nodes(), G.number_of_edges())
    if key not in store:
        store[key] = compute()
    return store[key]


def _evidential(G: nx.MultiDiGraph) -> nx.Graph:
    """Evidential relationships only (registry links excluded), parallel edges collapsed. Do not modify."""
    return _memo(G, "evidential", (), lambda: _simple_undirected(G, exclude=STRUCTURAL_RELATIONS))


def evidence_communities(G: nx.MultiDiGraph, min_size: int = 3, seed: int = 42) -> List[Set[str]]:
    """Louvain communities over evidential (non-registry) relationships, each counted once.

    Registry edges are excluded so clusters reflect incident structure rather than
    simply "everything from the same file". Deterministic for a fixed seed.
    """
    def compute():
        H = _evidential(G)
        core = H.subgraph([n for n in H.nodes if H.degree(n) > 0])
        if core.number_of_edges() == 0:
            return []
        comms = nx.community.louvain_communities(core, weight=None, seed=seed)
        return sorted((set(c) for c in comms if len(c) >= min_size), key=lambda c: (-len(c), sorted(c)[0]))

    return [set(c) for c in _memo(G, "communities", (min_size, seed), compute)]


METRIC_MEANING = {
    "betweenness": "How often the item lies on the shortest chains of recorded relationships between other "
                   "evidence (a bridge).",
    "degree": "Share of other items it is directly linked to (a hub).",
    "closeness": "How few links separate it from everything it is connected to.",
}
METRIC_LIMITS = ("Centrality describes the position of an item in the recorded relationships only. It depends on "
                 "what was analysed and linked, is not a measure of importance or involvement, and says nothing "
                 "about any person.")


def centrality_basis(G: nx.MultiDiGraph) -> str:
    """How the betweenness figures were obtained, for display next to them."""
    n = _evidential(G).number_of_nodes()
    if n <= BETWEENNESS_SAMPLE:
        return f"{WEIGHTING_NOTE} Betweenness is exact ({n} items)."
    return (f"{WEIGHTING_NOTE} Betweenness is estimated from {BETWEENNESS_SAMPLE} of {n} start points, sampled "
            "with a fixed seed (repeatable); the order of close values can differ from the exact one.")


def key_evidence(G: nx.MultiDiGraph, top_n: int = 8) -> List[Dict[str, Any]]:
    """Rank incident-level nodes by betweenness (bridging), then degree (hub); closeness is shown too.

    Cameras, files and locations are excluded from the ranking: they are always
    highly connected by construction and would crowd out actual evidence. Heard words and
    anonymous speaker turn groups (``S.NON_RANKED_TYPES``) are excluded too: they are groupings
    of model output, and a ranked speaker could be misread as "the central person". See
    ``METRIC_MEANING`` and ``METRIC_LIMITS`` for what the numbers mean. Closeness does not
    affect the order, so it is computed only for the rows returned.
    """
    def ranked():
        H = _evidential(G)
        candidates = [n for n, d in G.nodes(data=True) if d["type"] not in S.STRUCTURAL_TYPES
                      and d["type"] not in S.NON_RANKED_TYPES and H.degree(n) > 0]
        if not candidates:
            return []
        n_all = H.number_of_nodes()
        k = BETWEENNESS_SAMPLE if n_all > BETWEENNESS_SAMPLE else None
        betweenness = nx.betweenness_centrality(H, k=k, seed=42)
        degree = nx.degree_centrality(H)
        rows = []
        for n in candidates:
            d = G.nodes[n]
            rows.append({"node": n, "label": d.get("label", n), "type": d["type"],
                         "betweenness": round(betweenness.get(n, 0.0), 4), "degree": round(degree.get(n, 0.0), 4),
                         "closeness": None, "status": d.get("status", "")})
        rows.sort(key=lambda r: (r["betweenness"], r["degree"], r["node"]), reverse=True)
        return rows

    def top():
        H = _evidential(G)
        rows = [dict(r) for r in _memo(G, "key_ranked", (), ranked)[:top_n]]
        for r in rows:   # per connected component (Wasserman-Faust), as before
            r["closeness"] = round(nx.closeness_centrality(H, u=r["node"]), 4)
        return rows

    return [dict(r) for r in _memo(G, "key_evidence", (top_n,), top)]


def link_proposals(G: nx.MultiDiGraph, top_n: int = 10, min_score: float = 0.0) -> List[Dict[str, Any]]:
    """Pairs of evidence items that share linked neighbours but have no relationship themselves.

    Scored with the Adamic-Adar index (shared neighbours, weighted so that rare shared
    neighbours count more). These are suggestions of where to look, for an investigator to
    check against the original evidence; nothing here is stored or treated as a relationship.
    Registry links and structural items (cameras, files, locations) are left out, and an
    observation is never proposed to link to another observation of the same source track.
    """
    def compute():
        H = _evidential(G)
        # Speaker turn groups are left out: every pair of segments of one label would be "proposed".
        evidence = {n for n, d in G.nodes(data=True) if d["type"] not in S.STRUCTURAL_TYPES
                    and d["type"] != S.SPEAKER and H.degree(n) > 0}
        if len(evidence) < 3:
            return []
        sub = H.subgraph(evidence)
        pairs = []
        for u in sub:
            seen_v: Set[str] = set()
            for nbr in sub[u]:
                for v in sub[nbr]:
                    if v > u and v not in seen_v and not sub.has_edge(u, v):
                        seen_v.add(v)
                        pairs.append((u, v))
        if not pairs:
            return []
        rows = []
        for u, v, score in nx.adamic_adar_index(sub, pairs):
            if score <= min_score:
                continue
            shared = sorted(set(sub[u]) & set(sub[v]))
            rows.append({"a": u, "b": v, "a_label": G.nodes[u].get("label", u), "b_label": G.nodes[v].get("label", v),
                         "score": round(float(score), 3), "shared": [G.nodes[s].get("label", s) for s in shared],
                         "status": "PROPOSAL ONLY: not a relationship until an investigator records one"})
        rows.sort(key=lambda r: (-r["score"], r["a"], r["b"]))
        return rows[:top_n]

    return [dict(r) for r in _memo(G, "link_proposals", (top_n, min_score), compute)]


def isolated_evidence(G: nx.MultiDiGraph) -> List[Dict[str, Any]]:
    """Evidence items with no evidential relationship at all (only registry links).

    Useful as a check list: an observation that nothing else relates to may be noise, or a
    link that has not been analysed or recorded yet.
    """
    H = _evidential(G)
    out = []
    for n, d in G.nodes(data=True):
        if d["type"] in S.STRUCTURAL_TYPES or d["type"] in S.NON_RANKED_TYPES:
            continue
        if H.degree(n) == 0:
            out.append({"node": n, "label": d.get("label", n), "type": d["type"], "status": d.get("status", "")})
    return sorted(out, key=lambda r: (r["type"], r["label"]))


# ---------------------------------------------------------------------------
# Time
# ---------------------------------------------------------------------------
def nodes_in_window(G: nx.MultiDiGraph, start: Optional[float] = None, end: Optional[float] = None,
                    abs_start: Optional[datetime] = None, abs_end: Optional[datetime] = None) -> Set[str]:
    """Nodes whose time span intersects the window.

    Use (start, end) for source-relative seconds, or (abs_start, abs_end) for
    wall-clock time; the latter only matches nodes from anchored sources.
    """
    out = set()
    for n, d in G.nodes(data=True):
        if abs_start is not None or abs_end is not None:
            if not d.get("abs_start"):
                continue
            n0 = datetime.fromisoformat(d["abs_start"])
            n1 = datetime.fromisoformat(d.get("abs_end") or d["abs_start"])
            if (abs_end is None or n0 <= abs_end) and (abs_start is None or n1 >= abs_start):
                out.add(n)
        else:
            t0, t1 = d.get("t_start"), d.get("t_end")
            if t0 is None:
                continue
            t1 = t0 if t1 is None else t1
            if (end is None or t0 <= end) and (start is None or t1 >= start):
                out.add(n)
    return out


TEMPORAL_NOTE = ("Times are seconds from the start of each recording. Recordings are not aligned with each other "
                 "unless their start time is anchored, so compare bins across recordings only on the wall clock.")


def activity_over_time(G: nx.MultiDiGraph, bin_s: float = 60.0) -> List[Dict[str, Any]]:
    """Timed evidence items per recording and time bin (GRF-TMP): how evidence accumulates in each recording.

    Counts every non-structural node with a start time (observations, tracked entities, speech,
    events) in the bin containing its start, per recording, on that recording's own clock.
    """
    bin_s = float(bin_s) if bin_s and bin_s > 0 else 60.0
    bins: Dict[Tuple[str, int], Dict[str, Any]] = {}
    for _, d in G.nodes(data=True):
        t = d.get("t_start")
        if t is None or d.get("type") in S.STRUCTURAL_TYPES:
            continue
        k = int(float(t) // bin_s)
        key = (str(d.get("source_id") or "-"), k)
        rec = bins.setdefault(key, {"source_id": key[0], "bin_start_s": round(k * bin_s, 3),
                                    "bin_end_s": round((k + 1) * bin_s, 3), "items": 0, "by_type": {}})
        rec["items"] += 1
        rec["by_type"][d.get("type")] = rec["by_type"].get(d.get("type"), 0) + 1
    return sorted(bins.values(), key=lambda r: (r["source_id"], r["bin_start_s"]))


def entity_time_spans(G: nx.MultiDiGraph) -> List[Dict[str, Any]]:
    """First and last sighting of each tracked entity, ordered by first sighting (ESTIMATED track spans)."""
    rows = []
    for n, d in G.nodes(data=True):
        if d.get("type") not in S.ENTITY_TYPES or d.get("t_start") is None:
            continue
        t0, t1 = float(d["t_start"]), float(d.get("t_end") if d.get("t_end") is not None else d["t_start"])
        rows.append({"node": n, "label": d.get("label", n), "type": d.get("type"),
                     "source_id": d.get("source_id"), "camera_id": d.get("camera_id"),
                     "first_s": round(t0, 2), "last_s": round(t1, 2), "span_s": round(t1 - t0, 2),
                     "observations": d.get("observation_count"), "abs_start": d.get("abs_start"),
                     "epistemic": "ESTIMATED"})
    return sorted(rows, key=lambda r: (r["source_id"] or "", r["first_s"], r["label"]))


def chronological(G: nx.MultiDiGraph, nodes: Iterable[str]) -> List[str]:
    """Order nodes by wall-clock time when anchored, else by source then offset; untimed last."""
    def key(n):
        d = G.nodes[n]
        if d.get("abs_start"):
            return (0, d["abs_start"], "", 0.0)
        if d.get("t_start") is not None:
            return (1, "", d.get("source_id", ""), float(d["t_start"]))
        return (2, "", d.get("source_id", ""), 0.0)
    return sorted(nodes, key=key)


# ---------------------------------------------------------------------------
# Anonymous communication network
# ---------------------------------------------------------------------------
COMMS_NOTES = {
    "speakers": "Speaker labels are anonymous turn groups of ONE recording (baseline method or recording channel), "
                "never people; 'Speaker A' of two recordings is not the same voice. Segment-to-speaker links are "
                "unvalidated model output (Pending).",
    "similarity": "Voice similarity links are cosine similarities of uncalibrated voice features at or above the "
                  "audio module's review flag: a similarity measurement, not identity, and not a probability. "
                  "Listen to both recordings before recording any link.",
    "entities": "Shared terms are words in model-made transcript text found by rules; a word heard in two "
                "recordings is a lead to listen to, not evidence that the recordings are connected, and a name "
                "heard identifies no one.",
}


def communication_network(G: nx.MultiDiGraph) -> Dict[str, Any]:
    """Summary of the anonymous communication network of a case graph (read only, memoised).

    ``recordings``: each recording with transcript segments or speaker labels, its anonymous speakers (turns,
    seconds, segments linked by SPOKEN_BY, terms heard in those segments). ``similarity_links``: every
    POSSIBLY_SAME_VOICE edge with its measured value and status. ``shared_terms``: Spoken term nodes heard in two or
    more recordings, with each occurrence (segment, time, speaker label when linked). ``notes``: the uncertainty
    labels to show next to these tables. Nothing here ranks speakers or claims identity.
    """
    def compute():
        names = {d.get("source_id"): d.get("label") for _, d in G.nodes(data=True)
                 if d.get("type") in S.SOURCE_TYPES and d.get("source_id")}
        segments_of: Dict[str, int] = {}
        speaker_of: Dict[str, List[str]] = {}
        for n, d in G.nodes(data=True):
            if d.get("type") == S.TRANSCRIPT:
                sid = str(d.get("source_id") or "")
                segments_of[sid] = segments_of.get(sid, 0) + 1
                speaker_of[n] = [G.nodes[v].get("speaker_label", v) for _, v, e in G.out_edges(n, data=True)
                                 if e["relation"] == "SPOKEN_BY"]
        recordings: Dict[str, Dict[str, Any]] = {}

        def rec_row(sid: str) -> Dict[str, Any]:
            return recordings.setdefault(sid, {"source_id": sid, "recording": names.get(sid, sid),
                                               "transcript_segments": segments_of.get(sid, 0),
                                               "segments_with_speaker": 0, "speakers": []})

        for sid in segments_of:
            rec_row(sid)
        for n, d in G.nodes(data=True):
            if d.get("type") != S.SPEAKER:
                continue
            segs = [u for u, _, e in G.in_edges(n, data=True) if e["relation"] == "SPOKEN_BY"]
            terms = sorted({G.nodes[m].get("label", m) for u in segs for _, m, e in G.out_edges(u, data=True)
                            if e["relation"] == "MENTIONS"})
            row = rec_row(str(d.get("source_id") or ""))
            row["segments_with_speaker"] += len(segs)
            row["speakers"].append({"node": n, "label": d.get("speaker_label", n), "mode": d.get("mode", ""),
                                    "turns": d.get("turns"), "total_s": d.get("total_s"),
                                    "segments_linked": len(segs), "terms_heard": terms,
                                    "status": d.get("status", ""), "epistemic": d.get("epistemic_class", "")})
        for row in recordings.values():
            row["speakers"].sort(key=lambda s: str(s["label"]))
        links = []
        for u, v, e in G.edges(data=True):
            if e["relation"] != "POSSIBLY_SAME_VOICE":
                continue
            du, dv = G.nodes[u], G.nodes[v]
            links.append({"a": u, "b": v, "speaker_a": du.get("speaker_label", u), "recording_a": du.get("recording", ""),
                          "speaker_b": dv.get("speaker_label", v), "recording_b": dv.get("recording", ""),
                          "cosine_similarity": e.get("similarity", e.get("confidence")),
                          "threshold": e.get("threshold"), "origin": e.get("origin", ""), "status": e.get("status", ""),
                          "measure": e.get("measure", ""), "note": e.get("note", "")})
        links.sort(key=lambda r: (-(r["cosine_similarity"] or 0.0), r["a"], r["b"]))
        shared = []
        for n, d in G.nodes(data=True):
            if d.get("type") != S.MENTION:
                continue
            occ = []
            for u, _, e in G.in_edges(n, data=True):
                if e["relation"] != "MENTIONS":
                    continue
                du = G.nodes[u]
                occ.append({"observation_id": du.get("observation_id", ""), "node": u,
                            "source_id": du.get("source_id", ""), "recording": names.get(du.get("source_id"), ""),
                            "t_start": du.get("t_start"), "timestamp": du.get("timestamp", ""),
                            "speakers": speaker_of.get(u, [])})
            recs = sorted({o["source_id"] for o in occ if o["source_id"]})
            if len(recs) < 2:
                continue
            occ.sort(key=lambda o: (str(o["source_id"]), o["t_start"] if o["t_start"] is not None else 0.0))
            shared.append({"node": n, "term": d.get("label", n), "kind": d.get("kind", ""),
                           "recordings": [names.get(s, s) for s in recs], "recording_count": len(recs),
                           "occurrences": occ})
        shared.sort(key=lambda r: (-r["recording_count"], -len(r["occurrences"]), str(r["term"]).lower()))
        return {"recordings": sorted(recordings.values(), key=lambda r: str(r["recording"])),
                "similarity_links": links, "shared_terms": shared, "notes": dict(COMMS_NOTES)}

    import copy

    return copy.deepcopy(_memo(G, "communication_network", (), compute))
