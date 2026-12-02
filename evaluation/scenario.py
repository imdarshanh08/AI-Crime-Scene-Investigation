"""End-to-end evaluation on the case's own, investigator-labelled footage.

Compares system output with ground truth from evaluation/ground_truth.py:

Tracking          false-track rate, fragmentation (ID-switch proxy), appearance recall
Cross-camera      precision/recall, correct/false/missed association rates, pair AP;
                  for the re-ID method and two baselines (time+class, colour histogram)
Evidence graph    identity-link precision/recall, temporal direction accuracy,
                  provenance completeness of every edge
Reconstruction    per-identity retrieval precision/recall via graph traversal,
                  appearance-order accuracy (Kendall tau), timestamp deviation

Only labelled tracks are scored. Nothing is reported when the labels needed for a
metric are missing; the result says so instead.

Usage:  python -m evaluation.scenario
"""

from __future__ import annotations

from collections import defaultdict
from typing import Any, Dict

import networkx as nx
import pandas as pd

from core.timebase import Timebase
from evaluation import ground_truth as GT
from evaluation import metrics as M
from evaluation.results import save_result
from services.correlation import track_association as TA
from services.evidence_graph.engine import build_evidence_graph, load_case_data
from storage import db_manager

IDENTITY_RELATIONS = ("CROSSED_CAMERA", "POSSIBLY_SAME_OBJECT")


def _key(src: str, trk: str) -> str:
    return f"{src}:{trk}"


def run(save: bool = True) -> Dict[str, Any]:
    labels = GT.get_track_labels()
    tracks = TA.tracks_table()
    if tracks.empty or not labels:
        return {"status": "not evaluated", "reason": "No labelled tracks. Label tracks on the Evaluation page first."}
    tracks = tracks.assign(key=[_key(s, t) for s, t in zip(tracks["source_id"], tracks["track_id"])])
    by_key = tracks.set_index("key").to_dict("index")
    identity = {_key(s, t): v for (s, t), v in labels.items() if _key(s, t) in by_key}
    camera = {k: by_key[k]["camera_id"] for k in identity}
    appearances = GT.get_appearances()
    out: Dict[str, Any] = {"labelled_tracks": len(identity), "total_tracks": len(tracks),
                           "identities": sorted({v for v in identity.values() if v})}

    # ---------------------------------------------------------------- tracking
    gt_app = [(r["gt_identity"], r["camera_id"]) for r in appearances.to_dict("records")]
    out["tracking"] = M.track_labelling_metrics(identity, camera, gt_app)

    # ------------------------------------------------------------ association
    sources = db_manager.get_all_sources()
    tb = Timebase.from_sources(sources)
    transitions = {(r["camera_a"], r["camera_b"]): {**r, "configured": True}
                   for r in TA.get_transitions().to_dict("records")}
    labelled_tracks = tracks[tracks["key"].isin(identity)]
    scored = TA.score_pairs(labelled_tracks.drop(columns=["key"]), TA.load_embeddings(), tb, transitions)
    obs = db_manager.get_all_observations_df(modality="CCTV")
    obs_by_id = {r["Observation ID"]: r for r in obs.to_dict("records")}
    methods = {}
    for name in ("time_class", "colour", "reid_any", "reid_strong"):
        methods[name] = M.association_metrics(TA.method_pairs(scored, name, obs_by_id), identity, camera)
    truth = M.true_association_pairs(identity, camera)
    pair_scores = [(p["appearance"], (M._norm_pair(_key(p["a"]["source_id"], p["a"]["track_id"]),
                                                   _key(p["b"]["source_id"], p["b"]["track_id"])) in truth))
                   for p in scored if p["appearance"] is not None]
    out["association"] = {
        "methods": methods,
        "candidate_pairs": len(scored), "true_pairs": len(truth),
        "appearance_pair_AP": M.average_precision([s for s, _ in pair_scores], [y for _, y in pair_scores])
        if pair_scores else None,
    }

    # ------------------------------------------------------------ evidence graph
    case_ids = {s.get("investigation_id") for s in sources if s.get("investigation_id")}
    if len(case_ids) == 1:
        eg = build_evidence_graph(load_case_data(investigation_id=next(iter(case_ids))))
    else:
        eg = build_evidence_graph(load_case_data(allow_global=True))
    G = eg.graph
    predicted, directions = set(), []
    first_seen = {}
    for r in appearances.to_dict("records"):
        if r["t_start"] is not None and not pd.isna(r["t_start"]):
            first_seen[(r["gt_identity"], r["camera_id"])] = r["t_start"]
    for u, v, d in G.edges(data=True):
        if d["relation"] not in IDENTITY_RELATIONS or not (u.startswith("trk:") and v.startswith("trk:")):
            continue
        a, b = u[4:], v[4:]
        if a in identity and b in identity:
            predicted.add(M._norm_pair(a, b))
            if d["relation"] == "CROSSED_CAMERA" and identity[a] and identity[a] == identity[b]:
                # Direction is correct if the edge goes from the earlier to the later ground-truth appearance.
                ta = tb.to_absolute(by_key[a]["source_id"], first_seen.get((identity[a], camera[a])))
                tbb = tb.to_absolute(by_key[b]["source_id"], first_seen.get((identity[b], camera[b])))
                if ta is not None and tbb is not None:
                    directions.append(ta <= tbb)
    edges = list(G.edges(data=True))
    complete = sum(1 for _, _, d in edges if d.get("reasoning") and d.get("origin")
                   and any(str(p) for p in d.get("provenance", [])))
    out["graph"] = {
        "identity_links": M.set_prf(predicted, truth),
        "temporal_direction_accuracy": (sum(directions) / len(directions)) if directions else None,
        "directed_links_checked": len(directions),
        "provenance_completeness": complete / len(edges) if edges else None,
        "edges": len(edges), "contradictions": len(eg.contradictions),
    }

    # ---------------------------------------------------------- reconstruction
    H = nx.Graph()
    H.add_nodes_from(identity)
    for u, v, d in G.edges(data=True):
        if d["relation"] in IDENTITY_RELATIONS and u[4:] in identity and v[4:] in identity:
            H.add_edge(u[4:], v[4:])
    per_identity, taus, devs_pred, devs_true = {}, [], {}, {}
    members = defaultdict(list)
    for k, ident in identity.items():
        if ident:
            members[ident].append(k)
    for ident, ks in members.items():
        seed = min(ks, key=lambda k: by_key[k]["t_start"])
        retrieved = nx.node_connected_component(H, seed)
        per_identity[ident] = M.set_prf(retrieved, set(ks))
        # Chronological order of cameras: system (earliest track per camera, wall clock) vs ground truth.
        sys_first: Dict[str, Any] = {}
        for k in retrieved & set(ks):
            t = tb.to_absolute(by_key[k]["source_id"], by_key[k]["t_start"])
            if t is not None and (camera[k] not in sys_first or t < sys_first[camera[k]]):
                sys_first[camera[k]] = t
        # Timestamp deviation measures detection timing, so it uses every labelled track of the
        # identity, whether or not the graph linked it.
        for k in ks:
            devs_pred[(ident, camera[k])] = min(devs_pred.get((ident, camera[k]), float("inf")), by_key[k]["t_start"])
        gt_first = {}
        for (gid, cam), t0 in first_seen.items():
            if gid == ident:
                src = next((by_key[k]["source_id"] for k in ks if camera[k] == cam), None)
                t = tb.to_absolute(src, t0) if src else None
                if t is not None:
                    gt_first[cam] = t
                devs_true[(ident, cam)] = t0
        tau = M.kendall_tau(sorted(sys_first, key=sys_first.get), sorted(gt_first, key=gt_first.get))
        if tau is not None:
            taus.append(tau)
    retr = [v for v in per_identity.values()]
    out["reconstruction"] = {
        "per_identity_retrieval": per_identity,
        "mean_retrieval_precision": (sum(r["precision"] or 0 for r in retr) / len(retr)) if retr else None,
        "mean_retrieval_recall": (sum(r["recall"] or 0 for r in retr) / len(retr)) if retr else None,
        "order_kendall_tau_mean": (sum(taus) / len(taus)) if taus else None,
        "order_identities_checked": len(taus),
        "timestamp_deviation": M.timestamp_deviation(
            {k: v for k, v in devs_pred.items() if v != float("inf")}, devs_true),
    }
    out["status"] = "measured"
    if save:
        path = save_result(
            "scenario", out,
            dataset={"name": "case footage with investigator labels", "labelled_tracks": len(identity),
                     "identities": len(out["identities"]), "cameras": len(set(camera.values())),
                     "appearance_annotations": len(appearances)},
            method="Track-level human labels; association scored over labelled same-class cross-camera pairs; "
                   "reconstruction = connected component of identity links from the earliest labelled track.",
            notes="Metrics needing wall-clock time use only recordings with verified start times.",
        )
        out["path"] = str(path)
    return out


if __name__ == "__main__":
    import json

    print(json.dumps(run(), indent=2, default=str)[:4000])
