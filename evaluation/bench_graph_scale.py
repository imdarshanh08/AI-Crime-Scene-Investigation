"""Evidence-graph scale benchmark on SYNTHETIC case data (KI-19).

Builds a synthetic case (no real evidence, no database) with N CCTV observations spread over
cameras and tracks, then times the graph build and each analysis the Evidence Graph page offers.
The numbers describe this machine and this synthetic shape only.

    python -m evaluation.bench_graph_scale 1000 5000 20000
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path
from typing import Any, Dict

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


def synthetic_case(n_obs: int, cameras: int = 8, per_track: int = 10, objects=("person", "backpack", "car")):
    import pandas as pd

    from services.evidence_graph.engine import CaseData
    from tests.helpers import frame, obs, source

    sources = [source(f"SYN-SRC-{c}", f"SYN-CAM-{c}", start=f"2026-01-01 10:{c:02d}:00", location=f"Zone {c % 3}")
               for c in range(cameras)]
    rows = []
    for i in range(n_obs):
        c = i % cameras
        k = i // cameras
        track = k // per_track
        obj = objects[track % len(objects)]
        rows.append(obs(f"SYN-OBS-{i}", f"SYN-SRC-{c}", f"SYN-CAM-{c}", float(k % 600) + (k // 600) * 0.01,
                        obj=obj, track=f"SYN-CAM-{c}-T{track}-{obj}"))
    return CaseData(sources=sources, observations=frame(rows), events=pd.DataFrame(), event_members=pd.DataFrame(),
                    investigator_links=pd.DataFrame(), track_associations=pd.DataFrame())


def run(n_obs: int) -> Dict[str, Any]:
    from services.evidence_graph import analysis as A
    from services.evidence_graph.engine import build_evidence_graph

    out: Dict[str, Any] = {"synthetic_observations": n_obs}
    data = synthetic_case(n_obs)
    t = time.perf_counter()
    eg = build_evidence_graph(data)
    out["build_s"] = round(time.perf_counter() - t, 2)
    G = eg.graph
    out.update(nodes=G.number_of_nodes(), edges=G.number_of_edges())
    for name, fn in (("communities_s", lambda: A.evidence_communities(G)),
                     ("key_evidence_s", lambda: A.key_evidence(G, top_n=15)),
                     ("key_evidence_again_s", lambda: A.key_evidence(G, top_n=15)),
                     ("link_proposals_s", lambda: A.link_proposals(G, top_n=15)),
                     ("isolated_s", lambda: A.isolated_evidence(G))):
        t = time.perf_counter()
        fn()
        out[name] = round(time.perf_counter() - t, 2)
    return out


if __name__ == "__main__":
    sizes = [int(a) for a in sys.argv[1:]] or [1000, 5000]
    for n in sizes:
        print(json.dumps(run(n)), flush=True)
