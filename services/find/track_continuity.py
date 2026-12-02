"""FIND track continuity (FND-OCC): link track fragments that may be one object seen with a gap.

ByteTrack gives an object a new track ID after an occlusion or a few missed detections, so one
object can appear as several fragments and its "last seen" can sit in a fragment the user does not
connect to the earlier ones. This module proposes continuations from stored sightings only:

  two fragments of the same class are linked when the second starts after the first has ended,
  within ``max_gap_s`` seconds, and its first box centre lies within ``max_shift`` box diagonals
  of the first fragment's last box centre. Each fragment gets at most one successor and one
  predecessor (closest in time, then in space).

A link is an ESTIMATED continuity candidate for the investigator to check in the frames. It is
never a confirmed identity, and nothing here identifies a person.
"""
from __future__ import annotations

import json
import math
from typing import Any, Dict, List, Optional, Tuple

MAX_GAP_S = 3.0
MAX_SHIFT = 0.75
NOTE = ("Candidate continuation (ESTIMATED): the detector lost the object briefly and picked it up again nearby. "
        "Check the frames before treating the fragments as one object.")


def _bbox(a: Dict[str, Any]) -> Optional[List[float]]:
    box = a.get("bbox")
    if box is None:
        try:
            box = json.loads(a.get("bbox_json") or "[]")
        except (TypeError, ValueError):
            box = None
    if not box or len(box) != 4:
        return None
    return [float(v) for v in box]


def _centre(b: List[float]) -> Tuple[float, float]:
    return (b[0] + b[2]) / 2.0, (b[1] + b[3]) / 2.0


def _diagonal(b: List[float]) -> float:
    return max(1.0, math.hypot(b[2] - b[0], b[3] - b[1]))


def fragments(appearances: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """One record per track segment: class, first and last sighting (time, box, appearance ID)."""
    segs: Dict[str, Dict[str, Any]] = {}
    for a in appearances:
        seg = str(a.get("track_segment_id") or a.get("tracking_id") or "")
        box = _bbox(a)
        if not seg or seg == "Untracked" or box is None:
            continue
        t = float(a["timestamp_sec"])
        rec = segs.setdefault(seg, {"segment": seg, "object_class": a.get("object_class"),
                                    "first_t": t, "first_box": box, "first_id": a.get("appearance_id"),
                                    "last_t": t, "last_box": box, "last_id": a.get("appearance_id"), "sightings": 0})
        rec["sightings"] += 1
        if t < rec["first_t"]:
            rec.update(first_t=t, first_box=box, first_id=a.get("appearance_id"))
        if t >= rec["last_t"]:
            rec.update(last_t=t, last_box=box, last_id=a.get("appearance_id"))
    return sorted(segs.values(), key=lambda r: (r["first_t"], r["segment"]))


def link_track_fragments(appearances: List[Dict[str, Any]], max_gap_s: float = MAX_GAP_S,
                         max_shift: float = MAX_SHIFT) -> Dict[str, Any]:
    """Continuity links and the chains they form (only chains of two or more fragments are returned)."""
    segs = fragments(appearances)
    candidates = []
    for a in segs:
        for b in segs:
            if a is b or a["object_class"] != b["object_class"]:
                continue
            gap = b["first_t"] - a["last_t"]
            if gap <= 0 or gap > max_gap_s:          # overlapping in time: two objects, never linked
                continue
            (ax, ay), (bx, by) = _centre(a["last_box"]), _centre(b["first_box"])
            shift = math.hypot(bx - ax, by - ay) / _diagonal(a["last_box"])
            if shift <= max_shift:
                candidates.append((gap, shift, a["segment"], b["segment"]))
    succ: Dict[str, Dict[str, Any]] = {}
    pred: Dict[str, str] = {}
    by_id = {s["segment"]: s for s in segs}
    for gap, shift, a, b in sorted(candidates):
        if a in succ or b in pred:
            continue
        succ[a] = {"from_segment": a, "to_segment": b, "gap_s": round(gap, 2), "shift_diagonals": round(shift, 2),
                   "from_appearance": by_id[a]["last_id"], "to_appearance": by_id[b]["first_id"],
                   "object_class": by_id[a]["object_class"], "epistemic": "ESTIMATED"}
        pred[b] = a
    chains = []
    for s in segs:
        if s["segment"] in pred or s["segment"] not in succ:
            continue
        members, cur = [s["segment"]], s["segment"]
        while cur in succ:
            cur = succ[cur]["to_segment"]
            members.append(cur)
        chains.append({"chain_id": f"CHAIN-{len(chains) + 1}", "object_class": s["object_class"],
                       "segments": members, "first_t": by_id[members[0]]["first_t"],
                       "last_t": by_id[members[-1]]["last_t"],
                       "sightings": sum(by_id[m]["sightings"] for m in members),
                       "links": [succ[m] for m in members[:-1]], "epistemic": "ESTIMATED", "note": NOTE})
    return {"links": list(succ.values()), "chains": chains,
            "settings": {"max_gap_s": max_gap_s, "max_shift_diagonals": max_shift}}
