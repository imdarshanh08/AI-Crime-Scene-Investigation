"""Canonical TRACE-AI Evidence Provenance Schema.

Enforces exactly four epistemic classes across Graph, 3D, Query Engine, and Reports:
    OBSERVED     - Original pixel-level media / recorded audio / registry source facts
    ESTIMATED    - Algorithmic CV/audio outputs (YOLO, ByteTrack, bboxes, trajectories, transcripts)
    INFERRED     - Conclusions derived from multiple observations or correlations
    HYPOTHETICAL - Proposed scenarios, unverified hypotheses, or hypothetical actions

Three strictly independent dimensions:
    1. epistemic_class  (set by producing method; NEVER changed by investigator approval)
    2. review_status    (Pending | Approved | Rejected | Flagged | System)
    3. conflict_status  (None | Conflict)
"""

from __future__ import annotations

from typing import Any, Dict, Optional, Tuple

OBSERVED = "OBSERVED"
ESTIMATED = "ESTIMATED"
INFERRED = "INFERRED"
HYPOTHETICAL = "HYPOTHETICAL"

EPISTEMIC_CLASSES = (OBSERVED, ESTIMATED, INFERRED, HYPOTHETICAL)
REVIEW_STATUSES = ("Pending", "Approved", "Rejected", "Flagged", "System")

_STRUCTURAL_NODE_TYPES = {
    "Camera",
    "Location",
    "Video Recording",
    "Audio Recording",
    "Image",
}

_ESTIMATED_NODE_TYPES = {
    "Observation",
    "Transcript Segment",
    "Person Track",
    "Vehicle",
    "Personal Belonging",
    "Object",
}


def normalize_epistemic_class(value: Any, fallback: str = HYPOTHETICAL) -> Tuple[str, Optional[str]]:
    """Normalize an epistemic class without silently upgrading legacy/unknown values."""
    raw = str(value or "").strip().upper()
    if raw in EPISTEMIC_CLASSES:
        return raw, None
    return fallback, f"unclassified_legacy_value:{raw or 'EMPTY'}"


def classify_graph_node(data: Dict[str, Any]) -> Dict[str, Any]:
    """Return independent epistemic_class, review_status, and conflict_status for a graph node."""
    explicit = data.get("epistemic_class")
    warn: Optional[str] = None
    if explicit:
        ep, warn = normalize_epistemic_class(explicit, fallback=HYPOTHETICAL)
    else:
        ntype = str(data.get("type") or "")
        if ntype in _STRUCTURAL_NODE_TYPES:
            ep = OBSERVED
        elif ntype in _ESTIMATED_NODE_TYPES:
            ep = ESTIMATED
        elif ntype == "Event":
            ep = INFERRED
        else:
            ep = HYPOTHETICAL
            warn = f"unknown_node_type:{ntype or 'EMPTY'}"

    review_status = str(data.get("status") or "Pending")
    conflict_status = "Conflict" if bool(data.get("has_conflict")) else "None"
    return {
        "epistemic_class": ep,
        "review_status": review_status,
        "conflict_status": conflict_status,
        "provenance_warning": warn,
    }


def classify_graph_edge(data: Dict[str, Any]) -> Dict[str, Any]:
    """Return independent epistemic_class, review_status, and conflict_status for a graph edge.

    Approval NEVER changes epistemic_class.
    """
    rel = str(data.get("relation") or "").upper()
    origin = str(data.get("origin") or "")
    review_status = str(data.get("status") or "Pending")
    explicit = data.get("epistemic_class")
    warn: Optional[str] = None

    if explicit:
        ep, warn = normalize_epistemic_class(explicit, fallback=INFERRED)
    elif origin == "Evidence registry" and rel in ("CAPTURED_BY", "LOCATED_NEAR", "DETECTED_IN"):
        ep = OBSERVED if rel in ("CAPTURED_BY", "LOCATED_NEAR") else ESTIMATED
    elif rel in ("SAME_TRACK", "APPEARED_AT"):
        ep = ESTIMATED
    elif origin == "Investigator" and str(data.get("record_type") or "").upper().startswith("HYPOTHETICAL"):
        ep = HYPOTHETICAL
    else:
        # AI proposals, cross-camera links, temporal/event derivations, contradictions
        ep = INFERRED

    conflict_status = "Conflict" if (rel == "CONTRADICTS" or data.get("has_conflict")) else "None"
    return {
        "epistemic_class": ep,
        "review_status": review_status,
        "conflict_status": conflict_status,
        "provenance_warning": warn,
    }
