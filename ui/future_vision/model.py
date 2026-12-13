"""Data model for the Future Vision section: status vocabulary, evidence labels and the innovation record."""
from __future__ import annotations

from typing import Dict, List, Optional, Tuple

# Status vocabulary (owner prompt section 10; the PDFs use the same five terms).
STATUSES: Dict[str, str] = {
    "Existing foundation": "Reported as already present in TRACE-AI. Shown so the roadmap builds on it, not as a new claim.",
    "Enhancement candidate": "Existing capability requiring improvement, integration or verification.",
    "Future proposal": "Proposed capability, not implemented.",
    "Research candidate": "Model or method requiring experimental evaluation before adoption.",
    "Not finalized": "A possible design choice that has not been selected.",
}

# Evidence labels used consistently across the section.
EVIDENCE_LABELS: Dict[str, str] = {
    "OBSERVED": "Directly present in source pixels or audio, or in manually recorded source material.",
    "ESTIMATED": "Model output: detections, tracks, diarization turns, event classifications, interpolated paths.",
    "PREDICTED": "A possible future route, event or candidate next camera derived from a model or graph.",
    "INFERRED": "Reconstructed or reasoned from evidence; not directly observed.",
    "HYPOTHETICAL": "A narrative or scenario to test; never presented as observed fact.",
    "HUMAN-VERIFIED": "An authorized reviewer examined and confirmed the specific claim, with an audit record.",
}

# Workflow step kinds. The label is always shown as text, so the meaning never depends on colour alone.
STEP_KINDS: Dict[str, str] = {
    "I": "INPUT",
    "S": "SYSTEM",
    "H": "HUMAN DECISION",
    "O": "OUTCOME / AUDIT",
}

PARTS: Dict[str, str] = {
    "anti_crime": "SENTINEL · ANTI-CRIME",
    "safety": "SENTINEL · SAFETY",
    "advanced": "ADVANCED INVESTIGATIVE INTELLIGENCE",
    "pillars": "PROPOSED INTELLIGENT CCTV & AGRI-FIND",
}


def wf(*steps: str) -> List[Tuple[str, str]]:
    """Workflow from 'K: text' strings, K in STEP_KINDS (I input, S system, H human decision, O outcome/audit)."""
    out = []
    for s in steps:
        kind, _, text = s.partition(":")
        kind = kind.strip().upper()
        if kind not in STEP_KINDS or not text.strip():
            raise ValueError(f"bad workflow step {s!r}")
        out.append((kind, text.strip()))
    return out


def innovation(
    *,
    id: str,
    name: str,
    part: str,
    group: str,
    hierarchy: str,
    status: str,
    purpose: str,
    environments: List[str],
    intelligence: List[str],
    workflow: List[Tuple[str, str]],
    technologies: List[str],
    benefit: str,
    safeguards: List[str],
    metrics: List[str],
    also: Optional[List[str]] = None,
    foundation_note: str = "",
    not_finalized: Optional[List[str]] = None,
    subs: Optional[List[Dict]] = None,
    extra_sections: Optional[List[Tuple[str, List[str]]]] = None,
    keywords: str = "",
) -> Dict:
    """One innovation record with the eleven-part presentation structure (owner prompt section 8)."""
    if part not in PARTS:
        raise ValueError(f"unknown part {part}")
    for s in [status] + list(also or []):
        if s not in STATUSES:
            raise ValueError(f"{name}: unknown status {s}")
    if len(workflow) < 4 or not any(k == "H" for k, _ in workflow):
        raise ValueError(f"{name}: a workflow needs at least 4 steps and a human decision step")
    for field, value in (("purpose", purpose), ("benefit", benefit)):
        if not value.strip():
            raise ValueError(f"{name}: empty {field}")
    for field, value in (("environments", environments), ("intelligence", intelligence),
                         ("technologies", technologies), ("safeguards", safeguards), ("metrics", metrics)):
        if not value:
            raise ValueError(f"{name}: empty {field}")
    return {
        "id": id, "name": name, "part": part, "group": group, "hierarchy": hierarchy, "status": status,
        "also": list(also or []), "purpose": purpose, "environments": environments, "intelligence": intelligence,
        "workflow": workflow, "technologies": technologies, "benefit": benefit, "safeguards": safeguards,
        "metrics": metrics, "foundation_note": foundation_note, "not_finalized": list(not_finalized or []),
        "subs": list(subs or []), "extra_sections": list(extra_sections or []), "keywords": keywords,
    }


def sub(name: str, purpose: str, workflow: List[Tuple[str, str]], safeguards: List[str], metrics: List[str]) -> Dict:
    """A named sub-capability inside an umbrella innovation, with its own workflow."""
    if len(workflow) < 4 or not any(k == "H" for k, _ in workflow):
        raise ValueError(f"{name}: a workflow needs at least 4 steps and a human decision step")
    return {"name": name, "purpose": purpose, "workflow": workflow, "safeguards": safeguards, "metrics": metrics}
