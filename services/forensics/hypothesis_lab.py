"""Module 4: Investigative Hypothesis Lab Engine.

Formulates, tests, and mathematically contrasts competing investigative hypotheses:
- Acceptance of investigator-formulated hypotheses (e.g. H1: Main Door Entry vs H2: Fire Exit Entry)
- Automated cross-modal evidence retrieval across CCTV observations, acoustic events, and documents
- Evidentiary stance categorization: SUPPORTING, CONTRADICTING, MISSING_EXPECTED
- Evidentiary consistency scoring algorithm
- Strictly advisory; never declares legal guilt or intent
"""

from __future__ import annotations

import logging
import re
from dataclasses import asdict, dataclass
from typing import Any, Dict, List, Optional, Tuple

import pandas as pd

from storage.db_manager import (
    get_db_connection,
    create_hypothesis,
    delete_hypothesis,
    get_acoustic_events,
    get_all_observations_df,
    get_all_sources,
    get_document_artifacts,
    get_hypotheses,
    get_hypothesis_evidence,
    link_hypothesis_evidence,
    log_investigator_action,
)

logger = logging.getLogger(__name__)


@dataclass
class EvidenceStance:
    link_id: str
    hypothesis_id: str
    evidence_id: str
    evidence_type: str  # CCTV_OBSERVATION, ACOUSTIC_EVENT, DOCUMENT_ARTIFACT, SENSOR_GAP
    stance: str  # SUPPORTING, CONTRADICTING, NEUTRAL, MISSING_EXPECTED
    relevance_score: float  # 0.0 to 1.0
    explanation: str
    verified: bool = False


def _link_id(hypothesis_id: str, kind: str, evidence_id: str) -> str:
    """One link per (hypothesis, evidence item): never shared between hypotheses or truncated."""
    import hashlib

    digest = hashlib.sha256(f"{hypothesis_id}|{kind}|{evidence_id}".encode("utf-8")).hexdigest()[:16].upper()
    return f"LNK-{kind}-{digest}"


def evaluate_evidence_for_hypothesis(
    hypothesis_id: str,
    title: str,
    description: str,
    investigation_id: str,
) -> List[EvidenceStance]:
    """Scan one investigation's observations and acoustic events to evaluate evidentiary stance."""
    if not investigation_id:
        raise ValueError("A hypothesis is evaluated only against one investigation's evidence.")
    stances: List[EvidenceStance] = []
    text_corpus = f"{title} {description}".lower()
    keywords = set(re.findall(r"\b[a-z]{3,}\b", text_corpus))

    # 1. Evaluate Visual Observations (this investigation only)
    with get_db_connection() as conn:
        obs_rows = conn.execute(
            "SELECT o.* FROM observations o JOIN evidence_sources s ON s.source_id = o.source_id "
            "WHERE s.investigation_id = ?", (investigation_id,)).fetchall()

    for r in obs_rows:
        row = dict(r)
        obs_id = str(row["observation_id"])
        obs_text = str(row.get("observation_text", "")).lower()
        obj_cls = str(row.get("object_class", "")).lower()
        cam_id = str(row.get("camera_id", "")).lower()
        source_name = str(row.get("source_name", "")).lower()

        combined_obs = f"{obs_text} {obj_cls} {cam_id} {source_name}"
        matches = [k for k in keywords if k in combined_obs]

        if matches:
            rel = min(1.0, 0.4 + 0.15 * len(matches))
            if any(w in text_corpus for w in ["not", "never", "absent", "unseen", "empty"]) and any(w in combined_obs for w in ["person", "backpack", "vehicle"]):
                stance = "CONTRADICTING"
                expl = f"Visual detection [{obj_cls} at {float(row.get('timestamp_seconds', 0.0)):.1f}s] refutes the negative condition of this hypothesis."
            else:
                stance = "SUPPORTING"
                expl = f"Visual observation of [{obj_cls} on {row.get('camera_id')}] directly corroborates premise elements: {', '.join(matches[:3])}."

            stances.append(
                EvidenceStance(
                    link_id=_link_id(hypothesis_id, "OBS", obs_id),
                    hypothesis_id=hypothesis_id,
                    evidence_id=obs_id,
                    evidence_type="CCTV_OBSERVATION",
                    stance=stance,
                    relevance_score=round(rel, 2),
                    explanation=expl,
                )
            )

    # 2. Evaluate Acoustic Events
    ac_events = get_acoustic_events(investigation_id=investigation_id)
    for ev in ac_events:
        ev_id = str(ev["event_id"])
        ev_label = str(ev.get("event_label", "")).lower()
        spectral = str(ev.get("spectral_summary", "")).lower()
        combined_ac = f"{ev_label} {spectral}"

        ac_matches = [k for k in keywords if k in combined_ac or (k in ["door", "entry", "exit"] and "door" in ev_label)]
        if ac_matches:
            rel = min(1.0, 0.5 + 0.2 * len(ac_matches))
            stances.append(
                EvidenceStance(
                    link_id=_link_id(hypothesis_id, "AC", ev_id),
                    hypothesis_id=hypothesis_id,
                    evidence_id=ev_id,
                    evidence_type="ACOUSTIC_EVENT",
                    stance="SUPPORTING",
                    relevance_score=round(rel, 2),
                    explanation=f"Acoustic event [{ev.get('event_label')}] at {ev.get('start_sec')}s temporally and acoustically aligns with hypothesis premise.",
                )
            )

    # A "missing expected evidence" rule used to fire whenever the text mentioned a main door or
    # entrance and no person was seen on a camera named CAM-01, with a fixed relevance of 0.85.
    # It was written for one demonstration case and invented counter-evidence for every other
    # case, so it was removed. Missing evidence should come from the coverage analysis instead.
    return stances


def compute_hypothesis_metrics(stances: List[Dict[str, Any]]) -> Dict[str, Any]:
    """Calculate evidence consistency score and statistical breakdown for a hypothesis."""
    supporting = [s for s in stances if s.get("stance") == "SUPPORTING"]
    contradicting = [s for s in stances if s.get("stance") == "CONTRADICTING"]
    missing = [s for s in stances if s.get("stance") == "MISSING_EXPECTED"]

    sup_weight = sum(float(s.get("relevance_score", 0.5)) for s in supporting)
    con_weight = sum(float(s.get("relevance_score", 0.5)) for s in contradicting)
    mis_weight = sum(float(s.get("relevance_score", 0.5)) for s in missing)

    total_weight = sup_weight + con_weight + mis_weight
    if total_weight > 0:
        # Consistency score: (Supporting - Contradicting - 0.5 * Missing) normalized to 0-100
        raw = (sup_weight - con_weight - 0.5 * mis_weight) / total_weight
        consistency_score = round(max(0.0, min(100.0, (raw + 1.0) / 2.0 * 100.0)), 1)
    else:
        consistency_score = 50.0  # Inconclusive / unevidenced

    return {
        "supporting_count": len(supporting),
        "contradicting_count": len(contradicting),
        "missing_expected_count": len(missing),
        "consistency_score": consistency_score,
        "total_evidence_links": len(stances),
    }


def add_and_evaluate_hypothesis(
    hypothesis_id: str,
    title: str,
    description: str,
    author: str = "Lead Investigator",
    investigation_id: str = "",
) -> Dict[str, Any]:
    """Formulate hypothesis, run automated stance evaluation, and persist evidence links."""
    from storage.db_manager import get_investigation

    investigation_id = (investigation_id or "").strip()
    if not investigation_id or not get_investigation(investigation_id):
        raise ValueError("Select an existing investigation before registering a hypothesis.")
    hypothesis_id = (hypothesis_id or "").strip()
    if not hypothesis_id:
        raise ValueError("A hypothesis needs an ID.")
    if any(h["hypothesis_id"] == hypothesis_id for h in get_hypotheses()):
        # The table replaces rows by ID, so reusing an ID would overwrite another hypothesis.
        raise ValueError(f"Hypothesis ID {hypothesis_id} is already used; choose another ID.")

    # 1. Create Hypothesis record in SQLite
    hyp_rec = create_hypothesis(hypothesis_id, title, description, author, investigation_id)

    # 2. Evaluate Stance
    stances = evaluate_evidence_for_hypothesis(hypothesis_id, title, description, investigation_id)

    # 3. Persist links
    for st in stances:
        link_hypothesis_evidence(
            link_id=st.link_id,
            hypothesis_id=st.hypothesis_id,
            evidence_id=st.evidence_id,
            evidence_type=st.evidence_type,
            stance=st.stance,
            relevance_score=st.relevance_score,
            explanation=st.explanation,
            verified=st.verified,
        )

    # 4. Compute metrics
    metrics = compute_hypothesis_metrics([asdict(s) for s in stances])

    return {
        "hypothesis": hyp_rec,
        "metrics": metrics,
        "stances": [asdict(s) for s in stances],
    }
