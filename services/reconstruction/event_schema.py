"""Unified Structured Event Schema & Epistemic Categories for Hybrid 3D Reconstruction.

Every reconstructed 3D event carries:
- Spatial coordinates (origin + destination)
- Source provenance (CCTV | TEXT_NARRATIVE | VOICE_NARRATIVE | HYBRID)
- Epistemic status (OBSERVED | ESTIMATED | INFERRED | HYPOTHETICAL)
- Explicit uncertainty and conflict annotations
- Investigator review state
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any, Dict, List

EPISTEMIC_OBSERVED = "OBSERVED"         # Directly supported by CCTV/audio evidence
EPISTEMIC_ESTIMATED = "ESTIMATED"       # Computed from a detection (floor position, path between samples)
EPISTEMIC_INFERRED = "INFERRED"         # Derived from evidence (e.g. cross-camera gap)
EPISTEMIC_HYPOTHETICAL = "HYPOTHETICAL" # Investigator narrative or scenario exploration

SOURCE_CCTV = "CCTV"
SOURCE_TEXT = "TEXT_NARRATIVE"
SOURCE_VOICE = "VOICE_NARRATIVE"
SOURCE_HYBRID = "HYBRID"


@dataclass
class Event3D:
    event_id: str
    timestamp_sec: float
    end_sec: float
    time_label: str
    entity_id: str
    entity_label: str
    entity_type: str            # person | object | vehicle
    action: str                 # enters | walks | stops | turns | approaches | picks_up | drops | exits | interacts
    location: str
    target_object: str = ""
    pos_x: float = 0.0
    pos_y: float = 0.0
    pos_z: float = 0.0
    dest_x: float = 0.0
    dest_y: float = 0.0
    dest_z: float = 0.0
    source_type: str = SOURCE_HYBRID
    source_ref: str = ""        # e.g. crop/frame path or transcript quote
    evidence_id: str = ""       # source_id or observation_id
    camera_id: str = ""
    confidence: float = 0.5
    epistemic_status: str = EPISTEMIC_HYPOTHETICAL
    uncertainty_reason: str = ""
    conflict_group: str = ""
    review_status: str = "Pending"
    reviewer_notes: str = ""

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)
