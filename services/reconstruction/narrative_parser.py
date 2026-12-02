"""Natural-Language & Voice-Transcript Narrative Parser for Hybrid 3D Reconstruction.

Extracts:
- Entities (person, suspect, individual, vehicle, etc.)
- Actions (enters, approaches, picks_up, drops, stops, turns, exits, walks)
- Locations (rear entrance, table, reception desk, main door, etc.)
- Target objects (red backpack, bag, phone, laptop, wallet, keys, etc.)
- Approximate timestamps & relative time progression
- Missing or ambiguous information

Every narrative-extracted event is strictly labelled HYPOTHETICAL (investigator-provided
narrative, not independently verified fact) and carries explicit uncertainty notes.
"""

from __future__ import annotations

import re
import uuid
from typing import Any, Dict, List, Tuple

from services.reconstruction.event_schema import (
    EPISTEMIC_HYPOTHETICAL,
    Event3D,
    SOURCE_TEXT,
    SOURCE_VOICE,
)
from services.reconstruction.scene_builder import resolve_location_coords

_TIME_RE = re.compile(
    r"\b(?:at|around|approximately|approx\.?|near|about)?\s*"
    r"(\d{1,2}:\d{2}(?::\d{2})?(?:\s*[ap]\.?m\.?)?|"
    r"(?:ten|eleven|twelve|one|two|three|four|five|six|seven|eight|nine)\s+(?:thirty|fifteen|forty[- ]five|o'?clock))\b",
    re.IGNORECASE,
)

_ACTION_PATTERNS: List[Tuple[str, str]] = [
    (r"\b(enter(?:ed|s|ing)?|came\s+in|walked\s+into|stepped\s+into)\b", "enters"),
    (r"\b(approach(?:ed|es|ing)?|walk(?:ed|s|ing)?\s+(?:towards|to)|went\s+to|moved\s+to)\b", "approaches"),
    (r"\b(pick(?:ed|s|ing)?\s+up|took|grab(?:bed|s|bing)?|seized|lifted)\b", "picks_up"),
    (r"\b(drop(?:ped|s|ping)?|left\s+behind|placed|put\s+down|set\s+down)\b", "drops"),
    (r"\b(ran\s+out|sprinted|fled|ran\b)", "runs"),
    (r"\b(exit(?:ed|s|ing)?|left\s+(?:through|via|the)|depart(?:ed|s)?|went\s+out)\b", "exits"),
    (r"\b(stop(?:ped|s|ping)?|wait(?:ed|s|ing)?|paused|stood)\b", "stops"),
    (r"\b(turn(?:ed|s|ing)?)\b", "turns"),
    (r"\b(walk(?:ed|s|ing)?|mov(?:ed|es|ing)?|headed)\b", "walks"),
]

_LOCATION_KEYWORDS = sorted([
    "rear entrance", "rear door", "back door", "back entrance",
    "main entrance", "main door", "front entrance", "front door",
    "side exit", "side door", "reception desk", "security desk",
    "conference table", "package table", "parking area", "parking",
    "corridor", "hallway", "lobby", "entrance", "door", "exit", "table", "desk",
    "cabinet", "bench", "room", "office", "street", "gate", "vehicle",
], key=len, reverse=True)

_OBJECT_RE = re.compile(
    r"\b((?:red|blue|black|white|green|yellow|brown|dark|small|large)?\s*"
    r"(?:backpack|bag|handbag|suitcase|briefcase|laptop|phone|mobile\s+phone|"
    r"wallet|keys|bike\s+keys|package|box|weapon|knife|bottle))\b",
    re.IGNORECASE,
)


def _parse_time_to_seconds(label: str, base_minutes: float | None) -> Tuple[float, float | None]:
    """Convert HH:MM (AM/PM) or spoken time into relative seconds from the first timestamp."""
    m = re.match(r"(\d{1,2}):(\d{2})(?::(\d{2}))?\s*([ap])?", label.strip().lower())
    if m:
        hh = int(m.group(1))
        mm = int(m.group(2))
        ss = int(m.group(3) or 0)
        ampm = m.group(4)
        if ampm == "p" and hh < 12:
            hh += 12
        elif ampm == "a" and hh == 12:
            hh = 0
        total_min = hh * 60.0 + mm + ss / 60.0
        if base_minutes is None:
            return 0.0, total_min
        return max(0.0, round((total_min - base_minutes) * 60.0, 2)), base_minutes
    return -1.0, base_minutes


def _split_clauses(text: str) -> List[str]:
    """Split narrative paragraph into chronological action clauses."""
    # Split on sentence boundaries and sequential connectors ('and then', ', then', ';')
    raw_sentences = re.split(r"(?<=[.!?])\s+|\s*;\s*", text.strip())
    clauses: List[str] = []
    for sent in raw_sentences:
        if not sent.strip():
            continue
        sub = re.split(r"\s*,?\s+\band\s+(?=(?:then\s+)?(?:picked|took|grabbed|left|exited|walked|approached|stopped|dropped))|\s*,\s*(?=(?:approached|picked|took|grabbed|left|exited|walked|dropped))", sent, flags=re.IGNORECASE)
        for c in sub:
            cleaned = c.strip(" .,\n\t")
            if len(cleaned) >= 4:
                clauses.append(cleaned)
    return clauses


def parse_narrative_to_events(
    text: str,
    scene_config: Dict[str, Any],
    source_type: str = SOURCE_TEXT,
) -> Dict[str, Any]:
    """Convert natural-language text or voice transcript into structured Event3D dictionaries."""
    if not text or not text.strip():
        return {"events": [], "ambiguities": ["No narrative text provided."]}

    clauses = _split_clauses(text)
    events: List[Event3D] = []
    ambiguities: List[str] = []

    base_minutes: float | None = None
    running_sec = 0.0
    prev_x, prev_z = 0.0, 0.0
    last_location = "Unspecified area"
    last_entity = "Person 1"
    last_entity_type = "person"

    for idx, clause in enumerate(clauses):
        # 1. Timestamp extraction
        time_match = _TIME_RE.search(clause)
        time_label = ""
        if time_match:
            time_label = time_match.group(1).strip()
            rel_sec, base_minutes = _parse_time_to_seconds(time_label, base_minutes)
            if rel_sec >= 0.0:
                running_sec = rel_sec
            else:
                running_sec = idx * 4.0
        else:
            if idx > 0:
                running_sec += 4.0
            time_label = f"~+{int(running_sec)}s (Approx)"

        # 2. Entity extraction
        low = clause.lower()
        if any(w in low for w in ("vehicle", "car", "sedan", "van", "truck", "bike")):
            entity_label = "Vehicle 1"
            entity_type = "vehicle"
        elif any(w in low for w in ("person", "suspect", "individual", "man", "woman", "thief", "intruder", "someone")):
            entity_label = "Person 1"
            entity_type = "person"
        elif any(w in low for w in ("they", "he", "she")):
            entity_label = last_entity
            entity_type = last_entity_type
        else:
            entity_label = last_entity
            entity_type = last_entity_type
        last_entity, last_entity_type = entity_label, entity_type

        # 3. Action extraction
        action = "walks"
        for pat, act_name in _ACTION_PATTERNS:
            if re.search(pat, low):
                action = act_name
                break

        # 4. Location extraction (prefer longest phrase; carry forward prior location for in-place object interactions)
        location = "Unspecified area"
        for loc in _LOCATION_KEYWORDS:
            if loc in low:
                location = loc.title()
                break
        inherited_loc = False
        if location == "Unspecified area" and idx > 0 and last_location != "Unspecified area" and action in ("picks_up", "drops", "stops", "turns"):
            location = last_location
            dest_x, dest_z = prev_x, prev_z
            inherited_loc = True
        else:
            dest_x, dest_z = resolve_location_coords(location, scene_config, fallback_idx=idx)
        if location != "Unspecified area":
            last_location = location

        # 5. Target object extraction
        obj_match = _OBJECT_RE.search(clause)
        target_object = obj_match.group(1).strip().lower() if obj_match else ""

        # 6. Coordinates & Uncertainty
        if idx == 0:
            pos_x, pos_z = dest_x, dest_z
        else:
            pos_x, pos_z = prev_x, prev_z
        prev_x, prev_z = dest_x, dest_z

        uncertainty_parts: List[str] = ["Investigator-provided narrative (not independently verified)"]
        if not time_match:
            uncertainty_parts.append("No explicit timestamp in clause; timing estimated sequentially")
        if inherited_loc:
            uncertainty_parts.append(f"No explicit location in clause; kept at prior location ({location})")
        elif location == "Unspecified area":
            uncertainty_parts.append("No exact scene location stated; placed on approximate path")
            ambiguities.append(f"Clause {idx + 1} ('{clause[:45]}...'): missing exact location.")

        ev = Event3D(
            event_id=f"EV-NAR-{uuid.uuid4().hex[:8].upper()}",
            timestamp_sec=round(running_sec, 2),
            end_sec=round(running_sec + 3.5, 2),
            time_label=time_label,
            entity_id="ENT-NAR-01" if entity_type == "person" else "ENT-VEH-01",
            entity_label=entity_label,
            entity_type=entity_type,
            action=action,
            location=location,
            target_object=target_object,
            pos_x=pos_x,
            pos_y=0.0,
            pos_z=pos_z,
            dest_x=dest_x,
            dest_y=0.0,
            dest_z=dest_z,
            source_type=source_type,
            source_ref=clause,
            evidence_id="",
            camera_id="",
            confidence=0.45,
            epistemic_status=EPISTEMIC_HYPOTHETICAL,
            uncertainty_reason="; ".join(uncertainty_parts),
            review_status="Pending",
        )
        events.append(ev)

    if not any(_TIME_RE.search(c) for c in clauses):
        ambiguities.append("No absolute timestamps detected in narrative; relative progression (+4s/step) applied.")

    return {
        "events": [e.to_dict() for e in events],
        "ambiguities": ambiguities,
    }
