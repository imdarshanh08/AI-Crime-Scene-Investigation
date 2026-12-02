"""Vocabulary of the evidence graph: node types, relationship types and their meaning.

Keeping the definitions in one place lets the engine, the visualisation, the report
and the tests agree on exactly what each relationship asserts.
"""

from __future__ import annotations

# ---------------------------------------------------------------------------
# Node types
# ---------------------------------------------------------------------------
CAMERA = "Camera"
LOCATION = "Location"
VIDEO = "Video Recording"
AUDIO = "Audio Recording"
IMAGE = "Image"
PERSON = "Person Track"          # anonymous ByteTrack ID, never an identity
VEHICLE = "Vehicle"
BELONGING = "Personal Belonging"
OBJECT = "Object"
OBSERVATION = "Observation"
TRANSCRIPT = "Transcript Segment"
EVENT = "Event"
MENTION = "Spoken term"        # a word or pattern heard in a transcript, never a person or identity
# Anonymous turn group of ONE recording (baseline speaker segmentation, or a recording channel); never a person.
SPEAKER = "Anonymous speaker (per recording)"
RECONSTRUCTION = "3D Reconstruction (derived)"   # a visualisation built from recordings, never evidence
# Derived records ABOUT a file or about how it entered the case; never evidence of the incident.
EXAMINATION = "Forensic examination"            # latest integrity examination of a recording (an indicator)
ALERT = "PROTECT alert (rule-based candidate)"  # rule-based monitoring alert imported into the case
FIND_SEARCH = "FIND search"                     # object search whose sightings were imported into the case

ENTITY_TYPES = (PERSON, VEHICLE, BELONGING, OBJECT)
SOURCE_TYPES = (VIDEO, AUDIO, IMAGE)
RECORD_TYPES = (EXAMINATION, ALERT, FIND_SEARCH)
STRUCTURAL_TYPES = (CAMERA, LOCATION) + SOURCE_TYPES + (RECONSTRUCTION,) + RECORD_TYPES

NODE_TYPES = (CAMERA, LOCATION, VIDEO, AUDIO, IMAGE, PERSON, VEHICLE, BELONGING,
              OBJECT, OBSERVATION, TRANSCRIPT, EVENT, MENTION, SPEAKER, RECONSTRUCTION) + RECORD_TYPES
# Derived groupings of model output (heard words, anonymous speaker turn groups). They are linked so that the
# communication network can be followed, but they are not evidence items: centrality ("key evidence"), link
# suggestions and the isolated-evidence list leave them out, so no ranking can read as "the central person".
NON_RANKED_TYPES = (MENTION, SPEAKER)

# COCO class -> entity group
_VEHICLES = {"car", "motorcycle", "bicycle", "truck", "bus", "train", "boat", "airplane"}
_BELONGINGS = {"backpack", "handbag", "suitcase", "umbrella", "cell phone", "laptop", "tie",
               "wallet", "bottle", "book"}


def entity_type_for_class(object_class: str) -> str:
    cls = (object_class or "").strip().lower()
    if cls == "person":
        return PERSON
    if cls in _VEHICLES:
        return VEHICLE
    if cls in _BELONGINGS:
        return BELONGING
    return OBJECT


# ---------------------------------------------------------------------------
# Relationship types. Each entry: meaning shown in the UI and the report.
# ---------------------------------------------------------------------------
RELATIONS = {
    "CAPTURED_BY": "Recording was captured by this camera (evidence registry).",
    "LOCATED_NEAR": "Camera is installed at / near this investigator-entered location.",
    "DETECTED_IN": "Observation was produced from this recording, image or audio file.",
    "SAME_TRACK": "Observation belongs to this anonymous ByteTrack track (same source).",
    "APPEARED_AT": "Tracked entity was seen by this camera during the stated interval.",
    "APPEARED_BEFORE": "Source ended before target started on a comparable clock (inverse: APPEARED_AFTER).",
    "ASSOCIATED_WITH_EVENT": "Observation or track is a member of this candidate event.",
    "TEMPORALLY_OVERLAPS": "Intervals overlap on a comparable clock (shared source or verified anchors).",
    "CROSSED_CAMERA": "Same object class left one camera and appeared on another within the hand-off window. Candidate only.",
    "POSSIBLY_SAME_OBJECT": "Proposed association between appearances. Not proof of identity.",
    "HEARD_DURING": "Speech segment overlaps the visual evidence in time on a comparable clock.",
    "MENTIONS": "Transcript segment contains this term (a date, time, amount, phone number or code pattern, or an "
                "investigator vocabulary term). A word in model-made text, not an identification.",
    "SUPPORTS": "Evidence that corroborates the target (e.g. speech naming an object visible at that moment).",
    "CONTRADICTS": "Evidence that conflicts with the target in time, location, class or review decision.",
    "DISTINCT_ENTITIES": "Investigator ruled these out as the same entity.",
    "VISUALISED_IN": "Recording was used to build this derived 3D reconstruction (a visualisation, not evidence).",
    "EXAMINED_BY": "Recording was checked by this forensic integrity examination (latest one shown). Its assessment "
                   "is an indicator about the file, not proof, and says nothing about the incident.",
    "IMPORTED_AS": "This PROTECT alert's snapshot or clip was imported into the case as this recording. The alert is "
                   "a rule-based candidate, not a confirmed incident.",
    "IMPORTED_FROM_FIND": "Recording entered the case through this FIND search import (custody record). Its sightings "
                          "are the imported observations; the search itself is not evidence.",
    "SPATIALLY_PROXIMATE": "Investigator-recorded spatial proximity; does not assert temporal overlap.",
    "SPOKEN_IN": "Anonymous speaker turn group found in this recording by baseline speaker segmentation (or a "
                 "recording channel). Valid in this recording only; not a person.",
    "SPOKEN_BY": "Transcript segment falls mostly within this anonymous speaker's turns (time overlap with an "
                 "unvalidated baseline segmentation; channel label in channel mode). Not an identification.",
    "POSSIBLY_SAME_VOICE": "Two anonymous speakers of DIFFERENT recordings of one case have very similar voice "
                           "features (cosine similarity at or above the review flag). A similarity measurement, "
                           "not identity; uncalibrated.",
    "UNRESOLVED_RELATIONSHIP": "Stored relationship whose claim cannot be verified from available evidence.",
}

# Relationships that carry an evidential claim (used for retrieval and reports).
EVIDENTIAL_RELATIONS = {
    "SAME_TRACK", "APPEARED_AT", "APPEARED_BEFORE", "ASSOCIATED_WITH_EVENT", "TEMPORALLY_OVERLAPS",
    "CROSSED_CAMERA", "POSSIBLY_SAME_OBJECT", "HEARD_DURING", "MENTIONS", "SUPPORTS", "CONTRADICTS",
    "DISTINCT_ENTITIES", "SPATIALLY_PROXIMATE", "SPOKEN_BY", "POSSIBLY_SAME_VOICE",
}

ORIGIN_RULE = "Derived rule"          # deterministic rule over stored data
ORIGIN_AI = "AI proposal"             # stored model / correlation proposal awaiting review
ORIGIN_INVESTIGATOR = "Investigator"  # recorded by a human reviewer
ORIGIN_REGISTRY = "Evidence registry"  # provenance facts (file came from camera, etc.)

# ---------------------------------------------------------------------------
# Visual style (restrained palette; shape encodes type, colour encodes family)
# ---------------------------------------------------------------------------
NODE_STYLE = {
    CAMERA: {"shape": "box", "color": "#64748b"},
    LOCATION: {"shape": "box", "color": "#475569"},
    VIDEO: {"shape": "database", "color": "#3b82f6"},
    AUDIO: {"shape": "database", "color": "#8b5cf6"},
    IMAGE: {"shape": "database", "color": "#0ea5e9"},
    PERSON: {"shape": "dot", "color": "#f59e0b"},
    VEHICLE: {"shape": "dot", "color": "#14b8a6"},
    BELONGING: {"shape": "dot", "color": "#ef4444"},
    OBJECT: {"shape": "dot", "color": "#a3a3a3"},
    OBSERVATION: {"shape": "dot", "color": "#94a3b8"},
    TRANSCRIPT: {"shape": "triangle", "color": "#a78bfa"},
    EVENT: {"shape": "diamond", "color": "#22c55e"},
    MENTION: {"shape": "text", "color": "#fbbf24"},
    SPEAKER: {"shape": "hexagon", "color": "#f472b6"},
    RECONSTRUCTION: {"shape": "star", "color": "#c084fc"},
    EXAMINATION: {"shape": "square", "color": "#0d9488"},
    ALERT: {"shape": "triangleDown", "color": "#e11d48"},
    FIND_SEARCH: {"shape": "square", "color": "#65a30d"},
}

EDGE_STYLE = {
    "CAPTURED_BY": {"color": "#475569", "dashes": False},
    "MENTIONS": {"color": "#ca8a04", "dashes": [4, 3]},
    "VISUALISED_IN": {"color": "#a855f7", "dashes": [2, 6]},
    "EXAMINED_BY": {"color": "#0d9488", "dashes": [2, 6]},
    "IMPORTED_AS": {"color": "#e11d48", "dashes": [2, 6]},
    "IMPORTED_FROM_FIND": {"color": "#65a30d", "dashes": [2, 6]},
    "LOCATED_NEAR": {"color": "#475569", "dashes": False},
    "DETECTED_IN": {"color": "#334155", "dashes": False},
    "SAME_TRACK": {"color": "#a16207", "dashes": False},
    "APPEARED_AT": {"color": "#b45309", "dashes": False},
    "APPEARED_BEFORE": {"color": "#64748b", "dashes": [2, 4]},
    "ASSOCIATED_WITH_EVENT": {"color": "#16a34a", "dashes": False},
    "TEMPORALLY_OVERLAPS": {"color": "#0891b2", "dashes": [6, 4]},
    "CROSSED_CAMERA": {"color": "#38bdf8", "dashes": [6, 4]},
    "POSSIBLY_SAME_OBJECT": {"color": "#eab308", "dashes": [6, 4]},
    "HEARD_DURING": {"color": "#a78bfa", "dashes": [4, 4]},
    "SUPPORTS": {"color": "#22c55e", "dashes": False},
    "CONTRADICTS": {"color": "#ef4444", "dashes": False},
    "DISTINCT_ENTITIES": {"color": "#f87171", "dashes": [2, 2]},
    "SPATIALLY_PROXIMATE": {"color": "#fb923c", "dashes": [4, 4]},
    "UNRESOLVED_RELATIONSHIP": {"color": "#94a3b8", "dashes": [2, 4]},
    "SPOKEN_IN": {"color": "#db2777", "dashes": [2, 6]},
    "SPOKEN_BY": {"color": "#f472b6", "dashes": [4, 4]},
    "POSSIBLY_SAME_VOICE": {"color": "#ec4899", "dashes": [6, 4]},
}


def short_track(track_id: str) -> str:
    """'CAM-02-T14-person' -> 'T14' (falls back to the raw ID)."""
    import re

    m = re.search(r"(?:^|-)(T\d+)(?:-|$)", track_id or "")
    return m.group(1) if m else (track_id or "")
