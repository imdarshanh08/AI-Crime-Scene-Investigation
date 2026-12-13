"""3D Scene Builder: Generates configurable forensic environments with approximate geometry disclosure.

Supports:
- Room
- Office
- Corridor
- Building Entrance
- Parking Area
- Outdoor Area
- Custom investigator-defined layout
"""

from __future__ import annotations

from typing import Any, Dict, Iterable, List, Tuple

# A neutral choice: no walls, doors or furniture, setting not asserted. Used when the investigator
# has not chosen an environment, so no indoor (or outdoor) layout is ever assumed by default.
NO_LAYOUT = "No layout (schematic floor only)"

SCENE_TYPES = [
    "Room",
    "Office",
    "Corridor",
    "Building Entrance",
    "Parking Area",
    "Outdoor Area",
    "Custom",
    NO_LAYOUT,
]

SETTING_INDOOR = "indoor"
SETTING_OUTDOOR = "outdoor"
SETTING_UNSPECIFIED = "unspecified"
_ALL_KINDS = ("person", "vehicle", "object")
_NO_VEHICLE = ("person", "object")
# Which entity kinds a preset layout can hold. A road vehicle cannot be drawn inside an indoor
# preset without an explicit, labelled investigator override (spec_validation.validate_spec).
PRESET_SETTING: Dict[str, Tuple[str, Tuple[str, ...]]] = {
    "Room": (SETTING_INDOOR, _NO_VEHICLE),
    "Office": (SETTING_INDOOR, _NO_VEHICLE),
    "Corridor": (SETTING_INDOOR, _NO_VEHICLE),
    "Building Entrance": (SETTING_INDOOR, _NO_VEHICLE),
    "Custom": (SETTING_INDOOR, _NO_VEHICLE),        # walled custom room
    "Parking Area": (SETTING_OUTDOOR, _ALL_KINDS),
    "Outdoor Area": (SETTING_OUTDOOR, _ALL_KINDS),
    NO_LAYOUT: (SETTING_UNSPECIFIED, _ALL_KINDS),
}

# Detected classes that indicate a setting. Used only to SUGGEST a preset (INFERRED), never to choose one.
OUTDOOR_EVIDENCE_CLASSES = {"car", "truck", "bus", "motorcycle", "train", "boat", "airplane",
                            "traffic light", "stop sign", "fire hydrant", "parking meter"}
INDOOR_EVIDENCE_CLASSES = {"couch", "bed", "dining table", "tv", "refrigerator", "toilet", "oven", "sink",
                           "microwave", "toaster"}
# Narrative words that place something outside an indoor layout.
OUTDOOR_LOCATION_WORDS = ("outside", "outdoors", "street", "road", "driveway", "parking lot", "car park",
                          "parking", "highway", "lane", "sidewalk", "footpath", "pavement", "yard", "garden",
                          "compound", "junction", "crossing", "crosswalk")
# Narrative words that place an event inside a building (used only to compare the narrative's setting with
# the setting suggested by CCTV classes; never to choose a preset).
INDOOR_LOCATION_WORDS = ("house", "home", "room", "flat", "apartment", "office", "kitchen", "bedroom", "bathroom",
                         "living room", "hallway", "corridor", "lobby", "inside", "indoors", "staircase", "basement")


# An indoor word counts as the PLACE of the action only after a containment preposition or an entry verb
# ("in the kitchen", "inside the house", "entered the house"); "went home" or "parked outside the house"
# merely mention a building and do not place the scene indoors.
_INDOOR_PLACE_LEAD = (r"\b(?:in|inside|into|within|entered|enters|entering|broke\s+into)\s+"
                      r"(?:(?:the|a|an|his|her|their|my|our|this|that)\s+)?(?:[a-z]+\s+)?")


def narrative_setting_cues(texts: Iterable[str]) -> Dict[str, Any]:
    """Indoor / outdoor location words stated in narrative clauses (whole-word matches).

    Returns {"indoor": [...], "indoor_mentions": [...], "outdoor": [...], "setting": indoor|outdoor|mixed|
    unspecified}. "indoor" holds only words that place an action inside ("in the room", "entered the
    house"); bare mentions ("went home", "outside the house") are only in "indoor_mentions" and do not
    set the setting. The result is a statement of the narrative (HYPOTHETICAL), not a fact about the scene.
    """
    import re

    found_in, found_out, mentions = set(), set(), set()
    for t in texts:
        low = str(t or "").lower()
        mentions |= {w for w in INDOOR_LOCATION_WORDS if re.search(rf"\b{re.escape(w)}\b", low)}
        found_in |= {w for w in INDOOR_LOCATION_WORDS if w not in ("inside", "indoors")
                     and re.search(_INDOOR_PLACE_LEAD + rf"{re.escape(w)}\b", low)}
        found_out |= {w for w in OUTDOOR_LOCATION_WORDS if re.search(rf"\b{re.escape(w)}\b", low)}
    setting = ("mixed" if found_in and found_out else SETTING_INDOOR if found_in else
               SETTING_OUTDOOR if found_out else SETTING_UNSPECIFIED)
    return {"indoor": sorted(found_in), "indoor_mentions": sorted(mentions), "outdoor": sorted(found_out),
            "setting": setting}


def preset_setting(scene_type: str) -> Dict[str, Any]:
    """Setting (indoor / outdoor / unspecified) and the entity kinds the preset can hold."""
    setting, kinds = PRESET_SETTING.get(scene_type, (SETTING_INDOOR, _NO_VEHICLE))
    return {"preset": scene_type, "setting": setting, "allowed_kinds": list(kinds)}


def suggest_setting(class_counts: Dict[str, int] | Iterable[str]) -> Dict[str, Any]:
    """Suggest a setting from detected object classes. INFERRED: a suggestion for the investigator, never applied."""
    if not isinstance(class_counts, dict):
        counts: Dict[str, int] = {}
        for c in class_counts:
            counts[str(c).lower()] = counts.get(str(c).lower(), 0) + 1
    else:
        counts = {str(k).lower(): int(v) for k, v in class_counts.items()}
    out_cls = {c: n for c, n in counts.items() if c in OUTDOOR_EVIDENCE_CLASSES}
    in_cls = {c: n for c, n in counts.items() if c in INDOOR_EVIDENCE_CLASSES}
    if out_cls and not in_cls:
        setting, presets = SETTING_OUTDOOR, ["Outdoor Area", "Parking Area", NO_LAYOUT]
    elif in_cls and not out_cls:
        setting, presets = SETTING_INDOOR, ["Room", "Office", NO_LAYOUT]
    elif in_cls and out_cls:
        setting, presets = SETTING_UNSPECIFIED, [NO_LAYOUT]
    else:
        setting, presets = SETTING_UNSPECIFIED, [NO_LAYOUT]
    basis = ", ".join(f"{c} x{n}" for c, n in sorted({**out_cls, **in_cls}.items())) or "no setting-specific classes"
    return {"setting": setting, "suggested_presets": presets, "basis": basis, "epistemic": "INFERRED",
            "label": f"SUGGESTED setting: {setting} (INFERRED from detected classes: {basis}; not verified)"}

# Base presets: floor dimensions (width, depth), walls, doors, furniture/objects, cameras, named anchors
_PRESETS: Dict[str, Dict[str, Any]] = {
    "Room": {
        "floor": {"width": 12.0, "depth": 10.0, "color": "#1e293b"},
        "walls": [
            {"x": 0, "z": -5, "w": 12, "h": 3.0, "d": 0.25},
            {"x": -6, "z": 0, "w": 0.25, "h": 3.0, "d": 10},
            {"x": 6, "z": 0, "w": 0.25, "h": 3.0, "d": 10},
        ],
        "doors": [
            {"label": "Rear Entrance", "x": -4.0, "z": -4.85, "w": 1.4, "h": 2.3},
            {"label": "Main Door", "x": 4.2, "z": 4.85, "w": 1.5, "h": 2.3},
        ],
        "furniture": [
            {"label": "Table", "kind": "table", "x": 0.0, "z": 0.0, "w": 2.4, "h": 0.8, "d": 1.3},
            {"label": "Cabinet", "kind": "cabinet", "x": 4.5, "z": -3.8, "w": 1.6, "h": 1.8, "d": 0.7},
        ],
        "cameras": [
            {"id": "CAM-01", "x": -4.8, "y": 2.6, "z": -4.0, "look_x": 0.0, "look_z": 0.0},
            {"id": "CAM-02", "x": 4.8, "y": 2.6, "z": 4.0, "look_x": 0.0, "look_z": 0.0},
        ],
        "anchors": {
            "rear entrance": (-4.0, -4.0),
            "rear door": (-4.0, -4.0),
            "back door": (-4.0, -4.0),
            "back entrance": (-4.0, -4.0),
            "entrance": (-4.0, -4.0),
            "main door": (4.2, 4.0),
            "main entrance": (4.2, 4.0),
            "exit": (4.2, 4.0),
            "door": (4.2, 4.0),
            "table": (0.0, 0.85),
            "desk": (0.0, 0.85),
            "cabinet": (3.8, -3.2),
            "center": (0.0, 0.0),
            "room": (0.0, 0.0),
        },
    },
    "Office": {
        "floor": {"width": 14.0, "depth": 12.0, "color": "#1e293b"},
        "walls": [
            {"x": 0, "z": -6, "w": 14, "h": 3.0, "d": 0.25},
            {"x": -7, "z": 0, "w": 0.25, "h": 3.0, "d": 12},
            {"x": 7, "z": 0, "w": 0.25, "h": 3.0, "d": 12},
        ],
        "doors": [
            {"label": "Main Entrance", "x": 0.0, "z": 5.85, "w": 1.8, "h": 2.3},
            {"label": "Side Exit", "x": -6.85, "z": -2.5, "w": 1.4, "h": 2.3},
        ],
        "furniture": [
            {"label": "Reception Desk", "kind": "desk", "x": 0.0, "z": -1.5, "w": 3.2, "h": 1.0, "d": 1.2},
            {"label": "Conference Table", "kind": "table", "x": 3.8, "z": 1.5, "w": 2.6, "h": 0.8, "d": 1.4},
            {"label": "Filing Shelf", "kind": "cabinet", "x": -5.5, "z": -4.8, "w": 2.0, "h": 1.9, "d": 0.7},
        ],
        "cameras": [
            {"id": "CAM-01", "x": -6.3, "y": 2.8, "z": -5.3, "look_x": 0.0, "look_z": 0.0},
            {"id": "CAM-02", "x": 6.3, "y": 2.8, "z": 5.3, "look_x": 0.0, "look_z": -1.0},
        ],
        "anchors": {
            "reception desk": (0.0, -0.2),
            "desk": (0.0, -0.2),
            "table": (3.8, 0.5),
            "main entrance": (0.0, 4.8),
            "entrance": (0.0, 4.8),
            "exit": (-5.8, -2.5),
            "office": (0.0, 0.0),
        },
    },
    "Corridor": {
        "floor": {"width": 18.0, "depth": 5.0, "color": "#1e293b"},
        "walls": [
            {"x": 0, "z": -2.5, "w": 18, "h": 3.0, "d": 0.25},
            {"x": 0, "z": 2.5, "w": 18, "h": 3.0, "d": 0.25},
        ],
        "doors": [
            {"label": "West Entry", "x": -8.8, "z": 0.0, "w": 1.4, "h": 2.3},
            {"label": "East Exit", "x": 8.8, "z": 0.0, "w": 1.4, "h": 2.3},
        ],
        "furniture": [
            {"label": "Bench", "kind": "table", "x": -2.0, "z": -1.7, "w": 2.0, "h": 0.5, "d": 0.7},
        ],
        "cameras": [
            {"id": "CAM-01", "x": -8.2, "y": 2.7, "z": -1.9, "look_x": 2.0, "look_z": 0.0},
            {"id": "CAM-02", "x": 8.2, "y": 2.7, "z": 1.9, "look_x": -2.0, "look_z": 0.0},
        ],
        "anchors": {
            "entrance": (-7.5, 0.0),
            "rear entrance": (-7.5, 0.0),
            "exit": (7.5, 0.0),
            "main door": (7.5, 0.0),
            "corridor": (0.0, 0.0),
            "bench": (-2.0, -0.8),
        },
    },
    "Building Entrance": {
        "floor": {"width": 14.0, "depth": 12.0, "color": "#1e293b"},
        "walls": [
            {"x": 0, "z": -6, "w": 14, "h": 3.2, "d": 0.25},
        ],
        "doors": [
            {"label": "Lobby Glass Doors", "x": 0.0, "z": 5.6, "w": 3.0, "h": 2.6},
            {"label": "Inner Hallway", "x": 0.0, "z": -5.8, "w": 2.2, "h": 2.4},
        ],
        "furniture": [
            {"label": "Security Desk", "kind": "desk", "x": -3.5, "z": -1.0, "w": 2.6, "h": 1.0, "d": 1.2},
            {"label": "Package Table", "kind": "table", "x": 3.2, "z": -1.2, "w": 1.8, "h": 0.8, "d": 1.0},
        ],
        "cameras": [
            {"id": "CAM-01", "x": -5.8, "y": 2.9, "z": 4.8, "look_x": 0.0, "look_z": -1.0},
            {"id": "CAM-02", "x": 5.8, "y": 2.9, "z": -5.0, "look_x": 0.0, "look_z": 1.0},
        ],
        "anchors": {
            "entrance": (0.0, 4.8),
            "main door": (0.0, 4.8),
            "lobby": (0.0, 1.5),
            "reception desk": (-3.5, 0.4),
            "desk": (-3.5, 0.4),
            "table": (3.2, 0.0),
            "exit": (0.0, -4.8),
        },
    },
    "Parking Area": {
        "floor": {"width": 20.0, "depth": 16.0, "color": "#0f172a"},
        "walls": [
            {"x": 0, "z": -8, "w": 20, "h": 2.5, "d": 0.3},
        ],
        "doors": [
            {"label": "Vehicle Gate", "x": -7.5, "z": 7.8, "w": 4.0, "h": 2.2},
            {"label": "Pedestrian Door", "x": 6.5, "z": -7.8, "w": 1.6, "h": 2.2},
        ],
        "furniture": [
            {"label": "Parked Sedan", "kind": "vehicle", "x": -3.5, "z": -2.0, "w": 4.2, "h": 1.4, "d": 1.9},
            {"label": "Support Pillar", "kind": "pillar", "x": 3.5, "z": 1.5, "w": 0.9, "h": 3.0, "d": 0.9},
        ],
        "cameras": [
            {"id": "CAM-01", "x": -8.8, "y": 3.4, "z": 6.8, "look_x": -1.0, "look_z": -1.0},
            {"id": "CAM-02", "x": 8.8, "y": 3.4, "z": -6.8, "look_x": 0.0, "look_z": 0.0},
        ],
        "anchors": {
            "parking": (0.0, 0.0),
            "gate": (-7.5, 6.5),
            "entrance": (-7.5, 6.5),
            "vehicle": (-3.5, 0.0),
            "car": (-3.5, 0.0),
            "exit": (6.5, -6.5),
        },
    },
    "Outdoor Area": {
        "floor": {"width": 22.0, "depth": 18.0, "color": "#111827"},
        "walls": [],
        "doors": [
            {"label": "Street Access", "x": -9.0, "z": 7.0, "w": 3.5, "h": 2.0},
            {"label": "Building Gate", "x": 8.0, "z": -7.0, "w": 2.2, "h": 2.2},
        ],
        "furniture": [
            {"label": "Street Lamp", "kind": "pillar", "x": 0.0, "z": 0.0, "w": 0.4, "h": 4.0, "d": 0.4},
            {"label": "Bench", "kind": "table", "x": -4.0, "z": -3.0, "w": 2.0, "h": 0.6, "d": 0.8},
        ],
        "cameras": [
            {"id": "CAM-01", "x": -9.5, "y": 3.6, "z": -7.5, "look_x": 0.0, "look_z": 0.0},
            {"id": "CAM-02", "x": 9.5, "y": 3.6, "z": 7.5, "look_x": 0.0, "look_z": 0.0},
        ],
        "anchors": {
            "street": (-8.0, 6.0),
            "entrance": (-8.0, 6.0),
            "exit": (7.5, -6.0),
            "bench": (-4.0, -1.8),
            "outdoor": (0.0, 0.0),
        },
    },
    NO_LAYOUT: {
        "floor": {"width": 20.0, "depth": 16.0, "color": "#111827"},
        "walls": [],
        "doors": [],
        "furniture": [],
        "cameras": [],
        "anchors": {},
    },
}


def build_scene_config(
    scene_type: str = "Room",
    custom_width: float = 12.0,
    custom_depth: float = 10.0,
    cameras: List[Dict[str, Any]] | None = None,
    objects: List[Dict[str, Any]] | None = None,
) -> Dict[str, Any]:
    """Return a serializable 3D scene dictionary with explicit geometry provenance."""
    if scene_type == "Custom" or scene_type not in _PRESETS:
        base = {
            "floor": {"width": float(custom_width), "depth": float(custom_depth), "color": "#1e293b"},
            "walls": [
                {"x": 0, "z": -custom_depth / 2, "w": custom_width, "h": 3.0, "d": 0.25},
            ],
            "doors": [
                {"label": "Entry", "x": -custom_width * 0.35, "z": custom_depth / 2 - 0.15, "w": 1.6, "h": 2.3},
                {"label": "Exit", "x": custom_width * 0.35, "z": -custom_depth / 2 + 0.15, "w": 1.6, "h": 2.3},
            ],
            "furniture": [
                {"label": "Table", "kind": "table", "x": 0.0, "z": 0.0, "w": 2.2, "h": 0.8, "d": 1.2},
            ],
            "cameras": [
                {"id": "CAM-01", "x": -custom_width * 0.42, "y": 2.7, "z": -custom_depth * 0.42, "look_x": 0.0, "look_z": 0.0},
            ],
            "anchors": {
                "entrance": (-custom_width * 0.35, custom_depth * 0.38),
                "exit": (custom_width * 0.35, -custom_depth * 0.38),
                "table": (0.0, -0.8),
                "center": (0.0, 0.0),
            },
        }
    else:
        import copy
        base = copy.deepcopy(_PRESETS[scene_type])

    if cameras:
        base["cameras"] = cameras
    base["objects"] = objects or []
    base["scene_type"] = scene_type
    base.update({k: v for k, v in preset_setting(scene_type).items() if k != "preset"})
    base["is_approximate_geometry"] = True
    base["geometry_disclaimer"] = (
        "APPROXIMATE SCENE GEOMETRY: Layout represents an investigator-selected spatial schematic, "
        "not a laser-measured architectural survey."
    )
    return base


def resolve_location_coords(location_text: str, scene_config: Dict[str, Any], fallback_idx: int = 0) -> Tuple[float, float]:
    """Map a natural-language location phrase to (x, z) coordinates in the scene."""
    anchors: Dict[str, Tuple[float, float]] = scene_config.get("anchors", {})
    low = (location_text or "").lower().strip()
    for key in sorted(anchors.keys(), key=len, reverse=True):
        if key in low:
            coords = anchors[key]
            return float(coords[0]), float(coords[1])
    # Deterministic fallback spread so events don't all stack at (0,0)
    w = float(scene_config.get("floor", {}).get("width", 12.0))
    d = float(scene_config.get("floor", {}).get("depth", 10.0))
    offsets = [(-w * 0.25, -d * 0.2), (0.0, 0.0), (w * 0.25, d * 0.2), (w * 0.2, -d * 0.25)]
    pt = offsets[fallback_idx % len(offsets)]
    return round(pt[0], 2), round(pt[1], 2)
