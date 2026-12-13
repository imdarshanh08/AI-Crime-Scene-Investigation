"""Offline pure-Python Natural-Language Rule Parser for TRACE-AI PROTECT.

Interprets plain-English monitoring instructions into the exact StructuredProtectRule
specification shared with Manual Configuration, without external/cloud APIs and
without auto-activating rules (operator approval is always required).
"""
from __future__ import annotations

import hashlib
import json
import re
from typing import Any, Dict, List, Optional, Tuple

from services.protect.boundary_geometry import is_normalized_coords
from services.protect.protect_engine import (
    DEFAULT_ZONE_COORDS,
    RULE_TYPE_HELP,
    SUPPORTED_OBJECT_CLASSES,
    SUPPORTED_VEHICLE_CLASSES,
    VALID_PRIORITIES,
    build_structured_rule,
    list_configured_zones,
    parse_line,
    parse_zone,
    validate_structured_rule,
)

# Event labels aligned strictly to the operationally supported rule types.
EVENT_HUMAN_LABELS: Dict[str, str] = {
    "ZONE_INTRUSION": "Restricted zone intrusion / dwell",
    "VIRTUAL_TRIPWIRE": "Virtual tripwire crossing",
    "DWELL_ZONE": "Dwell-time monitoring zone",
    "SCHEDULE_ENTRY": "Scheduled window entry",
    "CROWD_SURGE": "Crowd formation above threshold",
    "CAMERA_TAMPERING": "Camera tampering / lens occlusion",
    "CONFRONTATION": "Possible physical confrontation (proximity rule)",
    "WEAPON_LIKE": "Weapon-like COCO object candidate",
    "ABANDONED_OBJECT": "Unattended bag/luggage candidate",
}

_NUMBER_WORDS: Dict[str, float] = {
    "a": 1.0,
    "an": 1.0,
    "zero": 0.0,
    "one": 1.0,
    "two": 2.0,
    "three": 3.0,
    "four": 4.0,
    "five": 5.0,
    "six": 6.0,
    "seven": 7.0,
    "eight": 8.0,
    "nine": 9.0,
    "ten": 10.0,
    "eleven": 11.0,
    "twelve": 12.0,
    "thirteen": 13.0,
    "fourteen": 14.0,
    "fifteen": 15.0,
    "twenty": 20.0,
    "twenty-five": 25.0,
    "thirty": 30.0,
    "forty": 40.0,
    "forty-five": 45.0,
    "fifty": 50.0,
    "sixty": 60.0,
    "ninety": 90.0,
}
_NUM_TOKEN_RE = "|".join(sorted(_NUMBER_WORDS.keys(), key=len, reverse=True)) + r"|\d+(?:\.\d+)?"

_UNSUPPORTED_RULES: List[Tuple[re.Pattern[str], str, str]] = [
    (
        re.compile(
            r"\b(face\s+recognition|facial\s+recognition|recogni[sz]e\s+(?:a\s+)?(?:faces?|people|person|individuals?)|"
            r"identify\s+(?:a\s+|the\s+)?(?:person|people|suspect|criminal|individual|who\s+entered)|"
            r"match\s+(?:a\s+|the\s+)?(?:face|identity)|watchlist\s+face)\b",
            re.I,
        ),
        "FACE_RECOGNITION",
        "Face recognition and automatic person identification are prohibited under TRACE-AI policy (D8) and not implemented in PROTECT.",
    ),
    (
        re.compile(
            r"\b(?:(?:object|item|bag|package|laptop|equipment)\s+(?:is\s+|was\s+|gets\s+|has\s+been\s+)?(?:removed|taken(?:\s+away)?|stolen|missing)|"
            r"(?:removed|missing|stolen)\s+(?:object|item|bag|package|laptop|equipment)|"
            r"object\s+removed|removed\s+object|item\s+removed|removed\s+item|"
            r"stolen|theft|taken\s+away|picked\s+up\s+and\s+(?:taken|removed))\b",
            re.I,
        ),
        "OBJECT_REMOVED",
        "Removed-object / stolen-item delta tracking is not supported. PROTECT currently supports ABANDONED_OBJECT stationarity, not removed-object tracking.",
    ),
    (
        re.compile(
            r"\b(license\s+plate|number\s+plate|plate\s+recognition|anpr|lpr|"
            r"read\s+(?:license\s+)?plate|ocr)\b",
            re.I,
        ),
        "LICENSE_PLATE_OCR",
        "License plate recognition (ANPR/OCR) is not implemented as a live PROTECT rule.",
    ),
    (
        re.compile(
            r"\b(gunshot|gun\s*shot|scream(?:ing)?|glass\s*break(?:ing)?|shouting|"
            r"loud\s+noise|audio\s+alert|acoustic(?:\s+impulse)?)\b",
            re.I,
        ),
        "ACOUSTIC_LIVE_RULE",
        "Acoustic impulse detection runs during recorded simulation replay only and is not a configurable live PROTECT rule.",
    ),
    (
        re.compile(
            r"\b(speeding|speed\s+(?:limit|over|above|exceed)|velocity|mph|km/?h|kph)\b",
            re.I,
        ),
        "VELOCITY_SPEEDING",
        "Vehicle or object velocity / speeding estimation is not implemented in PROTECT.",
    ),
    (
        re.compile(r"\b(gun|firearm|pistol|rifle|shotgun|handgun)\b", re.I),
        "FIREARM_MODEL",
        "Firearm detection is unavailable because no trained weapon model is installed; WEAPON_LIKE only inspects COCO classes (knife, scissors, baseball bat).",
    ),
    (
        re.compile(r"\b(thief|thieves|burglar|burglars|criminal|criminals|robber|robbers)\b", re.I),
        "GUILT_LABEL_D8",
        "PROTECT cannot classify criminal intent or guilt (D8); specify an observable COCO class such as 'person' or 'vehicle'.",
    ),
]

# Synonym -> canonical YOLO COCO classes supported by PROTECT
_SUBJECT_PATTERNS: List[Tuple[re.Pattern[str], List[str]]] = [
    (re.compile(r"\b(people|persons|individuals|crowd)\b", re.I), ["person"]),
    (re.compile(r"\b(person|someone|somebody|anyone|anybody|human|pedestrian|intruder|visitor|worker|staff)\b", re.I), ["person"]),
    (re.compile(r"\b(vehicles?|motor\s+vehicles?|automobiles?)\b", re.I), list(SUPPORTED_VEHICLE_CLASSES)),
    (re.compile(r"\b(cars?|sedans?|suvs?)\b", re.I), ["car"]),
    (re.compile(r"\b(trucks?|lorr(?:y|ies)|vans?)\b", re.I), ["truck"]),
    (re.compile(r"\b(motorcycles?|motorbikes?|scooters?)\b", re.I), ["motorcycle"]),
    (re.compile(r"\b(bus|buses)\b", re.I), ["bus"]),
    (re.compile(r"\b(bicycles?|bikes?|cyclists?)\b", re.I), ["bicycle"]),
    (re.compile(r"\b(backpacks?|rucksacks?)\b", re.I), ["backpack"]),
    (re.compile(r"\b(handbags?|purses?)\b", re.I), ["handbag"]),
    (re.compile(r"\b(suitcases?|luggage)\b", re.I), ["suitcase"]),
    (re.compile(r"\b(bags?|parcels?|packages?)\b", re.I), ["backpack", "handbag", "suitcase"]),
    (re.compile(r"\b(knife|knives)\b", re.I), ["knife"]),
    (re.compile(r"\b(scissors)\b", re.I), ["scissors"]),
    (re.compile(r"\b(baseball\s+bats?|bats?)\b", re.I), ["baseball bat"]),
]

_KNOWN_UNSUPPORTED_TARGETS = (
    "drone", "drones", "forklift", "forklifts", "dog", "dogs", "cat", "cats",
    "animal", "animals", "bird", "birds", "deer", "bear", "robot", "robots",
    "ladder", "ladders", "package", "box", "boxes",
)

_GENERIC_LOCATION_WORDS = {
    "zone", "area", "camera", "feed", "stream", "frame", "view", "scene", "screen",
    "room", "location", "place", "premises", "building", "site",
}


def _norm_text(val: str) -> str:
    return re.sub(r"\s+", " ", re.sub(r"[^a-z0-9]+", " ", str(val or "").lower())).strip()


def _num_val(token: str) -> Optional[float]:
    tok = str(token or "").strip().lower()
    if tok in _NUMBER_WORDS:
        return _NUMBER_WORDS[tok]
    try:
        return float(tok)
    except ValueError:
        return None


def _parse_hour_token(hour_s: str, min_s: Optional[str], ampm: Optional[str]) -> Tuple[Optional[int], Optional[str], bool]:
    """Return (hour_0_23, error_message, rounded_minutes)."""
    try:
        h = int(hour_s)
        m = int(min_s or 0)
    except ValueError:
        return None, f"Invalid time token '{hour_s}'.", False
    if m < 0 or m > 59:
        return None, f"Invalid minute '{m}' in time expression (must be 00-59).", False
    if ampm:
        ap = ampm.lower()
        if h < 1 or h > 12:
            return None, f"Invalid 12-hour clock value '{h} {ampm}'; expected 1-12.", False
        if ap == "pm" and h != 12:
            h += 12
        elif ap == "am" and h == 12:
            h = 0
    else:
        if h < 0 or h > 23:
            return None, f"Invalid hour '{h:02d}:{m:02d}'; PROTECT hours must be between 0 and 23.", False
    return h, None, m != 0


def _extract_schedule(text: str) -> Dict[str, Any]:
    """Extract optional schedule window (start_hour, end_hour, label, errors, warnings, explicit_all_day)."""
    low = text.lower()
    errors: List[str] = []
    warnings: List[str] = []

    if re.search(r"\b(all\s+day|24/7|24x7|anytime|always)\b", low):
        return {
            "has_schedule": False,
            "explicit_all_day": True,
            "start_hour": None,
            "end_hour": None,
            "schedule_label": "All Day (24/7)",
            "errors": errors,
            "warnings": warnings,
        }

    # Explicit range: "from 9 PM to 5 AM", "between 22:00 and 06:00", "09:00 - 17:00"
    m_range = re.search(
        r"\b(?:from|between)\s+(\d{1,2})(?::(\d{2}))?\s*(am|pm)?\s+(?:to|and|-|until|till)\s+(\d{1,2})(?::(\d{2}))?\s*(am|pm)?\b",
        low,
    )
    if not m_range:
        m_range = re.search(
            r"\b(\d{1,2}):(\d{2})\s*(am|pm)?\s*[-–]\s*(\d{1,2}):(\d{2})\s*(am|pm)?\b",
            low,
        )
    if m_range:
        h1, m1, ap1, h2, m2, ap2 = m_range.groups()
        sh, e1, r1 = _parse_hour_token(h1, m1, ap1)
        eh, e2, r2 = _parse_hour_token(h2, m2, ap2)
        if e1:
            errors.append(e1)
        if e2:
            errors.append(e2)
        if sh is not None and eh is not None:
            if sh == eh:
                errors.append(f"Schedule start_hour ({sh:02d}:00) and end_hour ({eh:02d}:00) cannot be equal.")
            if r1 or r2:
                warnings.append("Schedule minutes were rounded to whole hours (PROTECT schedules evaluate 0-23 hours).")
            return {
                "has_schedule": True,
                "explicit_all_day": False,
                "start_hour": sh,
                "end_hour": eh,
                "schedule_label": f"{sh:02d}:00 - {eh:02d}:00",
                "errors": errors,
                "warnings": warnings,
            }
        return {
            "has_schedule": True,
            "explicit_all_day": False,
            "start_hour": sh,
            "end_hour": eh,
            "schedule_label": "Invalid schedule",
            "errors": errors,
            "warnings": warnings,
        }

    # "after midnight" / "after <time>"
    if re.search(r"\bafter\s+midnight\b", low):
        return {
            "has_schedule": True,
            "explicit_all_day": False,
            "start_hour": 0,
            "end_hour": 6,
            "schedule_label": "00:00 - 06:00 (after midnight)",
            "errors": errors,
            "warnings": warnings,
        }

    m_after = re.search(r"\bafter\s+(\d{1,2})(?::(\d{2}))?\s*(am|pm)?\b", low)
    if m_after:
        h1, m1, ap1 = m_after.groups()
        # Require either am/pm or :mm or >=0 so we don't confuse "after 5 seconds" (already wouldn't match \b without unit, but check unit)
        after_end_pos = m_after.end()
        tail = low[after_end_pos:after_end_pos + 16]
        if not re.match(r"^\s*(?:seconds?|secs?|minutes?|mins?|hours?|hrs?|people|persons)", tail):
            sh, err, rounded = _parse_hour_token(h1, m1, ap1)
            if err:
                errors.append(err)
                return {
                    "has_schedule": True,
                    "explicit_all_day": False,
                    "start_hour": None,
                    "end_hour": None,
                    "schedule_label": "Invalid schedule",
                    "errors": errors,
                    "warnings": warnings,
                }
            assert sh is not None
            eh = 18 if sh == 6 else 6
            if rounded:
                warnings.append("Schedule minutes were rounded to whole hours (PROTECT schedules evaluate 0-23 hours).")
            return {
                "has_schedule": True,
                "explicit_all_day": False,
                "start_hour": sh,
                "end_hour": eh,
                "schedule_label": f"{sh:02d}:00 - {eh:02d}:00 (after {m_after.group(0).replace('after ', '').strip()})",
                "errors": errors,
                "warnings": warnings,
            }

    # "before <time>"
    m_before = re.search(r"\bbefore\s+(\d{1,2})(?::(\d{2}))?\s*(am|pm)?\b", low)
    if m_before:
        h2, m2, ap2 = m_before.groups()
        tail = low[m_before.end():m_before.end() + 16]
        if not re.match(r"^\s*(?:seconds?|secs?|minutes?|mins?|hours?|hrs?|people|persons)", tail):
            eh, err, rounded = _parse_hour_token(h2, m2, ap2)
            if err:
                errors.append(err)
                return {
                    "has_schedule": True,
                    "explicit_all_day": False,
                    "start_hour": None,
                    "end_hour": None,
                    "schedule_label": "Invalid schedule",
                    "errors": errors,
                    "warnings": warnings,
                }
            assert eh is not None
            sh = 0
            if eh == 0:
                errors.append("Schedule 'before 00:00' produces an empty window (00:00 - 00:00).")
            if rounded:
                warnings.append("Schedule minutes were rounded to whole hours (PROTECT schedules evaluate 0-23 hours).")
            return {
                "has_schedule": True,
                "explicit_all_day": False,
                "start_hour": sh,
                "end_hour": eh,
                "schedule_label": f"{sh:02d}:00 - {eh:02d}:00 (before {m_before.group(0).replace('before ', '').strip()})",
                "errors": errors,
                "warnings": warnings,
            }

    # Catch stray invalid clock times like "at 25:00"
    for m_clock in re.finditer(r"\b(\d{1,2}):(\d{2})\s*(am|pm)?\b", low):
        h_val, err, _ = _parse_hour_token(m_clock.group(1), m_clock.group(2), m_clock.group(3))
        if err:
            errors.append(err)
            return {
                "has_schedule": True,
                "explicit_all_day": False,
                "start_hour": None,
                "end_hour": None,
                "schedule_label": "Invalid schedule",
                "errors": errors,
                "warnings": warnings,
            }

    if re.search(r"\b(after[\s-]hours|overnight|at\s+night|nighttime|lockdown\s+hours)\b", low):
        return {
            "has_schedule": True,
            "explicit_all_day": False,
            "start_hour": 22,
            "end_hour": 6,
            "schedule_label": "22:00 - 06:00 (after-hours)",
            "errors": errors,
            "warnings": warnings,
        }

    if re.search(r"\b(during\s+business\s+hours|during\s+work\s+hours|during\s+daytime)\b", low):
        return {
            "has_schedule": True,
            "explicit_all_day": False,
            "start_hour": 9,
            "end_hour": 17,
            "schedule_label": "09:00 - 17:00 (business hours)",
            "errors": errors,
            "warnings": warnings,
        }

    return {
        "has_schedule": False,
        "explicit_all_day": False,
        "start_hour": None,
        "end_hour": None,
        "schedule_label": "All Day (24/7)",
        "errors": errors,
        "warnings": warnings,
    }


def _extract_duration_sec(text: str) -> Optional[float]:
    low = text.lower()
    if re.search(r"\bhalf\s+(?:a|an)\s+minute\b", low):
        return 30.0
    if re.search(r"\bhalf\s+(?:a|an)\s+hour\b", low):
        return 1800.0
    m = re.search(
        rf"(?:for\s+(?:more\s+than|over|at\s+least|longer\s+than)?\s*|(?:more\s+than|over|at\s+least|longer\s+than)\s+)?"
        rf"\b({_NUM_TOKEN_RE})\s*(seconds?|secs?|minutes?|mins?|hours?|hrs?)\b",
        low,
    )
    if not m:
        return None
    val = _num_val(m.group(1))
    if val is None:
        return None
    unit = m.group(2).lower()
    if unit.startswith("min"):
        return round(val * 60.0, 2)
    if unit.startswith(("hour", "hr")):
        return round(val * 3600.0, 2)
    return round(val, 2)


def _extract_crowd_threshold(text: str) -> Optional[int]:
    low = text.lower()
    m = re.search(
        rf"(?:more\s+than|over|at\s+least|exceeding|>=|>)?\s*\b({_NUM_TOKEN_RE})\s+(?:or\s+more\s+)?(?:people|persons|individuals)\b",
        low,
    )
    if not m:
        return None
    val = _num_val(m.group(1))
    if val is None:
        return None
    return max(2, int(round(val)))


def _extract_inline_zone_coords(text: str) -> Tuple[Optional[List[List[float]]], Optional[str]]:
    """Extract explicit inline coordinates from JSON list or x,y; x,y; x,y syntax."""
    m_json = re.search(r"(\[\s*\[\s*-?\d+(?:\.\d+)?\s*,\s*-?\d+(?:\.\d+)?\s*\](?:\s*,\s*\[\s*-?\d+(?:\.\d+)?\s*,\s*-?\d+(?:\.\d+)?\s*\]){2,}\s*\])", text)
    if m_json:
        try:
            pts = json.loads(m_json.group(1))
            parsed = parse_zone("; ".join(f"{float(p[0])},{float(p[1])}" for p in pts))
            return parsed, None
        except Exception as exc:
            return None, f"Invalid inline coordinate polygon: {exc}"

    m_semi = re.search(r"(-?\d+(?:\.\d+)?\s*,\s*-?\d+(?:\.\d+)?(?:\s*;\s*-?\d+(?:\.\d+)?\s*,\s*-?\d+(?:\.\d+)?){2,})", text)
    if m_semi:
        try:
            return parse_zone(m_semi.group(1)), None
        except ValueError as exc:
            return None, f"Invalid inline zone coordinates: {exc}"
    return None, None


def _extract_inline_line_coords(text: str) -> Tuple[Optional[List[List[float]]], Optional[str]]:
    """Extract explicit 2-endpoint tripwire coordinates from JSON or x1,y1; x2,y2 syntax."""
    m_json = re.search(
        r"(\[\s*\[\s*-?\d+(?:\.\d+)?\s*,\s*-?\d+(?:\.\d+)?\s*\]\s*,\s*\[\s*-?\d+(?:\.\d+)?\s*,\s*-?\d+(?:\.\d+)?\s*\]\s*\])",
        text,
    )
    if m_json:
        try:
            pts = json.loads(m_json.group(1))
            parsed = parse_line("; ".join(f"{float(p[0])},{float(p[1])}" for p in pts))
            return parsed, None
        except Exception as exc:
            return None, f"Invalid inline tripwire coordinates: {exc}"

    m_semi = re.search(
        r"(-?\d+(?:\.\d+)?\s*,\s*-?\d+(?:\.\d+)?\s*;\s*-?\d+(?:\.\d+)?\s*,\s*-?\d+(?:\.\d+)?)",
        text,
    )
    if m_semi:
        try:
            return parse_line(m_semi.group(1)), None
        except ValueError as exc:
            return None, f"Invalid inline tripwire coordinates: {exc}"
    return None, None


def _extract_tripwire_direction(text: str) -> str:
    low = text.lower()
    if re.search(r"\b(?:both\s+directions?|either\s+direction|either\s+way|bidirectional)\b", low):
        return "BOTH"
    if re.search(
        r"\b(?:a\s*(?:to|->)\s*b|outside\s+to\s+inside|out\s+to\s+in|inbound|incoming|enter(?:ing)?)\b",
        low,
    ):
        return "A_TO_B"
    if re.search(
        r"\b(?:b\s*(?:to|->)\s*a|inside\s+to\s+outside|in\s+to\s+out|outbound|outgoing|wrong\s+way|exit(?:ing)?|leav(?:es|ing))\b",
        low,
    ):
        return "B_TO_A"
    return "BOTH"


def _extract_polygon_direction(text: str) -> str:
    low = text.lower()
    has_exit = bool(re.search(r"\b(?:exits?|exiting|leaves?|leaving)\b", low))
    has_enter = bool(re.search(r"\b(?:enters?|entering|intrudes?|intrusion)\b", low))
    if has_exit and has_enter:
        return "BOTH"
    if has_exit:
        return "EXIT"
    return "ENTER"


def _extract_subject_classes(text: str, *, rule_hint: str = "") -> Tuple[List[str], Optional[str]]:
    """Extract COCO target classes and report unsupported object targets if explicitly requested."""
    low = text.lower()
    classes: List[str] = []
    for pat, mapped in _SUBJECT_PATTERNS:
        if pat.search(low):
            for c in mapped:
                if c not in classes:
                    classes.append(c)

    if classes:
        return classes, None

    # Check if user explicitly asked for an unsupported object target
    for bad in _KNOWN_UNSUPPORTED_TARGETS:
        if re.search(rf"\b{re.escape(bad)}\b", low):
            if bad in ("package", "box", "boxes") and rule_hint == "ABANDONED_OBJECT":
                return ["backpack", "handbag", "suitcase"], None
            return [], (
                f"Object target '{bad}' is not supported by PROTECT rules. "
                f"Supported COCO classes: {', '.join(SUPPORTED_OBJECT_CLASSES)}."
            )

    # Generic pattern: "when a/an <noun> enters/remains/is..."
    m_unk = re.search(r"\b(?:when(?:ever)?|if)\s+(?:a|an|any)\s+([a-z][a-z0-9_-]{1,25})\s+(?:enters?|remains?|stays?|appears?|is\s+in)\b", low)
    if m_unk:
        noun = m_unk.group(1)
        if noun not in ("camera", "lens", "crowd", "group"):
            return [], (
                f"Object target '{noun}' is not a supported COCO class in PROTECT. "
                f"Supported classes: {', '.join(SUPPORTED_OBJECT_CLASSES)}."
            )

    return [], None


def _extract_location_phrases(text: str) -> List[str]:
    """Extract candidate zone/camera location phrases from prepositions and entry verbs."""
    low = text.lower()
    phrases: List[str] = []
    stop_tail = r"(?=\s+(?:after|before|between|from|for|more\s+than|over|at\s+least|longer\s+than|with|when|if|during|every|all\s+day|24/7|on\s+camera)|[.,!?]|$)"
    patterns = [
        rf"\b(?:cross(?:es|ed|ing)?|steps?\s+across)\s+(?:the\s+|a\s+|an\s+)?([a-z0-9][a-z0-9\s_-]{{1,45}}?){stop_tail}",
        rf"\b(?:enters?|entering|access(?:es|ing)?|breach(?:es|ing)?|walks?\s+into|drives?\s+into|goes?\s+into)\s+(?:the\s+|a\s+|an\s+)?([a-z0-9][a-z0-9\s_-]{{1,45}}?){stop_tail}",
        rf"\b(?:in|into|inside|within|around|near|at|on|across)\s+(?:the\s+|a\s+|an\s+)?([a-z0-9][a-z0-9\s_-]{{1,45}}?){stop_tail}",
    ]
    for pat in patterns:
        for m in re.finditer(pat, low):
            cand = re.sub(r"\s+", " ", m.group(1)).strip(" -_,.")
            # Skip pure duration/time phrases captured after "for"/"at"
            if not cand or re.match(r"^(\d+|ten|five|one|two|three|six|night|daytime|business\s+hours|\d{1,2}:\d{2})", cand):
                continue
            if cand not in phrases:
                phrases.append(cand)
    return phrases


def _boundary_affinity(rule_type: str) -> str:
    rt = str(rule_type or "").upper()
    if rt == "VIRTUAL_TRIPWIRE":
        return "VIRTUAL_TRIPWIRE"
    if rt == "DWELL_ZONE":
        return "DWELL_ZONE"
    if rt == "ZONE_INTRUSION":
        return "POLYGON_ZONE"
    return ""


def _resolve_camera_and_zone(
    text: str,
    *,
    cameras: List[Dict[str, Any]],
    existing_rules: List[Dict[str, Any]],
    selected_camera_id: Optional[str],
    rule_type: str,
) -> Dict[str, Any]:
    """Match configured boundaries, cameras & configured zone names dynamically."""
    zones = list_configured_zones(cameras, existing_rules)
    cam_by_id = {str(c.get("camera_id") or ""): c for c in cameras if c.get("camera_id")}
    low = text.lower()
    norm_full = _norm_text(text)

    if rule_type == "VIRTUAL_TRIPWIRE":
        inline_coords, inline_err = _extract_inline_line_coords(text)
    else:
        inline_coords, inline_err = _extract_inline_zone_coords(text)
    if inline_err:
        return {
            "camera_id": selected_camera_id or "",
            "zone_name": "",
            "zone_coords": None,
            "boundary_id": "",
            "boundary_type": "",
            "direction_mode": "",
            "dwell_threshold_sec": 0.0,
            "invalid_zone": True,
            "ambiguities": [],
            "missing_fields": [],
            "validation_errors": [inline_err],
            "notes": [],
        }

    # 1. Explicit camera_id match in text
    explicit_cams = [
        cid for cid in cam_by_id
        if cid and re.search(rf"(?<![a-z0-9]){re.escape(cid.lower())}(?![a-z0-9])", low)
    ]

    # 2. Scan configured visual boundaries, rule zones, and camera names/locations against text
    boundary_zones = [z for z in zones if z["source"] == "boundary" and z.get("zone_name")]
    rule_zones = [z for z in zones if z["source"] == "rule" and z.get("zone_name")]
    cam_zones = [z for z in zones if z["source"] == "camera"]
    preferred_btype = _boundary_affinity(rule_type)

    def _match_entries(phrase_norm: str, entries: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        exact: List[Dict[str, Any]] = []
        partial: List[Dict[str, Any]] = []
        for z in entries:
            cand_names = [
                _norm_text(z.get("zone_name", "")),
                _norm_text(z.get("camera_location", "")),
                _norm_text(z.get("camera_name", "")),
                _norm_text(z.get("camera_id", "")),
            ]
            cand_names = [n for n in cand_names if n]
            if any(n == phrase_norm for n in cand_names):
                exact.append(z)
            elif any(phrase_norm in n or n in phrase_norm for n in cand_names if len(n) >= 3):
                partial.append(z)
        chosen = exact if exact else partial
        if chosen and preferred_btype:
            type_hits = [z for z in chosen if str(z.get("boundary_type") or "").upper() == preferred_btype]
            if type_hits:
                return type_hits
        return chosen

    extracted_phrases = _extract_location_phrases(text)
    matched_entries: List[Dict[str, Any]] = []
    matched_phrase = ""

    # First try matching extracted phrases specifically (boundaries -> rules -> cameras)
    for ph in extracted_phrases:
        ph_norm = _norm_text(ph)
        if not ph_norm:
            continue
        b_hits = _match_entries(ph_norm, boundary_zones)
        r_hits = _match_entries(ph_norm, rule_zones)
        c_hits = _match_entries(ph_norm, cam_zones)
        combined = b_hits or r_hits or c_hits
        if not combined:
            stripped = re.sub(
                r"\s+(?:virtual\s+tripwire|tripwire|dwell\s+zone|dwell|line|zone|area|perimeter|boundary)$",
                "",
                ph_norm,
            ).strip()
            if stripped and stripped != ph_norm:
                combined = (
                    _match_entries(stripped, boundary_zones)
                    or _match_entries(stripped, rule_zones)
                    or _match_entries(stripped, cam_zones)
                )
        if combined:
            matched_entries = combined
            matched_phrase = ph
            break

    # Fallback: scan configured boundary/zone names / camera locations directly inside full instruction text
    if not matched_entries:
        best_len = 0
        for z in boundary_zones + rule_zones + cam_zones:
            for field in (z.get("zone_name", ""), z.get("camera_location", ""), z.get("camera_name", "")):
                fn = _norm_text(field)
                if len(fn) >= 4 and re.search(rf"\b{re.escape(fn)}\b", norm_full):
                    if len(fn) > best_len:
                        best_len = len(fn)
                        matched_entries = [z]
                        matched_phrase = str(field).strip()
                    elif len(fn) == best_len and z["camera_id"] not in {m["camera_id"] for m in matched_entries}:
                        matched_entries.append(z)

    # Disambiguate using explicit camera_id or selected_camera_id when multiple entries share phrase
    if matched_entries and explicit_cams:
        filtered = [m for m in matched_entries if m["camera_id"] in explicit_cams]
        if filtered:
            matched_entries = filtered

    notes: List[str] = []
    ambiguities: List[str] = []
    missing_fields: List[str] = []
    validation_errors: List[str] = []

    distinct_cams = list(dict.fromkeys(m["camera_id"] for m in matched_entries if m.get("camera_id")))

    if len(distinct_cams) > 1:
        if selected_camera_id and selected_camera_id in distinct_cams:
            matched_entries = [m for m in matched_entries if m["camera_id"] == selected_camera_id]
            distinct_cams = [selected_camera_id]
            notes.append(f"Disambiguated '{matched_phrase}' to selected camera {selected_camera_id}.")
        else:
            cam_desc = ", ".join(
                f"{cid} ({cam_by_id[cid].get('location') or cam_by_id[cid].get('name', cid)})"
                for cid in distinct_cams
            )
            ambiguities.append(
                f"Location '{matched_phrase}' matches multiple configured cameras/zones ({cam_desc}). "
                "Select a specific target camera or use a unique zone name."
            )
            return {
                "camera_id": "",
                "zone_name": matched_phrase,
                "zone_coords": None,
                "boundary_id": "",
                "boundary_type": "",
                "direction_mode": "",
                "dwell_threshold_sec": 0.0,
                "invalid_zone": False,
                "ambiguities": ambiguities,
                "missing_fields": missing_fields,
                "validation_errors": validation_errors,
                "notes": notes,
            }

    def _entry_coords(entry: Optional[Dict[str, Any]]) -> Any:
        if not isinstance(entry, dict):
            return None
        return entry.get("geometry") or entry.get("line_coords") or entry.get("zone_coords")

    if len(distinct_cams) == 1:
        cid = distinct_cams[0]
        # Prefer a matching boundary first (with affinity for rule_type), then a rule zone
        bnd_entry = next(
            (
                m for m in matched_entries
                if m.get("source") == "boundary"
                and _entry_coords(m)
                and (not preferred_btype or str(m.get("boundary_type") or "").upper() == preferred_btype)
            ),
            None,
        )
        if bnd_entry is None and preferred_btype:
            bnd_entry = next(
                (
                    z for z in boundary_zones
                    if z["camera_id"] == cid
                    and _entry_coords(z)
                    and str(z.get("boundary_type") or "").upper() == preferred_btype
                ),
                None,
            )
        poly_entry = bnd_entry or next((m for m in matched_entries if _entry_coords(m)), None)
        if poly_entry is None and rule_type != "VIRTUAL_TRIPWIRE":
            poly_entry = next(
                (z for z in rule_zones if z["camera_id"] == cid and _entry_coords(z)),
                None,
            )

        coords = inline_coords or _entry_coords(poly_entry)
        zname = (
            matched_phrase
            or (poly_entry["zone_name"] if poly_entry else "")
            or str(cam_by_id[cid].get("location") or cam_by_id[cid].get("name") or cid)
        )
        if rule_type == "ZONE_INTRUSION" and not coords:
            coords = [list(pt) for pt in DEFAULT_ZONE_COORDS]
            notes.append(
                f"No saved zone polygon on {cid}; applied default coverage zone {DEFAULT_ZONE_COORDS} (editable before approval)."
            )
        elif rule_type == "VIRTUAL_TRIPWIRE" and not coords:
            coords = [[0.15, 0.5], [0.85, 0.5]]
            notes.append(
                f"No saved tripwire boundary on {cid}; applied default horizontal line [[0.15, 0.5], [0.85, 0.5]] (editable before approval)."
            )
        elif rule_type == "DWELL_ZONE" and not coords:
            coords = [[0.2, 0.2], [0.8, 0.2], [0.8, 0.8], [0.2, 0.8]]
            notes.append(
                f"No saved dwell polygon on {cid}; applied default normalized zone [[0.2, 0.2], [0.8, 0.2], [0.8, 0.8], [0.2, 0.8]] (editable before approval)."
            )
        is_bnd = bool(poly_entry and poly_entry.get("source") == "boundary" and not inline_coords)
        return {
            "camera_id": cid,
            "zone_name": zname,
            "zone_coords": coords,
            "boundary_id": str(poly_entry.get("boundary_id") or "") if is_bnd else "",
            "boundary_type": str(poly_entry.get("boundary_type") or "") if is_bnd else "",
            "direction_mode": str(poly_entry.get("direction_mode") or "") if is_bnd else "",
            "dwell_threshold_sec": float(poly_entry.get("dwell_threshold_sec") or 0.0) if is_bnd else 0.0,
            "invalid_zone": False,
            "ambiguities": ambiguities,
            "missing_fields": missing_fields,
            "validation_errors": validation_errors,
            "notes": notes,
        }

    # No zone/camera name matched! Check if the user explicitly named a nonexistent zone.
    meaningful_phrases = [
        p for p in extracted_phrases
        if _norm_text(p) not in _GENERIC_LOCATION_WORDS
    ]
    if meaningful_phrases:
        avail = ", ".join(
            sorted({
                str(z.get("zone_name") or "").strip()
                for z in zones
                if str(z.get("zone_name") or "").strip()
            })
        ) or "none configured"
        bad_loc = meaningful_phrases[0]
        validation_errors.append(
            f"Referenced zone/location '{bad_loc}' does not match any configured camera or zone. Available: {avail}."
        )
        return {
            "camera_id": "",
            "zone_name": bad_loc,
            "zone_coords": None,
            "boundary_id": "",
            "boundary_type": "",
            "direction_mode": "",
            "dwell_threshold_sec": 0.0,
            "invalid_zone": True,
            "ambiguities": ambiguities,
            "missing_fields": missing_fields,
            "validation_errors": validation_errors,
            "notes": notes,
        }

    # No named location phrase was given (or only generic word like "zone"): check explicit camera or fallback
    fallback_cid = ""
    if explicit_cams:
        if len(explicit_cams) == 1:
            fallback_cid = explicit_cams[0]
        else:
            ambiguities.append(f"Multiple camera IDs mentioned ({', '.join(explicit_cams)}); specify one target camera.")
    elif selected_camera_id and selected_camera_id in cam_by_id:
        fallback_cid = selected_camera_id
    elif len(cam_by_id) == 1 and rule_type not in ("ZONE_INTRUSION", "VIRTUAL_TRIPWIRE", "DWELL_ZONE"):
        fallback_cid = next(iter(cam_by_id))

    if not fallback_cid:
        if not cam_by_id:
            missing_fields.append("configured camera (add a camera in MONITOR or CONFIGURE first)")
        elif rule_type in ("ZONE_INTRUSION", "VIRTUAL_TRIPWIRE", "DWELL_ZONE"):
            missing_fields.append("target zone or camera location")
        else:
            missing_fields.append("target camera")
        return {
            "camera_id": "",
            "zone_name": "",
            "zone_coords": inline_coords,
            "boundary_id": "",
            "boundary_type": "",
            "direction_mode": "",
            "dwell_threshold_sec": 0.0,
            "invalid_zone": False,
            "ambiguities": ambiguities,
            "missing_fields": missing_fields,
            "validation_errors": validation_errors,
            "notes": notes,
        }

    bnd_fallback = next(
        (
            z for z in boundary_zones
            if z["camera_id"] == fallback_cid
            and _entry_coords(z)
            and (not preferred_btype or str(z.get("boundary_type") or "").upper() == preferred_btype)
        ),
        None,
    )
    poly_entry = bnd_fallback or (
        next((z for z in rule_zones if z["camera_id"] == fallback_cid and _entry_coords(z)), None)
        if rule_type != "VIRTUAL_TRIPWIRE"
        else None
    )
    coords = inline_coords or _entry_coords(poly_entry)
    if rule_type == "ZONE_INTRUSION" and not coords:
        coords = [list(pt) for pt in DEFAULT_ZONE_COORDS]
        notes.append(
            f"No saved zone polygon on {fallback_cid}; applied default coverage zone {DEFAULT_ZONE_COORDS} (editable before approval)."
        )
    elif rule_type == "VIRTUAL_TRIPWIRE" and not coords:
        coords = [[0.15, 0.5], [0.85, 0.5]]
        notes.append(
            f"No saved tripwire boundary on {fallback_cid}; applied default horizontal line [[0.15, 0.5], [0.85, 0.5]] (editable before approval)."
        )
    elif rule_type == "DWELL_ZONE" and not coords:
        coords = [[0.2, 0.2], [0.8, 0.2], [0.8, 0.8], [0.2, 0.8]]
        notes.append(
            f"No saved dwell polygon on {fallback_cid}; applied default normalized zone [[0.2, 0.2], [0.8, 0.2], [0.8, 0.8], [0.2, 0.8]] (editable before approval)."
        )
    cam = cam_by_id[fallback_cid]
    is_bnd = bool(poly_entry and poly_entry.get("source") == "boundary" and not inline_coords)
    return {
        "camera_id": fallback_cid,
        "zone_name": str((poly_entry.get("zone_name") if is_bnd else "") or cam.get("location") or cam.get("name") or fallback_cid),
        "zone_coords": coords,
        "boundary_id": str(poly_entry.get("boundary_id") or "") if is_bnd else "",
        "boundary_type": str(poly_entry.get("boundary_type") or "") if is_bnd else "",
        "direction_mode": str(poly_entry.get("direction_mode") or "") if is_bnd else "",
        "dwell_threshold_sec": float(poly_entry.get("dwell_threshold_sec") or 0.0) if is_bnd else 0.0,
        "invalid_zone": False,
        "ambiguities": ambiguities,
        "missing_fields": missing_fields,
        "validation_errors": validation_errors,
        "notes": notes,
    }


def parse_protect_instruction(
    instruction: str,
    *,
    cameras: List[Dict[str, Any]],
    existing_rules: List[Dict[str, Any]],
    selected_camera_id: Optional[str] = None,
    priority_override: Optional[str] = None,
) -> Dict[str, Any]:
    """Parse a plain-English PROTECT rule instruction into a validated StructuredProtectRule draft.

    Never auto-activates or persists rules; returns `operator_approved=False` and explicit
    validation / unsupported / missing / ambiguity diagnostics.
    """
    raw = str(instruction or "")
    clean = re.sub(r"\s+", " ", raw).strip()
    if not clean:
        return {
            "rule_id": "",
            "camera_id": selected_camera_id or "",
            "name": "",
            "rule_type": "",
            "event_label": "",
            "parameters": {},
            "priority": "MEDIUM",
            "is_enabled": 1,
            "source_mode": "nlp",
            "raw_instruction": raw,
            "zone_name": "",
            "schedule_label": "",
            "desired_action": "alert",
            "missing_fields": ["instruction"],
            "missing_conditions": ["Enter a monitoring instruction in plain English."],
            "ambiguities": [],
            "unsupported_reasons": [],
            "validation_errors": ["Enter a monitoring instruction in plain English."],
            "notes": [],
            "invalid_zone": False,
            "is_valid": False,
            "operator_approved": False,
            "approved_by": "",
            "approved_at": "",
        }

    low = clean.lower()
    unsupported_reasons: List[str] = []
    for pat, _code, reason in _UNSUPPORTED_RULES:
        if pat.search(clean):
            unsupported_reasons.append(reason)

    sched = _extract_schedule(clean)
    duration_sec = _extract_duration_sec(clean)
    crowd_thr = _extract_crowd_threshold(clean)

    # Determine rule_type from operational triggers
    rule_type = ""
    if re.search(
        r"\b(?:(?:camera|lens)(?:\s+lens)?\s+(?:is\s+|was\s+|gets\s+|has\s+been\s+)?(?:blocked|covered|obscured|tamper(?:ed|ing)?|obstructed|blacked\s+out|blackout)|"
        r"tamper(?:ing|ed)?|spray\s+paint|blinding\s+flare|defocus|blackout)\b",
        low,
    ):
        rule_type = "CAMERA_TAMPERING"
    elif re.search(r"\b(weapons?|knife|knives|scissors|baseball\s+bat)\b", low):
        rule_type = "WEAPON_LIKE"
    elif re.search(r"\b(fight(?:ing)?|confrontation|altercation|brawl|scuffle|physical\s+altercation)\b", low):
        rule_type = "CONFRONTATION"
    elif re.search(r"\b(crowd(?:ing)?|congregat(?:e|ing)|gather(?:ing)?|group\s+of)\b", low) or crowd_thr is not None:
        rule_type = "CROWD_SURGE"
    elif re.search(r"\b(unattended|abandoned|left\s+behind|forgotten)\b|\bleaves?\b.{0,25}\bbehind\b", low):
        rule_type = "ABANDONED_OBJECT"
    elif re.search(
        r"\b(tripwire|virtual\s+line|cross(?:es|ed|ing)?\s+(?:the\s+)?(?:virtual\s+)?(?:[a-z0-9_-]+\s+){0,3}(?:line|tripwire|threshold|boundary|perimeter)|"
        r"line\s*cross(?:ing)?|wrong\s+way)\b",
        low,
    ):
        rule_type = "VIRTUAL_TRIPWIRE"
    elif re.search(r"\b(dwell\s+zone|dwell[-\s]time(?:\s+zone)?|dwell\s+monitoring)\b", low):
        rule_type = "DWELL_ZONE"
    elif re.search(
        r"\b(enters?|entering|entry|exits?|exiting|leaves?|leaving|intrudes?|intrusion|trespass(?:es|ing)?|appears?|access(?:es|ing)?|"
        r"walks?\s+into|drives?\s+into|goes?\s+into|remains?|stays?|dwells?|loiter(?:s|ing)?|lingers?|parked|parks?|waiting|inside|present)\b",
        low,
    ):
        rule_type = "SCHEDULE_ENTRY" if sched["has_schedule"] else "ZONE_INTRUSION"
    elif sched["has_schedule"]:
        rule_type = "SCHEDULE_ENTRY"

    target_classes, target_err = _extract_subject_classes(clean, rule_hint=rule_type)
    validation_errors: List[str] = list(sched["errors"])
    missing_fields: List[str] = []
    notes: List[str] = list(sched["warnings"])

    if target_err:
        unsupported_reasons.append(target_err)

    if not rule_type and not unsupported_reasons:
        missing_fields.append(
            "monitored event (e.g. person enters/exits, tripwire crossing, dwell zone, vehicle remains, crowd surge, unattended bag, camera tampering)"
        )

    loc_res = _resolve_camera_and_zone(
        clean,
        cameras=cameras,
        existing_rules=existing_rules,
        selected_camera_id=selected_camera_id,
        rule_type=rule_type or "ZONE_INTRUSION",
    )
    if rule_type == "ZONE_INTRUSION" and loc_res.get("boundary_type") == "DWELL_ZONE" and not sched["has_schedule"]:
        rule_type = "DWELL_ZONE"

    # Default subject classes when rule_type implies one cleanly
    if not target_classes and not target_err:
        if rule_type in ("ZONE_INTRUSION", "VIRTUAL_TRIPWIRE", "DWELL_ZONE", "SCHEDULE_ENTRY"):
            missing_fields.append("object/subject class (e.g. person, vehicle, car, backpack)")
        elif rule_type == "CROWD_SURGE":
            target_classes = ["person"]
        elif rule_type == "ABANDONED_OBJECT":
            target_classes = ["backpack", "handbag", "suitcase"]

    missing_fields.extend(loc_res["missing_fields"])
    validation_errors.extend(loc_res["validation_errors"])
    notes.extend(loc_res["notes"])
    ambiguities = list(loc_res["ambiguities"])
    invalid_zone = bool(loc_res["invalid_zone"])

    # Desired action & priority
    if re.search(r"\b(critical|emergency|urgent|immediately)\b", low):
        desired_action = "critical_alert"
        default_prio = "CRITICAL"
    elif re.search(r"\bnotify\b", low):
        desired_action = "notify"
        default_prio = "HIGH" if rule_type in ("SCHEDULE_ENTRY", "WEAPON_LIKE", "CONFRONTATION", "CAMERA_TAMPERING") else "MEDIUM"
    else:
        desired_action = "alert"
        default_prio = "HIGH" if rule_type in ("SCHEDULE_ENTRY", "WEAPON_LIKE", "CONFRONTATION", "CAMERA_TAMPERING") else "MEDIUM"

    if re.search(r"\blow\s+priority\b", low):
        default_prio = "LOW"
    elif re.search(r"\bmedium\s+priority\b", low):
        default_prio = "MEDIUM"
    elif re.search(r"\bhigh\s+priority\b", low):
        default_prio = "HIGH"

    priority = str(priority_override or default_prio).strip().upper()
    if priority not in VALID_PRIORITIES:
        priority = default_prio

    # Build parameters dict matching manual format cleanly
    params: Dict[str, Any] = {}
    if rule_type == "ZONE_INTRUSION":
        if loc_res["zone_coords"]:
            params["zone_coords"] = loc_res["zone_coords"]
            if is_normalized_coords(loc_res["zone_coords"]):
                params["coord_space"] = "normalized"
        if target_classes:
            params["target_classes"] = target_classes
        params["dwell_sec"] = float(duration_sec if duration_sec is not None else 0.0)
        poly_dir = _extract_polygon_direction(clean)
        if poly_dir in ("EXIT", "BOTH"):
            params["trigger_on"] = poly_dir
        if loc_res.get("boundary_id"):
            params["boundary_id"] = loc_res["boundary_id"]
    elif rule_type == "VIRTUAL_TRIPWIRE":
        if loc_res["zone_coords"]:
            params["line_coords"] = loc_res["zone_coords"]
            if is_normalized_coords(loc_res["zone_coords"]):
                params["coord_space"] = "normalized"
        tw_dir = _extract_tripwire_direction(clean)
        params["direction"] = tw_dir
        if target_classes:
            params["target_classes"] = target_classes
        if loc_res.get("boundary_id"):
            params["boundary_id"] = loc_res["boundary_id"]
    elif rule_type == "DWELL_ZONE":
        if loc_res["zone_coords"]:
            params["zone_coords"] = loc_res["zone_coords"]
            if is_normalized_coords(loc_res["zone_coords"]):
                params["coord_space"] = "normalized"
        if target_classes:
            params["target_classes"] = target_classes
        eff_dwell = (
            float(duration_sec)
            if duration_sec is not None
            else float(loc_res.get("dwell_threshold_sec") or 10.0)
        )
        params["dwell_sec"] = max(1.0, eff_dwell)
        if duration_sec is None and not loc_res.get("dwell_threshold_sec"):
            notes.append("No dwell duration specified; defaulted threshold to 10.0 seconds.")
        if loc_res.get("boundary_id"):
            params["boundary_id"] = loc_res["boundary_id"]
    elif rule_type == "SCHEDULE_ENTRY":
        if sched["start_hour"] is not None:
            params["start_hour"] = int(sched["start_hour"])
        if sched["end_hour"] is not None:
            params["end_hour"] = int(sched["end_hour"])
        if target_classes:
            params["target_classes"] = target_classes
        params["dwell_sec"] = float(duration_sec if duration_sec is not None else 0.0)
        if loc_res["zone_coords"]:
            params["zone_coords"] = loc_res["zone_coords"]
            if is_normalized_coords(loc_res["zone_coords"]):
                params["coord_space"] = "normalized"
        if loc_res.get("boundary_id"):
            params["boundary_id"] = loc_res["boundary_id"]
    elif rule_type == "CROWD_SURGE":
        params["threshold"] = int(crowd_thr if crowd_thr is not None else 4)
        if crowd_thr is None:
            notes.append("No crowd count specified; defaulted threshold to 4 people.")
    elif rule_type == "ABANDONED_OBJECT":
        params["threshold_sec"] = float(max(1.0, duration_sec) if duration_sec is not None else 10.0)
    elif rule_type == "CONFRONTATION":
        params["window_sec"] = 3.5
        params["min_consecutive"] = 2

    cid = loc_res["camera_id"]
    zname = loc_res["zone_name"]
    short_hash = hashlib.sha1(clean.encode("utf-8")).hexdigest()[:4].upper()
    prefix = (rule_type or "UNSUPPORTED").split("_")[0][:4]
    cam_tag = re.sub(r"[^A-Z0-9]+", "", cid.upper())[:8] or "CAM"
    rule_id = f"NLP-{prefix}-{cam_tag}-{short_hash}"

    subj_label = ", ".join(target_classes) if target_classes else "unspecified"
    rule_name = f"{EVENT_HUMAN_LABELS.get(rule_type, 'Rule')}: {subj_label}"
    if zname:
        rule_name += f" @ {zname}"
    if rule_type == "SCHEDULE_ENTRY" and sched["schedule_label"]:
        rule_name += f" ({sched['schedule_label']})"

    # Construct StructuredProtectRule if rule_type is supported
    if rule_type in RULE_TYPE_HELP:
        spec = build_structured_rule(
            rule_id=rule_id,
            camera_id=cid,
            name=rule_name,
            rule_type=rule_type,
            priority=priority,
            is_enabled=1,
            parameters=params,
            source_mode="nlp",
            raw_instruction=clean,
            zone_name=zname,
            schedule_label=sched["schedule_label"],
            desired_action=desired_action,
            operator_approved=False,
        )
    else:
        spec = {
            "rule_id": rule_id,
            "camera_id": cid,
            "name": rule_name,
            "rule_type": rule_type,
            "parameters": params,
            "priority": priority,
            "is_enabled": 1,
            "source_mode": "nlp",
            "raw_instruction": clean,
            "zone_name": zname,
            "schedule_label": sched["schedule_label"],
            "desired_action": desired_action,
            "operator_approved": False,
            "approved_by": "",
            "approved_at": "",
        }

    spec["event_label"] = EVENT_HUMAN_LABELS.get(rule_type, "Unsupported / Unknown")
    spec["target_classes"] = list(target_classes)
    spec["dwell_sec"] = params.get("dwell_sec", params.get("threshold_sec", 0.0))
    spec["threshold"] = params.get("threshold")
    spec["start_hour"] = params.get("start_hour")
    spec["end_hour"] = params.get("end_hour")
    spec["direction_mode"] = params.get("direction") or params.get("direction_mode") or params.get("trigger_on") or ""
    spec["boundary_id"] = params.get("boundary_id", "")
    spec["missing_fields"] = list(dict.fromkeys(missing_fields))
    spec["ambiguities"] = list(dict.fromkeys(ambiguities))
    spec["unsupported_reasons"] = list(dict.fromkeys(unsupported_reasons))
    spec["validation_errors"] = list(dict.fromkeys(validation_errors))
    spec["invalid_zone"] = invalid_zone
    spec["notes"] = list(dict.fromkeys(notes))

    # Run unified engine validation so missing camera/params/invalid hours are also caught consistently
    val = validate_structured_rule(spec, cameras=cameras, rules=existing_rules)
    spec["validation_errors"] = list(dict.fromkeys(spec["validation_errors"] + val["errors"]))
    spec["missing_conditions"] = list(dict.fromkeys(spec["missing_fields"] + ([e for e in spec["validation_errors"] if "Missing" in e or "Referenced zone" in e])))
    spec["is_valid"] = bool(val["is_valid"]) and not spec["unsupported_reasons"] and not spec["ambiguities"] and not spec["missing_fields"] and not spec["invalid_zone"]
    if val["is_valid"]:
        spec["parameters"] = val["normalized_parameters"]

    return spec
