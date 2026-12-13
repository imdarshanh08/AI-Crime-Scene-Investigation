"""Natural-Language & Voice-Transcript Narrative Parser for Hybrid 3D Reconstruction.

Extracts, per clause:
- the clause SUBJECT (who acts): a person, the victim, another person, or a vehicle;
- a movement action (enters, approaches, picks_up, drops, runs, exits, stops, turns, walks);
- interactions between people (hit, strike, attack, punch, push, argue, shoot, stab, grab,
  threaten, kick, slap, beat) with an actor and a target;
- locations, target objects and approximate timestamps;
- what could not be interpreted (ambiguities), negated mentions, outdoor locations and
  vehicle mentions.

Interpretation rules (R3D semantic fix, 2026-12-05):
* words are matched whole (tokenised), so "carried" is not "car" and "woman" is not "man";
* a negated mention ("no car", "did not hit") creates nothing;
* a vehicle becomes an actor only when it is the grammatical subject of a vehicle-motion or
  impact verb ("the car sped away", "a van hit him"). A vehicle used as instrument or place
  ("came home by car", "left in a car parked outside") is a vehicle_mention: listed, never
  placed or animated;
* a pronoun subject (he / she / they) refers to the last person, never to a vehicle;
* each entity keeps its own previous position;
* interactions are HYPOTHETICAL records {actor, target, verb, animated: False}. They are
  written as stationary events (no movement is created from them) and are never animated;
  convergence of two paths is never presented as a collision;
* a clause whose verb is not recognised gets action "unspecified" (no movement) and an
  ambiguity entry; a movement without a stated destination is not drawn as a movement.

Every narrative-extracted event is HYPOTHETICAL (investigator-provided narrative, not
independently verified fact) and carries explicit uncertainty notes. The return value keeps
the original keys ("events", "ambiguities") so existing callers keep working.
"""

from __future__ import annotations

import re
import uuid
from typing import Any, Dict, List, Optional, Tuple

from services.reconstruction.event_schema import (
    EPISTEMIC_HYPOTHETICAL,
    Event3D,
    SOURCE_TEXT,
    SOURCE_VOICE,
)
from services.reconstruction.scene_builder import (
    OUTDOOR_LOCATION_WORDS,
    SETTING_INDOOR,
    preset_setting,
    resolve_location_coords,
)

PARSER_VERSION = "2.0-semantic"

_TIME_RE = re.compile(
    r"\b(?:at|around|approximately|approx\.?|near|about)?\s*"
    r"(\d{1,2}:\d{2}(?::\d{2})?(?:\s*[ap]\.?m\.?)?|"
    r"(?:ten|eleven|twelve|one|two|three|four|five|six|seven|eight|nine)\s+(?:thirty|fifteen|forty[- ]five|o'?clock))\b",
    re.IGNORECASE,
)

# Movement actions, in priority order (the first pattern that matches names the clause's movement).
_ACTION_PATTERNS: List[Tuple[str, str]] = [
    (r"\b(enter(?:ed|s|ing)?|came\s+in(?:to)?|came\s+home|walked\s+into|stepped\s+into|arrived|arrives|broke\s+in(?:to)?)\b", "enters"),
    (r"\b(approach(?:ed|es|ing)?|walk(?:ed|s|ing)?\s+(?:towards|toward|to|up\s+to)|went\s+to|moved\s+to)\b", "approaches"),
    (r"\b(pick(?:ed|s|ing)?\s+up|took|grab(?:bed|s|bing)?|seized|lifted)\b", "picks_up"),
    (r"\b(drop(?:ped|s|ping)?|left\s+behind|placed|put\s+down|set\s+down)\b", "drops"),
    (r"\b(ran\s+out|ran\s+away|sprinted|fled|flees|ran)\b", "runs"),
    (r"\b(exit(?:ed|s|ing)?|left(?!\s+behind)|leaves|depart(?:ed|s)?|went\s+out(?:side)?|walked\s+out)\b", "exits"),
    (r"\b(stop(?:ped|s|ping)?|wait(?:ed|s|ing)?|paused|stood|standing|sat|remained|stayed)\b", "stops"),
    (r"\b(turn(?:ed|s|ing)?)\b", "turns"),
    (r"\b(walk(?:ed|s|ing)?|mov(?:ed|es|ing)|headed|carri(?:ed|es)|carry(?:ing)?|went)\b", "walks"),
]
_MOVEMENT_RE = [(re.compile(p, re.IGNORECASE), a) for p, a in _ACTION_PATTERNS]

# Interactions (person -> person, or vehicle -> person when the vehicle is the subject).
_INTERACTION_PATTERNS: List[Tuple[str, str]] = [
    (r"\b(hit|hits|hitting)\b", "hits"),
    (r"\b(strike|strikes|striking|struck)\b", "strikes"),
    (r"\b(attack(?:s|ed|ing)?|assault(?:s|ed|ing)?)\b", "attacks"),
    (r"\b(punch(?:es|ed|ing)?)\b", "punches"),
    (r"\b(push(?:es|ed|ing)?|shov(?:e|es|ed|ing))\b", "pushes"),
    (r"\b(argu(?:e|es|ed|ing)|quarrel(?:s|ed|led|ing|ling)?|fought|fight(?:s|ing)?)\b", "argues_with"),
    (r"\b(shoot(?:s|ing)?|shot)\b", "shoots"),
    (r"\b(stab(?:s|bed|bing)?)\b", "stabs"),
    (r"\b(grab(?:s|bed|bing)?)\b", "grabs"),
    (r"\b(threaten(?:s|ed|ing)?)\b", "threatens"),
    (r"\b(kick(?:s|ed|ing)?)\b", "kicks"),
    (r"\b(slap(?:s|ped|ping)?)\b", "slaps"),
    (r"\b(beat|beats|beating|beaten)\b", "beats"),
    (r"\b(ran\s+over|run\s+over|runs\s+over|rammed|knocked\s+down)\b", "strikes"),
]
_INTERACTION_RE = [(re.compile(p, re.IGNORECASE), a) for p, a in _INTERACTION_PATTERNS]
INTERACTION_ACTIONS = frozenset(a for _, a in _INTERACTION_PATTERNS)

_VEHICLE_MOTION_RE = re.compile(
    r"\b(drove|drive[sn]?|driving|sped|speed(?:s|ing)?|revers(?:e|ed|es|ing)|raced|races|racing|swerved|"
    r"crashed|crashes|accelerated|pulled\s+(?:up|away|out|in|off)|arrived|arrives|left|leaves|departed|"
    r"came|comes|entered|enters|stopped|stops|moved|moves|reversed)\b", re.IGNORECASE)

PERSON_ALIASES = {"person", "suspect", "individual", "intruder", "thief", "attacker", "assailant", "offender",
                  "perpetrator", "burglar", "robber", "someone", "stranger", "accused", "culprit"}
PERSON_NOUNS = PERSON_ALIASES | {"man", "woman", "boy", "girl", "guy", "lady", "gentleman", "youth"}
VICTIM_NOUNS = {"victim"}
OTHER_PERSON_NOUNS = {"owner", "resident", "homeowner", "shopkeeper", "guard", "cashier", "friend", "wife",
                      "husband", "neighbour", "neighbor", "customer", "child", "boyfriend", "girlfriend"}
VEHICLE_NOUNS = {"car", "cars", "vehicle", "vehicles", "sedan", "van", "truck", "lorry", "bike", "motorbike",
                 "motorcycle", "scooter", "suv", "taxi", "cab", "jeep", "bus", "autorickshaw", "rickshaw"}
SUBJECT_PRONOUNS = {"he", "she", "they"}
OBJECT_PRONOUNS = {"him", "her", "them"}
NEGATORS = {"no", "not", "never", "without", "nobody", "none", "neither", "nor", "cannot"}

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
    r"wallet|keys|bike\s+keys|package|box|weapon|knife|bottle|gun|pistol|rod|stick|bat))\b",
    re.IGNORECASE,
)
_WEAPON_WORDS = {"knife", "gun", "pistol", "rod", "stick", "bat", "bottle", "weapon"}
_TOKEN_RE = re.compile(r"[a-z]+(?:'[a-z]+)?")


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


_SPLIT_VERBS = ("picked|took|grabbed|left|exited|walked|approached|stopped|dropped|ran|fled|went|drove|sped|"
                "hit|struck|attacked|punched|pushed|stabbed|shot|kicked|slapped|threatened|argued")


def _split_clauses(text: str) -> List[str]:
    """Split narrative paragraph into chronological action clauses."""
    raw_sentences = re.split(r"(?<=[.!?])\s+|\s*;\s*", text.strip())
    clauses: List[str] = []
    for sent in raw_sentences:
        if not sent.strip():
            continue
        sub = re.split(
            r"\s*,?\s+\band\s+(?=(?:then\s+)?(?:picked|took|grabbed|left|exited|walked|approached|stopped|dropped|ran|fled|drove|sped)\b)"
            r"|\s*,\s*(?=(?:then\s+)?(?:approached|picked|took|grabbed|left|exited|walked|dropped|ran|fled)\b)",
            sent, flags=re.IGNORECASE)
        for c in sub:
            cleaned = c.strip(" .,\n\t")
            if len(cleaned) >= 4:
                clauses.append(cleaned)
    return clauses


# ---------------------------------------------------------------------------
# token-level analysis

def _tokens(low: str) -> List[Tuple[str, int, int]]:
    return [(m.group(0), m.start(), m.end()) for m in _TOKEN_RE.finditer(low)]


_ARTICLES = {"a", "an", "the", "any", "his", "her", "their"}
_CLAUSE_BREAKS = {"and", "but", "then", "or", "so", "while", "when"}


def _negated(tokens: List[Tuple[str, int, int]], idx: int, low: str = "", window: int = 3) -> bool:
    """True when a negator governs token idx (scoped: no punctuation or conjunction in between).

    'without' and 'no' govern only the word right after them (an article or one modifier may sit
    between), so 'without hesitation, hit' does not negate 'hit'.
    """
    for j in range(idx - 1, max(-1, idx - window - 1), -1):
        gap = low[tokens[j][2]:tokens[j + 1][1]] if low else " "
        if any(ch in gap for ch in ",;:.!?"):
            return False
        w = tokens[j][0]
        if w in _CLAUSE_BREAKS:
            return False
        if w in ("without", "no", "none", "neither", "nor"):
            between = [t[0] for t in tokens[j + 1:idx]]
            return len(between) == 0 or (len(between) == 1 and (between[0] in _ARTICLES or w == "no"))
        if w in NEGATORS or w.endswith("n't"):
            return True
    return False


def _mentions(low: str) -> List[Dict[str, Any]]:
    """Entity mentions with their token index, character span and negation."""
    toks = _tokens(low)
    out = []
    for i, (w, s, e) in enumerate(toks):
        kind = None
        if w in VICTIM_NOUNS:
            kind = "victim"
        elif w in PERSON_NOUNS:
            kind = "person"
        elif w in OTHER_PERSON_NOUNS:
            kind = "other_person"
        elif w in VEHICLE_NOUNS:
            kind = "vehicle"
        elif w in SUBJECT_PRONOUNS:
            kind = "pronoun_subj"
        elif w in OBJECT_PRONOUNS:
            # "her bag" is a possessive, not a person
            kind = None if (w == "her" and _OBJECT_RE.match(low, e + 1)) else "pronoun_obj"
        if kind:
            prev = [t[0] for t in toks[max(0, i - 3):i]]
            nxt = [t[0] for t in toks[i + 1:i + 3]]
            out.append({"kind": kind, "word": w, "tok": i, "start": s, "end": e,
                        "negated": _negated(toks, i, low), "prev": prev, "next": nxt})
    return out


def _verb_spans(low: str) -> List[Dict[str, Any]]:
    toks = _tokens(low)
    starts = {s: i for i, (_, s, _) in enumerate(toks)}

    def tok_of(pos: int) -> int:
        return starts.get(pos, max([i for i, (_, s, _) in enumerate(toks) if s <= pos] or [0]))

    spans = []
    for rx, act in _MOVEMENT_RE:
        for m in rx.finditer(low):
            spans.append({"type": "move", "action": act, "start": m.start(), "end": m.end(), "text": m.group(0),
                          "negated": _negated(toks, tok_of(m.start()), low)})
    for rx, act in _INTERACTION_RE:
        for m in rx.finditer(low):
            spans.append({"type": "interact", "action": act, "start": m.start(), "end": m.end(), "text": m.group(0),
                          "negated": _negated(toks, tok_of(m.start()), low)})
    for m in _VEHICLE_MOTION_RE.finditer(low):
        spans.append({"type": "vmotion", "action": "", "start": m.start(), "end": m.end(), "text": m.group(0),
                      "negated": _negated(toks, tok_of(m.start()), low)})
    spans.sort(key=lambda v: v["start"])
    return spans


def _location_of(low: str) -> str:
    for loc in _LOCATION_KEYWORDS:
        if re.search(rf"\b{re.escape(loc)}\b", low):
            return loc.title()
    return "Unspecified area"


def _outdoor_words(low: str) -> List[str]:
    return [w for w in OUTDOOR_LOCATION_WORDS if re.search(rf"\b{re.escape(w)}\b", low)]


class _Registry:
    """Entities named in the narrative, with stable IDs and each entity's own last position."""

    def __init__(self) -> None:
        self.ents: Dict[str, Dict[str, Any]] = {}
        self.order: List[str] = []
        self.primary: Optional[str] = None
        self.primary_noun: Optional[str] = None
        self.last_person: Optional[str] = None
        self.last_subject: Optional[str] = None
        self.n_person = 0
        self.n_vehicle = 0

    def _new(self, eid: str, label: str, etype: str, role: str, noun: str) -> str:
        self.ents[eid] = {"entity_id": eid, "label": label, "entity_type": etype, "role": role, "noun": noun,
                          "pos": None, "epistemic": EPISTEMIC_HYPOTHETICAL}
        self.order.append(eid)
        return eid

    def person(self, noun: str) -> str:
        """Resolve a person noun to an entity (aliases and the first-named noun are the primary actor)."""
        if noun in VICTIM_NOUNS:
            if "ENT-NAR-V1" not in self.ents:
                self._new("ENT-NAR-V1", "Victim", "person", "victim", noun)
            return "ENT-NAR-V1"
        if self.primary and (noun in PERSON_ALIASES or noun == self.primary_noun):
            return self.primary
        for eid, e in self.ents.items():
            if e["noun"] == noun and e["entity_type"] == "person":
                return eid
        self.n_person += 1
        n = self.n_person
        if self.primary is None and noun not in OTHER_PERSON_NOUNS:
            self.primary_noun = noun
            self.primary = self._new(f"ENT-NAR-{n:02d}", f"Person {n}", "person", "actor", noun)
            return self.primary
        return self._new(f"ENT-NAR-{n:02d}", f"Person {n} ({noun})", "person", "other", noun)

    def pronoun_person(self) -> str:
        if self.last_person:
            return self.last_person
        return self.person("person")

    def vehicle(self, noun: str) -> str:
        for eid, e in self.ents.items():
            if e["entity_type"] == "vehicle" and e["noun"] == noun:
                return eid
        self.n_vehicle += 1
        return self._new(f"ENT-VEH-{self.n_vehicle:02d}", f"Vehicle {self.n_vehicle}", "vehicle", "actor", noun)


def _vehicle_role(m: Dict[str, Any], low: str) -> str:
    prev = m["prev"]
    if prev and prev[-1] in ("by",) or "by" in prev[-2:]:
        return "instrument"
    if any(w in ("in", "into", "inside", "from", "on", "onto") for w in prev[-2:]):
        return "location"
    nxt = [w for w in m["next"][:2] if w not in ("was", "is", "were", "sat", "stood", "remained")]
    if nxt and nxt[0] in ("parked", "standing", "waiting", "stationary"):
        return "parked"
    if any(w in ("near", "beside", "behind", "outside", "next") for w in prev):
        return "location"
    return "mention"


def parse_narrative_to_events(
    text: str,
    scene_config: Dict[str, Any],
    source_type: str = SOURCE_TEXT,
) -> Dict[str, Any]:
    """Convert natural-language text or voice transcript into structured Event3D dictionaries.

    Returns {"events", "ambiguities"} (unchanged keys) plus "interactions", "vehicle_mentions",
    "negated_mentions", "outdoor_locations", "entities" and "parser_version".
    """
    empty = {"events": [], "ambiguities": [], "interactions": [], "vehicle_mentions": [], "negated_mentions": [],
             "outdoor_locations": [], "entities": [], "parser_version": PARSER_VERSION}
    if not text or not text.strip():
        empty["ambiguities"] = ["No narrative text provided."]
        return empty

    scene_config = scene_config or {}
    setting = scene_config.get("setting") or preset_setting(str(scene_config.get("scene_type") or "Room"))["setting"]
    preset_name = scene_config.get("scene_type") or "selected preset"
    clauses = _split_clauses(text)
    reg = _Registry()
    events: List[Event3D] = []
    interactions: List[Dict[str, Any]] = []
    vehicle_mentions: List[Dict[str, Any]] = []
    negated: List[Dict[str, Any]] = []
    outdoor: List[Dict[str, Any]] = []
    ambiguities: List[str] = []

    base_minutes: float | None = None
    running_sec = 0.0
    last_end = 0.0
    last_location: Dict[str, str] = {}

    for idx, clause in enumerate(clauses):
        low = clause.lower()
        tag = f"Clause {idx + 1} ('{clause[:45]}...')"

        # 1. time
        time_match = _TIME_RE.search(clause)
        if time_match:
            time_label = time_match.group(1).strip()
            rel_sec, base_minutes = _parse_time_to_seconds(time_label, base_minutes)
            running_sec = rel_sec if rel_sec >= 0.0 else max(idx * 4.0, last_end + 0.5)
        else:
            if idx > 0:
                running_sec = max(running_sec + 4.0, last_end + 0.5)
            time_label = f"~+{int(running_sec)}s (Approx)"

        mentions = _mentions(low)
        verbs = _verb_spans(low)
        for m in mentions:
            if m["negated"] and m["kind"] in ("vehicle", "person", "victim", "other_person"):
                negated.append({"clause": clause, "word": m["word"], "kind": m["kind"]})
                ambiguities.append(f"{tag}: negated mention '{m['word']}' ignored (nothing created).")
        live = [m for m in mentions if not m["negated"]]
        live_verbs = [v for v in verbs if not v["negated"]]
        for v in verbs:
            if v["negated"] and v["type"] in ("move", "interact"):
                ambiguities.append(f"{tag}: negated action '{v['text']}' ignored.")
        first_verb = live_verbs[0] if live_verbs else None
        vpos = first_verb["start"] if first_verb else len(low)

        # 2. subject
        # A person or subject pronoun before the verb is the subject. A vehicle before the verb is the
        # subject only when no person is named there and it is not an instrument / place / parked
        # mention ("In the car, he hit her", "The car was parked outside and the man entered").
        pre = [m for m in live if m["start"] < vpos and m["kind"] in ("person", "victim", "other_person", "vehicle", "pronoun_subj")]
        pre_people = [m for m in pre if m["kind"] != "vehicle"]
        pre_vehicles = [m for m in pre if m["kind"] == "vehicle" and _vehicle_role(m, low) == "mention"]
        subj_m = pre_people[0] if pre_people else (pre_vehicles[0] if pre_vehicles else None)
        subject: Optional[str] = None
        subject_is_vehicle = False
        if subj_m is not None:
            if subj_m["kind"] == "vehicle":
                after = [v for v in live_verbs if v["start"] >= subj_m["end"]]
                verb_after = after[0] if after else None
                if verb_after is not None and verb_after["type"] in ("vmotion", "interact") and not (
                        verb_after["type"] == "vmotion" and re.match(r"parked", verb_after["text"])):
                    subject, subject_is_vehicle = reg.vehicle(subj_m["word"]), True
                elif verb_after is not None and verb_after["type"] == "move" and verb_after["action"] in ("exits", "enters", "stops", "runs"):
                    subject, subject_is_vehicle = reg.vehicle(subj_m["word"]), True
            elif subj_m["kind"] == "pronoun_subj":
                subject = reg.pronoun_person()
            else:
                subject = reg.person(subj_m["word"])
        if subject is None and live_verbs:
            # implicit subject ("... and hit him", "walked to the table"): the last subject, but a
            # person verb never falls back onto a vehicle
            if reg.last_subject and (reg.ents[reg.last_subject]["entity_type"] == "person" or
                                     (first_verb and first_verb["type"] == "vmotion")):
                subject = reg.last_subject
            elif reg.last_person:
                subject = reg.last_person
            elif live_verbs:
                subject = reg.person("person")
                ambiguities.append(f"{tag}: no subject named; attributed to an unidentified person (Person 1).")

        # 3. vehicle mentions that are not the subject: never placed or animated
        for m in live:
            if m["kind"] != "vehicle":
                continue
            if subject_is_vehicle and m is subj_m:
                continue
            role = _vehicle_role(m, low)
            vehicle_mentions.append({"clause_index": idx + 1, "clause": clause, "word": m["word"], "role": role,
                                     "epistemic": EPISTEMIC_HYPOTHETICAL, "animated": False, "placed": False,
                                     "note": "Vehicle mentioned in the narrative as " + role +
                                             "; it is not an actor in this clause, so it is not placed or animated."})
            ambiguities.append(f"{tag}: vehicle '{m['word']}' mentioned as {role}; listed only (not placed, not animated).")

        # 4. outdoor locations against an indoor preset
        ow = _outdoor_words(low)
        if ow:
            outdoor.append({"clause_index": idx + 1, "clause": clause, "words": ow, "setting": setting})
            if setting == SETTING_INDOOR:
                ambiguities.append(f"{tag}: outdoor location {ow} mentioned but the selected preset '{preset_name}' "
                                   "is indoor; nothing is placed outside the layout.")

        if subject is None:
            ambiguities.append(f"{tag}: no actor or action recognised; no event created.")
            continue
        ent = reg.ents[subject]
        if ent["entity_type"] == "person":
            reg.last_person = subject
        reg.last_subject = subject

        # 5. movement action (priority order) and location
        # "grabbed a bag" is a pick-up; "grabbed her" is an interaction (decided by what follows the verb)
        def _grab_targets_person(v: Dict[str, Any]) -> bool:
            nxt_m = [m for m in live if m["start"] >= v["end"] and m["kind"] != "pronoun_subj"][:1]
            o = _OBJECT_RE.search(low, v["end"])
            return bool(nxt_m) and nxt_m[0]["kind"] != "vehicle" and not (o and o.start() < nxt_m[0]["start"])

        clause_interactions = [v for v in live_verbs if v["type"] == "interact"
                               and (v["action"] != "grabs" or _grab_targets_person(v))]
        person_grabs = {v["start"] for v in clause_interactions if v["action"] == "grabs"}
        move_action = None
        for rx, act in _MOVEMENT_RE:
            mm = next((m_ for m_ in rx.finditer(low) if m_.start() not in person_grabs), None)
            if mm and not any(v["negated"] and v["start"] == mm.start() for v in verbs):
                move_action = act
                break
        if move_action is None and not clause_interactions and subject_is_vehicle:
            move_action = "moves"
        if move_action is None and not clause_interactions:
            move_action = "unspecified"
            ambiguities.append(f"{tag}: action not recognised; recorded as 'unspecified' (no movement drawn).")

        location = _location_of(low)
        if subject_is_vehicle and location == "Vehicle":
            location = "Unspecified area"
        obj_match = _OBJECT_RE.search(clause)
        target_object = obj_match.group(1).strip().lower() if obj_match else ""

        uncertainty = ["Investigator-provided narrative (not independently verified)"]
        if not time_match:
            uncertainty.append("No explicit timestamp in clause; timing estimated sequentially")

        prev_pos = ent["pos"]
        t0 = round(running_sec, 2)
        last_end = max(last_end, t0)
        if move_action is not None:
            if location != "Unspecified area":
                dest = resolve_location_coords(location, scene_config, fallback_idx=idx)
                last_location[subject] = location
            elif prev_pos is not None:
                dest = prev_pos
                if move_action in ("picks_up", "drops", "stops", "turns") and subject in last_location:
                    location = last_location[subject]
                    uncertainty.append(f"No explicit location in clause; kept at prior location ({location})")
                elif move_action not in ("unspecified",):
                    uncertainty.append("Movement stated without a destination; not drawn as a movement")
                    ambiguities.append(f"{tag}: movement '{move_action}' has no stated destination; entity kept "
                                       "where it was (no path invented).")
            else:
                dest = resolve_location_coords("", scene_config, fallback_idx=idx)
                uncertainty.append("No exact scene location stated; first appearance placed on an approximate, "
                                   "illustrative point")
                ambiguities.append(f"{tag}: missing exact location.")
            pos = prev_pos if prev_pos is not None else dest
            ent["pos"] = dest
            if subject_is_vehicle:
                uncertainty.append("Vehicle movement narrated with the vehicle as subject")
                if setting == SETTING_INDOOR:
                    ambiguities.append(f"{tag}: a vehicle is narrated as moving but the preset '{preset_name}' is "
                                       "indoor; compilation will be refused unless an investigator override is recorded.")
            ev = Event3D(
                event_id=f"EV-NAR-{uuid.uuid4().hex[:8].upper()}",
                timestamp_sec=t0, end_sec=round(t0 + 3.5, 2), time_label=time_label,
                entity_id=subject, entity_label=ent["label"], entity_type=ent["entity_type"],
                action=move_action, location=location,
                target_object=target_object if target_object and not clause_interactions else (
                    target_object if move_action in ("picks_up", "drops") else ""),
                pos_x=pos[0], pos_y=0.0, pos_z=pos[1], dest_x=dest[0], dest_y=0.0, dest_z=dest[1],
                source_type=source_type, source_ref=clause, evidence_id="", camera_id="", confidence=0.45,
                epistemic_status=EPISTEMIC_HYPOTHETICAL, uncertainty_reason="; ".join(uncertainty),
                review_status="Pending",
            )
            events.append(ev)
            last_end = max(last_end, ev.end_sec)

        # 6. interactions: stationary, HYPOTHETICAL, never animated
        k = 0
        for v in clause_interactions:
            after = [m for m in live if m["start"] >= v["end"] and m["kind"] != "pronoun_subj"][:1]
            target_id, target_label = "", ""
            obj_after = _OBJECT_RE.search(low, v["end"])
            if after:
                tm = after[0]
                if tm["kind"] in ("person", "victim", "other_person"):
                    target_id = reg.person(tm["word"])
                elif tm["kind"] == "pronoun_obj":
                    others = [e for e in reversed(reg.order) if e != subject and reg.ents[e]["entity_type"] == "person"]
                    target_id = others[0] if others else ""
                elif tm["kind"] == "vehicle":
                    target_label = f"vehicle ({tm['word']}, mention only)"
                if target_id:
                    target_label = reg.ents[target_id]["label"]
            if not target_label:
                target_label = "unidentified"
                ambiguities.append(f"{tag}: target of '{v['text']}' not identified.")
            instrument = ""
            if obj_after and obj_after.group(1).strip().split()[-1] in _WEAPON_WORDS:
                instrument = obj_after.group(1).strip().lower()
            pos = ent["pos"] if ent["pos"] is not None else resolve_location_coords("", scene_config, fallback_idx=idx)
            ent["pos"] = pos
            t_i = round(max(last_end, t0) + 0.25 + 0.5 * k, 2)
            k += 1
            note = (f"Interaction stated in narrative (HYPOTHETICAL): {ent['label']} {v['action']} {target_label}"
                    + (f" with {instrument}" if instrument else "") +
                    ". Not animated; no contact or collision is depicted.")
            ev = Event3D(
                event_id=f"EV-NAR-{uuid.uuid4().hex[:8].upper()}",
                timestamp_sec=t_i, end_sec=round(t_i + 0.5, 2), time_label=time_label,
                entity_id=subject, entity_label=ent["label"], entity_type=ent["entity_type"],
                action=v["action"], location=last_location.get(subject, "Unspecified area"),
                target_object=target_label,
                pos_x=pos[0], pos_y=0.0, pos_z=pos[1], dest_x=pos[0], dest_y=0.0, dest_z=pos[1],
                source_type=source_type, source_ref=clause, evidence_id="", camera_id="", confidence=0.45,
                epistemic_status=EPISTEMIC_HYPOTHETICAL, uncertainty_reason=note, review_status="Pending",
            )
            events.append(ev)
            last_end = max(last_end, ev.end_sec)
            interactions.append({
                "interaction_id": f"INT-{ev.event_id[7:]}", "event_id": ev.event_id, "verb": v["action"],
                "verb_text": v["text"], "actor_id": subject, "actor": ent["label"], "actor_type": ent["entity_type"],
                "target_id": target_id, "target": target_label, "instrument": instrument, "clause": clause,
                "timestamp_sec": t_i, "epistemic": EPISTEMIC_HYPOTHETICAL, "animated": False,
            })

    if not any(_TIME_RE.search(c) for c in clauses):
        ambiguities.append("No absolute timestamps detected in narrative; relative progression (+4s/step) applied.")

    return {
        "events": [e.to_dict() for e in events],
        "ambiguities": ambiguities,
        "interactions": interactions,
        "vehicle_mentions": vehicle_mentions,
        "negated_mentions": negated,
        "outdoor_locations": outdoor,
        "entities": [{k: v for k, v in reg.ents[e].items() if k != "pos"} for e in reg.order],
        "parser_version": PARSER_VERSION,
    }


def reresolve_edited_events(rows: List[Dict[str, Any]], scene_config: Dict[str, Any]) -> List[Dict[str, Any]]:
    """Re-resolve positions after an investigator edits extracted events.

    Each entity keeps its own previous position; interactions and 'unspecified' rows stay where
    the entity is (no movement); entity_type is taken from the edited row so a mis-typed entity
    can be corrected (for example a 'vehicle' that is really a person).
    """
    prev: Dict[str, Tuple[float, float]] = {}
    out = []
    used = {str(r.get("entity_id") or "") for r in rows}
    retyped: Dict[Tuple[str, str], str] = {}

    def _fresh(prefix: str) -> str:
        n = 1
        while f"{prefix}{n:02d}" in used:
            n += 1
        used.add(f"{prefix}{n:02d}")
        return f"{prefix}{n:02d}"

    for idx, base in enumerate(rows):
        base = dict(base)
        etype = str(base.get("entity_type") or "person").lower()
        if etype not in ("person", "vehicle", "object"):
            etype = "person"
        base["entity_type"] = etype
        eid = str(base.get("entity_id") or "")
        # A re-typed entity gets a NEW, unused id (shared by all its rows), never another entity's id,
        # so correcting a class can never merge two tracks.
        wrong_prefix = (etype == "vehicle" and eid and not eid.startswith("ENT-VEH")) or (
            etype != "vehicle" and eid.startswith("ENT-VEH"))
        if wrong_prefix:
            key = (eid, etype)
            if key not in retyped:
                retyped[key] = _fresh("ENT-VEH-" if etype == "vehicle" else "ENT-NAR-")
            eid = retyped[key]
        base["entity_id"] = eid or _fresh("ENT-VEH-" if etype == "vehicle" else "ENT-NAR-")
        action = str(base.get("action") or "unspecified")
        loc = str(base.get("location") or "Unspecified area")
        p = prev.get(base["entity_id"])
        if action in INTERACTION_ACTIONS or action == "unspecified" or loc == "Unspecified area":
            d = p if p is not None else resolve_location_coords(loc, scene_config, fallback_idx=idx)
        else:
            d = resolve_location_coords(loc, scene_config, fallback_idx=idx)
        s = p if p is not None else d
        base["pos_x"], base["pos_z"] = s
        base["dest_x"], base["dest_z"] = d
        prev[base["entity_id"]] = d
        out.append(base)
    return out
