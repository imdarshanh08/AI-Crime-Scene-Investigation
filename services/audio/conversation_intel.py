"""Conversation intelligence over transcript segments: rule/lexicon findings with provenance (no model).

What it produces, all from fixed rules (patterns, cue words, word lists) applied to Whisper transcripts:
  - entities: person names mentioned after a cue ("Mr", "named", "talk to"), locations (place-name suffixes,
    cue word + capitalised word, a small gazetteer, generic place words), organisations (company suffixes),
    vehicles (makes, colour + vehicle type, registration-like codes), and the dates, times, phone numbers,
    money amounts and reference codes of ``transcript_mentions`` plus spoken time expressions;
  - topics: frequent words/phrases (``transcript_topics.frequent_terms``) and keyword categories;
  - important statements: segments ranked by cue phrases and entity density;
  - co-reference: a pronoun linked to the most recent mention of the matching kind within a few segments of
    the same recording (heuristic, often wrong);
  - repeated entities across the case's transcripts.

Every finding carries {source_id, observation_id, start, end, excerpt, method}. A "person name" is a word
that was heard, never an identification of anyone (D8); nothing here assesses truthfulness, intent or guilt.
Non-English segments are analysed on their English translation (machine output) and keep the original text.
"""
from __future__ import annotations

import hashlib
import re
from collections import defaultdict
from typing import Any, Dict, Iterable, List, Optional, Tuple

from services.audio import transcript_mentions as TM
from services.audio import transcript_topics as TT

VERSION = "aud-conv-rules-1"
LIMITATIONS = [
    "Rule- and word-list-based extraction, not a trained named-entity model: names, places and organisations are "
    "found only when they follow the listed cues or patterns; many are missed and some matches are wrong.",
    "A person name is a word heard in the recording; it does not identify anyone and says nothing about a person.",
    "Transcripts and translations are Whisper output and can be wrong; listen to the audio before relying on a finding.",
    "Statement ranking counts cue phrases and entities; it is not an assessment of truthfulness, intent or guilt.",
    "Co-reference links a pronoun to the most recent mention of the matching kind; it is a heuristic and often wrong.",
    "A mention repeated across recordings is a lead to listen to, not evidence that the recordings are connected.",
]

_CAP = r"[A-Z][a-z]+(?:[-'][A-Z]?[a-z]+)?"
_CAPW = r"(?:[A-Z][a-z]+|[A-Z]{2,4})"
_NAME = rf"{_CAP}(?:\s+{_CAP}){{0,2}}"
_TITLES = (r"Mr|Mrs|Ms|Miss|Dr|Mister|Officer|Inspector|Sergeant|Constable|Detective|Agent|Captain|Uncle|Aunty|"
           r"Auntie|Sri|Shri|Smt")
PERSON_TITLE = re.compile(rf"\b(?:{_TITLES})\.?\s+({_NAME})")
PERSON_VERB = re.compile(rf"\b(?i:my name is|name is|name's|named|called|this is|spoke to|speak to|talk to|talked to|"
                         rf"meet|met|ask|asked|tell|told|contact|call|with)\s+({_NAME})")
_PLACE_SUFFIX = (r"Street|St|Road|Rd|Avenue|Ave|Lane|Nagar|Market|Station|Airport|Mall|Park|Bridge|Highway|Circle|"
                 r"Layout|Colony|Square|Junction|Cross|Gate|Bazaar|Chowk|Temple|Church|Mosque|Hospital|College|School|"
                 r"Hotel|Stadium|Port|Terminal|Bus Stand|Bus Stop|Metro")
LOC_SUFFIX = re.compile(rf"\b((?:{_CAPW}\s+){{1,3}}(?:{_PLACE_SUFFIX}))\b")
LOC_CUE = re.compile(rf"\b(?i:at|in|near|from|to|behind|outside|inside|towards|toward|reach|reached|via|opposite)\s+"
                     rf"(?:(?i:the)\s+)?({_NAME})")
GAZETTEER = ["Bengaluru", "Bangalore", "Mumbai", "Delhi", "New Delhi", "Chennai", "Hyderabad", "Kolkata", "Pune",
             "Mysuru", "Mysore", "Mangaluru", "Mangalore", "Hubli", "Belagavi", "Goa", "Kochi", "Ahmedabad", "Jaipur",
             "Lucknow", "Surat", "Nagpur", "Indore", "Bhopal", "Patna", "Chandigarh", "Coimbatore", "Madurai",
             "Visakhapatnam", "Dubai", "London", "Singapore", "Colombo", "Kathmandu", "Dhaka", "Karnataka", "Kerala",
             "Tamil Nadu", "Maharashtra", "Andhra Pradesh", "Telangana", "Gujarat", "Rajasthan"]
GAZ_RE = re.compile(r"\b(" + "|".join(sorted((re.escape(g) for g in GAZETTEER), key=len, reverse=True)) + r")\b")
PLACE_WORDS = ["bus stand", "bus stop", "railway station", "train station", "metro station", "petrol pump",
               "gas station", "parking lot", "car park", "warehouse", "godown", "airport", "atm", "lodge", "toll gate",
               "flyover", "highway", "bakery", "factory", "hospital", "market", "mall", "bank", "hotel", "temple"]
PLACE_RE = re.compile(r"\b(" + "|".join(sorted((re.escape(w) for w in PLACE_WORDS), key=len, reverse=True)) + r")\b",
                      re.IGNORECASE)
_ORG_SUFFIX = (r"Ltd|Limited|Inc|Corp|Corporation|Company|Co|Bank|Group|Enterprises|Traders|Agency|Associates|"
               r"Industries|Pvt|LLP|Motors|Logistics|Transport|Travels|Solutions|Services|Finance|Jewellers|Electronics")
ORG_RE = re.compile(rf"\b((?:[A-Z][\w&'-]*\s+){{1,4}}(?:{_ORG_SUFFIX})\.?)(?!\w)")
MAKES = ["Toyota", "Honda", "Maruti", "Suzuki", "Hyundai", "Tata", "Mahindra", "Ford", "BMW", "Audi", "Mercedes",
         "Kia", "Nissan", "Renault", "Volkswagen", "Skoda", "Bajaj", "Hero", "TVS", "Royal Enfield", "Yamaha", "KTM",
         "Innova", "Swift", "Alto", "Activa", "Pulsar", "Scorpio", "Bolero", "Creta", "Splendor", "Ertiga", "Fortuner"]
MAKE_RE = re.compile(r"\b((?:" + "|".join(sorted(map(re.escape, MAKES), key=len, reverse=True))
                     + r")(?:\s+[A-Z][A-Za-z0-9]+)?)\b")
_COLOURS = "white|black|red|blue|silver|grey|gray|green|yellow|brown|orange|maroon|golden"
_VTYPES = ("car|van|truck|lorry|bike|scooter|motorcycle|motorbike|auto|rickshaw|autorickshaw|taxi|cab|jeep|suv|bus|"
           "tempo|pickup")
COLOUR_VEHICLE = re.compile(rf"\b((?:{_COLOURS})\s+(?:{_VTYPES}))\b", re.IGNORECASE)
PLATE_RE = re.compile(r"\b([A-Z]{2}[\s-]?\d{1,2}[\s-]?[A-Z]{0,3}[\s-]?\d{4})\b")
MOBILE_RE = re.compile(r"(?<![\d+])((?:\+91[\s-]?)?[6-9]\d{4}[\s-]?\d{5})(?!\d)")
NOT_NAMES = set("""
The A An I It This That There Then He She They We You Him Her Them Us Me My Your His Our Their Okay Ok Yes No Hello
Hi Please Sorry Thanks Thank God Today Tomorrow Tonight Yesterday Morning Evening Night Afternoon Sir Madam Everyone
Everybody Someone Somebody Nobody Anyone What Where When Why How Who Which And But Or So If Because Police Monday
Tuesday Wednesday Thursday Friday Saturday Sunday January February March April May June July August September
October November December English Hindi Kannada Tamil Telugu Malayalam Marathi Urdu Bengali Gujarati Punjabi Here
Now Just Well Oh Ah Um Uh Bro Boss Mom Dad Mother Father Brother Sister Friend Friends Home Office Work Time Money
Meet Come Go Call Tell Ask Take Bring Wait Let Get Near At In On From To Behind Outside Inside Towards Via Opposite
Reach Reached Is Was Did Do Can Will Should Must Also Only Even Still Yeah Listen Look See
""".split())

CUES: Dict[str, List[str]] = {
    "first-hand account": [r"\bi (?:saw|heard|was there|went|met|called|told|gave|took|noticed)\b",
                           r"\bwe (?:saw|heard|went|met)\b"],
    "reported speech": [r"\b(?:he|she|they) (?:said|told|says)\b", r"\btold (?:me|us|him|her)\b"],
    "arrangement": [r"\b(?:meet|meeting|bring|deliver|pick (?:it )?up|drop (?:it )?off|hand over|collect)\b",
                    r"\bcome to\b"],
    "money": [r"\b(?:pay|paid|payment|cash|money|rupees|lakhs?|transfer)\b"],
    "time reference": [TM.SPOKEN_TIME.pattern],
    "urgency or secrecy wording": [r"\b(?:don'?t tell|nobody (?:should|must) know|keep (?:it|this) quiet|delete|"
                                   r"hurry|quickly|urgent|right now)\b"],
    "denial wording": [r"\bi (?:didn'?t|did not|was not|wasn'?t|never)\b"],
}
_CUE_RES = {cat: [re.compile(p, re.IGNORECASE) for p in pats] for cat, pats in CUES.items()}
PRONOUNS = {"person": re.compile(r"\b(he|him|his|she|her)\b", re.IGNORECASE),
            "location": re.compile(r"\b(there)\b", re.IGNORECASE),
            "vehicle": re.compile(r"\b((?:the|that) (?:car|van|vehicle|bike|truck|scooter))\b", re.IGNORECASE)}
ENTITY_CLASS = {"person name (mentioned)": "person", "location": "location", "place word": "location",
                "organisation": "organisation", "vehicle": "vehicle", "registration-like code": "vehicle"}


def _fmt(sec: Optional[float]) -> str:
    if sec is None:
        return "--:--"
    return f"{int(sec // 60):02d}:{sec % 60:05.2f}"


def _float(v) -> Optional[float]:
    try:
        f = float(v)
        return None if f != f else f
    except (TypeError, ValueError):
        return None


_CHANNEL_PREFIX = re.compile(r"^\[Channel (\d+)\]")


def segments_from_observations(rows: Iterable[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Canonical transcript segments from Audio observation rows (database column names)."""
    out = []
    for r in rows:
        if str(r.get("Modality") or "Audio") != "Audio":
            continue
        start, end = _float(r.get("Timestamp (seconds)")), _float(r.get("Segment End (seconds)"))
        m = _CHANNEL_PREFIX.match(str(r.get("Observation") or ""))
        out.append({"source_id": str(r.get("Source ID") or ""), "recording": str(r.get("Camera ID") or r.get("Source") or ""),
                    "source_name": str(r.get("Source") or ""), "observation_id": str(r.get("Observation ID") or ""),
                    "start": start, "end": end if end is not None else start,
                    "timestamp": str(r.get("Timestamp") or f"{_fmt(start)} - {_fmt(end)}"),
                    "original": str(r.get("Original Transcript") or "").strip(),
                    "translation": str(r.get("English Translation") or "").strip(),
                    "language": str(r.get("Detected Language") or "").strip().lower(),
                    "channel": int(m.group(1)) if m else None, "speaker": r.get("speaker")})
    return sorted(out, key=lambda s: (s["source_id"], s["start"] if s["start"] is not None else 0.0,
                                      s["channel"] or 0))


def working_text(seg: Dict[str, Any]) -> Tuple[str, str]:
    """(text analysed, field name): the English translation for non-English speech when present, else the original."""
    lang, tr, orig = seg.get("language") or "", seg.get("translation") or "", seg.get("original") or ""
    if tr and lang not in ("en", "english") and tr != orig:
        return tr, "translation"
    return (orig, "original") if orig else (tr, "translation")


def _excerpt(text: str, a: int, b: int, pad: int = 50) -> str:
    lo, hi = max(0, a - pad), min(len(text), b + pad)
    return ("..." if lo else "") + text[lo:hi].strip() + ("..." if hi < len(text) else "")


def _finding(seg: Dict[str, Any], kind: str, value: str, method: str, text: str, field: str, a: int, b: int) -> Dict[str, Any]:
    fid = hashlib.sha1(f"{seg.get('observation_id')}|{kind}|{value.lower()}|{a}".encode("utf-8")).hexdigest()[:12]
    return {"finding_id": fid, "kind": kind, "value": value, "method": method,
            "source_id": seg.get("source_id"), "recording": seg.get("recording"),
            "observation_id": seg.get("observation_id"), "start": seg.get("start"), "end": seg.get("end"),
            "timestamp": seg.get("timestamp"), "excerpt": _excerpt(text, a, b), "text_field": field,
            "original_text": seg.get("original"), "speaker": seg.get("speaker"), "channel": seg.get("channel"),
            "_pos": a}


def _clean_name(raw: str) -> str:
    toks = raw.split()
    while toks and toks[-1] in NOT_NAMES:
        toks.pop()
    while toks and toks[0] in NOT_NAMES:
        toks.pop(0)
    return " ".join(toks)


def extract_entities(seg: Dict[str, Any], vocabulary: Iterable[str] = (),
                     known_names: Iterable[str] = ()) -> List[Dict[str, Any]]:
    """Rule-based entity findings for ONE segment (see module docstring for the rules).

    ``known_names``: person names found after a cue in other segments; matched here as whole words (case-sensitive).
    """
    text, field = working_text(seg)
    if not text:
        return []
    found: List[Dict[str, Any]] = []
    taken: List[Tuple[int, int]] = []
    seen = set()

    def add(kind, value, method, a, b, check_overlap=True):
        value = " ".join(value.split())
        if not value or (kind, value.lower()) in seen:
            return
        if check_overlap and any(a < y and x < b for x, y in taken):
            return
        seen.add((kind, value.lower()))
        taken.append((a, b))
        found.append(_finding(seg, kind, value, method, text, field, a, b))

    gaz = {m.group(1).lower() for m in GAZ_RE.finditer(text)}
    makes = {m.lower() for m in MAKES}
    for m in ORG_RE.finditer(text):
        name = _clean_name(m.group(1))
        if len(name.split()) >= 2:
            add("organisation", name, "capitalised words + company suffix", m.start(1), m.end(1))
    for m in LOC_SUFFIX.finditer(text):
        name = _clean_name(m.group(1))
        if len(name.split()) >= 2:
            add("location", name, "capitalised words + place-name suffix", m.start(1), m.end(1))
    for m in GAZ_RE.finditer(text):
        add("location", m.group(1), f"gazetteer-lite ({len(GAZETTEER)} place names)", m.start(1), m.end(1))
    for m in MAKE_RE.finditer(text):
        add("vehicle", m.group(1), "vehicle make/model word list", m.start(1), m.end(1))
    for m in COLOUR_VEHICLE.finditer(text):
        add("vehicle", m.group(1).lower(), "colour + vehicle type", m.start(1), m.end(1))
    for m in PLATE_RE.finditer(text):
        add("registration-like code", m.group(1), "registration-plate-like pattern (Indian format)", m.start(1), m.end(1))
    for m in MOBILE_RE.finditer(text):
        add("phone number", m.group(1), "10-digit mobile number pattern (Indian format)", m.start(1), m.end(1))
    for rx, method in ((PERSON_TITLE, "title cue + capitalised name"), (PERSON_VERB, "verb cue + capitalised name")):
        for m in rx.finditer(text):
            name = _clean_name(m.group(1))
            if not name or name.lower() in gaz or name.split()[0].lower() in makes:
                continue
            a = m.start(1) + m.group(1).find(name.split()[0])
            add("person name (mentioned)", name, method, a, a + len(name))
    for name in known_names:
        for m in re.finditer(r"(?<!\w)" + re.escape(name) + r"(?!\w)", text):
            add("person name (mentioned)", name, "name heard after a cue elsewhere in this case's transcripts",
                m.start(), m.end())
    for m in LOC_CUE.finditer(text):
        name = _clean_name(m.group(1))
        if not name or name.split()[0].lower() in makes:
            continue
        a = m.start(1) + m.group(1).find(name.split()[0])
        add("location", name, "cue word + capitalised word (weak)", a, a + len(name))
    for m in PLACE_RE.finditer(text):
        add("place word", m.group(1).lower(), "generic place word list", m.start(1), m.end(1))
    for t in TM.spoken_time_expressions(text):
        add("time expression (spoken)", t["value"], "spoken time pattern", t["start"], t["end"])
    # Dates, times, money, phone numbers, reference codes and vocabulary terms: transcript_mentions (same patterns as
    # Document Forensics). Searched in the analysed text and, when different, the original text.
    texts = [(text, field)] + ([(seg["original"], "original")] if field == "translation" and seg.get("original") else [])
    for t, f in texts:
        for row in TM.find_mentions([{"original": t, "observation_id": seg.get("observation_id"),
                                      "recording": seg.get("recording"), "timestamp": seg.get("timestamp")}], vocabulary):
            pos = t.lower().find(row["mention"].lower())
            pos = max(pos, 0)
            if (row["kind"], row["mention"].lower()) in seen:
                continue
            seen.add((row["kind"], row["mention"].lower()))
            method = ("investigator vocabulary term" if row["kind"] == "vocabulary term"
                      else "pattern (transcript_mentions / Document Forensics)")
            found.append(_finding(seg, row["kind"], row["mention"], method, t, f, pos, pos + len(row["mention"])))
    return sorted(found, key=lambda f: f["_pos"])


def score_statement(seg: Dict[str, Any], entities: List[Dict[str, Any]]) -> Dict[str, Any]:
    text, _ = working_text(seg)
    cues = []
    for cat, rxs in _CUE_RES.items():
        for rx in rxs:
            m = rx.search(text)
            if m:
                cues.append({"category": cat, "matched": m.group(0)})
                break
    kinds = sorted({e["kind"] for e in entities})
    score = len(cues) + 0.5 * len(entities)
    return {"score": round(score, 2), "cues": cues, "entity_kinds": kinds, "entities": len(entities)}


def resolve_coreferences(segments: List[Dict[str, Any]], entities_by_seg: Dict[str, List[Dict[str, Any]]],
                         window: int = 3) -> List[Dict[str, Any]]:
    """Pronoun -> most recent same-class mention within ``window`` earlier segments of the same recording."""
    out = []
    by_source: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    for s in segments:
        by_source[s["source_id"]].append(s)
    for sid, segs in by_source.items():
        for i, seg in enumerate(segs):
            text, field = working_text(seg)
            for cls, rx in PRONOUNS.items():
                m = rx.search(text)
                if not m:
                    continue
                antecedent, distance = None, None
                for d in range(0, window + 1):
                    if i - d < 0:
                        break
                    cands = [e for e in entities_by_seg.get(segs[i - d]["observation_id"], [])
                             if ENTITY_CLASS.get(e["kind"]) == cls and (d > 0 or e["_pos"] < m.start())]
                    if cands:
                        antecedent, distance = cands[-1], d
                        break
                if antecedent is None:
                    continue
                f = _finding(seg, "co-reference (heuristic)", f"{m.group(1)} -> {antecedent['value']}",
                             f"heuristic: pronoun linked to the most recent {cls} mention within {window} segment(s) "
                             "of this recording; may be wrong", text, field, m.start(), m.end())
                f.update(pronoun=m.group(1), resolved_to=antecedent["value"], antecedent_kind=antecedent["kind"],
                         antecedent_observation_id=antecedent["observation_id"], antecedent_start=antecedent["start"],
                         segments_back=distance)
                out.append(f)
    return out


def _norm(value: str) -> str:
    return re.sub(r"[\s-]+", " ", value.strip().lower())


def entity_index(entities: Iterable[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Distinct entities with every occurrence (recording, observation, time), most widespread first."""
    idx: Dict[Tuple[str, str], Dict[str, Any]] = {}
    for e in entities:
        key = (e["kind"], _norm(e["value"]))
        entry = idx.setdefault(key, {"kind": e["kind"], "value": e["value"], "recordings": set(), "sources": set(),
                                     "occurrences": []})
        entry["recordings"].add(str(e["recording"]))
        entry["sources"].add(str(e["source_id"]))
        entry["occurrences"].append({k: e[k] for k in ("source_id", "recording", "observation_id", "start", "end",
                                                       "timestamp", "excerpt", "method")})
    rows = [{**v, "recordings": sorted(v["recordings"]), "sources": sorted(v["sources"]), "count": len(v["occurrences"])}
            for v in idx.values()]
    return sorted(rows, key=lambda r: (-len(r["sources"]), -r["count"], r["kind"], r["value"].lower()))


def _public(f: Dict[str, Any]) -> Dict[str, Any]:
    return {k: v for k, v in f.items() if not k.startswith("_")}


def analyse_conversation(segments: List[Dict[str, Any]], vocabulary: Iterable[str] = (), coref_window: int = 3,
                         statement_threshold: float = 1.5, focus_source_id: Optional[str] = None) -> Dict[str, Any]:
    """All findings for ``segments`` (canonical format: see ``segments_from_observations``).

    ``focus_source_id``: statements, co-references and entities are reported for that recording only, while
    repeated entities are computed across every segment given (the case's transcripts).
    """
    vocabulary = list(vocabulary or [])
    entities_by_seg: Dict[str, List[Dict[str, Any]]] = {}
    all_entities: List[Dict[str, Any]] = []
    known = sorted({e["value"] for seg in segments for e in extract_entities(seg, vocabulary)
                    if e["kind"] == "person name (mentioned)"}, key=len, reverse=True)
    for seg in segments:
        ents = extract_entities(seg, vocabulary, known)
        entities_by_seg[seg["observation_id"]] = ents
        all_entities += ents
    focus = [s for s in segments if not focus_source_id or s["source_id"] == focus_source_id]
    statements = []
    for seg in focus:
        sc = score_statement(seg, entities_by_seg.get(seg["observation_id"], []))
        if sc["score"] >= statement_threshold:
            text, field = working_text(seg)
            f = _finding(seg, "statement", text, "rule-based ranking: cue phrases + 0.5 x entities", text, field, 0,
                         len(text))
            f.update(excerpt=text if len(text) <= 240 else text[:237] + "...", **sc)
            statements.append(f)
    statements.sort(key=lambda s: (-s["score"], s["start"] or 0))
    coref = resolve_coreferences(focus, entities_by_seg, window=coref_window)
    index = entity_index(all_entities)
    repeated = [r for r in index if len(r["sources"]) >= 2
                and (not focus_source_id or focus_source_id in r["sources"])]
    focus_entities = [e for e in all_entities if not focus_source_id or e["source_id"] == focus_source_id]
    topic_terms = TT.frequent_terms(focus)
    categories = TT.lexicon_topics(focus)
    leads = []
    for r in repeated:
        leads.append({"lead": f"{r['kind']} '{r['value']}' is heard in {len(r['sources'])} recordings of this case",
                      "basis": "repeated entity across recordings", "refs": r["occurrences"]})
    for e in focus_entities:
        if e["kind"] in ("phone number", "registration-like code", "reference code", "money amount"):
            leads.append({"lead": f"{e['kind']} '{e['value']}' heard at {e['timestamp']}", "basis": "pattern match",
                          "refs": [{k: e[k] for k in ("source_id", "observation_id", "start", "end", "excerpt")}]})
    for s in statements[:5]:
        leads.append({"lead": f"statement at {s['timestamp']} matched {', '.join(c['category'] for c in s['cues']) or 'entities'}",
                      "basis": "statement ranking", "refs": [{k: s[k] for k in ("source_id", "observation_id", "start",
                                                                                "end", "excerpt")}]})
    return {"version": VERSION, "segments_analysed": len(focus), "case_segments": len(segments),
            "entities": [_public(e) for e in focus_entities],
            "entity_index": [r for r in index if not focus_source_id or focus_source_id in r["sources"]],
            "repeated_entities": repeated, "statements": [_public(s) for s in statements],
            "coreferences": [_public(c) for c in coref], "topics": {"frequent_terms": topic_terms,
                                                                   "categories": categories},
            "leads": leads, "notes": {"topics": TT.NOTE, "categories": TT.LEXICON_NOTE, "mentions": TM.LIMITATION},
            "limitations": LIMITATIONS}
