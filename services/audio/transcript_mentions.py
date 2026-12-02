"""Transcript search and rule-based mentions for one investigation's transcripts.

This is NOT named-entity recognition. No language model for people, places or organisations is
installed (spaCy and transformers are absent), so nothing here recognises a name it was not given.
What it does:
  - search: case-insensitive word or phrase search in the original text and the English translation;
  - mentions: pattern matches (dates, times, money amounts, phone numbers, reference codes, using
    the same patterns as Document Forensics) and the investigator's own vocabulary terms, matched
    as whole words, each tied to the segment it was heard in (recording, time, observation ID);
  - shared mentions: pairs of recordings in which the same mention occurs. A shared mention is a
    lead to listen to, not evidence that the recordings are related.
Transcripts are Whisper output and can be wrong, so every result must be checked against the audio.
"""
from __future__ import annotations

import re
from itertools import combinations
from typing import Any, Dict, Iterable, List

from services.forensics.document_forensics import extract_forensic_entities

LIMITATION = ("Pattern matches and your vocabulary terms only: not named-entity recognition, so names, places "
              "and organisations are found only if you list them. Transcripts can be wrong; listen before relying "
              "on a mention. A mention shared by two recordings is a lead, not a link.")

_KINDS = {"dates": "date", "times": "time", "monetary_amounts": "money amount", "phone_numbers": "phone number",
          "identification_codes": "reference code", "license_plates": "registration-like code"}


def _texts(segment: Dict[str, Any]) -> List[str]:
    return [str(segment.get(k) or "") for k in ("original", "translation") if str(segment.get(k) or "").strip()]


def _term_pattern(term: str) -> re.Pattern:
    words = [re.escape(w) for w in term.split()]
    return re.compile(r"(?<!\w)" + r"\s+".join(words) + r"(?!\w)", re.IGNORECASE)


def search_transcripts(segments: Iterable[Dict[str, Any]], query: str) -> List[Dict[str, Any]]:
    """Segments whose original text or translation contains the query as whole words."""
    query = " ".join(str(query or "").split())
    if not query:
        return []
    pattern = _term_pattern(query)
    return [s for s in segments if any(pattern.search(t) for t in _texts(s))]


def find_mentions(segments: Iterable[Dict[str, Any]], vocabulary: Iterable[str] = ()) -> List[Dict[str, Any]]:
    """One row per (mention, segment). Mentions keep the spelling first seen; matching ignores case."""
    terms = [" ".join(str(t).split()) for t in vocabulary or [] if str(t).strip()]
    rows: List[Dict[str, Any]] = []
    for seg in segments:
        found: Dict[str, str] = {}
        for text in _texts(seg):
            for key, values in extract_forensic_entities(text).items():
                for value in values:
                    found.setdefault(" ".join(value.split()).lower() + "|" + _KINDS.get(key, key),
                                     " ".join(value.split()))
            for term in terms:
                if _term_pattern(term).search(text):
                    found.setdefault(term.lower() + "|vocabulary term", term)
        for key, mention in found.items():
            rows.append({"mention": mention, "kind": key.split("|", 1)[1],
                         "observation_id": seg.get("observation_id"), "recording": seg.get("recording"),
                         "timestamp": seg.get("timestamp")})
    return rows


def mention_index(rows: Iterable[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Each distinct mention with the recordings and segments it occurs in, most widespread first."""
    index: Dict[str, Dict[str, Any]] = {}
    for r in rows:
        key = r["mention"].lower() + "|" + r["kind"]
        entry = index.setdefault(key, {"mention": r["mention"], "kind": r["kind"], "recordings": set(), "segments": []})
        entry["recordings"].add(str(r["recording"]))
        entry["segments"].append(f"{r['recording']} {r['timestamp']} ({r['observation_id']})")
    out = [{**e, "recordings": sorted(e["recordings"]), "occurrences": len(e["segments"])} for e in index.values()]
    return sorted(out, key=lambda e: (-len(e["recordings"]), -e["occurrences"], e["mention"].lower()))


def shared_mentions(rows: Iterable[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Pairs of recordings in which at least one same mention occurs (a mention network's edges)."""
    pairs: Dict[tuple, set] = {}
    for entry in mention_index(rows):
        for a, b in combinations(entry["recordings"], 2):
            pairs.setdefault((a, b), set()).add(entry["mention"])
    return [{"recording_a": a, "recording_b": b, "shared": sorted(m, key=str.lower)}
            for (a, b), m in sorted(pairs.items(), key=lambda kv: (-len(kv[1]), kv[0]))]


# ---------------------------------------------------------------------------------------------------------------
# Spoken time expressions (extension for conversation intelligence). Speech is rarely transcribed as "21:30"; these
# patterns catch "at nine o'clock", "10 pm", "tomorrow morning", "on Friday". Relative expressions ("tomorrow")
# depend on when the recording was made, which the transcript does not establish.
_NUM_WORD = r"(?:one|two|three|four|five|six|seven|eight|nine|ten|eleven|twelve|\d{1,2})"
SPOKEN_TIME = re.compile(
    rf"\b(?:{_NUM_WORD}(?:[:.]\d{{2}}|\s+(?:thirty|fifteen|forty[- ]five))?\s*(?:o'?\s?clock|a\.?m\.?|p\.?m\.?)"
    rf"|(?:half past|quarter past|quarter to)\s+{_NUM_WORD}"
    r"|(?:tonight|tomorrow(?:\s+(?:morning|evening|night|afternoon))?|yesterday(?:\s+(?:morning|evening|night|afternoon))?"
    r"|this\s+(?:morning|evening|afternoon)|last\s+night|next\s+week)"
    r"|(?:on\s+)?(?:monday|tuesday|wednesday|thursday|friday|saturday|sunday)(?:\s+(?:morning|evening|night|afternoon))?)\b",
    re.IGNORECASE)


def spoken_time_expressions(text: str) -> List[Dict[str, Any]]:
    """[{value, start, end}] for spoken time expressions in ``text`` (character offsets)."""
    return [{"value": " ".join(m.group(0).split()), "start": m.start(), "end": m.end()}
            for m in SPOKEN_TIME.finditer(text or "")]
