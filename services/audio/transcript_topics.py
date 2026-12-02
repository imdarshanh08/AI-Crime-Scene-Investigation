"""Frequent words and phrases in a case's transcripts (NLP-TOP, first step; no model).

Not a topic model: it counts content words (stop words removed) and two-word phrases in the
English translations (or the original text when no translation exists) and lists where each
occurs. Repeated terms across recordings are leads to listen to, not conclusions about what was
discussed. Transcripts are model output and can be wrong.
"""
from __future__ import annotations

import re
from collections import defaultdict
from typing import Any, Dict, Iterable, List

NOTE = ("Word and phrase counts from the transcripts (stop words removed), not a topic model. Transcripts can be wrong; "
        "listen before relying on a term.")
STOP = set("""
a about above after again against all am an and any are as at be because been before being below between both but by
can could did do does doing down during each few for from further had has have having he her here hers herself him
himself his how i if in into is it its itself just let me more most my myself no nor not now of off on once only or
other our ours ourselves out over own same she should so some such than that the their theirs them themselves then
there these they this those through to too under until up very was we were what when where which while who whom why
will with would you your yours yourself yourselves yes yeah okay ok oh um uh hmm also get got go going gone come came
know think say said tell told want like just really right well one two three four five six seven eight nine ten
there's it's i'm don't can't won't didn't isn't wasn't aren't that's what's let's we're they're you're i've i'll
""".split())
WORD = re.compile(r"[a-z][a-z'-]{2,}")


def _words(text: str) -> List[str]:
    return [w.strip("'-") for w in WORD.findall((text or "").lower()) if w.strip("'-") not in STOP]


def frequent_terms(segments: Iterable[Dict[str, Any]], top_n: int = 15, min_count: int = 2) -> List[Dict[str, Any]]:
    """Content words and two-word phrases seen at least ``min_count`` times, most frequent first."""
    counts: Dict[str, int] = defaultdict(int)
    where: Dict[str, List[str]] = defaultdict(list)
    recordings: Dict[str, set] = defaultdict(set)
    for seg in segments:
        text = seg.get("translation") or seg.get("original") or ""
        words = _words(text)
        terms = words + [f"{a} {b}" for a, b in zip(words, words[1:])]
        for term in terms:
            counts[term] += 1
        for term in set(terms):
            where[term].append(f"{seg.get('recording')} {seg.get('timestamp')} ({seg.get('observation_id')})")
            recordings[term].add(str(seg.get("recording")))
    rows = [{"term": t, "kind": "phrase" if " " in t else "word", "count": c, "recordings": sorted(recordings[t]),
             "segments": where[t]} for t, c in counts.items() if c >= min_count]
    # A phrase is listed when it repeats; its words are then not listed again unless they also occur elsewhere.
    phrases = {r["term"]: r["count"] for r in rows if r["kind"] == "phrase"}
    covered = defaultdict(int)
    for phrase, c in phrases.items():
        for w in phrase.split():
            covered[w] = max(covered[w], c)
    rows = [r for r in rows if r["kind"] == "phrase" or r["count"] > covered.get(r["term"], 0)]
    return sorted(rows, key=lambda r: (-r["count"], -len(r["recordings"]), r["kind"] != "phrase", r["term"]))[:top_n]


# ---------------------------------------------------------------------------------------------------------------
# Keyword categories (extension for conversation intelligence). Still not a topic model: a fixed word list per
# category, matched as whole words. A word in a category says what words were heard, not what was meant or done.
LEXICON_NOTE = ("Keyword categories from a fixed word list, matched as whole words in the transcripts. Not a topic model; "
                "a category says which words were heard, not what was meant, intended or done.")
TOPIC_LEXICON: Dict[str, List[str]] = {
    "money and payment": ["money", "cash", "pay", "paid", "payment", "rupees", "lakh", "lakhs", "crore", "dollars",
                          "transfer", "account", "bank", "loan", "debt", "owe", "price", "amount", "upi", "cheque"],
    "vehicles and transport": ["car", "van", "truck", "lorry", "bike", "scooter", "motorcycle", "auto", "rickshaw",
                               "taxi", "cab", "bus", "jeep", "suv", "vehicle", "plate", "parked", "drive", "driving"],
    "meeting and arrangements": ["meet", "meeting", "come", "bring", "deliver", "delivery", "pick", "drop", "wait",
                                 "send", "collect", "hand", "arrange", "plan", "ready"],
    "time and schedule": ["tonight", "tomorrow", "today", "yesterday", "morning", "evening", "night", "afternoon",
                          "clock", "hour", "hours", "minutes", "late", "early", "before", "after"],
    "places and directions": ["street", "road", "station", "airport", "market", "shop", "house", "flat", "building",
                              "gate", "corner", "near", "behind", "outside", "inside", "left", "right", "parking"],
    "phones and contact": ["phone", "call", "called", "number", "message", "text", "whatsapp", "sim", "mobile",
                           "contact", "voicemail"],
    "weapons and harm (words)": ["knife", "gun", "pistol", "weapon", "hurt", "hit", "kill", "attack", "blood",
                                 "fight", "threat", "threaten"],
    "documents and identity papers (words)": ["passport", "licence", "license", "aadhaar", "card", "document",
                                              "papers", "certificate", "receipt", "invoice"],
}


def lexicon_topics(segments: Iterable[Dict[str, Any]], lexicon: Dict[str, List[str]] = None) -> List[Dict[str, Any]]:
    """Segments whose text contains words of each keyword category, with the words and where they were heard."""
    lexicon = lexicon or TOPIC_LEXICON
    word_to_cat = {w: cat for cat, words in lexicon.items() for w in words}
    out: Dict[str, Dict[str, Any]] = {}
    for seg in segments:
        text = seg.get("translation") or seg.get("original") or ""
        tokens = [w.strip("'-") for w in WORD.findall(text.lower())]
        hits: Dict[str, Dict[str, int]] = defaultdict(lambda: defaultdict(int))
        for w in tokens:
            if w in word_to_cat:
                hits[word_to_cat[w]][w] += 1
        for cat, words in hits.items():
            entry = out.setdefault(cat, {"category": cat, "count": 0, "words": defaultdict(int), "recordings": set(),
                                         "segments": []})
            entry["count"] += sum(words.values())
            for w, c in words.items():
                entry["words"][w] += c
            entry["recordings"].add(str(seg.get("recording")))
            entry["segments"].append({"observation_id": seg.get("observation_id"), "recording": seg.get("recording"),
                                      "source_id": seg.get("source_id"), "start": seg.get("start"),
                                      "end": seg.get("end"), "timestamp": seg.get("timestamp"),
                                      "words": sorted(words)})
    rows = [{**e, "words": dict(sorted(e["words"].items(), key=lambda kv: -kv[1])),
             "recordings": sorted(e["recordings"]), "method": "keyword category (fixed word list)"}
            for e in out.values()]
    return sorted(rows, key=lambda r: (-len(r["segments"]), r["category"]))
