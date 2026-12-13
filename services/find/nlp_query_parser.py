"""Deterministic Natural-Language Query Parser for FIND Home Object Search.

Pure Python, offline, zero-model-download parser that decomposes free-form
user queries into structured target objects, COCO exact/proxy mappings,
spatial anchor relations, color/size/shape/material attributes, and
distinguishing features while strictly preserving the KI-21 unsupported-class
guard for bare or modifier-only non-COCO queries.
"""

from __future__ import annotations

import difflib
import re
from typing import Any, Dict, List, Optional, Tuple

# Exact 80 COCO class names supported by YOLO11s / YOLOv8n.
VALIDATED_COCO_CLASSES = frozenset({
    "person", "bicycle", "car", "motorcycle", "airplane", "bus", "train", "truck", "boat",
    "traffic light", "fire hydrant", "stop sign", "parking meter", "bench", "bird", "cat",
    "dog", "horse", "sheep", "cow", "elephant", "bear", "zebra", "giraffe", "backpack",
    "umbrella", "handbag", "tie", "suitcase", "frisbee", "skis", "snowboard", "sports ball",
    "kite", "baseball bat", "baseball glove", "skateboard", "surfboard", "tennis racket",
    "bottle", "wine glass", "cup", "fork", "knife", "spoon", "bowl", "banana", "apple",
    "sandwich", "orange", "broccoli", "carrot", "hot dog", "pizza", "donut", "cake",
    "chair", "couch", "potted plant", "bed", "dining table", "toilet", "tv", "laptop",
    "mouse", "remote", "keyboard", "cell phone", "microwave", "oven", "toaster", "sink",
    "refrigerator", "book", "clock", "vase", "scissors", "teddy bear", "hair drier",
    "toothbrush",
})

EXACT_QUERY_CLASSES: Dict[str, List[str]] = {
    **{c: [c] for c in VALIDATED_COCO_CLASSES},
    "phone": ["cell phone"],
    "mobile": ["cell phone"],
    "mobile phone": ["cell phone"],
    "smartphone": ["cell phone"],
    "tv remote": ["remote"],
    "television remote": ["remote"],
    "water bottle": ["bottle"],
    "computer": ["laptop"],
}

QUERY_VARIANTS: Dict[str, str] = {
    "bagpack": "backpack", "back pack": "backpack", "backpak": "backpack", "bag pack": "backpack",
    "rucksack": "backpack", "knapsack": "backpack", "school bag": "backpack", "schoolbag": "backpack",
    "cellphone": "cell phone", "cell-phone": "cell phone", "smart phone": "cell phone", "mobilephone": "cell phone",
    "labtop": "laptop", "lap top": "laptop", "laptop computer": "laptop",
    "umbrela": "umbrella", "umbrellla": "umbrella", "bottel": "bottle", "botle": "bottle",
    "purse": "handbag", "hand bag": "handbag", "luggage": "suitcase", "suit case": "suitcase",
    "television": "tv", "telly": "tv", "sofa": "couch", "motorbike": "motorcycle", "mug": "cup",
    "fridge": "refrigerator", "teddy": "teddy bear", "hair dryer": "hair drier", "hairdryer": "hair drier",
    "remote control": "remote", "doughnut": "donut", "aeroplane": "airplane", "football": "sports ball",
    "key board": "keyboard", "pc mouse": "mouse", "computer mouse": "mouse", "scissor": "scissors",
}

PROXY_QUERY_MAPPINGS: Dict[str, List[str]] = {
    "bag": ["backpack", "handbag", "suitcase"],
    "wallet": ["handbag", "book", "cell phone"],
    "keys": ["remote", "scissors"],
    "bike keys": ["remote", "scissors"],
    "shop keys": ["remote", "scissors"],
    "spectacles": ["sports ball", "cup"],
    "glasses": ["sports ball", "cup"],
    "tablet": ["laptop", "book"],
    "box": ["suitcase", "backpack", "refrigerator"],
    "delivery box": ["suitcase", "backpack"],
    "product": ["bottle", "cup", "bowl", "book", "vase"],
    "scanner": ["remote", "cell phone"],
    "barcode scanner": ["remote", "cell phone"],
}

# Compound noun heads that make a preceding COCO word act only as a modifier ("car keys", "laptop bag").
COMPOUND_HEADS = frozenset({
    "keys", "key", "keyring", "case", "cover", "charger", "cable", "bag", "lock", "seat", "box",
    "stand", "strap", "holder", "battery", "sticker", "pouch", "sleeve", "wallet", "card", "tag",
    "glasses", "spectacles", "watch", "tablet", "passport",
})

# Sensitive firearm/weapon queries must stay UNSUPPORTED_CLASS even when open-vocab is enabled.
_BLOCKED_WEAPON_TERMS = frozenset({
    "gun", "guns", "firearm", "firearms", "pistol", "pistols", "rifle", "rifles",
    "revolver", "shotgun", "weapon", "weapons", "handgun", "ammunition", "ammo",
    "bomb", "explosive", "explosives",
})

# Spatial anchor aliases beyond exact COCO names/variants.
_ANCHOR_ALIASES: Dict[str, List[str]] = {
    "table": ["dining table"],
    "coffee table": ["dining table"],
    "study table": ["dining table"],
    "side table": ["dining table"],
    "desk": ["dining table"],
    "counter": ["dining table", "sink"],
    "countertop": ["dining table"],
    "armchair": ["chair"],
    "stool": ["chair"],
    "settee": ["couch"],
    "monitor": ["tv"],
    "screen": ["tv"],
    "display": ["tv"],
}

# Non-COCO indoor item category & related COCO proposal hints for opt-in open-vocab search.
_OPEN_VOCAB_CATEGORY_HINTS: Dict[str, Tuple[str, List[str]]] = {
    "wallet": ("personal_accessory", ["handbag", "book", "cell phone"]),
    "purse": ("personal_accessory", ["handbag"]),
    "charger": ("electronics", ["cell phone", "mouse", "remote"]),
    "adapter": ("electronics", ["cell phone", "mouse", "remote"]),
    "cable": ("electronics", ["cell phone", "mouse"]),
    "cord": ("electronics", ["cell phone", "mouse"]),
    "power bank": ("electronics", ["cell phone", "remote"]),
    "earphones": ("electronics", ["cell phone", "remote"]),
    "headphones": ("electronics", ["cell phone", "handbag"]),
    "spectacles": ("eyewear", []),
    "glasses": ("eyewear", []),
    "sunglasses": ("eyewear", []),
    "eyewear": ("eyewear", []),
    "keys": ("personal_accessory", ["remote"]),
    "keychain": ("personal_accessory", ["remote"]),
    "watch": ("personal_accessory", ["clock"]),
    "tablet": ("electronics", ["laptop", "book"]),
    "object": ("generic_object", ["remote", "cell phone", "mouse", "bottle", "cup", "handbag", "book", "backpack"]),
    "item": ("generic_object", ["remote", "cell phone", "mouse", "bottle", "cup", "handbag", "book", "backpack"]),
    "thing": ("generic_object", ["remote", "cell phone", "mouse", "bottle", "cup", "handbag", "book", "backpack"]),
}

_COLOR_SYNONYMS: Dict[str, str] = {
    "black": "black", "dark": "black", "charcoal": "black", "ebony": "black", "jet": "black",
    "blue": "blue", "navy": "blue", "cobalt": "blue", "cyan": "blue", "azure": "blue", "teal": "blue",
    "sky blue": "blue", "dark blue": "blue", "light blue": "blue",
    "red": "red", "crimson": "red", "maroon": "red", "scarlet": "red", "burgundy": "red",
    "golden": "golden", "gold": "golden",
    "yellow": "yellow", "amber": "yellow",
    "white": "white", "ivory": "white", "cream": "white",
    "green": "green", "olive": "green", "lime": "green", "emerald": "green",
    "silver": "silver", "grey": "grey", "gray": "grey", "ash": "grey",
    "brown": "brown", "tan": "brown", "beige": "brown", "khaki": "brown", "bronze": "brown",
    "orange": "orange",
    "purple": "purple", "violet": "purple", "lavender": "purple",
    "pink": "pink", "magenta": "pink", "rose": "pink",
}

_SIZE_TERMS = frozenset({
    "small", "tiny", "mini", "miniature", "little", "medium", "mid-sized", "large", "big", "huge", "oversized",
})

_SHAPE_TERMS = frozenset({
    "thin", "slim", "narrow", "round", "circular", "oval", "rectangular", "square",
    "flat", "tall", "long", "short", "wide", "compact", "cylindrical", "curved",
})

_MATERIAL_TERMS = frozenset({
    "leather", "metal", "metallic", "golden", "gold", "silver", "steel", "brass", "aluminum",
    "plastic", "glass", "wooden", "wood", "fabric", "cloth", "canvas", "denim", "rubber",
    "silicone", "matte", "glossy", "shiny", "striped", "patterned", "checkered",
})

_STRONG_SPATIAL_PREPS = (
    "on top of", "in front of", "next to", "close to", "beside", "above", "over", "near",
    "around", "underneath", "under", "below", "beneath", "inside", "into", "within", "behind", "on",
)
_WEAK_SPATIAL_PREPS = ("in", "at")
_PLACEMENT_VERBS = (
    "placed", "kept", "left", "lying", "sitting", "resting", "set", "put",
    "located", "found", "standing", "hanging", "dropped", "forgot",
)
_SPATIAL_ANCHOR_HINT_WORDS = frozenset({
    "room", "kitchen", "hall", "hallway", "bedroom", "living", "table", "desk", "sofa", "couch",
    "chair", "bed", "tv", "television", "shelf", "floor", "counter", "countertop", "corner",
    "door", "drawer", "cabinet", "car", "bag", "backpack", "box", "fridge", "refrigerator",
    "sink", "bench", "armchair", "stool", "monitor", "ground", "wall", "window", "stand",
})

_LEAD_IN_PATTERNS = (
    r"^(?:please\s+)?(?:can you\s+|could you\s+)?(?:help me\s+)?",
    r"^(?:where\s+(?:is|was|are|were)\s+)",
    r"^(?:find|look\s+for|search\s+for|search|locate|spot|track|show\s+me|get|detect)\s+",
)
_DETERMINERS = frozenset({"my", "the", "a", "an", "any", "this", "that", "these", "those", "some", "missing", "lost"})


def normalize_query(query: str) -> str:
    """Lowercase, strip punctuation (preserving hyphens), and collapse whitespace."""
    cleaned = re.sub(r"[^\w\s-]", " ", (query or "").lower())
    return re.sub(r"\s+", " ", cleaned).strip()


def _singular(token: str) -> str:
    if token.endswith("ies") and len(token) > 4:
        return token[:-3] + "y"
    if token.endswith("ches") or token.endswith("shes") or token.endswith("xes"):
        return token[:-2]
    if token.endswith("s") and not token.endswith("ss") and len(token) > 3:
        return token[:-1]
    return token


def _term_spans(norm_q: str, term: str) -> List[Tuple[int, int]]:
    norm_term = normalize_query(term)
    if not norm_term:
        return []
    return [(m.start(), m.end()) for m in re.finditer(rf"(?<!\w){re.escape(norm_term)}(?!\w)", norm_q)]


def _query_contains_term(norm_q: str, term: str) -> bool:
    if not norm_q or not term:
        return False
    return bool(_term_spans(norm_q, term))


def all_query_terms() -> Dict[str, List[str]]:
    terms = {k: list(v) for k, v in EXACT_QUERY_CLASSES.items()}
    for variant, cls in QUERY_VARIANTS.items():
        terms.setdefault(variant, [cls])
    return terms


def _object_words() -> set:
    words = set(COMPOUND_HEADS)
    for term in list(all_query_terms()) + list(PROXY_QUERY_MAPPINGS):
        words.update(term.split())
    return words


def _head_hits(norm_q: str, terms: Dict[str, List[str]]) -> List[Tuple[str, List[str]]]:
    """Terms found as the head of a noun phrase; nested or modifier terms are dropped."""
    found = [(s, e, t) for t in terms for s, e in _term_spans(norm_q, t)]
    found = [
        f for f in found
        if not any(o is not f and o[0] <= f[0] and f[1] <= o[1] and (o[1] - o[0]) > (f[1] - f[0]) for o in found)
    ]
    words = _object_words()
    hits: List[Tuple[str, List[str]]] = []
    for _s, e, t in found:
        after = norm_q[e:].split()
        nxt = after[0] if after else ""
        if nxt and (nxt in words or _singular(nxt) in words) and not any(t2 for s2, _e2, t2 in found if s2 > e):
            continue
        hits.append((t, terms[t]))
    return hits


def suggest_query_class(query: str) -> Optional[str]:
    """Close spelling match among supported COCO/variant names (never searched automatically)."""
    norm_q = normalize_query(query)
    terms = all_query_terms()
    names = sorted(set(terms))
    compact = {n.replace(" ", "").replace("-", ""): n for n in names}
    exact_terms = set(terms)
    candidates = [norm_q] + [t for t in norm_q.split() if len(t) >= 5 and t not in exact_terms]
    for cand in candidates:
        key = cand.replace(" ", "").replace("-", "")
        if len(key) < 5:
            continue
        match = difflib.get_close_matches(key, list(compact), n=1, cutoff=0.85)
        if match:
            name = compact[match[0]]
            return (terms.get(name) or [name])[0]
    return None


def get_proxy_suggestions(query: str) -> List[str]:
    """Return optional proxy COCO classes for a query if any exist."""
    norm_q = normalize_query(query)
    hits = set()
    for keyword, mapped_classes in PROXY_QUERY_MAPPINGS.items():
        if _query_contains_term(norm_q, keyword):
            hits.update(c for c in mapped_classes if c in VALIDATED_COCO_CLASSES)
    return sorted(hits)


def _extract_negations(norm_q: str) -> Tuple[str, List[str]]:
    """Extract negated clauses ('not red', 'without a zip') and strip them from working text."""
    negations: List[str] = []
    pattern = re.compile(
        r"\b(?:not|without|except|excluding|no)\s+(?:a\s+|an\s+|the\s+|any\s+)?([a-z0-9-]+(?:\s+[a-z0-9-]+){0,2})"
    )

    def _collect(m: re.Match) -> str:
        phrase = m.group(0).strip()
        if phrase:
            negations.append(phrase)
        return " "

    cleaned = pattern.sub(_collect, norm_q)
    return re.sub(r"\s+", " ", cleaned).strip(), negations


def _resolve_anchor_classes(anchor_raw: str) -> List[str]:
    """Map a spatial anchor phrase ('the television', 'the sofa', 'the dining table') to COCO classes."""
    norm_a = normalize_query(anchor_raw)
    if not norm_a:
        return []
    terms = all_query_terms()
    for alias, mapped in _ANCHOR_ALIASES.items():
        terms.setdefault(alias, list(mapped))
    hits = _head_hits(norm_a, terms)
    if not hits:
        singular_a = " ".join(_singular(t) for t in norm_a.split())
        hits = _head_hits(singular_a, terms)
    classes: List[str] = []
    for _t, cls_list in hits:
        for c in cls_list:
            if c in VALIDATED_COCO_CLASSES and c not in classes:
                classes.append(c)
    return classes


def _canonical_relation(raw_rel: str) -> str:
    rel = raw_rel.strip().lower()
    mapping = {
        "on top of": "on",
        "over": "above",
        "underneath": "under",
        "beneath": "under",
        "close to": "near",
        "into": "inside",
        "within": "inside",
    }
    return mapping.get(rel, rel)


def split_spatial_clauses(norm_q: str) -> Tuple[str, List[Dict[str, Any]], List[str]]:
    """Separate spatial anchor phrases BEFORE extracting target object classes.

    Ensures 'blue water bottle placed on the dining table' isolates 'bottle' as
    the target and 'dining table' as a spatial anchor rather than a target class.
    """
    if not norm_q:
        return "", [], []

    strong_alt = "|".join(re.escape(p) for p in sorted(_STRONG_SPATIAL_PREPS, key=len, reverse=True))
    weak_alt = "|".join(re.escape(p) for p in _WEAK_SPATIAL_PREPS)
    verb_alt = "|".join(_PLACEMENT_VERBS)

    # Match optional relative-clause + placement verb + spatial preposition.
    boundary_re = re.compile(
        rf"(?:\s+(?:(?:that|which)\s+)?(?:(?:i|we|they|someone|he|she)\s+)?(?:{verb_alt})\s+|\s+)"
        rf"(?P<prep>{strong_alt}|{weak_alt})\s+(?P<rest>.+)$"
    )

    # Find the earliest valid spatial split in norm_q.
    split_match: Optional[re.Match] = None
    for m in re.finditer(
        rf"(?:\s+(?:(?:that|which)\s+)?(?:(?:i|we|they|someone|he|she)\s+)?(?:{verb_alt})\s+|\s+)"
        rf"(?P<prep>{strong_alt}|{weak_alt})\b",
        norm_q,
    ):
        prep = m.group("prep")
        rest = norm_q[m.end():].strip()
        if not rest:
            continue
        if prep in _WEAK_SPATIAL_PREPS:
            has_verb = any(_query_contains_term(m.group(0), v) for v in _PLACEMENT_VERBS)
            rest_words = {_singular(w) for w in rest.split()}
            has_anchor = bool(_resolve_anchor_classes(rest) or (rest_words & _SPATIAL_ANCHOR_HINT_WORDS))
            if not (has_verb or has_anchor):
                continue
        split_match = m
        break

    if split_match is None:
        return norm_q, [], []

    target_part = norm_q[:split_match.start()].strip()
    spatial_tail = norm_q[split_match.start():].strip()
    # If the query began directly with a spatial preposition ("on the dining table"), keep target empty.
    if not target_part and boundary_re.match(" " + norm_q):
        target_part = ""

    # Split chained spatial relations inside spatial_tail on strong prepositions.
    chain_re = re.compile(
        rf"(?:(?:(?:that|which)\s+)?(?:(?:i|we|they|someone|he|she)\s+)?(?:{verb_alt})\s+)?"
        rf"\b(?P<prep>{strong_alt}|{weak_alt})\b\s+"
    )
    matches = list(chain_re.finditer(spatial_tail))
    relations: List[Dict[str, Any]] = []
    location_clues: List[str] = []

    for i, m in enumerate(matches):
        prep = m.group("prep")
        start_anchor = m.end()
        end_anchor = matches[i + 1].start() if i + 1 < len(matches) else len(spatial_tail)
        anchor_raw = spatial_tail[start_anchor:end_anchor].strip()
        if not anchor_raw:
            continue
        if prep in _WEAK_SPATIAL_PREPS:
            has_verb = any(_query_contains_term(m.group(0), v) for v in _PLACEMENT_VERBS)
            rest_words = {_singular(w) for w in anchor_raw.split()}
            if not (has_verb or _resolve_anchor_classes(anchor_raw) or (rest_words & _SPATIAL_ANCHOR_HINT_WORDS)):
                continue
        anchor_classes = _resolve_anchor_classes(anchor_raw)
        relations.append({
            "relation": _canonical_relation(prep),
            "anchor_raw": anchor_raw,
            "anchor_classes": anchor_classes,
        })
        clue_text = spatial_tail[m.start():end_anchor].strip()
        if clue_text:
            location_clues.append(clue_text)

    if not relations:
        return norm_q, [], []
    return target_part, relations, location_clues


def _extract_attributes(target_clause: str) -> Tuple[List[str], List[str], List[str], List[str], List[str]]:
    """Extract colors, sizes, shapes, materials/textures, and 'with ...' features."""
    if not target_clause:
        return [], [], [], [], []

    features: List[str] = []
    for m in re.finditer(r"\bwith\s+(?:a\s+|an\s+|the\s+)?([^,.;]+?)(?=\s*$|\s+with\b)", target_clause):
        feat_full = f"with {m.group(1).strip()}"
        feat_inner = m.group(1).strip()
        if feat_full not in features:
            features.append(feat_full)
        if len(feat_inner.split()) >= 2 and feat_inner not in features:
            features.append(feat_inner)

    tokens = target_clause.split()
    non_color_tokens = [t for t in tokens if t not in _COLOR_SYNONYMS and t not in _DETERMINERS and t not in {"find", "look", "for", "search", "locate", "with"}]

    colors: List[str] = []
    # Check multi-word colors first ("sky blue", "dark blue", "light blue").
    for phrase, canon in sorted(_COLOR_SYNONYMS.items(), key=lambda kv: len(kv[0]), reverse=True):
        if " " in phrase and _query_contains_term(target_clause, phrase) and canon not in colors:
            colors.append(canon)
    for tok in tokens:
        if tok in _COLOR_SYNONYMS:
            # 'orange' alone is the COCO fruit class unless another object noun is present.
            if tok == "orange" and not non_color_tokens:
                continue
            canon = _COLOR_SYNONYMS[tok]
            if canon not in colors:
                colors.append(canon)

    sizes: List[str] = []
    shapes: List[str] = []
    materials: List[str] = []
    for tok in tokens:
        if tok in _SIZE_TERMS and tok not in sizes:
            sizes.append(tok)
        if tok in _SHAPE_TERMS and tok not in shapes:
            shapes.append(tok)
        if tok in _MATERIAL_TERMS and tok not in materials:
            materials.append(tok)

    return colors, sizes, shapes, materials, features


def _extract_target_object(
    target_clause: str,
    colors: List[str],
    sizes: List[str],
    shapes: List[str],
    materials: List[str],
) -> str:
    """Derive a clean target object phrase from the non-spatial clause."""
    s = target_clause.strip()
    for pat in _LEAD_IN_PATTERNS:
        s = re.sub(pat, "", s).strip()
    # Strip trailing 'with ...' distinguishing feature phrases.
    s_no_feat = re.sub(r"\bwith\s+.*$", "", s).strip()
    if s_no_feat:
        s = s_no_feat

    attr_words = set(_COLOR_SYNONYMS) | _SIZE_TERMS | _SHAPE_TERMS | _MATERIAL_TERMS | _DETERMINERS | set(colors) | set(sizes) | set(shapes) | set(materials)
    kept = [tok for tok in s.split() if tok not in attr_words]
    if not kept:
        # Preserve head token if all tokens were color/material words (e.g., 'orange').
        non_det = [tok for tok in s.split() if tok not in _DETERMINERS]
        return " ".join(non_det).strip()
    return " ".join(kept).strip()


def classify_target_clause(
    target_clause: str,
    raw_query: str,
    *,
    allow_proxy: bool = False,
) -> Tuple[List[str], str, str, List[Dict[str, str]], List[str]]:
    """Run exact/variant/compound-head/proxy/typo mapping on the target clause only."""
    norm_t = normalize_query(target_clause)
    terms = all_query_terms()
    hits = _head_hits(norm_t, terms) if norm_t else []
    if not hits and norm_t:
        singular_t = " ".join(_singular(t) for t in norm_t.split())
        hits = _head_hits(singular_t, terms)
    if not hits and norm_t:
        compact_t = norm_t.replace(" ", "").replace("-", "")
        hits = [(t, c) for t, c in terms.items() if compact_t and t.replace(" ", "").replace("-", "") == compact_t]

    exact_hits = sorted({c for _, classes in hits for c in classes if c in VALIDATED_COCO_CLASSES})
    if exact_hits:
        normalised_terms = sorted({t for t, _ in hits if t in QUERY_VARIANTS})
        note = f"Direct COCO class match: {', '.join(exact_hits)}."
        if normalised_terms:
            note += (
                " Query normalised (spelling, spacing or same-object name): "
                + ", ".join(f"'{t}' -> {QUERY_VARIANTS[t]}" for t in normalised_terms)
                + "."
            )
        norm_pairs = [{"typed": t, "searched_as": QUERY_VARIANTS[t]} for t in normalised_terms]
        return exact_hits, "EXACT", note, norm_pairs, []

    if allow_proxy and norm_t:
        proxy_hits = set()
        for keyword, mapped_classes in PROXY_QUERY_MAPPINGS.items():
            if _query_contains_term(norm_t, keyword):
                proxy_hits.update(c for c in mapped_classes if c in VALIDATED_COCO_CLASSES)
        if proxy_hits:
            combined = sorted(proxy_hits)
            note = (
                f"Opt-in proxy mode: '{raw_query}' is not a native YOLO COCO class; using approximate proxy classes "
                f"({', '.join(combined)}). Proxy matches do NOT prove the queried object was seen."
            )
            return combined, "PROXY", note, [], []

    note = f"Unsupported object class: '{raw_query}'. The current COCO detector cannot directly detect '{raw_query}'."
    modifiers = sorted({t for t in terms for _ in _term_spans(norm_t, t)}) if norm_t else []
    if modifiers:
        note += f" ('{', '.join(modifiers)}' only describes the object here, so it was not searched on its own.)"
    suggestion = suggest_query_class(norm_t or raw_query)
    if suggestion:
        note += f" Did you mean '{suggestion}'?"
    return [], "UNSUPPORTED_CLASS", note, [], modifiers


def is_descriptive_nl_query(parsed: Dict[str, Any]) -> bool:
    """True when the query contains attributes, distinguishing features, or spatial clues."""
    return bool(
        parsed.get("colors")
        or parsed.get("sizes")
        or parsed.get("shapes")
        or parsed.get("materials_textures")
        or parsed.get("distinguishing_features")
        or parsed.get("spatial_relations")
        or parsed.get("location_clues")
    )


def _has_blocked_weapon_term(norm_q: str) -> bool:
    tokens = set(norm_q.split())
    return bool(tokens & _BLOCKED_WEAPON_TERMS)


def parse_find_query(
    query: str,
    *,
    allow_proxy: bool = False,
    allow_open_vocab: bool = False,
) -> Dict[str, Any]:
    """Parse a natural-language FIND query into structured targets, attributes, and spatial anchors."""
    raw_query = str(query or "")
    norm_q = normalize_query(raw_query)

    if not norm_q:
        return {
            "raw_query": raw_query,
            "normalized_query": "",
            "target_object": "",
            "object_category": "empty",
            "target_classes": [],
            "anchor_classes": [],
            "attribute_proposal_classes": [],
            "colors": [],
            "shapes": [],
            "materials_textures": [],
            "sizes": [],
            "distinguishing_features": [],
            "spatial_relations": [],
            "location_clues": [],
            "negations": [],
            "mapping_kind": "UNSUPPORTED_CLASS",
            "mapping_note": "Empty search query.",
            "search_mode": "empty",
            "confidence": 0.0,
            "uncertainty_notes": ["No query text was provided."],
            "is_descriptive_nl": False,
        }

    # 1. Extract negations first so negated words do not become positive clues.
    working_q, negations = _extract_negations(norm_q)

    # 2. Separate spatial anchor phrases BEFORE extracting target object classes.
    target_clause, spatial_relations, location_clues = split_spatial_clauses(working_q)
    anchor_classes: List[str] = []
    for rel in spatial_relations:
        for ac in rel.get("anchor_classes", []):
            if ac not in anchor_classes:
                anchor_classes.append(ac)

    # 3. Extract visual attributes & distinguishing features from target_clause.
    colors, sizes, shapes, materials_textures, distinguishing_features = _extract_attributes(target_clause)

    # 4. Derive target_object name.
    target_object = _extract_target_object(target_clause, colors, sizes, shapes, materials_textures)

    # 5. Classify target_clause against COCO / variants / KI-21 guards / proxy.
    target_classes, mapping_kind, mapping_note, _norm_pairs, modifiers = classify_target_clause(
        target_clause, raw_query, allow_proxy=allow_proxy
    )

    # 6. Determine object_category & optional attribute_proposal_classes for open-vocab mode.
    object_category = "unsupported"
    attribute_proposal_classes: List[str] = []
    if mapping_kind == "EXACT":
        object_category = "coco_exact"
    elif mapping_kind == "PROXY":
        object_category = "coco_proxy"
    else:
        target_tokens = [target_object] + list(target_object.split())
        for tok in target_tokens:
            if tok in _OPEN_VOCAB_CATEGORY_HINTS:
                object_category, hint_classes = _OPEN_VOCAB_CATEGORY_HINTS[tok]
                attribute_proposal_classes = [c for c in hint_classes if c in VALIDATED_COCO_CLASSES]
                break
        if object_category == "unsupported" and target_object:
            for kw, mapped in PROXY_QUERY_MAPPINGS.items():
                if _query_contains_term(target_object, kw):
                    object_category = "proxy_candidate"
                    attribute_proposal_classes = [c for c in mapped if c in VALIDATED_COCO_CLASSES]
                    break

    has_clues = bool(colors or sizes or shapes or materials_textures or distinguishing_features or spatial_relations)
    is_blocked_weapon = _has_blocked_weapon_term(norm_q)

    uncertainty_notes: List[str] = []
    search_mode = "exact"
    confidence = 0.0

    if mapping_kind == "EXACT":
        search_mode = "exact"
        confidence = 0.90 if not _norm_pairs else 0.85
        if has_clues:
            confidence = min(0.95, confidence + 0.05)
            uncertainty_notes.append(
                "COCO class detection uses YOLO; color, size, shape, and spatial-anchor scores are ESTIMATED visual heuristics."
            )
        else:
            uncertainty_notes.append(
                "Detects the COCO object class only; it does not prove personal ownership or identity."
            )
    elif mapping_kind == "PROXY":
        search_mode = "proxy"
        confidence = 0.45
        uncertainty_notes.append(
            "Proxy COCO classes are approximate stand-ins (investigative lead only), not verified detections of the queried object."
        )
    elif allow_open_vocab and not is_blocked_weapon and not modifiers and (has_clues or object_category == "generic_object" and anchor_classes):
        search_mode = "open_vocab_attribute"
        mapping_kind = "VISUAL_CANDIDATE"
        mapping_note = (
            f"Open-vocabulary attribute/spatial candidate search for '{target_object or raw_query}': "
            "uses YOLO spatial anchors and visual attribute region proposals (ESTIMATED leads only, never exact class proof)."
        )
        confidence = 0.55 if (colors or sizes or shapes or distinguishing_features) and anchor_classes else 0.45
        uncertainty_notes.append(
            f"'{target_object or raw_query}' has no native COCO class; candidates are ranked on measured color, size, shape, and spatial-anchor cues (VISUAL_CANDIDATE)."
        )
    else:
        search_mode = "unsupported"
        mapping_kind = "UNSUPPORTED_CLASS"
        confidence = 0.0
        if is_blocked_weapon:
            uncertainty_notes.append("No firearm/weapon detector is installed; weapon queries remain unsupported.")
        else:
            uncertainty_notes.append(
                "No native COCO class matches this query and no open-vocabulary attribute/spatial search is active."
            )

    if spatial_relations and not anchor_classes:
        uncertainty_notes.append(
            "Spatial phrase mentions an anchor without a native COCO class (e.g., door/corner); anchor geometry cannot be box-verified."
        )

    return {
        "raw_query": raw_query,
        "normalized_query": norm_q,
        "target_object": target_object,
        "object_category": object_category,
        "target_classes": list(target_classes),
        "anchor_classes": anchor_classes,
        "attribute_proposal_classes": attribute_proposal_classes,
        "colors": colors,
        "shapes": shapes,
        "materials_textures": materials_textures,
        "sizes": sizes,
        "distinguishing_features": distinguishing_features,
        "spatial_relations": spatial_relations,
        "location_clues": location_clues,
        "negations": negations,
        "mapping_kind": mapping_kind,
        "mapping_note": mapping_note,
        "search_mode": search_mode,
        "confidence": round(float(confidence), 2),
        "uncertainty_notes": uncertainty_notes,
        "is_descriptive_nl": has_clues,
    }
