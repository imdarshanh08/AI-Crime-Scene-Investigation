"""FIND Workspace Engine — Smart Home & Shop Object Finder.

Provides automated object tracking across recorded CCTV footage:
- Query-to-class matching (phones, keys, remotes, bags, bottles, laptops, boxes, products)
- Frame-level object detection & ByteTrack tracking
- High-resolution crop extraction with SHA-256 provenance
- Chronological appearance timeline (First Seen -> Subsequent Appearances -> Last Visible Appearance)
- Strict single-search evidence graph construction
- Database persistence in find_sessions, find_searches, and find_appearances
"""

from __future__ import annotations

import json
import logging
import os
import re
import threading
import time
import uuid
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

import cv2
import networkx as nx
import numpy as np

from core.config import FIND_CROPS_DIR, FIND_DIR, FIND_HOME_DIR, FIND_SHOP_DIR, FIND_REF_IMAGES_DIR
from services.detection.yolo_detector import configure_inference, detector_name, get_optimal_device, load_model
from services.find.embedding_cache import FindDetectionCache, build_cache_key
from services.find.nlp_query_parser import (
    classify_target_clause,
    is_descriptive_nl_query,
    normalize_query as _nlp_normalize_query,
    parse_find_query,
    split_spatial_clauses,
)
from services.find.visual_reranker import (
    compute_osnet_embeddings_batch,
    propose_attribute_regions,
    score_candidate,
)
from storage.db_manager import (
    create_find_session,
    delete_find_footage,
    get_find_appearances as _db_get_find_appearances,
    get_find_footage,
    get_find_footage_by_id,
    get_find_searches,
    get_find_sessions,
    get_source_by_id,
    log_investigator_action,
    record_find_appearances,
    record_find_search,
    save_find_footage,
)

_REAL_LOAD_MODEL = load_model

logger = logging.getLogger(__name__)
FIND_CROPS_DIR.mkdir(parents=True, exist_ok=True)
FIND_HOME_DIR.mkdir(parents=True, exist_ok=True)
FIND_SHOP_DIR.mkdir(parents=True, exist_ok=True)
FIND_REF_IMAGES_DIR.mkdir(parents=True, exist_ok=True)


def _detector_label() -> str:
    """Display name of the detector weights in use (YOLO11s, or the YOLOv8n fallback)."""
    from services.detection.yolo_detector import detector_label

    return detector_label()


def compute_image_similarity(ref_img: np.ndarray, crop_img: np.ndarray) -> Optional[float]:
    """Compute color histogram correlation between reference image and detected crop."""
    try:
        if ref_img is None or crop_img is None or crop_img.size == 0 or ref_img.size == 0:
            return None
        hsv_ref = cv2.cvtColor(ref_img, cv2.COLOR_BGR2HSV)
        hsv_crop = cv2.cvtColor(crop_img, cv2.COLOR_BGR2HSV)
        hist_ref = cv2.calcHist([hsv_ref], [0, 1], None, [30, 32], [0, 180, 0, 256])
        hist_crop = cv2.calcHist([hsv_crop], [0, 1], None, [30, 32], [0, 180, 0, 256])
        cv2.normalize(hist_ref, hist_ref, 0, 1, cv2.NORM_MINMAX)
        cv2.normalize(hist_crop, hist_crop, 0, 1, cv2.NORM_MINMAX)
        score = cv2.compareHist(hist_ref, hist_crop, cv2.HISTCMP_CORREL)
        return float(max(0.0, min(1.0, score)))
    except Exception as e:
        logger.debug(f"Histogram comparison unavailable: {e}")
        return None


_REAL_COMPUTE_IMAGE_SIMILARITY = compute_image_similarity


def save_uploaded_find_video(uploaded_file, environment: str, camera_id: Optional[str] = None) -> Dict[str, Any]:
    """Save an uploaded CCTV video to the environment's isolated storage and record metadata."""
    env_dir = FIND_HOME_DIR if environment.upper() == "HOME" else FIND_SHOP_DIR
    env_dir.mkdir(parents=True, exist_ok=True)

    if not camera_id:
        camera_id = "CAM-HOME-01" if environment.upper() == "HOME" else "CAM-SHOP-01"

    clean_name = re.sub(r'[^a-zA-Z0-9_\-\.]', '_', uploaded_file.name)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")

    def _write_footage_row(info: Dict[str, Any]) -> Dict[str, Any]:
        duration_sec = 0.0
        try:
            cap = cv2.VideoCapture(str(info["path"]))
            if cap.isOpened():
                fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
                frames = cap.get(cv2.CAP_PROP_FRAME_COUNT)
                duration_sec = round(frames / fps, 2)
                cap.release()
        except Exception:
            pass
        return save_find_footage(
            environment=environment.upper(),
            filename=uploaded_file.name,
            file_path=str(info["path"]),
            file_size_mb=round(info["size_bytes"] / (1024 * 1024), 2),
            duration_sec=duration_sec,
            camera_id=camera_id,
        )

    from services.media.intake import ingest_evidence

    # Shared intake: chunked, hashed while written, published atomically (never overwrites), Gatekeeper-validated
    # (rejects are quarantined), INTAKE custody event with case=UNASSIGNED, examination queued with the hash.
    res = ingest_evidence(
        uploaded_file, "CCTV", f"FIND {environment} upload", unassigned=True,
        origin_ref=getattr(uploaded_file, "name", ""),
        dest=env_dir / f"{timestamp}_{clean_name}",
        quarantine_context=f"FIND {environment.upper()} upload",
        register_unassigned=_write_footage_row, record_id_key="footage_id",
        queue_examination=True, exam_context="FIND",
    )
    if res.status == "error" and res.error is not None:
        raise res.error
    if res.status != "stored" or res.record is None:
        note = f" The file was kept unchanged in quarantine as {Path(res.quarantined_path).name}." \
            if res.quarantined_path else ""
        raise ValueError(f"FIND upload rejected by Gatekeeper: {res.reason or res.message}{note}")
    return res.record


def save_uploaded_reference_image(uploaded_file, environment: str) -> str:
    """Save an optional reference photo of a target object."""
    FIND_REF_IMAGES_DIR.mkdir(parents=True, exist_ok=True)
    clean_name = re.sub(r'[^a-zA-Z0-9_\-\.]', '_', uploaded_file.name)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    from services.media.intake import ingest_evidence

    # Stored, hashed and Gatekeeper-checked as a photo; an INTAKE custody event (case=UNASSIGNED) is written.
    # It is a search input, not evidence: no source is registered and no examination is queued.
    res = ingest_evidence(
        uploaded_file, "Photo", "FIND reference image", unassigned=True,
        origin_ref=getattr(uploaded_file, "name", ""),
        dest=FIND_REF_IMAGES_DIR / f"REF_{environment.upper()}_{timestamp}_{clean_name}",
        quarantine_context=f"FIND {environment.upper()} reference image",
    )
    if res.status == "error" and res.error is not None:
        raise res.error
    if res.status != "stored":
        # A rejected image was moved unchanged to quarantine; the page's own image check then reports it
        # as invalid, so it is never used for similarity.
        logger.warning("FIND reference image rejected: %s", res.reason or res.message)
        return res.quarantined_path or res.stored_path
    return res.stored_path


def validate_footage_integrity(
    footage_id: str,
    expected_file_path: Optional[str] = None,
    expected_camera_id: Optional[str] = None,
    expected_filename: Optional[str] = None,
    tolerance_sec: float = 2.0,
) -> Tuple[bool, str, Dict[str, Any]]:
    """Validate source footage integrity prior to processing.

    Verifies:
    1. footage_id exists in find_footage repository (or source_videos as fallback).
    2. The underlying video file exists on disk and is non-empty.
    3. If expected_file_path provided, it matches the registered path.
    4. If expected_filename provided, it matches the registered filename.
    5. Opens video with cv2.VideoCapture, computing actual fps, frames, and duration.
    6. Verifies actual duration matches stored metadata within ±tolerance_sec.
    7. Verifies camera channel matches stored camera record if expected_camera_id provided.

    Returns:
        (is_valid: bool, error_message: str, footage_metadata: Dict[str, Any])
    """
    if not footage_id:
        return False, "Footage ID is required for source integrity verification.", {}

    rec = get_find_footage_by_id(footage_id)
    if not rec:
        rec = get_source_by_id(footage_id)
        if rec:
            rec = {
                "footage_id": rec.get("source_id", footage_id),
                "filename": rec.get("source_name") or rec.get("filename", ""),
                "file_path": rec.get("file_path", ""),
                "camera_id": rec.get("camera_id", ""),
                "duration_sec": rec.get("duration_seconds") or rec.get("duration_sec", 0.0),
                "file_size_mb": rec.get("file_size_mb", 0.0),
            }

    if not rec:
        return False, f"Footage ID '{footage_id}' was not found in database registry.", {}

    file_path = rec.get("file_path", "")
    if not file_path:
        return False, f"Footage record '{footage_id}' has no associated file path.", rec

    p = Path(file_path)
    if not p.exists():
        return False, f"Footage file does not exist on disk: {file_path}", rec

    if p.stat().st_size == 0:
        return False, f"Footage file on disk is empty (0 bytes): {file_path}", rec

    if expected_file_path:
        try:
            if p.resolve() != Path(expected_file_path).resolve():
                return False, f"File path mismatch for footage '{footage_id}': expected '{expected_file_path}', registry points to '{file_path}'.", rec
        except Exception:
            if str(p) != str(expected_file_path):
                return False, f"File path mismatch for footage '{footage_id}': expected '{expected_file_path}', registry points to '{file_path}'.", rec

    if expected_filename:
        reg_fn = Path(rec.get("filename", "")).name.lower()
        exp_fn = Path(expected_filename).name.lower()
        if reg_fn and exp_fn and reg_fn != exp_fn and (reg_fn not in exp_fn and exp_fn not in reg_fn):
            return False, f"Filename mismatch for footage '{footage_id}': expected '{expected_filename}', registry has '{rec.get('filename')}'.", rec

    cap = cv2.VideoCapture(str(p))
    if not cap.isOpened():
        return False, f"Unable to open video stream from file: {file_path}", rec

    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    cap.release()

    actual_duration = round(total_frames / fps, 2) if fps > 0 else 0.0
    stored_duration = float(rec.get("duration_sec") or 0.0)

    if stored_duration > 0 and abs(actual_duration - stored_duration) > tolerance_sec:
        return False, (
            f"Footage duration mismatch for '{rec.get('filename')}': stored duration is {stored_duration:.2f}s "
            f"but actual video stream duration is {actual_duration:.2f}s (tolerance: ±{tolerance_sec}s)."
        ), rec

    stored_camera = rec.get("camera_id")
    if expected_camera_id and stored_camera and stored_camera not in ("CAM-01", ""):
        if expected_camera_id != stored_camera:
            return False, (
                f"Camera channel mismatch for '{rec.get('filename')}': expected '{expected_camera_id}' "
                f"but footage is registered to camera '{stored_camera}'."
            ), rec

    meta = dict(rec)
    meta["actual_duration_sec"] = actual_duration
    meta["actual_total_frames"] = total_frames
    meta["actual_fps"] = fps
    return True, "", meta
    meta["actual_fps"] = fps
    return True, "", meta

CANDIDATE_EXACT_CLASS = "EXACT_CLASS"
CANDIDATE_VISUAL_CANDIDATE = "VISUAL_CANDIDATE"
CANDIDATE_PROXY_CLASS = "PROXY_CLASS"
CANDIDATE_UNCERTAIN = "UNCERTAIN"
CANDIDATE_NO_MATCH = "NO_MATCH"
CANDIDATE_UNSUPPORTED_CLASS = "UNSUPPORTED_CLASS"

# Exact 80 COCO class names supported by the installed YOLOv8n model (yolov8n.pt).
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

EXACT_QUERY_CLASSES = {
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
for _alias, _targets in EXACT_QUERY_CLASSES.items():
    for _cls in _targets:
        if _cls not in VALIDATED_COCO_CLASSES:
            raise ValueError(f"Unvalidated COCO class '{_cls}' in EXACT_QUERY_CLASSES['{_alias}']")

# Approximate proxy mappings (OPT-IN ONLY via allow_proxy=True; never used in default exact search).
PROXY_QUERY_MAPPINGS = {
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

# Retained for backward import inspection only; exact vs proxy routing uses EXACT_QUERY_CLASSES & PROXY_QUERY_MAPPINGS.
QUERY_CLASS_SYNONYMS = {
    **EXACT_QUERY_CLASSES,
    **PROXY_QUERY_MAPPINGS,
}


@dataclass
class ObjectAppearance:
    appearance_id: str
    search_id: str
    source_video_id: str
    camera_id: str
    frame_idx: int
    timestamp_sec: float
    object_class: str
    confidence: float
    bbox: List[int]
    tracking_id: str
    crop_path: str
    is_last_appearance: bool = False
    detector_confidence: float = 0.0
    similarity_score: Optional[float] = None
    similarity_method: str = ""
    candidate_type: str = CANDIDATE_UNCERTAIN
    match_limitations: List[str] = field(default_factory=list)
    review_status: str = "Pending"
    track_segment_id: str = "Untracked"
    match_reason: str = ""
    is_keyframe: bool = True
    keyframe_reason: str = ""
    detected_description: str = ""
    matching_attributes: List[str] = field(default_factory=list)
    spatial_evidence: str = ""
    attribute_score: Optional[float] = None
    spatial_score: Optional[float] = None
    relevance_score: Optional[float] = None


def _resolve_nlp_meta_write_path(search_id: str, crops_dir: Optional[Path | str] = None) -> Path:
    if crops_dir is not None:
        base = Path(crops_dir)
    else:
        from core import config as _cfg

        base = Path(_cfg.FIND_CROPS_DIR)
    base.mkdir(parents=True, exist_ok=True)
    safe_sid = "".join(c if c.isalnum() or c in "._-" else "_" for c in str(search_id or "search"))[:96] or "search"
    return base / f"{safe_sid}_nlp_meta.json"


def _save_find_nlp_metadata(
    search_id: str,
    payload: Dict[str, Any],
    *,
    crops_dir: Optional[Path | str] = None,
) -> Optional[Path]:
    try:
        path = _resolve_nlp_meta_write_path(search_id, crops_dir=crops_dir)
        tmp = path.with_name(path.name + ".tmp")
        tmp.write_text(json.dumps(payload, default=str, indent=2), encoding="utf-8")
        os.replace(tmp, path)
        return path
    except Exception as exc:
        logger.warning("Could not write FIND NLP metadata for %s: %s", search_id, exc)
        return None


def get_find_nlp_metadata(
    search_id: str,
    *,
    crops_dir: Optional[Path | str] = None,
    output_dir: Optional[Path | str] = None,
) -> Dict[str, Any]:
    """Load persisted search-level & per-appearance NLP metadata dynamically."""
    if not search_id:
        return {}
    from core import config as _cfg

    safe_sid = "".join(c if c.isalnum() or c in "._-" else "_" for c in str(search_id or "search"))[:96] or "search"
    candidates: List[Path] = []
    if crops_dir is not None:
        candidates.append(Path(crops_dir) / f"{safe_sid}_nlp_meta.json")
    if output_dir is not None:
        candidates.append(Path(output_dir) / "find_crops" / f"{safe_sid}_nlp_meta.json")
    candidates.append(Path(_cfg.OUTPUT_DIR) / "find_crops" / f"{safe_sid}_nlp_meta.json")
    candidates.append(Path(_cfg.FIND_CROPS_DIR) / f"{safe_sid}_nlp_meta.json")

    for p in candidates:
        if p.is_file():
            try:
                return json.loads(p.read_text(encoding="utf-8"))
            except Exception as exc:
                logger.debug("Unreadable FIND NLP metadata %s: %s", p, exc)
                return {}
    return {}


def get_find_appearances(
    search_id: str,
    output_dir: Optional[Path | str] = None,
    crops_dir: Optional[Path | str] = None,
) -> List[Dict[str, Any]]:
    """Retrieve stored appearances enriched with persisted NLP/reranker metadata."""
    rows = _db_get_find_appearances(search_id, output_dir=output_dir)
    nlp_meta = get_find_nlp_metadata(search_id, crops_dir=crops_dir, output_dir=output_dir)
    app_meta = nlp_meta.get("appearances_nlp") or {}
    for d in rows:
        ext = app_meta.get(d["appearance_id"], {})
        d["detected_description"] = ext.get("detected_description") or d.get("object_class", "")
        d["matching_attributes"] = ext.get("matching_attributes", [])
        d["spatial_evidence"] = ext.get("spatial_evidence", "")
        d["attribute_score"] = ext.get("attribute_score")
        d["spatial_score"] = ext.get("spatial_score")
        d["relevance_score"] = ext.get("relevance_score")
    return rows


DEFAULT_KEYFRAME_INTERVAL_FRAMES = 150
DEFAULT_BBOX_IOU_CHANGE_THRESHOLD = 0.75
DEFAULT_VISUAL_CHANGE_THRESHOLD = 0.85
DEFAULT_MAX_KEYFRAMES_PER_SEGMENT = 0  # 0 = unlimited


def _safe_crop_slug(value: Any, max_len: int = 32) -> str:
    cleaned = re.sub(r"[^A-Za-z0-9_-]", "_", str(value or "").strip())
    cleaned = re.sub(r"_+", "_", cleaned).strip("_")
    return (cleaned or "unknown")[:max_len]


def _build_crop_filename(
    search_id: str,
    footage_id: str,
    frame_idx: int,
    det_idx: int,
    cls_name: str,
    track_segment_id: str,
) -> str:
    """Build a deterministic, Windows-safe, collision-resistant crop filename."""
    s_id = _safe_crop_slug(search_id, max_len=36)
    f_id = _safe_crop_slug(footage_id, max_len=16)
    c_id = _safe_crop_slug(cls_name, max_len=24)
    t_id = _safe_crop_slug(track_segment_id or "Untracked", max_len=24)
    return f"{s_id}_{f_id}_f{int(frame_idx):06d}_d{int(det_idx):03d}_{c_id}_{t_id}.jpg"


def _normalize_query(query: str) -> str:
    """Lowercase, strip punctuation (preserving hyphens), and collapse whitespace."""
    return _nlp_normalize_query(query)


def _query_contains_term(normalized_query: str, term: str) -> bool:
    """Match whole tokens/phrases only so 'cupboard' never matches 'cup' or 'notebook' 'book'."""
    if not normalized_query or not term:
        return False
    norm_term = _normalize_query(term)
    if not norm_term:
        return False
    return bool(re.search(rf"(?<!\w){re.escape(norm_term)}(?!\w)", normalized_query))


def get_proxy_suggestions(query: str) -> List[str]:
    """Return optional proxy COCO classes for a query if any exist (never run without opt-in)."""
    norm_q = _normalize_query(query)
    hits = set()
    for keyword, mapped_classes in PROXY_QUERY_MAPPINGS.items():
        if _query_contains_term(norm_q, keyword):
            hits.update(c for c in mapped_classes if c in VALIDATED_COCO_CLASSES)
    return sorted(hits)


# Spelling, spacing and same-object variants, applied automatically (FND-QRY, 2026-11-29). Each names the
# same object the COCO class annotates; substitutes (a wallet is not a handbag) stay proxy-only.
QUERY_VARIANTS = {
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
for _variant, _cls in QUERY_VARIANTS.items():
    if _cls not in VALIDATED_COCO_CLASSES:
        raise ValueError(f"Unvalidated COCO class '{_cls}' in QUERY_VARIANTS['{_variant}']")

# Words that, right after an object word, make that word a modifier ("car keys", "laptop bag").
_COMPOUND_HEADS = {"keys", "key", "keyring", "case", "cover", "charger", "cable", "bag", "lock", "seat", "box",
                   "stand", "strap", "holder", "battery", "sticker", "pouch", "sleeve", "wallet", "card", "tag",
                   "glasses", "spectacles", "watch", "tablet", "passport"}


def _all_query_terms() -> Dict[str, List[str]]:
    terms = {k: list(v) for k, v in EXACT_QUERY_CLASSES.items()}
    for variant, cls in QUERY_VARIANTS.items():
        terms.setdefault(variant, [cls])
    return terms


def _object_words() -> set:
    words = set(_COMPOUND_HEADS)
    for term in list(_all_query_terms()) + list(PROXY_QUERY_MAPPINGS):
        words.update(term.split())
    return words


def _singular(token: str) -> str:
    if token.endswith("ies") and len(token) > 4:
        return token[:-3] + "y"
    if token.endswith("ches") or token.endswith("shes") or token.endswith("xes"):
        return token[:-2]
    if token.endswith("s") and not token.endswith("ss") and len(token) > 3:
        return token[:-1]
    return token


def _term_spans(norm_q: str, term: str) -> List[Tuple[int, int]]:
    norm_term = _normalize_query(term)
    if not norm_term:
        return []
    return [(m.start(), m.end()) for m in re.finditer(rf"(?<!\w){re.escape(norm_term)}(?!\w)", norm_q)]


def _head_hits(norm_q: str, terms: Dict[str, List[str]]) -> List[Tuple[str, List[str]]]:
    """Terms found as the head of a noun phrase; terms inside a longer match or used as a modifier are dropped."""
    found = [(s, e, t) for t in terms for s, e in _term_spans(norm_q, t)]
    found = [f for f in found if not any(o is not f and o[0] <= f[0] and f[1] <= o[1] and (o[1] - o[0]) > (f[1] - f[0])
                                         for o in found)]
    words = _object_words()
    hits = []
    for s, e, t in found:
        after = norm_q[e:].split()
        nxt = after[0] if after else ""
        if nxt and (nxt in words or _singular(nxt) in words) and not any(t2 for s2, e2, t2 in found if s2 > e):
            continue                                       # "car keys": car describes the object
        hits.append((t, terms[t]))
    return hits


def suggest_query_class(query: str) -> Optional[str]:
    """A close spelling match among supported names, offered to the user, never searched automatically."""
    import difflib

    norm_q = _normalize_query(query)
    names = sorted(set(_all_query_terms()))
    compact = {n.replace(" ", "").replace("-", ""): n for n in names}
    exact_terms = set(_all_query_terms())
    # Words that already are supported names were rejected on purpose (a modifier): never re-offer them.
    candidates = [norm_q] + [t for t in norm_q.split() if len(t) >= 5 and t not in exact_terms]
    for cand in candidates:
        key = cand.replace(" ", "").replace("-", "")
        if len(key) < 5:
            continue
        match = difflib.get_close_matches(key, list(compact), n=1, cutoff=0.85)
        if match:
            name = compact[match[0]]
            cls = (_all_query_terms().get(name) or [name])[0]
            return cls
    return None


def classify_query_mapping(query: str, allow_proxy: bool = False) -> Tuple[List[str], str, str]:
    """Return (target_classes, mapping_kind ['EXACT'|'PROXY'|'UNSUPPORTED_CLASS'], mapping_note)."""
    norm_q = _normalize_query(query)
    target_clause, rels, _clues = split_spatial_clauses(norm_q)
    check_q = target_clause if (rels or target_clause) else norm_q
    terms = _all_query_terms()
    hits = _head_hits(check_q, terms) if check_q else []
    if not hits and check_q:                               # plural or spacing forms: "backpacks", "back-pack"
        singular_q = " ".join(_singular(t) for t in check_q.split())
        hits = _head_hits(singular_q, terms)
    if not hits and check_q:
        compact_q = check_q.replace(" ", "").replace("-", "")
        hits = [(t, c) for t, c in terms.items() if compact_q and t.replace(" ", "").replace("-", "") == compact_q]

    exact_hits = sorted({c for _, classes in hits for c in classes if c in VALIDATED_COCO_CLASSES})
    if exact_hits:
        normalised = sorted({t for t, _ in hits if t in QUERY_VARIANTS})
        note = f"Direct COCO class match: {', '.join(exact_hits)}."
        if normalised:
            note += (" Query normalised (spelling, spacing or same-object name): "
                     + ", ".join(f"'{t}' -> {QUERY_VARIANTS[t]}" for t in normalised) + ".")
        return exact_hits, "EXACT", note

    if allow_proxy and check_q:
        proxy_hits = set()
        for keyword, mapped_classes in PROXY_QUERY_MAPPINGS.items():
            if _query_contains_term(check_q, keyword):
                proxy_hits.update(c for c in mapped_classes if c in VALIDATED_COCO_CLASSES)
        if proxy_hits:
            combined = sorted(proxy_hits)
            return (
                combined,
                "PROXY",
                f"Opt-in proxy mode: '{query}' is not a native YOLO COCO class; using approximate proxy classes "
                f"({', '.join(combined)}). Proxy matches do NOT prove the queried object was seen.",
            )

    note = f"Unsupported object class: '{query}'. The current {_detector_label()} COCO detector cannot directly detect '{query}'."
    modifiers = sorted({t for t in terms for _ in _term_spans(check_q, t)}) if check_q else []
    if modifiers:
        note += (f" ('{', '.join(modifiers)}' only describes the object here, so it was not searched on its own.)")
    suggestion = suggest_query_class(check_q or query)
    if suggestion:
        note += f" Did you mean '{suggestion}'?"
    return [], CANDIDATE_UNSUPPORTED_CLASS, note


def describe_query(query: str, allow_proxy: bool = False, allow_open_vocab: bool = False) -> Dict[str, Any]:
    """How FIND will read ``query``, for showing BEFORE a search runs (Stage H query preview).

    Wraps ``classify_query_mapping`` (the same function the search uses, so preview and search cannot
    disagree) and splits its result into parts: the COCO classes searched, the mapping kind, which spelling or
    same-object variants were applied, which object words were treated as modifiers and not searched, a close
    spelling suggestion (never searched automatically) and the opt-in proxy classes available.
    """
    norm_q = _normalize_query(query)
    target_clause, rels, _clues = split_spatial_clauses(norm_q)
    check_q = target_clause if (rels or target_clause) else norm_q
    classes, kind, note = classify_query_mapping(query, allow_proxy=allow_proxy)
    parsed = parse_find_query(query, allow_proxy=allow_proxy, allow_open_vocab=allow_open_vocab)
    if kind == CANDIDATE_UNSUPPORTED_CLASS and parsed.get("search_mode") == "open_vocab_attribute":
        kind = CANDIDATE_VISUAL_CANDIDATE
        note = parsed.get("mapping_note", note)

    singular_q = " ".join(_singular(t) for t in check_q.split()) if check_q else ""
    terms = _all_query_terms()
    searched_terms = [o for o in terms if any(c in classes for c in terms[o])
                      and (_term_spans(check_q, o) or _term_spans(singular_q, o))] if check_q else []
    normalised = [{"typed": v, "searched_as": QUERY_VARIANTS[v]} for v in searched_terms if v in QUERY_VARIANTS
                  and not any(o != v and _term_spans(o, v) for o in searched_terms)]   # "teddy" in "teddy bear"
    # Object words present but not searched ("car" in "car keys"); words inside a searched phrase
    # ("bear" in "teddy bear") are part of that name, not modifiers.
    modifiers = sorted(t for t in terms if _term_spans(check_q, t) and not any(c in classes for c in terms[t])
                       and not any(o != t and _term_spans(o, t) for o in searched_terms)) if check_q else []
    suggestion = suggest_query_class(check_q or query) if kind == CANDIDATE_UNSUPPORTED_CLASS else None
    proxies = get_proxy_suggestions(check_q or query) if kind == CANDIDATE_UNSUPPORTED_CLASS else []
    return {
        "query": query, "normalised_query": norm_q, "classes": list(classes), "kind": kind, "note": note,
        "searchable": bool(classes) or parsed.get("search_mode") == "open_vocab_attribute",
        "normalised": normalised, "modifiers": modifiers,
        "suggestion": suggestion, "proxy_classes_available": proxies, "proxy_mode": kind == "PROXY",
        "open_vocab_mode": parsed.get("search_mode") == "open_vocab_attribute",
        "anchor_classes": list(parsed.get("anchor_classes") or []),
        "attribute_proposal_classes": list(parsed.get("attribute_proposal_classes") or []),
        "parsed_query": parsed,
        "detector": f"{_detector_label()} (COCO, 80 classes)",
    }


def resolve_target_classes(query: str, allow_proxy: bool = False) -> List[str]:
    """Map natural language object query to validated detector classes (no fallback for unsupported queries)."""
    classes, _, _ = classify_query_mapping(query, allow_proxy=allow_proxy)
    return classes


class IntegrityBlockedError(ValueError):
    """Raised when FIND blocks a search due to a confirmed forensic integrity mismatch or quarantine."""


def check_find_forensic_integrity(footage_id: str, video_path: str = "") -> Dict[str, Any]:
    """Check forensic_store and Gatekeeper lifecycle for a FIND footage ID (never guesses by filename)."""
    if not footage_id:
        return {"blocked": False, "hash_status": "UNEXAMINED", "exam_id": None, "reason": "No footage_id provided."}

    try:
        from services.gatekeeper.gatekeeper import compute_sha256, escalate_hash_mismatch, get_lifecycle_state
        from storage import forensic_store

        lc = get_lifecycle_state(footage_id)
        if lc and lc.get("state") == "QUARANTINED":
            return {
                "blocked": True,
                "hash_status": "MISMATCH",
                "exam_id": None,
                "reason": f"Evidence '{footage_id}' is QUARANTINED ({lc.get('last_reason') or 'integrity failure'}).",
            }

        exams = forensic_store.list_examinations(context="FIND", context_ref=footage_id)
        if exams.empty:
            exams = forensic_store.list_examinations(context="INVESTIGATE", context_ref=footage_id)
        if exams.empty:
            return {
                "blocked": False,
                "hash_status": "UNEXAMINED",
                "exam_id": None,
                "reason": "No forensic examination recorded yet (unverified).",
            }

        for ex in exams.to_dict("records"):
            if ex.get("hash_status") == "MISMATCH":
                return {
                    "blocked": True,
                    "hash_status": "MISMATCH",
                    "exam_id": ex.get("exam_id"),
                    "reason": (
                        f"Forensic examination '{ex.get('exam_id')}' reported SHA-256 MISMATCH for '{footage_id}'; "
                        "FIND search is blocked."
                    ),
                }

        latest = exams.iloc[0].to_dict()
        exp_sha = str(latest.get("sha256_at_intake") or "").strip()
        if exp_sha and video_path and Path(video_path).is_file():
            actual_sha = compute_sha256(Path(video_path))
            if actual_sha.lower() != exp_sha.lower():
                escalate_hash_mismatch(
                    source_id=footage_id,
                    expected_sha256=exp_sha,
                    actual_sha256=actual_sha,
                    stage="FIND_PRE_SEARCH",
                    exam_id=str(latest.get("exam_id") or ""),
                    reason="FIND pre-search SHA-256 mismatch against intake examination hash.",
                )
                return {
                    "blocked": True,
                    "hash_status": "MISMATCH",
                    "exam_id": latest.get("exam_id"),
                    "reason": (
                        f"SHA-256 mismatch detected before FIND search (expected {exp_sha[:12]}..., "
                        f"actual {actual_sha[:12]}...); FIND search is blocked."
                    ),
                }
        return {
            "blocked": False,
            "hash_status": str(latest.get("hash_status") or "PENDING"),
            "exam_id": latest.get("exam_id"),
            "reason": "",
        }
    except Exception as exc:
        logger.warning("FIND forensic integrity check warning for %s: %s", footage_id, exc)
        return {"blocked": False, "hash_status": "UNVERIFIED", "exam_id": None, "reason": str(exc)}


def _bbox_iou(a: List[int], b: List[int]) -> float:
    ix = max(0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    if inter <= 0:
        return 0.0
    ua = max(1, (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter)
    return inter / ua


def search_object_in_video(
    video_path: str,
    source_video_id: str,
    camera_id: str,
    search_query: str,
    environment: str = "HOME",  # "HOME" (SHOP is Inactive / Coming Soon)
    session_id: Optional[str] = None,
    sample_every_n_frames: int = 5,
    min_confidence: float = 0.25,
    reference_image_path: Optional[str] = None,
    footage_id: Optional[str] = None,
    enforce_integrity: bool = True,
    expected_filename: Optional[str] = None,
    track_continuous: bool = False,
    progress_callback: Optional[Callable[[float, str], None]] = None,
    cancel_check: Optional[Callable[[], bool]] = None,
    max_frames: Optional[int] = None,
    allow_proxy: bool = False,
    keyframe_interval_frames: int = DEFAULT_KEYFRAME_INTERVAL_FRAMES,
    bbox_iou_threshold: float = DEFAULT_BBOX_IOU_CHANGE_THRESHOLD,
    visual_change_threshold: float = DEFAULT_VISUAL_CHANGE_THRESHOLD,
    max_keyframes_per_segment: int = DEFAULT_MAX_KEYFRAMES_PER_SEGMENT,
    motion_gating: bool = False,
    tracker: str = "bytetrack",
    allow_open_vocab: bool = False,
    search_mode: str = "auto",
    enable_nlp_rerank: bool = True,
    use_cache: Optional[bool] = None,
    use_osnet_ref: Optional[bool] = None,
    _captured_output_dir: Optional[Path] = None,
    _captured_crops_dir: Optional[Path] = None,
    _search_id_override: Optional[str] = None,
    _session_id_override: Optional[str] = None,
    _stage_callback: Optional[Callable[[str, int, Optional[int], int], None]] = None,
) -> Dict[str, Any]:
    """Analyze video frames to locate candidate appearances of the requested object.

    ``tracker`` picks one of the trackers bundled with Ultralytics (``yolo_detector.TRACKERS``); the default
    ByteTrack is what the FIND page uses. Other trackers exist for benchmarking (Stage H) and change track IDs.
    """
    if environment.upper() == "SHOP":
        raise ValueError("SHOP mode is Inactive / Coming Soon. Only HOME mode is active.")
    from services.detection.yolo_detector import TRACKERS as _TRACKERS

    if tracker not in _TRACKERS:
        raise ValueError(f"Unknown tracker '{tracker}'; choose one of {', '.join(_TRACKERS)}")
    target_footage_id = footage_id or source_video_id
    sub_filename = expected_filename or Path(video_path).name

    # STAGE 2 DIAGNOSTIC LOG: Submitted footage ID and filename
    logger.info(
        f"[FIND INTEGRITY PIPELINE - STAGE 2/5] Submitted Footage ID: '{target_footage_id}', "
        f"Submitted Filename: '{sub_filename}', Camera: '{camera_id}', Query: '{search_query}', Environment: '{environment}'"
    )

    if _stage_callback:
        try:
            _stage_callback("VALIDATING", 0, None, 0)
        except Exception:
            pass

    # Mandatory source-integrity validation
    meta: Dict[str, Any] = {}
    if enforce_integrity and target_footage_id:
        is_valid, err_msg, meta = validate_footage_integrity(
            footage_id=target_footage_id,
            expected_file_path=video_path,
            expected_camera_id=camera_id,
            expected_filename=expected_filename,
            tolerance_sec=2.0,
        )
        if not is_valid:
            logger.error(f"[FIND INTEGRITY FAILURE] Pre-flight validation failed: {err_msg}")
            raise ValueError(f"Mandatory Source Integrity Failure: {err_msg}")
        if meta.get("file_path"):
            video_path = meta["file_path"]
        if meta.get("camera_id"):
            camera_id = meta["camera_id"]

    vid_p = Path(video_path)
    if not vid_p.exists():
        logger.error(f"[FIND INTEGRITY FAILURE] Resolved physical file does not exist: {video_path}")
        raise FileNotFoundError(f"Video file not found: {video_path}")

    # Mandatory forensic integrity gate BEFORE opening video or initializing YOLO/ByteTrack
    forensic_gate = check_find_forensic_integrity(target_footage_id, str(vid_p))
    if forensic_gate.get("blocked"):
        logger.error(f"[FIND INTEGRITY BLOCKED] {forensic_gate['reason']}")
        raise IntegrityBlockedError(forensic_gate["reason"])

    # STAGE 3 DIAGNOSTIC LOG: Resolved physical file path
    logger.info(
        f"[FIND INTEGRITY PIPELINE - STAGE 3/5] Resolved Physical File Path: '{vid_p.resolve()}', "
        f"File Size: {vid_p.stat().st_size / (1024*1024):.2f} MB, Resolved Filename: '{vid_p.name}'"
    )

    # Preserve explicit environment camera ID and prevent generic downgrade
    if not camera_id or camera_id == "CAM-01":
        camera_id = "CAM-HOME-01"

    # Ensure active session
    if _session_id_override:
        session_id = _session_id_override
    elif not session_id:
        sess = create_find_session(environment, f"{environment} Search: {search_query}")
        session_id = sess["session_id"]

    search_id = _search_id_override or f"SRCH-{environment[:4]}-{datetime.now().strftime('%Y%m%d%H%M%S%f')}"
    if _captured_output_dir is not None:
        resolved_out_dir = Path(_captured_output_dir)
    else:
        from core import config as _cfg

        resolved_out_dir = Path(_cfg.OUTPUT_DIR)
    crops_dir = Path(_captured_crops_dir) if _captured_crops_dir is not None else (resolved_out_dir / "find_crops")
    eff_allow_proxy = bool(allow_proxy or search_mode == "proxy")
    eff_allow_open_vocab = bool(allow_open_vocab or search_mode == "open_vocab_attribute")
    parsed_query = parse_find_query(
        search_query,
        allow_proxy=eff_allow_proxy,
        allow_open_vocab=eff_allow_open_vocab,
    )
    eff_search_mode = parsed_query.get("search_mode", "unsupported")
    if eff_search_mode in ("exact", "proxy"):
        target_classes, mapping_kind, mapping_note = classify_query_mapping(search_query, allow_proxy=eff_allow_proxy)
    elif eff_search_mode == "open_vocab_attribute":
        target_classes = []
        mapping_kind = CANDIDATE_VISUAL_CANDIDATE
        mapping_note = parsed_query.get("mapping_note", "")
    else:
        target_classes, mapping_kind, mapping_note = classify_query_mapping(search_query, allow_proxy=eff_allow_proxy)
    suggested_proxies = get_proxy_suggestions(search_query)

    if eff_search_mode in ("unsupported", "empty") or (
        eff_search_mode != "open_vocab_attribute" and (mapping_kind == CANDIDATE_UNSUPPORTED_CLASS or not target_classes)
    ):
        final_recording_name = meta.get("filename") or vid_p.name
        unsupported_msg = (
            f"Unsupported object class: '{search_query}'. "
            f"The current {_detector_label()} COCO detector cannot directly detect this object, so no substitute detection was run."
        )
        _save_find_nlp_metadata(
            search_id,
            {
                "search_id": search_id,
                "search_mode": eff_search_mode,
                "parsed_query": parsed_query,
                "attribute_matches_summary": {},
                "rerank_summary": {"reranked": False, "reason": "unsupported_query"},
                "appearances_nlp": {},
            },
            crops_dir=crops_dir,
        )
        record_find_search(
            search_id=search_id,
            session_id=session_id,
            environment=environment,
            target_object_query=search_query,
            source_video_id=target_footage_id,
            camera_id=camera_id,
            total_appearances=0,
            first_seen_sec=None,
            last_seen_sec=None,
            reference_image_path=reference_image_path,
            recording_name=final_recording_name,
            start_sec=0.0,
            end_sec=float(meta.get("duration_sec") or 0.0),
            duration_sec=float(meta.get("duration_sec") or 0.0),
            analyzed_duration_sec=0.0,
            frames_analyzed=0,
            frames_total=int(meta.get("actual_total_frames") or 0),
            frames_skipped=0,
            analysis_status=CANDIDATE_UNSUPPORTED_CLASS,
            footage_id=target_footage_id,
            file_path=str(vid_p),
        )
        log_investigator_action(
            action="FIND_OBJECT_SEARCH_UNSUPPORTED",
            entity_type="FindSearch",
            entity_id=search_id,
            details=unsupported_msg,
        )
        return {
            "search_id": search_id,
            "session_id": session_id,
            "environment": environment,
            "target_classes": [],
            "mapping_kind": CANDIDATE_UNSUPPORTED_CLASS,
            "mapping_note": mapping_note,
            "suggested_proxy_classes": suggested_proxies,
            "overall_candidate_type": CANDIDATE_UNSUPPORTED_CLASS,
            "candidate_summary": {},
            "total_appearances": 0,
            "first_seen_sec": None,
            "last_seen_sec": None,
            "appearances": [],
            "ranked_appearances": [],
            "found": False,
            "status_message": unsupported_msg,
            "start_sec": 0.0,
            "end_sec": float(meta.get("duration_sec") or 0.0),
            "duration_sec": float(meta.get("duration_sec") or 0.0),
            "analyzed_duration_sec": 0.0,
            "frames_analyzed": 0,
            "frames_total": int(meta.get("actual_total_frames") or 0),
            "frames_skipped": 0,
            "analysis_status": CANDIDATE_UNSUPPORTED_CLASS,
            "camera_id": camera_id,
            "device_used": "N/A (unsupported query)",
            "source_video_name": final_recording_name,
            "recording_name": final_recording_name,
            "footage_id": target_footage_id,
            "file_path": str(vid_p),
            "reference_image_used": bool(reference_image_path),
            "reference_image_path": reference_image_path,
            "latest_appearance": None,
            "parsed_query": parsed_query,
            "attribute_matches_summary": {},
            "rerank_summary": {"reranked": False, "reason": "unsupported_query"},
            "search_mode": eff_search_mode,
            "cache_hit": False,
        }

    if cancel_check and cancel_check():
        final_recording_name = meta.get("filename") or vid_p.name
        cancel_msg = "Search CANCELLED before video decoding; 0 frames analyzed."
        record_find_search(
            search_id=search_id,
            session_id=session_id,
            environment=environment,
            target_object_query=search_query,
            source_video_id=target_footage_id,
            camera_id=camera_id,
            total_appearances=0,
            first_seen_sec=None,
            last_seen_sec=None,
            reference_image_path=reference_image_path,
            recording_name=final_recording_name,
            start_sec=0.0,
            end_sec=float(meta.get("duration_sec") or 0.0),
            duration_sec=float(meta.get("duration_sec") or 0.0),
            analyzed_duration_sec=0.0,
            frames_analyzed=0,
            frames_total=int(meta.get("actual_total_frames") or 0),
            frames_skipped=0,
            analysis_status="CANCELLED",
            footage_id=target_footage_id,
            file_path=str(vid_p),
        )
        log_investigator_action("FIND_OBJECT_SEARCH_CANCELLED", "FindSearch", search_id, cancel_msg)
        return {
            "search_id": search_id, "session_id": session_id, "environment": environment,
            "target_classes": target_classes, "mapping_kind": mapping_kind, "mapping_note": mapping_note,
            "overall_candidate_type": CANDIDATE_NO_MATCH, "candidate_summary": {}, "total_appearances": 0,
            "first_seen_sec": None, "last_seen_sec": None, "appearances": [], "found": False,
            "status_message": cancel_msg, "start_sec": 0.0, "end_sec": float(meta.get("duration_sec") or 0.0),
            "duration_sec": float(meta.get("duration_sec") or 0.0), "analyzed_duration_sec": 0.0,
            "frames_analyzed": 0, "frames_total": int(meta.get("actual_total_frames") or 0), "frames_skipped": 0,
            "analysis_status": "CANCELLED", "camera_id": camera_id, "device_used": "N/A (cancelled)",
            "source_video_name": final_recording_name, "recording_name": final_recording_name,
            "footage_id": target_footage_id, "file_path": str(vid_p),
            "reference_image_used": bool(reference_image_path), "reference_image_path": reference_image_path,
            "latest_appearance": None, "keyframes_saved": 0, "crops_skipped": 0, "track_segment_summaries": [],
        }

    cap = cv2.VideoCapture(str(vid_p))
    if not cap.isOpened():
        logger.error(f"[FIND INTEGRITY FAILURE] Could not open video file: {video_path}")
        raise ValueError(f"Could not open video file: {video_path}")

    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    if fps <= 0:
        fps = 25.0
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    total_duration_sec = round(total_frames / fps, 2) if fps > 0 else 0.0

    # STAGE 4 DIAGNOSTIC LOG: Actual video duration read by OpenCV
    logger.info(
        f"[FIND INTEGRITY PIPELINE - STAGE 4/5] Actual Video Duration read by OpenCV: {total_duration_sec:.2f}s "
        f"(FPS: {fps:.2f}, Total Frames: {total_frames})"
    )

    # Pre-flight agreement check: OpenCV duration vs registered duration
    if meta and meta.get("duration_sec"):
        reg_dur = float(meta["duration_sec"])
        if reg_dur > 0 and abs(total_duration_sec - reg_dur) > 2.0:
            cap.release()
            err_msg = (
                f"Resolved OpenCV video duration ({total_duration_sec:.2f}s) disagrees with registered "
                f"footage duration ({reg_dur:.2f}s) for footage ID '{target_footage_id}'."
            )
            logger.error(f"[FIND INTEGRITY FAILURE] {err_msg}")
            raise ValueError(f"Mandatory Source Integrity Failure: {err_msg}. Aborting detection.")

    # Load reference image if provided for visual verification
    ref_img = None
    if reference_image_path and Path(reference_image_path).exists():
        try:
            ref_img = cv2.imread(str(reference_image_path))
        except Exception as e:
            logger.warning(f"Could not load reference image for visual comparison: {e}")

    import torch

    crops_dir.mkdir(parents=True, exist_ok=True)

    # Always use a fresh YOLO instance so ByteTrack state never leaks between searches
    if cancel_check and cancel_check():
        cap.release()
        final_recording_name = meta.get("filename") or vid_p.name
        cancel_msg = "Search CANCELLED after video probe; 0 frames analyzed."
        record_find_search(
            search_id=search_id, session_id=session_id, environment=environment,
            target_object_query=search_query, source_video_id=target_footage_id, camera_id=camera_id,
            total_appearances=0, first_seen_sec=None, last_seen_sec=None,
            reference_image_path=reference_image_path, recording_name=final_recording_name,
            start_sec=0.0, end_sec=total_duration_sec, duration_sec=total_duration_sec,
            analyzed_duration_sec=0.0, frames_analyzed=0, frames_total=total_frames, frames_skipped=0,
            analysis_status="CANCELLED", footage_id=target_footage_id, file_path=str(vid_p),
        )
        log_investigator_action("FIND_OBJECT_SEARCH_CANCELLED", "FindSearch", search_id, cancel_msg)
        return {
            "search_id": search_id, "session_id": session_id, "environment": environment,
            "target_classes": target_classes, "mapping_kind": mapping_kind, "mapping_note": mapping_note,
            "overall_candidate_type": CANDIDATE_NO_MATCH, "candidate_summary": {}, "total_appearances": 0,
            "first_seen_sec": None, "last_seen_sec": None, "appearances": [], "found": False,
            "status_message": cancel_msg, "start_sec": 0.0,
            "end_sec": total_duration_sec, "duration_sec": total_duration_sec, "analyzed_duration_sec": 0.0,
            "frames_analyzed": 0, "frames_total": total_frames, "frames_skipped": 0,
            "analysis_status": "CANCELLED", "camera_id": camera_id, "device_used": "N/A (cancelled)",
            "source_video_name": final_recording_name, "recording_name": final_recording_name,
            "footage_id": target_footage_id, "file_path": str(vid_p),
            "reference_image_used": bool(reference_image_path), "reference_image_path": reference_image_path,
            "latest_appearance": None, "keyframes_saved": 0, "crops_skipped": 0, "track_segment_summaries": [],
        }

    if _stage_callback:
        try:
            _stage_callback("SCANNING", 0, total_frames if total_frames > 0 else None, 0)
        except Exception:
            pass

    sample_stride = max(1, int(sample_every_n_frames))
    wanted_targets = {c.lower() for c in target_classes}
    wanted_anchors = {c.lower() for c in (parsed_query.get("anchor_classes") or [])}
    wanted_proposals = (
        {c.lower() for c in (parsed_query.get("attribute_proposal_classes") or [])}
        if eff_search_mode == "open_vocab_attribute"
        else set()
    )
    is_open_vocab = (eff_search_mode == "open_vocab_attribute")
    use_nl_scoring = bool(enable_nlp_rerank and (parsed_query.get("is_descriptive_nl") or is_open_vocab))

    cache_enabled = (use_cache is True) or (use_cache is None and load_model is _REAL_LOAD_MODEL)
    cache_obj = FindDetectionCache(resolved_out_dir) if cache_enabled else None
    cache_key = (
        build_cache_key(
            vid_p,
            sample_every_n_frames=sample_stride,
            min_confidence=min_confidence,
            tracker=tracker,
            model_id=detector_name(),
            track_continuous=track_continuous,
            motion_gating=motion_gating,
            max_frames=max_frames,
        )
        if cache_obj is not None
        else None
    )
    cached_entry = cache_obj.get(cache_key) if (cache_obj is not None and cache_key is not None) else None
    cache_hit = cached_entry is not None
    cached_frames_map: Dict[str, List[Dict[str, Any]]] = cached_entry.get("frames", {}) if cache_hit else {}
    frames_to_cache: Dict[str, List[Dict[str, Any]]] = {}

    if cache_hit:
        model = None
        device, device_desc = ("cpu", f"Cache hit ({cached_entry.get('device_used', 'cached')})")
    else:
        model = load_model(fresh=True)
        device, device_desc = get_optimal_device()

    appearances: List[ObjectAppearance] = []
    frame_idx = 0
    frames_analyzed = 0
    frames_skipped = 0
    analysis_status = "COMPLETED"
    last_track_frame: Dict[str, int] = {}
    track_segment_num: Dict[str, int] = {}
    segment_states: Dict[str, Dict[str, Any]] = {}
    segment_summaries: Dict[str, Dict[str, Any]] = {}
    kf_interval = max(1, int(keyframe_interval_frames))
    iou_thresh = float(bbox_iou_threshold)
    vis_thresh = float(visual_change_threshold)
    max_kf_seg = max(0, int(max_keyframes_per_segment))
    from services.find.motion_gate import MotionGate

    motion_gate = MotionGate() if (motion_gating and not track_continuous) else None

    try:
        while True:
            if cancel_check and cancel_check():
                analysis_status = "CANCELLED"
                break
            if max_frames is not None and frame_idx >= max_frames:
                analysis_status = "PARTIAL_BOUNDED"
                break

            is_sampled_frame = (frame_idx % sample_stride == 0)

            if cache_hit:
                if not is_sampled_frame or (motion_gating and str(frame_idx) not in cached_frames_map):
                    if not cap.grab():
                        if total_frames > 0 and frame_idx < total_frames - 1 and analysis_status == "COMPLETED":
                            analysis_status = "INCOMPLETE"
                        break
                    frame_idx += 1
                    frames_skipped += 1
                    continue

                raw_dets = cached_frames_map.get(str(frame_idx), [])
                need_decode = is_open_vocab or any(
                    str(d.get("cls_name", "")).lower() in wanted_targets for d in raw_dets
                )
                if need_decode:
                    ret, frame = cap.read()
                else:
                    ret = cap.grab()
                    frame = None
                if not ret:
                    if total_frames > 0 and frame_idx < total_frames - 1 and analysis_status == "COMPLETED":
                        analysis_status = "INCOMPLETE"
                    break
                if cancel_check and cancel_check():
                    analysis_status = "CANCELLED"
                    break
            else:
                ret, frame = cap.read()
                if not ret:
                    if total_frames > 0 and frame_idx < total_frames - 1 and analysis_status == "COMPLETED":
                        analysis_status = "INCOMPLETE"
                    break

                if cancel_check and cancel_check():
                    analysis_status = "CANCELLED"
                    break

                if not track_continuous and not is_sampled_frame:
                    frame_idx += 1
                    frames_skipped += 1
                    continue

                if motion_gate is not None and motion_gate.unchanged(frame, frame_idx / fps):
                    frame_idx += 1
                    frames_skipped += 1
                    continue

                # Run YOLO with ByteTrack on this frame (continuous if track_continuous=True)
                configure_inference(model, device)
                results = model.track(frame, persist=True, device=device, verbose=False, tracker=f"{tracker}.yaml")
                if not is_sampled_frame:
                    frame_idx += 1
                    frames_skipped += 1
                    continue

                raw_dets = []
                if results and results[0].boxes is not None:
                    boxes = results[0].boxes
                    h_frame, w_frame = frame.shape[:2]
                    for idx in range(len(boxes)):
                        cls_id = int(boxes.cls[idx].item())
                        cls_name = model.names.get(cls_id, "unknown")
                        det_conf = float(boxes.conf[idx].item())
                        if det_conf < min_confidence:
                            continue
                        xyxy = boxes.xyxy[idx].tolist()
                        x1, y1, x2, y2 = [int(v) for v in xyxy]
                        x1, y1 = max(0, x1), max(0, y1)
                        x2, y2 = min(w_frame, x2), min(h_frame, y2)
                        track_id = "Untracked"
                        if boxes.id is not None and boxes.id[idx] is not None:
                            track_id = f"TRK-{int(boxes.id[idx].item())}"
                        raw_dets.append({
                            "cls_name": cls_name,
                            "det_conf": round(det_conf, 4),
                            "bbox": [x1, y1, x2, y2],
                            "track_id": track_id,
                        })
                if cache_obj is not None:
                    frames_to_cache[str(frame_idx)] = raw_dets

            frames_analyzed += 1
            ts_sec = round(frame_idx / fps, 2)
            if progress_callback and total_frames > 0:
                try:
                    progress_callback(min(1.0, frame_idx / total_frames), f"Frame {frame_idx}/{total_frames} ({ts_sec:.1f}s)")
                except Exception:
                    pass
            if _stage_callback and (frames_analyzed == 1 or frames_analyzed % 5 == 0):
                try:
                    _stage_callback("SCANNING", frames_analyzed, total_frames if total_frames > 0 else None, len(appearances))
                except Exception:
                    pass

            if frame is not None and (raw_dets or is_open_vocab):
                anchor_dets: List[Dict[str, Any]] = [
                    {
                        "class": d["cls_name"],
                        "conf": float(d["det_conf"]),
                        "bbox": list(d["bbox"]),
                        "track_id": d["track_id"],
                    }
                    for d in raw_dets
                    if str(d.get("cls_name", "")).lower() in wanted_anchors
                ]

                frame_candidates: List[Tuple[float, str, List[int], str, bool]] = []
                wanted_set = wanted_proposals if is_open_vocab else wanted_targets
                for d in raw_dets:
                    cls_name = str(d["cls_name"])
                    if cls_name.lower() not in wanted_set:
                        continue
                    frame_candidates.append((float(d["det_conf"]), cls_name, list(d["bbox"]), str(d["track_id"]), False))

                # Deduplicate overlapping boxes of the same class on the same frame
                frame_candidates.sort(key=lambda c: -c[0])
                kept_candidates: List[Tuple[float, str, List[int], str, bool]] = []
                for det_conf, cls_name, bbox, track_id, is_prop in frame_candidates:
                    if any(kc == cls_name and _bbox_iou(kb, bbox) > 0.80 for _, kc, kb, _, _ in kept_candidates):
                        continue
                    kept_candidates.append((det_conf, cls_name, bbox, track_id, is_prop))

                # Add attribute/spatial-guided region proposals in open-vocab mode
                if is_open_vocab:
                    proposals = propose_attribute_regions(frame, parsed_query, anchor_dets)
                    for prop in proposals:
                        pb = prop["bbox"]
                        if any(_bbox_iou(kb, pb) > 0.55 for _, _, kb, _, _ in kept_candidates):
                            continue
                        kept_candidates.append((
                            float(prop["proposal_score"]),
                            str(prop["object_class"]),
                            list(pb),
                            "Untracked",
                            True,
                        ))

                for det_idx, (det_conf, cls_name, bbox, track_id, is_prop) in enumerate(kept_candidates):
                    x1, y1, x2, y2 = bbox
                    crop = frame[y1:y2, x1:x2]

                    # Reference-image similarity kept strictly separate from detector confidence
                    sim_score: Optional[float] = None
                    sim_method = ""
                    if ref_img is not None and crop.size > 0:
                        raw_sim = compute_image_similarity(ref_img, crop)
                        if raw_sim is not None:
                            sim_score = round(float(raw_sim), 3)
                            sim_method = "HSV color histogram correlation (cv2.HISTCMP_CORREL)"

                    score_info: Optional[Dict[str, Any]] = None
                    if use_nl_scoring and crop.size > 0:
                        score_info = score_candidate(
                            frame,
                            bbox,
                            det_class=cls_name,
                            det_conf=det_conf,
                            parsed_query=parsed_query,
                            anchor_dets=anchor_dets,
                            sim_score=sim_score,
                            is_region_proposal=is_prop,
                        )
                        # Enforce attribute/spatial consistency gates for open-vocab candidates
                        if is_open_vocab and not is_prop:
                            if parsed_query.get("colors") and (score_info["color_score"] is None or score_info["color_score"] < 0.30):
                                continue
                            if wanted_anchors and (score_info["spatial_score"] is None or score_info["spatial_score"] < 0.25):
                                continue

                    # Track segment continuity tracking (computed BEFORE crop naming & keyframe decision)
                    if track_id != "Untracked":
                        prev_f = last_track_frame.get(track_id)
                        if prev_f is None:
                            track_segment_num[track_id] = 1
                        elif (not track_continuous and sample_stride > 1 and (frame_idx - prev_f) > 1):
                            track_segment_num[track_id] = track_segment_num.get(track_id, 1) + 1
                        elif (frame_idx - prev_f) > max(1, sample_stride):
                            track_segment_num[track_id] = track_segment_num.get(track_id, 1) + 1
                        last_track_frame[track_id] = frame_idx
                        track_segment_id = f"{track_id}-SEG{track_segment_num[track_id]}"
                    else:
                        track_segment_id = "Untracked"

                    crop_filename = _build_crop_filename(
                        search_id=search_id,
                        footage_id=target_footage_id,
                        frame_idx=frame_idx,
                        det_idx=det_idx,
                        cls_name=cls_name,
                        track_segment_id=track_segment_id,
                    )
                    candidate_crop_path = crops_dir / crop_filename

                    # Track-aware keyframe selection (never merges across different track_segment_ids)
                    is_keyframe = True
                    kf_reason = ""
                    saved_crop_path = ""
                    if crop.size == 0:
                        is_keyframe = False
                        kf_reason = "EMPTY_CROP"
                    elif track_segment_id == "Untracked":
                        is_keyframe = True
                        kf_reason = "UNTRACKED_DETECTION"
                    else:
                        seg_st = segment_states.get(track_segment_id)
                        if seg_st is None:
                            is_keyframe = True
                            kf_reason = "TRACK_SEGMENT_START"
                        elif max_kf_seg > 0 and seg_st["keyframes_saved"] >= max_kf_seg:
                            is_keyframe = False
                            kf_reason = "SEGMENT_CAP_DEFERRED"
                        elif (frame_idx - seg_st["last_kf_frame"]) >= kf_interval:
                            is_keyframe = True
                            kf_reason = "PERIODIC_INTERVAL"
                        elif _bbox_iou(bbox, seg_st["last_kf_bbox"]) < iou_thresh:
                            is_keyframe = True
                            kf_reason = "BBOX_MOVEMENT"
                        else:
                            vis_sim = compute_image_similarity(seg_st["last_kf_crop"], crop)
                            if vis_sim is not None and vis_sim < vis_thresh:
                                is_keyframe = True
                                kf_reason = "VISUAL_CHANGE"
                            else:
                                is_keyframe = False
                                kf_reason = "REDUNDANT_STATIONARY"

                    if is_keyframe and crop.size > 0:
                        if cv2.imwrite(str(candidate_crop_path), crop) and candidate_crop_path.is_file():
                            saved_crop_path = str(candidate_crop_path)
                        else:
                            is_keyframe = False
                            kf_reason = "WRITE_FAILED"

                    if track_segment_id != "Untracked":
                        seg_sum = segment_summaries.setdefault(track_segment_id, {
                            "track_id": track_id,
                            "track_segment_id": track_segment_id,
                            "object_class": cls_name,
                            "first_frame": frame_idx,
                            "last_frame": frame_idx,
                            "first_timestamp_sec": ts_sec,
                            "last_timestamp_sec": ts_sec,
                            "observation_count": 0,
                            "keyframes_saved": 0,
                        })
                        seg_sum["last_frame"] = frame_idx
                        seg_sum["last_timestamp_sec"] = ts_sec
                        seg_sum["observation_count"] += 1

                        if is_keyframe and saved_crop_path:
                            seg_sum["keyframes_saved"] += 1
                            segment_states[track_segment_id] = {
                                "last_kf_frame": frame_idx,
                                "last_kf_bbox": list(bbox),
                                "last_kf_crop": crop.copy(),
                                "keyframes_saved": seg_sum["keyframes_saved"],
                                "pending_last": None,
                            }
                        elif crop.size > 0:
                            seg_st = segment_states.setdefault(track_segment_id, {
                                "last_kf_frame": frame_idx,
                                "last_kf_bbox": list(bbox),
                                "last_kf_crop": crop.copy(),
                                "keyframes_saved": seg_sum["keyframes_saved"],
                                "pending_last": None,
                            })
                            seg_st["pending_last"] = (len(appearances), crop.copy(), candidate_crop_path)

                    # Honest candidate classification
                    limitations: List[str] = []
                    if not track_continuous and sample_stride > 1:
                        limitations.append(f"Sampled every {sample_stride} frames; tracker continuity is discontinuous across skipped frames.")
                    if (x2 - x1) < 32 or (y2 - y1) < 32:
                        limitations.append("Small bounding box (<32px); reduced visual reliability.")
                    if det_conf < 0.40 and not is_prop:
                        limitations.append(f"Low detector confidence ({det_conf:.0%}).")
                    if sim_method:
                        limitations.append("Reference similarity uses HSV color histogram only, not semantic recognition.")
                    if score_info and score_info.get("extra_limitations"):
                        limitations.extend(score_info["extra_limitations"])

                    rel_score = score_info["relevance_score"] if score_info else round(det_conf, 3)

                    if is_open_vocab:
                        limitations.insert(
                            0,
                            "Open-vocabulary attribute/spatial candidate (ESTIMATED heuristic match, not a verified COCO class detection).",
                        )
                        cand_type = CANDIDATE_VISUAL_CANDIDATE if rel_score >= 0.40 else CANDIDATE_UNCERTAIN
                        reason = (
                            f"Open-vocab visual candidate '{cls_name}' for '{search_query}' "
                            f"(relevance {rel_score:.0%}; {score_info['spatial_evidence'] if score_info else 'visual cues'})."
                        )
                    elif mapping_kind == "PROXY":
                        limitations.insert(0, mapping_note)
                        cand_type = CANDIDATE_UNCERTAIN if det_conf < 0.40 else CANDIDATE_PROXY_CLASS
                        reason = f"Proxy COCO class '{cls_name}' matched for query '{search_query}' (detector {det_conf:.0%})."
                    else:
                        if det_conf < 0.40:
                            cand_type = CANDIDATE_UNCERTAIN
                            reason = f"Low-confidence exact class '{cls_name}' detection ({det_conf:.0%})."
                        elif sim_score is not None and sim_score >= 0.55:
                            cand_type = CANDIDATE_VISUAL_CANDIDATE
                            reason = f"Exact class '{cls_name}' ({det_conf:.0%}) with HSV color similarity {sim_score:.0%}."
                        else:
                            cand_type = CANDIDATE_EXACT_CLASS
                            reason = f"Exact COCO class '{cls_name}' detection ({det_conf:.0%})."

                    app_id = f"{search_id}-A{len(appearances)+1:03d}"
                    appearances.append(
                        ObjectAppearance(
                            appearance_id=app_id,
                            search_id=search_id,
                            source_video_id=source_video_id,
                            camera_id=camera_id,
                            frame_idx=frame_idx,
                            timestamp_sec=ts_sec,
                            object_class=cls_name,
                            confidence=round(det_conf, 3),
                            bbox=[x1, y1, x2, y2],
                            tracking_id=track_id,
                            crop_path=saved_crop_path,
                            is_last_appearance=False,
                            detector_confidence=round(det_conf, 3),
                            similarity_score=sim_score,
                            similarity_method=sim_method,
                            candidate_type=cand_type,
                            match_limitations=limitations,
                            review_status="Pending",
                            track_segment_id=track_segment_id,
                            match_reason=reason,
                            is_keyframe=is_keyframe,
                            keyframe_reason=kf_reason,
                            detected_description=score_info["detected_description"] if score_info else cls_name,
                            matching_attributes=score_info["matching_attributes"] if score_info else [],
                            spatial_evidence=score_info["spatial_evidence"] if score_info else "",
                            attribute_score=score_info["attribute_score"] if score_info else None,
                            spatial_score=score_info["spatial_score"] if score_info else None,
                            relevance_score=rel_score,
                        )
                    )

            if device != "cpu" and frames_analyzed > 0 and frames_analyzed % 100 == 0:
                torch.cuda.empty_cache()
            if _stage_callback:
                try:
                    _stage_callback("SCANNING", frames_analyzed, total_frames if total_frames > 0 else None, len(appearances))
                except Exception:
                    pass
            frame_idx += 1
    except Exception as exc:
        from services import gpu_coordinator

        logger.error(f"Search interrupted by exception: {exc}")
        if gpu_coordinator.is_cuda_oom(exc):
            raise
        analysis_status = "INTERRUPTED"
    finally:
        cap.release()
        try:
            if model is not None:
                del model
        except Exception:
            pass
        from services import gpu_coordinator

        gpu_coordinator.release_cached_memory()

    analyzed_duration_sec = round(frame_idx / fps, 2) if fps > 0 else 0.0

    # Save frame detection cache on completed non-hit runs
    if cache_obj is not None and cache_key is not None and not cache_hit and analysis_status == "COMPLETED":
        try:
            cache_obj.put(
                cache_key,
                {
                    "version": 1,
                    "fps": fps,
                    "total_frames": total_frames,
                    "device_used": device_desc,
                    "frames": frames_to_cache,
                },
            )
        except Exception as exc:
            logger.debug("Could not persist FIND detection cache: %s", exc)

    if _stage_callback:
        try:
            _stage_callback("FLUSHING_KEYFRAMES", frames_analyzed, total_frames if total_frames > 0 else None, len(appearances))
        except Exception:
            pass

    # Flush final sighting crop for every track segment whose last sighting was deferred
    for seg_id, seg_st in segment_states.items():
        pending = seg_st.get("pending_last")
        if pending is not None:
            app_idx, pending_crop, pending_path = pending
            if pending_crop is not None and pending_crop.size > 0:
                if cv2.imwrite(str(pending_path), pending_crop) and pending_path.is_file():
                    appearances[app_idx].crop_path = str(pending_path)
                    appearances[app_idx].is_keyframe = True
                    appearances[app_idx].keyframe_reason = "TRACK_SEGMENT_END"
                    if seg_id in segment_summaries:
                        segment_summaries[seg_id]["keyframes_saved"] += 1

    # Ensure no broken crop reference is ever persisted
    for a in appearances:
        if a.crop_path and not Path(a.crop_path).is_file():
            a.crop_path = ""
            a.is_keyframe = False

    # Post-scan OSNet 512-d reference similarity (strictly after YOLO release & cache clear)
    run_osnet = (use_osnet_ref is True) or (
        use_osnet_ref is None and compute_image_similarity is _REAL_COMPUTE_IMAGE_SIMILARITY
    )
    osnet_used = False
    if run_osnet and ref_img is not None and appearances:
        crop_indices: List[int] = []
        crop_imgs: List[np.ndarray] = [ref_img]
        for idx_a, a in enumerate(appearances):
            if a.crop_path and Path(a.crop_path).is_file():
                im = cv2.imread(a.crop_path)
                if im is not None and im.size > 0:
                    crop_indices.append(idx_a)
                    crop_imgs.append(im)
        if len(crop_imgs) > 1:
            embs = compute_osnet_embeddings_batch(crop_imgs)
            if embs is not None and len(embs) == len(crop_imgs):
                osnet_used = True
                ref_emb = embs[0]
                for pos, idx_a in enumerate(crop_indices):
                    a = appearances[idx_a]
                    osnet_sim = float(max(0.0, min(1.0, float(np.dot(ref_emb, embs[pos + 1])))))
                    hsv_sim = float(a.similarity_score) if a.similarity_score is not None else 0.0
                    a.similarity_score = round(0.45 * hsv_sim + 0.55 * osnet_sim, 3)
                    a.similarity_method = "HSV histogram + OSNet-x1.0 embedding (post-scan)"
                    if a.relevance_score is not None:
                        a.relevance_score = round(min(1.0, 0.70 * a.relevance_score + 0.30 * a.similarity_score), 3)

    keyframes_saved = sum(1 for a in appearances if a.crop_path)
    crops_skipped = len(appearances) - keyframes_saved

    # Determine true chronological first/last appearances and overall candidate category
    first_seen = min((a.timestamp_sec for a in appearances), default=None)
    last_seen = max((a.timestamp_sec for a in appearances), default=None)
    cand_counts: Dict[str, int] = {}
    for a in appearances:
        cand_counts[a.candidate_type] = cand_counts.get(a.candidate_type, 0) + 1

    latest_chronological: Optional[ObjectAppearance] = None
    if appearances:
        latest_chronological = max(appearances, key=lambda a: (a.timestamp_sec, a.frame_idx))
        latest_chronological.is_last_appearance = True
        if cand_counts.get(CANDIDATE_VISUAL_CANDIDATE):
            overall_cand = CANDIDATE_VISUAL_CANDIDATE
            status_message = (
                f"Found {len(appearances)} candidate sighting(s) for '{search_query}' "
                f"(visual/attribute candidate; requires human review)."
            )
        elif cand_counts.get(CANDIDATE_EXACT_CLASS):
            overall_cand = CANDIDATE_EXACT_CLASS
            status_message = (
                f"Found {len(appearances)} exact-class candidate sighting(s) for '{search_query}' "
                f"(requires human verification)."
            )
        elif cand_counts.get(CANDIDATE_PROXY_CLASS):
            overall_cand = CANDIDATE_PROXY_CLASS
            status_message = (
                f"Found {len(appearances)} PROXY_CLASS candidate(s) ({', '.join(target_classes)}) for '{search_query}'. "
                f"NOT verified as '{search_query}'."
            )
        else:
            overall_cand = CANDIDATE_UNCERTAIN
            status_message = (
                f"Found {len(appearances)} UNCERTAIN candidate(s) for '{search_query}' "
                f"(low confidence or proxy match)."
            )
    else:
        overall_cand = CANDIDATE_NO_MATCH
        if analysis_status == "COMPLETED":
            status_message = (
                "No reliable matching detection was found in the analysed CCTV footage. "
                "Not seen since CCTV recording began."
            )
        else:
            status_message = (
                f"No reliable matching detection was found (Analysis Incomplete: {analysis_status}). "
                f"Only {frames_analyzed}/{total_frames} frames ({analyzed_duration_sec:.1f}s) were evaluated."
            )

    final_recording_name = meta.get("filename") or vid_p.name
    if analysis_status == "CANCELLED":
        status_message = (
            f"Search CANCELLED after {frames_analyzed} analyzed frame(s); "
            f"{len(appearances)} partial candidate(s) preserved (not a completed search)."
        )
    if motion_gate is not None:
        status_message += (f" Motion gating: {motion_gate.skipped} unchanged sampled frame(s) skipped, "
                           f"{motion_gate.analysed} analysed.")

    if _stage_callback:
        try:
            _stage_callback("PERSISTING", frames_analyzed, total_frames if total_frames > 0 else None, len(appearances))
        except Exception:
            pass

    # Persist in SQLite
    record_find_search(
        search_id=search_id,
        session_id=session_id,
        environment=environment,
        target_object_query=search_query,
        source_video_id=target_footage_id,
        camera_id=camera_id,
        total_appearances=len(appearances),
        first_seen_sec=first_seen,
        last_seen_sec=last_seen,
        reference_image_path=reference_image_path,
        recording_name=final_recording_name,
        start_sec=0.0,
        end_sec=total_duration_sec,
        duration_sec=total_duration_sec,
        analyzed_duration_sec=analyzed_duration_sec,
        frames_analyzed=frames_analyzed,
        frames_total=total_frames,
        frames_skipped=frames_skipped,
        analysis_status=analysis_status,
        footage_id=target_footage_id,
        file_path=str(vid_p),
    )

    # STAGE 5 DIAGNOSTIC LOG: Search session persisted footage ID
    logger.info(
        f"[FIND INTEGRITY PIPELINE - STAGE 5/5] Search Session Persisted: Search ID: '{search_id}', "
        f"Footage ID: '{target_footage_id}', Recording Name: '{final_recording_name}', Duration: {total_duration_sec:.2f}s"
    )

    def _app_to_dict(a: ObjectAppearance) -> Dict[str, Any]:
        d = asdict(a)
        d["bbox_json"] = json.dumps(d.pop("bbox"))
        return d

    chronological_dicts = [_app_to_dict(a) for a in appearances]
    ranked_dicts = sorted(
        chronological_dicts,
        key=lambda d: (
            -(d.get("relevance_score") if d.get("relevance_score") is not None else d.get("detector_confidence", 0.0)),
            -float(d.get("detector_confidence", 0.0)),
            float(d.get("timestamp_sec", 0.0)),
        ),
    )
    output_appearances = ranked_dicts if (use_nl_scoring or is_open_vocab) else chronological_dicts

    attribute_matches_summary = {
        "total_candidates": len(appearances),
        "with_attribute_match": sum(1 for a in appearances if (a.attribute_score or 0.0) >= 0.45),
        "with_spatial_match": sum(1 for a in appearances if (a.spatial_score or 0.0) >= 0.45),
        "top_relevance_score": ranked_dicts[0].get("relevance_score") if ranked_dicts else None,
    }
    rerank_summary = {
        "reranked": bool(use_nl_scoring or is_open_vocab or osnet_used),
        "search_mode": eff_search_mode,
        "cache_hit": cache_hit,
        "osnet_used": osnet_used,
        "anchor_classes": list(parsed_query.get("anchor_classes") or []),
    }

    _save_find_nlp_metadata(
        search_id,
        {
            "search_id": search_id,
            "search_mode": eff_search_mode,
            "parsed_query": parsed_query,
            "attribute_matches_summary": attribute_matches_summary,
            "rerank_summary": rerank_summary,
            "appearances_nlp": {
                d["appearance_id"]: {
                    "detected_description": d.get("detected_description", ""),
                    "matching_attributes": d.get("matching_attributes", []),
                    "spatial_evidence": d.get("spatial_evidence", ""),
                    "attribute_score": d.get("attribute_score"),
                    "spatial_score": d.get("spatial_score"),
                    "relevance_score": d.get("relevance_score"),
                }
                for d in chronological_dicts
            },
        },
        crops_dir=crops_dir,
    )

    record_find_appearances(chronological_dicts, output_dir=resolved_out_dir)

    log_investigator_action(
        action="FIND_OBJECT_SEARCH_CANCELLED" if analysis_status == "CANCELLED" else "FIND_OBJECT_SEARCH_COMPLETED",
        entity_type="FindSearch",
        entity_id=search_id,
        details=f"Query '{search_query}' in {environment}: {len(appearances)} candidates ({overall_cand}). {status_message}",
    )

    latest_dict = _app_to_dict(latest_chronological) if latest_chronological is not None else None

    return {
        "search_id": search_id,
        "session_id": session_id,
        "environment": environment,
        "target_classes": target_classes,
        "mapping_kind": mapping_kind,
        "mapping_note": mapping_note,
        "overall_candidate_type": overall_cand,
        "candidate_summary": cand_counts,
        "total_appearances": len(appearances),
        "first_seen_sec": first_seen,
        "last_seen_sec": last_seen,
        "appearances": output_appearances,
        "ranked_appearances": ranked_dicts,
        "found": len(appearances) > 0 and analysis_status != "CANCELLED",
        "status_message": status_message,
        "start_sec": 0.0,
        "end_sec": total_duration_sec,
        "duration_sec": total_duration_sec,
        "analyzed_duration_sec": analyzed_duration_sec,
        "frames_analyzed": frames_analyzed,
        "frames_total": total_frames,
        "frames_skipped": frames_skipped,
        "frames_skipped_unchanged": motion_gate.skipped if motion_gate is not None else 0,
        "motion_gating": motion_gate is not None,
        "analysis_status": analysis_status,
        "camera_id": camera_id,
        "device_used": device_desc,
        "source_video_name": final_recording_name,
        "recording_name": final_recording_name,
        "footage_id": target_footage_id,
        "file_path": str(vid_p),
        "reference_image_used": bool(ref_img is not None),
        "reference_image_path": reference_image_path,
        "latest_appearance": latest_dict,
        "keyframes_saved": keyframes_saved,
        "crops_skipped": crops_skipped,
        "track_segment_summaries": list(segment_summaries.values()),
        "parsed_query": parsed_query,
        "attribute_matches_summary": attribute_matches_summary,
        "rerank_summary": rerank_summary,
        "search_mode": eff_search_mode,
        "cache_hit": cache_hit,
    }


def build_find_evidence_graph(search_id: str) -> nx.DiGraph:
    """Construct an isolated interactive NetworkX graph strictly for the given FIND search."""
    appearances = get_find_appearances(search_id)
    G = nx.DiGraph()

    if not appearances:
        return G

    # Root Target Object Node
    obj_class = appearances[0]["object_class"]
    root_node = f"obj:{search_id}"
    G.add_node(
        root_node,
        label=f"Target: {obj_class.upper()}",
        type="TARGET_OBJECT",
        color="#38bdf8",
        size=26,
    )

    # Add Camera Node
    cam_id = appearances[0]["camera_id"]
    cam_node = f"cam:{cam_id}"
    G.add_node(cam_node, label=f"Camera {cam_id}", type="CAMERA", color="#a855f7", size=22)

    for a in appearances:
        app_node = f"app:{a['appearance_id']}"
        is_last = bool(a.get("is_last_appearance", 0))
        color = "#ef4444" if is_last else "#10b981"
        label = f"LAST SEEN ({a['timestamp_sec']:.1f}s)" if is_last else f"Seen at {a['timestamp_sec']:.1f}s"

        G.add_node(
            app_node,
            label=label,
            type="LAST_APPEARANCE" if is_last else "APPEARANCE",
            timestamp_sec=a["timestamp_sec"],
            crop_path=a.get("crop_path", ""),
            confidence=a["confidence"],
            color=color,
            size=22 if is_last else 16,
        )

        G.add_edge(root_node, app_node, relation="APPEARED_AT", timestamp=a["timestamp_sec"])
        G.add_edge(app_node, cam_node, relation="CAPTURED_BY")

    # FND-OCC: fragments that may be one object seen with a gap (ESTIMATED, never a confirmed identity).
    from services.find.track_continuity import link_track_fragments

    for link in link_track_fragments(appearances)["links"]:
        u, v = f"app:{link['from_appearance']}", f"app:{link['to_appearance']}"
        if u in G and v in G:
            G.add_edge(u, v, relation="POSSIBLY_CONTINUES", epistemic="ESTIMATED", gap_s=link["gap_s"],
                       shift_diagonals=link["shift_diagonals"], dashes=True)

    return G


# ---------------------------------------------------------------------------
# Stage A/B: Dedicated FIND Background Worker, State Machine & Cancellation
# ---------------------------------------------------------------------------
class DuplicateFindJobError(ValueError):
    """Raised when an identical FIND search is already QUEUED, RUNNING, or CANCELLING."""


class InvalidJobTransitionError(ValueError):
    """Raised when an invalid or post-terminal state transition is requested."""


JOB_QUEUED = "QUEUED"
JOB_RUNNING = "RUNNING"
JOB_CANCELLING = "CANCELLING"
JOB_CANCELLED = "CANCELLED"
JOB_COMPLETED = "COMPLETED"
JOB_FAILED = "FAILED"
JOB_UNSUPPORTED_CLASS = "UNSUPPORTED_CLASS"
# Found after a restart: the server process that ran the job stopped before the job finished.
# Only list_find_job_history() assigns it, to a job's status file; no running job moves into it.
JOB_INTERRUPTED = "INTERRUPTED"

TERMINAL_JOB_STATES = frozenset({JOB_CANCELLED, JOB_COMPLETED, JOB_FAILED, JOB_UNSUPPORTED_CLASS,
                                 JOB_INTERRUPTED})
ACTIVE_JOB_STATES = frozenset({JOB_QUEUED, JOB_RUNNING, JOB_CANCELLING})
# Outcomes the worker may still record after a cancel request, when the search had already
# finished and been persisted before the request took effect. Not available to other callers.
LATE_CANCEL_OUTCOMES = frozenset({JOB_COMPLETED, JOB_UNSUPPORTED_CLASS})
FINISHED_JOBS_KEPT = 100  # finished jobs kept in memory for status display; results stay in the database

VALID_JOB_TRANSITIONS: Dict[str, frozenset] = {
    JOB_QUEUED: frozenset({JOB_RUNNING, JOB_CANCELLING, JOB_CANCELLED, JOB_FAILED}),
    JOB_RUNNING: frozenset({JOB_CANCELLING, JOB_COMPLETED, JOB_FAILED, JOB_UNSUPPORTED_CLASS}),
    JOB_CANCELLING: frozenset({JOB_CANCELLED, JOB_FAILED}),
    JOB_CANCELLED: frozenset(),
    JOB_COMPLETED: frozenset(),
    JOB_FAILED: frozenset(),
    JOB_UNSUPPORTED_CLASS: frozenset(),
    JOB_INTERRUPTED: frozenset(),
}

# FND-A3: each job keeps a small status file, so that after a restart the FIND page can still say
# which searches never finished. Files are written atomically and never deleted.
JOB_RECORD_DIRNAME = "find_jobs"
JOB_HISTORY_SHOWN = 50
INTERRUPTED_MESSAGE = ("The server stopped before this search finished, so its results may be missing or "
                       "incomplete. Run the search again.")
_JOB_RECORD_FIELDS = ("search_id", "session_id", "environment", "footage_id", "search_query", "status", "stage",
                      "frames_analyzed", "frames_total", "detections_so_far", "submitted_at", "updated_at",
                      "started_at", "finished_at", "error", "cancel_requested_late")
_PROCESS_IDENTITY: Dict[str, Any] = {}


def _process_identity() -> Dict[str, Any]:
    """PID and start time of this server process (the PID alone can be reused after a restart)."""
    if not _PROCESS_IDENTITY:
        try:
            import psutil

            me = psutil.Process()
            _PROCESS_IDENTITY.update(pid=me.pid, process_started=me.create_time())
        except Exception:  # psutil missing or refused: the owner cannot be confirmed later
            _PROCESS_IDENTITY.update(pid=os.getpid(), process_started=None)
    return dict(_PROCESS_IDENTITY)


def _owner_still_running(record: Dict[str, Any]) -> bool:
    try:
        import psutil

        started = psutil.Process(int(record.get("pid"))).create_time()
        return abs(started - float(record.get("process_started"))) < 1.0
    except Exception:  # no such process, no start time recorded, or psutil unavailable
        return False


def _write_json_atomic(path: Path, data: Dict[str, Any]) -> None:
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(data, default=str, indent=1), encoding="utf-8")
    os.replace(tmp, path)


def _write_job_record_locked(job: Dict[str, Any]) -> None:
    """Save the job's current state to its status file. A write failure never stops the search."""
    folder = job.get("_record_dir")
    if not folder or not job.get("search_id"):
        return
    record = {k: job.get(k) for k in _JOB_RECORD_FIELDS}
    record.update(_process_identity())
    try:
        Path(folder).mkdir(parents=True, exist_ok=True)
        _write_json_atomic(Path(folder) / f"{job['search_id']}.json", record)
    except OSError as exc:
        logger.warning("FIND job status file not written for %s: %s", job.get("search_id"), exc)


def list_find_job_history(environment: Optional[str] = None, output_dir: Optional[Path] = None,
                          limit: int = JOB_HISTORY_SHOWN) -> List[Dict[str, Any]]:
    """Recent FIND jobs from their status files, newest first, including earlier server runs.

    A job still QUEUED, RUNNING or CANCELLING in its file, whose server process is no longer
    running, is reported as INTERRUPTED and its file is updated to say so. Results themselves are
    in the database; these files hold status only.
    """
    from core import config as _cfg

    folder = Path(output_dir or _cfg.OUTPUT_DIR) / JOB_RECORD_DIRNAME
    if not folder.is_dir():
        return []
    rows: List[Dict[str, Any]] = []
    for path in sorted(folder.glob("SRCH-*.json"), reverse=True):
        try:
            record = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue
        if environment and record.get("environment") != environment.upper():
            continue
        if record.get("status") in ACTIVE_JOB_STATES:
            with _FIND_LOCK:
                live_here = record.get("search_id") in _FIND_JOBS
            if not live_here and not _owner_still_running(record):
                record.update(status=JOB_INTERRUPTED, stage=JOB_INTERRUPTED, error=INTERRUPTED_MESSAGE,
                              interrupted_found_at=datetime.now().isoformat(timespec="seconds"))
                try:
                    _write_json_atomic(path, record)
                except OSError as exc:
                    logger.warning("Could not mark %s as interrupted: %s", path.name, exc)
        rows.append({k: v for k, v in record.items() if k not in ("pid", "process_started")})
        if len(rows) >= limit:
            break
    return rows


@dataclass(frozen=True)
class FindExecutionContext:
    """Immutable snapshot of database, output, and search targets captured at submission time."""
    search_id: str
    session_id: str
    master_db_path: Path
    output_dir: Path
    crops_dir: Path
    video_path: Path
    source_video_id: str
    footage_id: str
    camera_id: str
    search_query: str
    environment: str
    target_classes: Tuple[str, ...]
    mapping_kind: str
    mapping_note: str
    sample_every_n_frames: int = 5
    min_confidence: float = 0.25
    reference_image_path: Optional[str] = None
    enforce_integrity: bool = True
    expected_filename: Optional[str] = None
    track_continuous: bool = False
    max_frames: Optional[int] = None
    allow_proxy: bool = False
    keyframe_interval_frames: int = DEFAULT_KEYFRAME_INTERVAL_FRAMES
    bbox_iou_threshold: float = DEFAULT_BBOX_IOU_CHANGE_THRESHOLD
    visual_change_threshold: float = DEFAULT_VISUAL_CHANGE_THRESHOLD
    max_keyframes_per_segment: int = DEFAULT_MAX_KEYFRAMES_PER_SEGMENT
    motion_gating: bool = False
    allow_open_vocab: bool = False
    search_mode: str = "auto"
    enable_nlp_rerank: bool = True


_FIND_EXECUTOR = ThreadPoolExecutor(max_workers=1, thread_name_prefix="find_search")
_FIND_LOCK = threading.Lock()
_FIND_FUTURES: Dict[str, Any] = {}
_FIND_JOBS: Dict[str, Dict[str, Any]] = {}
_FIND_CANCEL_EVENTS: Dict[str, threading.Event] = {}
_FIND_WORKER_ERRORS: List[Tuple[str, str]] = []


def _transition_job_locked(job: Dict[str, Any], new_status: str) -> None:
    cur = str(job.get("status") or "")
    if cur == new_status:
        return
    allowed = VALID_JOB_TRANSITIONS.get(cur, frozenset())
    if new_status not in allowed:
        raise InvalidJobTransitionError(f"Invalid FIND job transition: {cur} -> {new_status}")
    job["status"] = new_status
    job["updated_at"] = datetime.now().isoformat(timespec="seconds")


def _finish_after_late_cancel_locked(job: Dict[str, Any], outcome: str) -> None:
    """CANCELLING -> COMPLETED/UNSUPPORTED_CLASS, only for a search that finished before the cancel took effect."""
    if job.get("status") != JOB_CANCELLING or outcome not in LATE_CANCEL_OUTCOMES:
        raise InvalidJobTransitionError(f"Invalid late-cancel resolution: {job.get('status')} -> {outcome}")
    job["status"] = outcome
    job["cancel_requested_late"] = True
    job["updated_at"] = datetime.now().isoformat(timespec="seconds")


def _prune_finished_jobs_locked(keep: int = FINISHED_JOBS_KEPT) -> None:
    """Bound memory: forget the oldest finished jobs (their records remain in the database)."""
    finished = [jid for jid, j in _FIND_JOBS.items() if j.get("status") in TERMINAL_JOB_STATES]
    for jid in finished[: max(0, len(finished) - keep)]:
        _FIND_JOBS.pop(jid, None)
        _FIND_CANCEL_EVENTS.pop(jid, None)
        fut = _FIND_FUTURES.get(jid)
        if fut is not None and fut.done():
            _FIND_FUTURES.pop(jid, None)


def transition_find_job_state(search_id: str, new_status: str) -> str:
    """Thread-safe validated state transition helper."""
    with _FIND_LOCK:
        job = _FIND_JOBS.get(search_id)
        if job is None:
            raise KeyError(f"Unknown FIND job: {search_id}")
        _transition_job_locked(job, new_status)
        return str(job["status"])


def _compute_progress_pct(status: str, frames_analyzed: int, frames_total: Optional[int], sample_stride: int = 1) -> Optional[float]:
    if status in (JOB_COMPLETED, JOB_UNSUPPORTED_CLASS):
        return 100.0
    if not frames_total or frames_total <= 0:
        return None
    if status == JOB_QUEUED:
        return 0.0
    est_total = max(1, (frames_total + max(1, sample_stride) - 1) // max(1, sample_stride))
    return round(min(99.0, (max(0, frames_analyzed) / est_total) * 100.0), 1)


def _snapshot_job_locked(job: Dict[str, Any]) -> Dict[str, Any]:
    snap = dict(job)
    status = str(snap.get("status") or JOB_QUEUED)
    started_m = snap.pop("_started_monotonic", None)
    snap.pop("_record_dir", None)
    finished_m = snap.pop("_finished_monotonic", None)
    stride = int(snap.pop("_sample_stride", 5) or 5)
    if started_m is None:
        elapsed = 0.0
    elif finished_m is not None:
        elapsed = round(max(0.0, finished_m - started_m), 2)
    else:
        elapsed = round(max(0.0, time.monotonic() - started_m), 2)
    frames_analyzed = int(snap.get("frames_analyzed") or 0)
    frames_total = snap.get("frames_total")
    if frames_total is not None and int(frames_total) <= 0:
        frames_total = None
    snap["frames_total"] = frames_total
    snap["elapsed_sec"] = elapsed
    snap["progress_pct"] = _compute_progress_pct(status, frames_analyzed, frames_total, stride)
    snap["cancellable"] = status in (JOB_QUEUED, JOB_RUNNING)
    snap["error_message"] = snap.get("error")
    if isinstance(snap.get("result"), dict):
        snap["result"] = dict(snap["result"])
    return snap


def get_find_worker_errors() -> List[Tuple[str, str]]:
    """Return recorded (search_id, error_message) pairs from failed FIND worker jobs."""
    with _FIND_LOCK:
        return list(_FIND_WORKER_ERRORS)


def clear_find_worker_errors() -> None:
    with _FIND_LOCK:
        _FIND_WORKER_ERRORS.clear()


def get_find_job_status(search_id: str) -> Optional[Dict[str, Any]]:
    """Return a safe, immutable-snapshot copy of a FIND background job's status and progress."""
    if not search_id:
        return None
    with _FIND_LOCK:
        job = _FIND_JOBS.get(search_id)
        return _snapshot_job_locked(job) if job is not None else None


def get_find_job_progress(search_id: str) -> Optional[Dict[str, Any]]:
    """Return the structured Stage B progress payload for a FIND job."""
    snap = get_find_job_status(search_id)
    if snap is None:
        return None
    return {
        "search_id": snap["search_id"],
        "status": snap["status"],
        "stage": snap["stage"],
        "frames_analyzed": snap["frames_analyzed"],
        "frames_total": snap["frames_total"],
        "progress_pct": snap["progress_pct"],
        "detections_so_far": snap["detections_so_far"],
        "elapsed_sec": snap["elapsed_sec"],
        "cancellable": snap["cancellable"],
        "error_message": snap["error_message"],
        "updated_at": snap["updated_at"],
    }


def get_active_find_job(environment: Optional[str] = None) -> Optional[Dict[str, Any]]:
    """Return the currently QUEUED, RUNNING, or CANCELLING FIND job."""
    with _FIND_LOCK:
        for job in _FIND_JOBS.values():
            if job.get("status") in ACTIVE_JOB_STATES:
                if environment is None or job.get("environment") == environment.upper():
                    return _snapshot_job_locked(job)
    return None


def cancel_find_search(search_id: str) -> Dict[str, Any]:
    """Request cooperative cancellation for an active FIND search job."""
    with _FIND_LOCK:
        job = _FIND_JOBS.get(search_id)
        if job is None:
            return {"search_id": search_id, "accepted": False, "status": None, "reason": "Job not found."}
        cur = str(job.get("status") or "")
        if cur in TERMINAL_JOB_STATES:
            return {
                "search_id": search_id,
                "accepted": False,
                "status": cur,
                "reason": f"Job already in terminal state '{cur}'.",
            }
        ev = _FIND_CANCEL_EVENTS.get(search_id)
        if ev is not None:
            ev.set()
        if cur in (JOB_QUEUED, JOB_RUNNING):
            _transition_job_locked(job, JOB_CANCELLING)
            _write_job_record_locked(job)
        return {
            "search_id": search_id,
            "accepted": True,
            "status": str(job["status"]),
            "reason": "Cooperative cancellation requested.",
        }


def _execute_find_job(ctx: FindExecutionContext) -> None:
    from storage import db_manager

    with _FIND_LOCK:
        cancel_ev = _FIND_CANCEL_EVENTS.setdefault(ctx.search_id, threading.Event())
        job = _FIND_JOBS.get(ctx.search_id)
        if job is not None:
            job["_started_monotonic"] = time.monotonic()
            job["started_at"] = datetime.now().isoformat(timespec="seconds")
            if job.get("status") == JOB_QUEUED:
                _transition_job_locked(job, JOB_CANCELLING if cancel_ev.is_set() else JOB_RUNNING)
            _write_job_record_locked(job)

    def _record_failure(msg: str) -> None:
        logger.error("FIND worker job %s failed: %s", ctx.search_id, msg)
        with _FIND_LOCK:
            j = _FIND_JOBS.get(ctx.search_id)
            if j is not None:
                if j.get("status") not in TERMINAL_JOB_STATES:
                    _transition_job_locked(j, JOB_FAILED)
                j["stage"] = JOB_FAILED
                j["error"] = msg
                j["finished_at"] = datetime.now().isoformat(timespec="seconds")
                j["_finished_monotonic"] = time.monotonic()
                _write_job_record_locked(j)
            _FIND_WORKER_ERRORS.append((ctx.search_id, msg))

    def _stage_cb(stage: str, frames_analyzed: int, frames_total: Optional[int], detections_so_far: int) -> None:
        with _FIND_LOCK:
            j = _FIND_JOBS.get(ctx.search_id)
            if j is not None and j.get("status") not in TERMINAL_JOB_STATES:
                j["stage"] = stage
                j["frames_analyzed"] = int(frames_analyzed)
                if frames_total is not None:
                    j["frames_total"] = int(frames_total) if frames_total > 0 else None
                j["detections_so_far"] = int(detections_so_far)
                j["updated_at"] = datetime.now().isoformat(timespec="seconds")

    if not ctx.master_db_path.parent.is_dir() or not ctx.master_db_path.is_file():
        _record_failure(f"Captured FIND master database unavailable: {ctx.master_db_path}")
        return
    if not ctx.output_dir.parent.is_dir():
        _record_failure(f"Captured FIND output directory parent unavailable: {ctx.output_dir}")
        return

    try:
        with db_manager.scoped_master_db(ctx.master_db_path):
            if cancel_ev.is_set():
                cancel_msg = "Search CANCELLED while queued; 0 frames analyzed."
                record_find_search(
                    search_id=ctx.search_id,
                    session_id=ctx.session_id,
                    environment=ctx.environment,
                    target_object_query=ctx.search_query,
                    source_video_id=ctx.footage_id,
                    camera_id=ctx.camera_id,
                    total_appearances=0,
                    first_seen_sec=None,
                    last_seen_sec=None,
                    reference_image_path=ctx.reference_image_path,
                    recording_name=ctx.expected_filename or ctx.video_path.name,
                    analysis_status=JOB_CANCELLED,
                    footage_id=ctx.footage_id,
                    file_path=str(ctx.video_path),
                )
                log_investigator_action("FIND_OBJECT_SEARCH_CANCELLED", "FindSearch", ctx.search_id, cancel_msg)
                res = {
                    "search_id": ctx.search_id, "session_id": ctx.session_id, "environment": ctx.environment,
                    "target_classes": list(ctx.target_classes), "mapping_kind": ctx.mapping_kind,
                    "mapping_note": ctx.mapping_note, "overall_candidate_type": CANDIDATE_NO_MATCH,
                    "candidate_summary": {}, "total_appearances": 0, "first_seen_sec": None, "last_seen_sec": None,
                    "appearances": [], "found": False, "status_message": cancel_msg,
                    "frames_analyzed": 0, "frames_total": 0, "frames_skipped": 0,
                    "analysis_status": JOB_CANCELLED, "camera_id": ctx.camera_id,
                    "footage_id": ctx.footage_id, "file_path": str(ctx.video_path),
                    "latest_appearance": None, "keyframes_saved": 0, "crops_skipped": 0, "track_segment_summaries": [],
                }
            else:
                from services import gpu_coordinator

                with gpu_coordinator.gpu_job(
                    "FIND search", on_wait=lambda: _stage_cb("WAITING_FOR_GPU", 0, None, 0)
                ):
                    res = _search_in_worker(ctx, cancel_ev, _stage_cb)

        if res.get("analysis_status") == JOB_CANCELLED:
            final_status = JOB_CANCELLED
        elif res.get("analysis_status") == "INTERRUPTED":
            final_status = JOB_FAILED
            _record_failure("FIND search was interrupted by a runtime exception inside the video scan loop.")
        elif res.get("overall_candidate_type") == CANDIDATE_UNSUPPORTED_CLASS:
            final_status = JOB_UNSUPPORTED_CLASS
        else:
            final_status = JOB_COMPLETED

        with _FIND_LOCK:
            j = _FIND_JOBS.get(ctx.search_id)
            if j is not None:
                cur = j.get("status")
                if cur == JOB_CANCELLING and final_status in LATE_CANCEL_OUTCOMES:
                    # The search finished and was persisted before the cancel took effect: report what
                    # actually happened, and record that a cancel was requested too late.
                    _finish_after_late_cancel_locked(j, final_status)
                elif cur not in TERMINAL_JOB_STATES:
                    if final_status == JOB_CANCELLED and cur == JOB_RUNNING:
                        _transition_job_locked(j, JOB_CANCELLING)
                    _transition_job_locked(j, final_status)
                j["stage"] = final_status
                j["frames_analyzed"] = int(res.get("frames_analyzed") or j.get("frames_analyzed") or 0)
                ft = res.get("frames_total")
                if ft is not None and int(ft) > 0:
                    j["frames_total"] = int(ft)
                j["detections_so_far"] = int(res.get("total_appearances") or j.get("detections_so_far") or 0)
                j["result"] = res
                j["finished_at"] = datetime.now().isoformat(timespec="seconds")
                j["_finished_monotonic"] = time.monotonic()
                _write_job_record_locked(j)
    except Exception as exc:
        from services import gpu_coordinator

        if gpu_coordinator.is_cuda_oom(exc):
            _record_failure("The GPU ran out of memory during the search, so it did not finish. Run it again: "
                            "it uses the CPU when the GPU is busy or short of memory.")
        else:
            _record_failure(f"{type(exc).__name__}: {exc}")


def _search_in_worker(ctx: FindExecutionContext, cancel_ev: threading.Event, stage_cb) -> Dict[str, Any]:
    return search_object_in_video(
        video_path=str(ctx.video_path),
        source_video_id=ctx.source_video_id,
        camera_id=ctx.camera_id,
        search_query=ctx.search_query,
        environment=ctx.environment,
        session_id=ctx.session_id,
        sample_every_n_frames=ctx.sample_every_n_frames,
        min_confidence=ctx.min_confidence,
        reference_image_path=ctx.reference_image_path,
        footage_id=ctx.footage_id,
        enforce_integrity=ctx.enforce_integrity,
        expected_filename=ctx.expected_filename,
        track_continuous=ctx.track_continuous,
        cancel_check=cancel_ev.is_set,
        max_frames=ctx.max_frames,
        allow_proxy=ctx.allow_proxy,
        keyframe_interval_frames=ctx.keyframe_interval_frames,
        bbox_iou_threshold=ctx.bbox_iou_threshold,
        visual_change_threshold=ctx.visual_change_threshold,
        max_keyframes_per_segment=ctx.max_keyframes_per_segment,
        motion_gating=ctx.motion_gating,
        allow_open_vocab=ctx.allow_open_vocab,
        search_mode=ctx.search_mode,
        enable_nlp_rerank=ctx.enable_nlp_rerank,
        _captured_output_dir=ctx.output_dir,
        _captured_crops_dir=ctx.crops_dir,
        _search_id_override=ctx.search_id,
        _session_id_override=ctx.session_id,
        _stage_callback=stage_cb,
    )


def submit_find_search(
    video_path: str,
    source_video_id: str,
    camera_id: str,
    search_query: str,
    environment: str = "HOME",
    session_id: Optional[str] = None,
    sample_every_n_frames: int = 5,
    min_confidence: float = 0.25,
    reference_image_path: Optional[str] = None,
    footage_id: Optional[str] = None,
    enforce_integrity: bool = True,
    expected_filename: Optional[str] = None,
    track_continuous: bool = False,
    max_frames: Optional[int] = None,
    allow_proxy: bool = False,
    keyframe_interval_frames: int = DEFAULT_KEYFRAME_INTERVAL_FRAMES,
    bbox_iou_threshold: float = DEFAULT_BBOX_IOU_CHANGE_THRESHOLD,
    visual_change_threshold: float = DEFAULT_VISUAL_CHANGE_THRESHOLD,
    max_keyframes_per_segment: int = DEFAULT_MAX_KEYFRAMES_PER_SEGMENT,
    motion_gating: bool = False,
    allow_open_vocab: bool = False,
    search_mode: str = "auto",
    enable_nlp_rerank: bool = True,
) -> str:
    """Capture immutable DB/output paths and queue a FIND video search in the dedicated worker."""
    env_norm = environment.upper()
    if env_norm == "SHOP":
        raise ValueError("SHOP mode is Inactive / Coming Soon. Only HOME mode is active.")

    from core import config as _cfg
    from storage import db_manager

    target_footage_id = footage_id or source_video_id
    norm_query = _normalize_query(search_query)

    captured_db = Path(db_manager.MASTER_DB_PATH).resolve()
    if not captured_db.parent.is_dir() or not captured_db.is_file():
        raise FileNotFoundError(f"Master database unavailable for FIND worker: {captured_db}")
    captured_out = Path(_cfg.OUTPUT_DIR).resolve()
    if not captured_out.parent.is_dir():
        raise FileNotFoundError(f"Output directory parent unavailable for FIND worker: {captured_out}")
    captured_crops = (captured_out / "find_crops").resolve()

    eff_allow_proxy = bool(allow_proxy or search_mode == "proxy")
    eff_allow_open_vocab = bool(allow_open_vocab or search_mode == "open_vocab_attribute")
    parsed_preview = parse_find_query(search_query, allow_proxy=eff_allow_proxy, allow_open_vocab=eff_allow_open_vocab)
    if parsed_preview.get("search_mode") == "open_vocab_attribute":
        target_classes = []
        mapping_kind = CANDIDATE_VISUAL_CANDIDATE
        mapping_note = parsed_preview.get("mapping_note", "")
    else:
        target_classes, mapping_kind, mapping_note = classify_query_mapping(search_query, allow_proxy=eff_allow_proxy)
    search_id = f"SRCH-{env_norm[:4]}-{datetime.now().strftime('%Y%m%d%H%M%S%f')}-{uuid.uuid4().hex[:4].upper()}"

    with _FIND_LOCK:
        for existing in _FIND_JOBS.values():
            if existing.get("status") in ACTIVE_JOB_STATES and (
                existing.get("environment") == env_norm
                and existing.get("footage_id") == target_footage_id
                and existing.get("normalized_query") == norm_query
            ):
                raise DuplicateFindJobError(
                    f"A FIND search for '{search_query}' on footage '{target_footage_id}' is already {existing['status']} ({existing['search_id']})."
                )

        if not session_id:
            sess = create_find_session(env_norm, f"{env_norm} Search: {search_query}")
            session_id = sess["session_id"]

        ctx = FindExecutionContext(
            search_id=search_id,
            session_id=session_id,
            master_db_path=captured_db,
            output_dir=captured_out,
            crops_dir=captured_crops,
            video_path=Path(video_path),
            source_video_id=source_video_id,
            footage_id=target_footage_id,
            camera_id=camera_id,
            search_query=search_query,
            environment=env_norm,
            target_classes=tuple(target_classes),
            mapping_kind=mapping_kind,
            mapping_note=mapping_note,
            sample_every_n_frames=sample_every_n_frames,
            min_confidence=min_confidence,
            reference_image_path=reference_image_path,
            enforce_integrity=enforce_integrity,
            expected_filename=expected_filename,
            track_continuous=track_continuous,
            max_frames=max_frames,
            allow_proxy=allow_proxy,
            keyframe_interval_frames=keyframe_interval_frames,
            bbox_iou_threshold=bbox_iou_threshold,
            visual_change_threshold=visual_change_threshold,
            max_keyframes_per_segment=max_keyframes_per_segment,
            motion_gating=bool(motion_gating),
            allow_open_vocab=bool(eff_allow_open_vocab),
            search_mode=search_mode,
            enable_nlp_rerank=bool(enable_nlp_rerank),
        )
        now_iso = datetime.now().isoformat(timespec="seconds")
        _prune_finished_jobs_locked()
        _FIND_CANCEL_EVENTS[search_id] = threading.Event()
        _FIND_JOBS[search_id] = {
            "search_id": search_id,
            "session_id": session_id,
            "environment": env_norm,
            "footage_id": target_footage_id,
            "search_query": search_query,
            "normalized_query": norm_query,
            "status": JOB_QUEUED,
            "stage": JOB_QUEUED,
            "frames_analyzed": 0,
            "frames_total": None,
            "detections_so_far": 0,
            "submitted_at": now_iso,
            "updated_at": now_iso,
            "started_at": None,
            "finished_at": None,
            "_started_monotonic": None,
            "_finished_monotonic": None,
            "_sample_stride": max(1, int(sample_every_n_frames)),
            "result": None,
            "error": None,
            "cancel_requested_late": False,
            "_record_dir": str(captured_out / JOB_RECORD_DIRNAME),
        }
        _write_job_record_locked(_FIND_JOBS[search_id])
        fut = _FIND_EXECUTOR.submit(_execute_find_job, ctx)
        for k in [fid for fid, f in _FIND_FUTURES.items() if f.done()]:
            _FIND_FUTURES.pop(k, None)
        _FIND_FUTURES[search_id] = fut
    return search_id


def drain(timeout: float = 600.0) -> None:
    """Wait until every queued FIND worker job has finished; raises TimeoutError on timeout."""
    deadline = time.time() + timeout
    with _FIND_LOCK:
        pending = list(_FIND_FUTURES.values())
    for fut in pending:
        remaining = max(0.01, deadline - time.time())
        fut.result(timeout=remaining)
    remaining = max(0.01, deadline - time.time())
    _FIND_EXECUTOR.submit(lambda: None).result(timeout=remaining)
    with _FIND_LOCK:
        for k in [fid for fid, f in _FIND_FUTURES.items() if f.done()]:
            _FIND_FUTURES.pop(k, None)
