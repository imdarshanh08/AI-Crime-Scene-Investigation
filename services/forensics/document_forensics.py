"""Module 6: Document & Digital Artifact Forensics Engine.

Analyzes photographic evidence of documents, receipts, badges, and records:
- EXIF & container metadata extraction (GPS, timestamp, sensor parameters)
- Visual text region segmentation & line contour analysis
- Forensic entity extraction (dates, timestamps, currency amounts, phones, ID codes)
- Document typology classification (Receipt, ID Badge, Official Document, Vehicle Plate)
- Full-text and entity search across evidence corpus
"""

from __future__ import annotations

import json
import logging
import re
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np
from PIL import ExifTags, Image

from core.config import DOCUMENTS_DIR
from storage.db_manager import (
    get_document_artifacts,
    log_investigator_action,
    save_document_artifact,
    search_document_artifacts,
)

logger = logging.getLogger(__name__)
DOCUMENTS_DIR.mkdir(parents=True, exist_ok=True)


def extract_image_exif(image_path: str) -> Dict[str, Any]:
    """Extract complete EXIF and camera metadata from image file."""
    meta: Dict[str, Any] = {}
    try:
        with Image.open(image_path) as img:
            meta["format"] = img.format
            meta["dimensions"] = f"{img.width}x{img.height}"
            meta["mode"] = img.mode

            raw_exif = img.getexif()
            if raw_exif:
                for tag_id, value in raw_exif.items():
                    tag_name = ExifTags.TAGS.get(tag_id, str(tag_id))
                    # Avoid binary blobs
                    if isinstance(value, (str, int, float)):
                        meta[tag_name] = value
                    elif isinstance(value, bytes):
                        meta[tag_name] = f"<{len(value)} bytes binary>"
    except Exception as exc:
        logger.warning(f"EXIF read warning on {image_path}: {exc}")
        meta["exif_error"] = str(exc)

    return meta


def segment_text_regions(image_path: str) -> Tuple[List[Dict[str, int]], np.ndarray]:
    """Segment document text blocks using morphological edge gradients and contour detection."""
    img = cv2.imread(image_path)
    if img is None:
        return [], np.zeros((100, 100), dtype=np.uint8)

    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    # Morphological gradient to isolate text stroke edges
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    grad = cv2.morphologyEx(gray, cv2.MORPH_GRADIENT, kernel)

    # Otsu thresholding
    _, thresh = cv2.threshold(grad, 0, 255, cv2.THRESH_BINARY | cv2.THRESH_OTSU)

    # Connect horizontal text lines
    line_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (15, 3))
    connected = cv2.morphologyEx(thresh, cv2.MORPH_CLOSE, line_kernel)

    contours, _ = cv2.findContours(connected, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    boxes = []
    for c in contours:
        x, y, w, h = cv2.boundingRect(c)
        if w > 20 and h > 8 and (w / h) > 1.2:
            boxes.append({"x": int(x), "y": int(y), "width": int(w), "height": int(h)})

    return boxes, thresh


def extract_forensic_entities(text: str) -> Dict[str, List[str]]:
    """Parse structured forensic entities from extracted document text using regex."""
    entities: Dict[str, List[str]] = {
        "dates": [],
        "times": [],
        "monetary_amounts": [],
        "phone_numbers": [],
        "identification_codes": [],
        "license_plates": [],
    }

    # Dates
    date_patterns = [
        r"\b\d{4}[-/]\d{1,2}[-/]\d{1,2}\b",
        r"\b\d{1,2}[-/]\d{1,2}[-/]\d{2,4}\b",
        r"\b(?:Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec)[a-z]* \d{1,2},? \d{4}\b",
    ]
    for p in date_patterns:
        entities["dates"].extend(re.findall(p, text, re.IGNORECASE))

    # Timestamps
    time_pat = r"\b(?:[01]?\d|2[0-3]):[0-5]\d(?::[0-5]\d)?(?:\s?[APap][Mm])?\b"
    entities["times"].extend(re.findall(time_pat, text))

    # Monetary amounts
    money_pat = r"(?:\$|€|£|USD|EUR|INR|Rs\.?)\s?\d+(?:,\d{3})*(?:\.\d{2})?"
    entities["monetary_amounts"].extend(re.findall(money_pat, text))

    # Phone numbers
    phone_pat = r"(?:\+?\d{1,3}[-.\s]?)?\(?\d{3}\)?[-.\s]?\d{3}[-.\s]?\d{4}"
    entities["phone_numbers"].extend(re.findall(phone_pat, text))

    # ID & Authorization Codes. The prefix must be followed by a separator (or a digit) and the code
    # must contain a digit: matched case-insensitively, the old pattern read ordinary words such as
    # "Nothing", "nobody" or "Identify" as codes (No+thing, ID+entify). All-letter codes are not found.
    id_pat = r"\b(?:ID|REF|INV|AUTH|TXN|NO|POLICE)(?:\s?[-#:]\s?|\s|(?=\d))(?=[A-Z0-9]*\d)[A-Z0-9]{4,16}\b"
    entities["identification_codes"].extend(re.findall(id_pat, text, re.IGNORECASE))

    # Deduplicate while preserving order
    for k in entities:
        entities[k] = list(dict.fromkeys(entities[k]))

    return entities


def classify_document_type(text: str, entities: Dict[str, List[str]], meta: Dict[str, Any]) -> str:
    """Heuristic classification of document typology."""
    lower = text.lower()
    if entities.get("monetary_amounts") or any(w in lower for w in ["total", "subtotal", "receipt", "cash", "tax"]):
        return "FINANCIAL_RECEIPT_OR_INVOICE"
    if entities.get("identification_codes") or any(w in lower for w in ["badge", "security", "pass", "permit", "access"]):
        return "IDENTIFICATION_BADGE_OR_PERMIT"
    if any(w in lower for w in ["vehicle", "vin", "license", "registration", "speed", "traffic"]):
        return "VEHICLE_OR_TRANSIT_DOCUMENT"
    if entities.get("dates") or entities.get("times"):
        return "DATED_INCIDENT_DOCUMENT"
    return "GENERAL_FORENSIC_DOCUMENT"


def process_document_artifact(
    image_path: str,
    source_id: str,
    ocr_text_override: Optional[str] = None,
    investigation_id: str = "",
) -> Dict[str, Any]:
    """Execute complete digital artifact extraction and register in SQLite.

    The artifact is filed under ``investigation_id``, which must exist and own ``source_id``.
    """
    from storage.db_manager import get_investigation, get_source_by_id

    investigation_id = (investigation_id or "").strip()
    if not investigation_id or not get_investigation(investigation_id):
        raise ValueError("Select an existing investigation before processing a document artifact.")
    source = get_source_by_id(source_id) if source_id else None
    if not source or source.get("investigation_id") != investigation_id:
        raise ValueError("The document must come from evidence registered in the selected investigation.")
    from services.gatekeeper import authorize_operation

    decision = authorize_operation(source_id, "DOCUMENT_EXAMINATION", case_id=investigation_id)
    if not decision.allowed:            # quarantined, mismatched or missing evidence is not examined
        raise PermissionError(f"Gatekeeper blocked DOCUMENT_EXAMINATION: {decision.reason}")
    p = Path(image_path)
    if not p.exists():
        raise FileNotFoundError(f"Document artifact image not found: {image_path}")

    # 1. EXIF Metadata
    exif_meta = extract_image_exif(str(p))

    # 2. Text Region Segmentation
    boxes, _ = segment_text_regions(str(p))
    exif_meta["text_regions_detected"] = len(boxes)

    # 3. Text Extraction: Use provided override or synthesize structural descriptor
    from services.forensics import ocr_engine

    ocr = None
    if ocr_text_override:
        extracted_text = ocr_text_override.strip()
    elif ocr_engine.available():      # optional offline OCR (installed only with the owner's approval)
        ocr = ocr_engine.recognise(str(p))
        extracted_text = ocr["text"] or f"DOCUMENT ARTIFACT [{p.name}]: OCR found no text."
    else:
        # Generate structured descriptive transcript from image name and regions
        extracted_text = f"DOCUMENT ARTIFACT [{p.name}]: {len(boxes)} text lines segmented. Captured on {exif_meta.get('DateTime', 'Unknown Date')}."

    # 4. Extract Forensic Entities
    entities = extract_forensic_entities(extracted_text)

    # 5. Classify Type
    doc_type = classify_document_type(extracted_text, entities, exif_meta)

    # 6. Save in SQLite
    artifact_id = f"DOC-{source_id[:6]}-{len(get_document_artifacts())+1:03d}"
    save_document_artifact(
        artifact_id=artifact_id,
        source_id=source_id,
        source_path=str(p),
        extracted_text=extracted_text,
        entity_type=doc_type,
        entities_json=json.dumps(entities),
        # No OCR model runs: the text is typed by the investigator or is a segmentation summary,
        # so there is no confidence to report. The column requires a number; 0.0 is stored and
        # marked not applicable in the metadata.
        metadata_json=json.dumps({**exif_meta, "confidence_status": "NOT_APPLICABLE" if ocr is None else "MODEL_SCORE",
                                  "text_origin": ("investigator_transcription" if ocr_text_override else
                                                  f"ocr:{ocr['method']} {ocr['version']}" if ocr else "segmentation_summary"),
                                  "ocr_lines": ocr["lines"] if ocr else [],
                                  "ocr_status": ocr_engine.status()}),
        confidence=0.0,
        investigation_id=investigation_id,
    )

    log_investigator_action(
        action="DOCUMENT_ARTIFACT_EXTRACTED",
        entity_type="DocumentForensics",
        entity_id=artifact_id,
        details=f"Class: {doc_type}, Entities: {sum(len(v) for v in entities.values())}",
    )

    return {
        "artifact_id": artifact_id,
        "source_id": source_id,
        "source_path": str(p),
        "entity_type": doc_type,
        "extracted_text": extracted_text,
        "entities": entities,
        "metadata": exif_meta,
    }

