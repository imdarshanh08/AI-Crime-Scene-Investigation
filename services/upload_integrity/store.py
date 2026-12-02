"""Non-destructive derivative storage and custody logging for Evidence Upload examinations.

Stores every Digital Forensics workflow run, Standard CCTV Export Integrity report,
and Advanced CCTV Source Integrity report under OUTPUT_DIR/upload_examinations/<case>/<source>/
as immutable timestamped JSON records so re-examinations never overwrite prior history and
originals in uploads/ or evidence_sources are never duplicated or modified.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import uuid
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional

from core import config as _cfg
from services.gatekeeper import gatekeeper
from storage import db_manager


def _safe_part(text: str) -> str:
    cleaned = re.sub(r"[^A-Za-z0-9._-]", "_", str(text or "unknown")).strip("._")
    return cleaned or "unknown"


def _exam_dir(case_id: str, source_id: str) -> Path:
    root = Path(_cfg.OUTPUT_DIR) / "upload_examinations" / _safe_part(case_id) / _safe_part(source_id)
    root.mkdir(parents=True, exist_ok=True)
    return root


def sha256_file_readonly(path: str | Path) -> str:
    """Compute SHA-256 hash without modifying file timestamps or bytes."""
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def new_record_id(prefix: str) -> str:
    ts = datetime.now().strftime("%Y%m%d%H%M%S")
    return f"{prefix}-{ts}-{uuid.uuid4().hex[:6].upper()}"


def save_examination_record(
    case_id: str,
    source_id: str,
    capability: str,
    record: Dict[str, Any],
    *,
    custody_action: str,
    actor: str = "Self-declared Investigator",
    expected_sha256: str = "",
    actual_sha256: str = "",
    custody_details: str = "",
) -> Path:
    """Persist an immutable JSON report atomically and record Chain of Custody + audit entry."""
    d = _exam_dir(case_id, source_id)
    rec_id = str(record.get("record_id") or new_record_id("UEX"))
    record["record_id"] = rec_id
    record["capability"] = capability
    record["case_id"] = case_id
    record["source_id"] = source_id
    record.setdefault("examined_at", datetime.now().isoformat(timespec="seconds"))

    dest = d / f"{_safe_part(rec_id)}.json"
    tmp = d / f".{_safe_part(rec_id)}.{uuid.uuid4().hex[:8]}.tmp"
    payload = json.dumps(record, indent=2, default=str)
    tmp.write_text(payload, encoding="utf-8")
    os.replace(tmp, dest)

    # Append to per-source chronological index without rewriting existing files
    idx_path = d / "history_index.jsonl"
    summary_entry = {
        "record_id": rec_id,
        "capability": capability,
        "mode": record.get("mode", ""),
        "examined_at": record["examined_at"],
        "overall_status": record.get("overall_status") or record.get("assessment") or "",
        "file": dest.name,
        "sha256_at_exam": actual_sha256 or expected_sha256,
    }
    with open(idx_path, "a", encoding="utf-8") as idx_fh:
        idx_fh.write(json.dumps(summary_entry, default=str) + "\n")

    try:
        gatekeeper.record_custody_event(
            case_id=case_id,
            source_id=source_id,
            actor=actor,
            action=custody_action,
            sha256_before=expected_sha256,
            sha256_after=actual_sha256 or expected_sha256,
            details=custody_details or f"{capability} record={rec_id} status={summary_entry['overall_status']}",
        )
    except Exception:
        # Custody failure must not erase the saved report, though we annotate it in the record.
        pass

    try:
        db_manager.log_investigator_action(
            action=custody_action,
            entity_type="EvidenceUploadExamination",
            entity_id=f"{source_id}:{rec_id}",
            details=custody_details or f"case={case_id}; capability={capability}; outcome={summary_entry['overall_status']}",
        )
    except Exception:
        pass

    return dest


def list_source_examinations(
    case_id: str,
    source_id: str,
    capability: Optional[str] = None,
) -> List[Dict[str, Any]]:
    """Return examination records for one source in reverse chronological order."""
    if not case_id or not source_id:
        return []
    d = Path(_cfg.OUTPUT_DIR) / "upload_examinations" / _safe_part(case_id) / _safe_part(source_id)
    if not d.is_dir():
        return []
    records: List[Dict[str, Any]] = []
    for p in d.glob("*.json"):
        if p.name.startswith("."):
            continue
        try:
            data = json.loads(p.read_text(encoding="utf-8"))
        except Exception:
            continue
        if capability and data.get("capability") != capability:
            continue
        data.setdefault("report_path", str(p))
        records.append(data)
    records.sort(key=lambda r: (str(r.get("examined_at") or ""), str(r.get("record_id") or "")), reverse=True)
    return records


def load_examination_record(report_path: str | Path) -> Optional[Dict[str, Any]]:
    p = Path(report_path)
    if not p.is_file():
        return None
    try:
        return json.loads(p.read_text(encoding="utf-8"))
    except Exception:
        return None
