"""Write-once record storage and custody logging for Evidence Upload examinations.

Stores every Digital Forensics workflow run, Standard CCTV Export Integrity report,
and Advanced CCTV Source Integrity report under OUTPUT_DIR/upload_examinations/<case>/<source>/
as timestamped JSON records. This code never overwrites or deletes an existing record (each run gets
a new file, created exclusively), and originals in uploads/ are never duplicated or modified.

The files are ordinary files: they are write-once by convention, not tamper-proof. Each record carries
`content_sha256` (SHA-256 of the canonical record content, excluding the `custody` block and `report_path`),
which is also written into the Chain of Custody entry, so a later change to a record's content is detectable
with `verify_record_content`.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import time
import uuid
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from core import config as _cfg
from services.gatekeeper import gatekeeper
from storage import db_manager

# Keys excluded from the content hash: the custody block is added after the hash is computed, and
# report_path is a convenience field filled in by readers.
_UNHASHED_KEYS = ("custody", "report_path")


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


def record_content_sha256(record: Dict[str, Any]) -> str:
    """SHA-256 of the canonical JSON of a record, excluding the custody block and report_path."""
    body = {k: v for k, v in record.items() if k not in _UNHASHED_KEYS}
    canonical = json.dumps(body, sort_keys=True, separators=(",", ":"), default=str)
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def verify_record_content(record: Dict[str, Any]) -> bool:
    """True when the record's content still matches the content_sha256 stored in its custody block."""
    stored = str(((record.get("custody") or {}).get("content_sha256")) or "")
    return bool(stored) and stored == record_content_sha256(record)


def retain_reference_profile(
    case_id: str,
    source_id: str,
    raw_bytes: bytes,
    original_name: str = "",
) -> Tuple[str, Path]:
    """Keep an exact copy of an investigator-supplied profile JSON, named by its SHA-256 (write-once).

    Returns (sha256, path). An identical profile already kept is not rewritten.
    """
    sha = hashlib.sha256(raw_bytes).hexdigest()
    d = _exam_dir(case_id, source_id) / "reference_profiles"
    d.mkdir(parents=True, exist_ok=True)
    dest = d / f"{sha}.json"
    if not dest.exists():
        tmp = d / f".{sha}.{uuid.uuid4().hex[:8]}.tmp"
        tmp.write_bytes(raw_bytes)
        try:
            os.link(tmp, dest)          # fails if dest appeared meanwhile; never overwrites
        except FileExistsError:
            pass
        except OSError:
            if not dest.exists():
                os.replace(tmp, dest)
        finally:
            if tmp.exists():
                tmp.unlink()
    meta = d / f"{sha}.name.txt"
    if original_name and not meta.exists():
        meta.write_text(str(original_name)[:255], encoding="utf-8")
    return sha, dest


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
    """Persist a write-once JSON report and record a Chain of Custody + audit entry.

    A custody or audit-log failure never loses the report; it is written into the record's `custody` block
    (status FAILED with the error) and into the per-source history index, so the UI can show it.
    """
    d = _exam_dir(case_id, source_id)
    rec_id = str(record.get("record_id") or new_record_id("UEX"))
    record["record_id"] = rec_id
    record["capability"] = capability
    record["case_id"] = case_id
    record["source_id"] = source_id
    record.setdefault("examined_at", datetime.now().isoformat(timespec="seconds"))
    record["saved_at_ns"] = time.time_ns()
    record.pop("custody", None)
    record.pop("report_path", None)

    content_sha = record_content_sha256(record)
    overall = record.get("overall_status") or record.get("assessment") or ""

    custody: Dict[str, Any] = {
        "content_sha256": content_sha,
        "action": custody_action,
        "actor": actor,
        "actor_note": "Self-declared name; not an authenticated identity.",
        "status": "RECORDED",
        "error": "",
        "audit_log_status": "RECORDED",
        "audit_log_error": "",
    }
    details = (custody_details or f"{capability} record={rec_id} status={overall}") + f"; report_sha256={content_sha}"
    try:
        gatekeeper.record_custody_event(
            case_id=case_id,
            source_id=source_id,
            actor=actor,
            action=custody_action,
            sha256_before=expected_sha256,
            sha256_after=actual_sha256 or expected_sha256,
            details=details,
        )
    except Exception as exc:
        custody["status"] = "FAILED"
        custody["error"] = f"{type(exc).__name__}: {exc}"[:500]

    try:
        db_manager.log_investigator_action(
            action=custody_action,
            entity_type="EvidenceUploadExamination",
            entity_id=f"{source_id}:{rec_id}",
            details=details,
        )
    except Exception as exc:
        custody["audit_log_status"] = "FAILED"
        custody["audit_log_error"] = f"{type(exc).__name__}: {exc}"[:500]

    record["custody"] = custody
    dest = d / f"{_safe_part(rec_id)}.json"
    if dest.exists():
        raise FileExistsError(f"Examination record {dest.name} already exists; records are never overwritten.")
    payload = json.dumps(record, indent=2, default=str)
    tmp = d / f".{_safe_part(rec_id)}.{uuid.uuid4().hex[:8]}.tmp"
    tmp.write_text(payload, encoding="utf-8")
    try:
        os.link(tmp, dest)               # exclusive: raises if dest exists
    except FileExistsError:
        tmp.unlink(missing_ok=True)
        raise
    except OSError:
        os.replace(tmp, dest)
    finally:
        if tmp.exists():
            tmp.unlink()

    # Append to the per-source chronological index (append-only; existing lines are never rewritten)
    idx_path = d / "history_index.jsonl"
    summary_entry = {
        "record_id": rec_id,
        "capability": capability,
        "mode": record.get("mode", ""),
        "examined_at": record["examined_at"],
        "overall_status": overall,
        "file": dest.name,
        "sha256_at_exam": actual_sha256 or expected_sha256,
        "content_sha256": content_sha,
        "custody_status": custody["status"],
        "custody_error": custody["error"],
    }
    with open(idx_path, "a", encoding="utf-8") as idx_fh:
        idx_fh.write(json.dumps(summary_entry, default=str) + "\n")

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
        if not isinstance(data, dict) or not data.get("capability"):
            continue
        if capability and data.get("capability") != capability:
            continue
        data.setdefault("report_path", str(p))
        records.append(data)
    records.sort(
        key=lambda r: (str(r.get("examined_at") or ""), int(r.get("saved_at_ns") or 0), str(r.get("record_id") or "")),
        reverse=True,
    )
    return records


def load_examination_record(report_path: str | Path) -> Optional[Dict[str, Any]]:
    p = Path(report_path)
    if not p.is_file():
        return None
    try:
        return json.loads(p.read_text(encoding="utf-8"))
    except Exception:
        return None
