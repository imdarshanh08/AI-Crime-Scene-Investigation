"""Investigator review of Evidence Check A/B/C records, kept in an append-only, hash-chained sidecar.

A review never touches the examination record: the record JSON and its content SHA-256 stay exactly as
written. Each review is one JSON line in ``<record>.reviews.jsonl`` next to the record. Every line carries
``entry_sha256`` (SHA-256 of its canonical content) and ``prev_entry_sha256`` (the previous line's hash, or
64 zeros for the first line), so an edited, removed or reordered line breaks the chain and is reported as an
integrity failure. The sidecar is an ordinary file: the chain makes later edits detectable, it does not
prevent them (someone who rewrites every line consistently is not detected by the chain alone; the audit-log
entry written for each review records the entry hash independently).

Review status vocabulary is the application's own (core.config.REVIEW_STATUSES: Pending, Approved,
Rejected, Flagged); "Flagged" is shown as "needs further examination". The reviewer name is self-declared
and is never an authenticated identity (decisions D3/C1). A review never changes the forensic assessment,
an epistemic class or a conflict state; those are reported separately.
"""

from __future__ import annotations

import hashlib
import json
import os
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

from core import config as _cfg
from core.config import REVIEW_STATUSES
from services.upload_integrity.store import _safe_part, record_content_sha256
from storage import db_manager

REVIEW_SCHEMA = "trace-ai/evidence-check-review/v1"
GENESIS_HASH = "0" * 64
REVIEWER_IDENTITY = "SELF_DECLARED_NOT_AUTHENTICATED"
REVIEW_STATUS_LABELS = {
    "Pending": "Pending",
    "Approved": "Approved",
    "Rejected": "Rejected",
    "Flagged": "Flagged (needs further examination)",
}
CAPABILITY_LABELS = {
    "DIGITAL_FORENSICS_EXAMINATION": "A - Digital Forensics Examination",
    "STANDARD_CCTV_EXPORT_INTEGRITY": "B - Standard CCTV Export Integrity Check",
    "ADVANCED_CCTV_SOURCE_INTEGRITY": "C - Advanced CCTV Source Integrity",
}
INDICATOR_WORDING = ("Every assessment is an indicator, not proof: an anomaly is not proof of tampering and no "
                     "anomaly is not proof of authenticity. A matching content SHA-256 shows only that the record "
                     "is unchanged since it was written.")
MAX_REVIEWER_CHARS = 80
MAX_NOTE_CHARS = 2000


# ---------------------------------------------------------------------------
# Paths and hashing
# ---------------------------------------------------------------------------
def _case_root(case_id: str) -> Path:
    return Path(_cfg.OUTPUT_DIR) / "upload_examinations" / _safe_part(case_id)


def record_file(case_id: str, source_id: str, record_id: str) -> Path:
    """Path of a record file (not created)."""
    return _case_root(case_id) / _safe_part(source_id) / f"{_safe_part(record_id)}.json"


def reviews_path(record_path: str | Path) -> Path:
    p = Path(record_path)
    return p.with_name(f"{p.stem}.reviews.jsonl")


def entry_sha256(entry: Dict[str, Any]) -> str:
    body = {k: v for k, v in entry.items() if k != "entry_sha256"}
    canonical = json.dumps(body, sort_keys=True, separators=(",", ":"), default=str)
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


# ---------------------------------------------------------------------------
# Record integrity
# ---------------------------------------------------------------------------
def record_integrity(record: Optional[Dict[str, Any]], index_content_sha256: str = "") -> Dict[str, Any]:
    """Compare the record content with its stored content SHA-256 (and the history index copy, if any).

    status: MATCH, CONTENT_MISMATCH, INDEX_MISMATCH, NO_STORED_HASH or UNREADABLE. Only MATCH is not a failure.
    """
    if not isinstance(record, dict):
        return {"status": "UNREADABLE", "failure": True, "stored": "", "recomputed": "",
                "message": "INTEGRITY FAILURE: the record file could not be read as a JSON object."}
    stored = str(((record.get("custody") or {}).get("content_sha256")) or "")
    recomputed = record_content_sha256(record)
    if not stored:
        return {"status": "NO_STORED_HASH", "failure": True, "stored": "", "recomputed": recomputed,
                "message": "No content SHA-256 was stored with this record (older record); its content cannot be "
                           "checked."}
    if stored != recomputed:
        return {"status": "CONTENT_MISMATCH", "failure": True, "stored": stored, "recomputed": recomputed,
                "message": "INTEGRITY FAILURE: the record content no longer matches the content SHA-256 recorded "
                           "when it was written."}
    if index_content_sha256 and index_content_sha256 != stored:
        return {"status": "INDEX_MISMATCH", "failure": True, "stored": stored, "recomputed": recomputed,
                "message": "INTEGRITY FAILURE: the content SHA-256 stored in the record differs from the one in the "
                           "examination history index (the record or the index was changed)."}
    return {"status": "MATCH", "failure": False, "stored": stored, "recomputed": recomputed,
            "message": "Record content matches the content SHA-256 recorded when it was written."}


# ---------------------------------------------------------------------------
# Review chain
# ---------------------------------------------------------------------------
def read_review_chain(record_path: str | Path, record_id: str = "") -> Dict[str, Any]:
    """Read and check the review sidecar of one record.

    chain_status: NO_REVIEWS, INTACT or BROKEN. When BROKEN, current_status is None (the latest decision
    cannot be relied on) and every problem is listed in errors; readable entries are still returned.
    """
    path = reviews_path(record_path)
    out: Dict[str, Any] = {"path": str(path), "entries": [], "errors": [], "chain_status": "NO_REVIEWS",
                           "current_status": "Pending", "current_entry": None}
    if not path.exists():
        return out
    try:
        lines = path.read_text(encoding="utf-8").splitlines()
    except Exception as exc:
        out.update(chain_status="BROKEN", current_status=None,
                   errors=[f"Review history unreadable: {type(exc).__name__}: {exc}"])
        return out
    prev = GENESIS_HASH
    for n, line in enumerate(lines, start=1):
        if not line.strip():
            out["errors"].append(f"line {n}: empty line inside the review history")
            continue
        try:
            entry = json.loads(line)
            if not isinstance(entry, dict):
                raise ValueError("not a JSON object")
        except Exception as exc:
            out["errors"].append(f"line {n}: not valid JSON ({exc})")
            prev = None
            continue
        problems = []
        if entry.get("entry_sha256") != entry_sha256(entry):
            problems.append("entry content does not match its entry_sha256")
        if prev is None or entry.get("prev_entry_sha256") != prev:
            problems.append("prev_entry_sha256 does not link to the previous entry")
        if entry.get("seq") != n:
            problems.append(f"sequence number {entry.get('seq')} where {n} was expected")
        if record_id and entry.get("record_id") != record_id:
            problems.append(f"entry names record {entry.get('record_id')}, not {record_id}")
        if entry.get("review_status") not in REVIEW_STATUSES:
            problems.append(f"unknown review status {entry.get('review_status')!r}")
        entry = dict(entry)
        entry["_chain_ok"] = not problems
        out["entries"].append(entry)
        for p in problems:
            out["errors"].append(f"line {n}: {p}")
        prev = entry.get("entry_sha256")
    if out["errors"]:
        out["chain_status"] = "BROKEN"
        out["current_status"] = None
    elif out["entries"]:
        out["chain_status"] = "INTACT"
        out["current_entry"] = out["entries"][-1]
        out["current_status"] = out["entries"][-1]["review_status"]
    return out


def record_review(
    case_id: str,
    source_id: str,
    record_id: str,
    status: str,
    reviewer_name: str,
    note: str = "",
) -> Dict[str, Any]:
    """Append one review to the record's sidecar and write an audit-log entry. Returns the stored entry.

    Refused (ValueError): unknown status, empty reviewer name, record not found or of another case/source,
    a broken review history, or approval of a record whose content no longer matches its content SHA-256.
    The record file itself is never opened for writing.
    """
    status = str(status or "").strip()
    if status not in REVIEW_STATUSES:
        raise ValueError(f"Unknown review status {status!r}; use one of {', '.join(REVIEW_STATUSES)}.")
    reviewer = " ".join(str(reviewer_name or "").split())
    if not reviewer:
        raise ValueError("Enter a reviewer name (self-declared; not an authenticated identity).")
    if len(reviewer) > MAX_REVIEWER_CHARS:
        raise ValueError(f"Reviewer name is longer than {MAX_REVIEWER_CHARS} characters.")
    note = str(note or "").strip()
    if len(note) > MAX_NOTE_CHARS:
        raise ValueError(f"Review note is longer than {MAX_NOTE_CHARS} characters.")
    if not case_id or not source_id or not record_id:
        raise ValueError("Case, evidence item and record are required.")

    path = record_file(case_id, source_id, record_id)
    if not path.is_file():
        raise ValueError(f"Examination record {record_id} was not found for this case and evidence item.")
    try:
        record = json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        record = None
    if isinstance(record, dict) and (str(record.get("case_id") or "") != case_id
                                     or str(record.get("source_id") or "") != source_id
                                     or str(record.get("record_id") or "") != record_id):
        raise ValueError("The record does not belong to this case and evidence item; review refused.")
    integ = record_integrity(record)
    if integ["failure"] and status == "Approved":
        raise ValueError(f"Approval refused: {integ['message']} Record the review as Rejected or Flagged instead.")

    chain = read_review_chain(path, record_id)
    if chain["chain_status"] == "BROKEN":
        raise ValueError("Review refused: the existing review history fails its integrity check ("
                         + "; ".join(chain["errors"][:3]) + "). It is left unchanged for examination.")
    entries = chain["entries"]
    rec = record if isinstance(record, dict) else {}
    entry: Dict[str, Any] = {
        "schema": REVIEW_SCHEMA,
        "seq": len(entries) + 1,
        "record_id": record_id,
        "case_id": case_id,
        "source_id": source_id,
        "capability": rec.get("capability", ""),
        "record_content_sha256": integ["stored"],
        "record_content_recomputed_sha256": integ["recomputed"],
        "record_integrity_at_review": integ["status"],
        "assessment_at_review": _assessment(rec),
        "review_status": status,
        "reviewer_name": reviewer,
        "reviewer_identity": REVIEWER_IDENTITY,
        "note": note,
        "reviewed_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "review_scope_note": "Review status is independent of the forensic assessment, epistemic class and "
                             "conflict state; none of them is changed by this review.",
        "prev_entry_sha256": entries[-1]["entry_sha256"] if entries else GENESIS_HASH,
    }
    entry["entry_sha256"] = entry_sha256(entry)
    line = json.dumps(entry, sort_keys=True, separators=(",", ":"), default=str) + "\n"
    with open(reviews_path(path), "a", encoding="utf-8", newline="\n") as fh:
        fh.write(line)
        fh.flush()
        os.fsync(fh.fileno())

    result = dict(entry)
    result["audit_log_status"] = "RECORDED"
    result["audit_log_error"] = ""
    try:
        db_manager.log_investigator_action(
            action="EVIDENCE_CHECK_REVIEW",
            entity_type="EvidenceUploadExamination",
            entity_id=source_id,
            details=(f"case={case_id}; record={record_id}; review_status={status}; reviewer (self-declared, not "
                     f"authenticated)={reviewer}; record_content_sha256={integ['stored'] or '-'}; "
                     f"record_integrity={integ['status']}; review_entry_sha256={entry['entry_sha256']}"),
        )
    except Exception as exc:
        result["audit_log_status"] = "FAILED"
        result["audit_log_error"] = f"{type(exc).__name__}: {exc}"[:500]
    return result


# ---------------------------------------------------------------------------
# Record summary (for UI and PDF)
# ---------------------------------------------------------------------------
def _assessment(rec: Dict[str, Any]) -> str:
    return str(rec.get("assessment") or rec.get("forensic_assessment") or rec.get("overall_status") or "")


def _compact_characteristics_rows(rows: Any) -> List[Dict[str, Any]]:
    compact: List[Dict[str, Any]] = []
    for r in rows or []:
        if not isinstance(r, dict):
            continue
        compact.append({
            "key": r.get("key", ""),
            "characteristic": r.get("characteristic", ""),
            "selected": bool(r.get("selected", True)),
            "expected_value": r.get("expected_value"),
            "actual_value": r.get("actual_value"),
            "status": r.get("status", "NOT VERIFIABLE"),
            "explanation": str(r.get("explanation") or "")[:240],
        })
    return compact


def summarise_record(rec: Dict[str, Any]) -> Dict[str, Any]:
    """Plain-text facts of one record: type, mode, assessment, matched characteristics, thresholds, indicators."""
    cap = str(rec.get("capability") or "")
    detail = rec.get("detail") or {}
    raw_rows = rec.get("characteristics_table") or (detail.get("characteristics_table") if isinstance(detail, dict) else None)
    raw_summary = rec.get("characteristics_summary") or (detail.get("characteristics_summary") if isinstance(detail, dict) else None)
    raw_epistemic = rec.get("epistemic_breakdown") or (detail.get("epistemic_breakdown") if isinstance(detail, dict) else None)
    out: Dict[str, Any] = {
        "type": CAPABILITY_LABELS.get(cap, cap or "unknown"),
        "mode": "",
        "assessment": _assessment(rec) or "not recorded",
        "assessment_reason": str(rec.get("assessment_reason") or ""),
        "matched": [],
        "thresholds": "",
        "indicators": [],
        "sha256": str(rec.get("sha256_examined") or rec.get("actual_sha256") or ""),
        "examined_at": str(rec.get("examined_at") or ""),
        "characteristics_rows": _compact_characteristics_rows(raw_rows),
        "characteristics_summary": dict(raw_summary) if isinstance(raw_summary, dict) else {},
        "epistemic_breakdown": dict(raw_epistemic) if isinstance(raw_epistemic, dict) else {},
        "limitations": list(rec.get("limitations") or []),
    }
    if cap == "DIGITAL_FORENSICS_EXAMINATION":
        out["mode"] = f"protocol status {rec.get('protocol_status') or '-'}"
        if rec.get("linked_exam_id"):
            out["mode"] += f"; linked examination {rec['linked_exam_id']}"
        for s in rec.get("stages") or []:
            out["indicators"].append(f"{s.get('protocol_id')}: {s.get('status')} - {str(s.get('summary') or '')[:200]}")
    elif cap == "STANDARD_CCTV_EXPORT_INTEGRITY":
        base = rec.get("baseline") or {}
        out["mode"] = f"baseline {rec.get('comparison_mode') or '-'} ({base.get('type') or '-'})"
        out["matched"] = [f"{m.get('characteristic')}: {m.get('value')}" for m in rec.get("matched_characteristics") or []]
        thr = rec.get("comparison_thresholds") or {}
        out["thresholds"] = "; ".join(f"{k}={v}" for k, v in thr.items())
        out["indicators"] = ([f"[{d.get('severity')}] {d.get('note') or d.get('characteristic')}" for d in rec.get("deviations") or []]
                             + [f"[{a.get('severity')}] {a.get('message') or a.get('kind')}" for a in rec.get("anomaly_indicators") or []])
    elif cap == "ADVANCED_CCTV_SOURCE_INTEGRITY":
        out["mode"] = str(rec.get("mode_label") or rec.get("mode") or "-")
        out["matched"] = [f"{m.get('field') or m.get('characteristic') or m}: {m.get('measured', m.get('value', ''))}"
                          if isinstance(m, dict) else str(m) for m in (detail.get("matched_fields") or [])]
        fc = detail.get("frame_comparison")
        if isinstance(fc, dict):
            out["thresholds"] = "frame comparison: " + "; ".join(f"{k}={v}" for k, v in fc.items())
        out["indicators"] = [f"[{f.get('severity')}] {f.get('message')}" for f in rec.get("findings") or []]
    return out


# ---------------------------------------------------------------------------
# Case-wide collection (PDF)
# ---------------------------------------------------------------------------
def collect_case_evidence_checks(case_id: str) -> Dict[str, Any]:
    """Every Evidence Check record of one case with its integrity and review state, failures included.

    Nothing is dropped silently: unreadable records, records whose content or index hash disagree, records
    listed in the history index but missing, review histories that fail their chain check, and review files
    without a record are all returned (``items`` and ``problems``). Records naming another case are not shown
    and are counted in ``problems``.
    """
    root = _case_root(case_id)
    result: Dict[str, Any] = {"case_id": case_id, "items": [], "problems": []}
    if not case_id or not root.is_dir():
        return result
    for src_dir in sorted(p for p in root.iterdir() if p.is_dir()):
        index: Dict[str, Dict[str, Any]] = {}
        idx_path = src_dir / "history_index.jsonl"
        if idx_path.exists():
            for n, line in enumerate(idx_path.read_text(encoding="utf-8", errors="replace").splitlines(), start=1):
                if not line.strip():
                    continue
                try:
                    e = json.loads(line)
                    index[str(e.get("file"))] = e
                except Exception:
                    result["problems"].append(f"{src_dir.name}/history_index.jsonl line {n}: unreadable")
        seen = set()
        for p in sorted(src_dir.glob("*.json")):
            if p.name.startswith("."):
                continue
            seen.add(p.name)
            try:
                rec = json.loads(p.read_text(encoding="utf-8"))
            except Exception:
                rec = None
            if isinstance(rec, dict) and rec.get("case_id") and str(rec.get("case_id")) != case_id:
                result["problems"].append(f"{src_dir.name}/{p.name}: names another case; not included")
                continue
            if isinstance(rec, dict) and not rec.get("capability"):
                continue  # not an examination record (no capability field)
            integ = record_integrity(rec, str((index.get(p.name) or {}).get("content_sha256") or ""))
            rec = rec if isinstance(rec, dict) else {}
            rid = str(rec.get("record_id") or p.stem)
            result["items"].append({
                "file": str(p), "source_dir": src_dir.name, "record_id": rid,
                "source_id": str(rec.get("source_id") or src_dir.name),
                "source_name": str(rec.get("source_name") or ""),
                "examined_at": str(rec.get("examined_at") or ""),
                "summary": summarise_record(rec) if rec else {
                    "type": "unreadable record", "mode": "", "assessment": "unknown", "assessment_reason": "",
                    "matched": [], "thresholds": "", "indicators": [],
                    "sha256": "", "examined_at": "", "characteristics_rows": [],
                    "characteristics_summary": {}, "epistemic_breakdown": {}, "limitations": [],
                },
                "integrity": integ,
                "reviews": read_review_chain(p, rid if rec else ""),
                "examiner": str(rec.get("actor") or ""),
            })
        for fname in sorted(set(index) - seen):
            result["problems"].append(f"{src_dir.name}/{fname}: listed in the history index but the record file is "
                                      "missing (INTEGRITY FAILURE)")
        for rv in sorted(src_dir.glob("*.reviews.jsonl")):
            if rv.name[: -len(".reviews.jsonl")] + ".json" not in seen:
                result["problems"].append(f"{src_dir.name}/{rv.name}: review history without its record "
                                          "(INTEGRITY FAILURE)")
    result["items"].sort(key=lambda i: (i["source_dir"], i["examined_at"], i["record_id"]))
    return result
