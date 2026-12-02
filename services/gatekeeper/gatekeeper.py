"""TRACE-AI Evidence Gatekeeper & Durable Job Manager.

Enforces backend integrity, case-scope isolation, lifecycle state transitions,
operation-specific validation, chain-of-custody logging, and durable job recovery.
"""

from __future__ import annotations

import hashlib
import json
import logging
import threading
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import cv2
from PIL import Image

from storage import db_manager

_JOB_CREATE_LOCK = threading.Lock()
log = logging.getLogger(__name__)

# A job left QUEUED/RUNNING by an earlier run of the application can never finish, and an active job
# blocks a new one for the same case, source and operation. So, once per database per process, before
# the first job is created or listed, such jobs are marked FAILED ("safe to re-run"). Jobs created by
# this process are never touched: the cutoff is the time this module was loaded.
_PROCESS_START = db_manager._now()
_RECOVERED_DBS: set = set()
_RECOVER_LOCK = threading.Lock()


def _recover_once() -> None:
    override = getattr(db_manager._THREAD_DB_OVERRIDE, "path", None)
    key = str(Path(override or db_manager.MASTER_DB_PATH).resolve())
    with _RECOVER_LOCK:
        if key in _RECOVERED_DBS:
            return
        _RECOVERED_DBS.add(key)
    try:
        n = recover_interrupted_jobs(_PROCESS_START)
        if n:
            log.info("marked %d job(s) interrupted by an earlier application stop as FAILED", n)
    except Exception as exc:  # recovery must never block new work
        log.warning("could not recover interrupted jobs: %s", exc)


class DuplicateJobError(ValueError):
    """Raised when an active QUEUED or RUNNING job already exists for (case_id, source_id, operation)."""

LIFECYCLE_STATES = (
    "UPLOADED",
    "REGISTERED",
    "VALIDATING",
    "EXAMINING",
    "REVIEW_REQUIRED",
    "CLEARED_FOR_PROCESSING",
    "PROCESSING",
    "PROCESSED",
    "FAILED",
    "QUARANTINED",
    "CANCELLED",
)

ALLOWED_TRANSITIONS: Dict[str, set[str]] = {
    "UPLOADED": {"REGISTERED", "VALIDATING", "FAILED", "QUARANTINED", "CANCELLED"},
    "REGISTERED": {"VALIDATING", "EXAMINING", "CLEARED_FOR_PROCESSING", "PROCESSING", "FAILED", "QUARANTINED", "CANCELLED"},
    "VALIDATING": {"EXAMINING", "REVIEW_REQUIRED", "CLEARED_FOR_PROCESSING", "FAILED", "QUARANTINED", "CANCELLED"},
    "EXAMINING": {"REVIEW_REQUIRED", "CLEARED_FOR_PROCESSING", "FAILED", "QUARANTINED", "CANCELLED"},
    "REVIEW_REQUIRED": {"CLEARED_FOR_PROCESSING", "QUARANTINED", "EXAMINING", "CANCELLED"},
    "CLEARED_FOR_PROCESSING": {"PROCESSING", "EXAMINING", "QUARANTINED", "CANCELLED"},
    "PROCESSING": {"PROCESSED", "FAILED", "QUARANTINED", "CANCELLED"},
    "PROCESSED": {"EXAMINING", "PROCESSING", "REVIEW_REQUIRED", "QUARANTINED"},
    "FAILED": {"VALIDATING", "EXAMINING", "CANCELLED", "QUARANTINED"},
    "QUARANTINED": {"VALIDATING"},  # Explicit re-validation required to leave quarantine
    "CANCELLED": {"VALIDATING"},
}

BLOCKED_STATES = {"QUARANTINED", "FAILED", "CANCELLED"}


@dataclass
class GatekeeperDecision:
    allowed: bool
    operation: str
    source_id: str
    case_id: str
    state: str
    reason: str
    details: Dict[str, Any] = field(default_factory=dict)


def compute_sha256(file_path: Path) -> str:
    h = hashlib.sha256()
    with open(file_path, "rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def record_custody_event(
    case_id: str,
    source_id: str,
    actor: str,
    action: str,
    sha256_before: str = "",
    sha256_after: str = "",
    details: str = "",
) -> str:
    ev_id = f"COC-{uuid.uuid4().hex[:10].upper()}"
    with db_manager.get_db_connection() as conn:
        conn.execute(
            """
            INSERT INTO chain_of_custody_events (
                event_id, case_id, source_id, actor, action, sha256_before, sha256_after, details, timestamp
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (ev_id, case_id or "", source_id or "", actor, action, sha256_before, sha256_after, details[:500], db_manager._now()),
        )
    return ev_id


def get_chain_of_custody(source_id: Optional[str] = None, case_id: Optional[str] = None) -> List[Dict[str, Any]]:
    q = "SELECT * FROM chain_of_custody_events WHERE 1=1"
    params: List[Any] = []
    if source_id:
        q += " AND source_id = ?"
        params.append(source_id)
    if case_id:
        q += " AND case_id = ?"
        params.append(case_id)
    q += " ORDER BY timestamp DESC LIMIT 500"
    with db_manager.get_db_connection() as conn:
        rows = conn.execute(q, tuple(params)).fetchall()
        return [dict(r) for r in rows]


def register_evidence_lifecycle(
    source_id: str,
    case_id: str,
    sha256: str = "",
    state: str = "REGISTERED",
    reason: str = "Registered at intake",
) -> None:
    if state not in LIFECYCLE_STATES:
        raise ValueError(f"Invalid lifecycle state: {state}")
    now = db_manager._now()
    with db_manager.get_db_connection() as conn:
        conn.execute(
            """
            INSERT INTO evidence_lifecycle (source_id, case_id, state, sha256, updated_at, last_reason)
            VALUES (?, ?, ?, ?, ?, ?)
            ON CONFLICT(source_id) DO UPDATE SET
                case_id = excluded.case_id,
                state = excluded.state,
                sha256 = CASE WHEN excluded.sha256 != '' THEN excluded.sha256 ELSE evidence_lifecycle.sha256 END,
                updated_at = excluded.updated_at,
                last_reason = excluded.last_reason
            """,
            (source_id, case_id, state, sha256, now, reason),
        )
    record_custody_event(case_id, source_id, "EvidenceGatekeeper", f"STATE:{state}", sha256_after=sha256, details=reason)


def get_lifecycle_state(source_id: str) -> Optional[Dict[str, Any]]:
    with db_manager.get_db_connection() as conn:
        row = conn.execute("SELECT * FROM evidence_lifecycle WHERE source_id = ?", (source_id,)).fetchone()
        return dict(row) if row else None


def transition_lifecycle(source_id: str, new_state: str, reason: str = "") -> Dict[str, Any]:
    if new_state not in LIFECYCLE_STATES:
        raise ValueError(f"Unknown lifecycle state: {new_state}")
    src = db_manager.get_source_by_id(source_id)
    if not src:
        raise ValueError(f"Evidence source not found: {source_id}")

    cur = get_lifecycle_state(source_id)
    if cur is None:
        register_evidence_lifecycle(
            source_id=source_id,
            case_id=src.get("investigation_id") or "INV-2026-HQ-0941",
            sha256=src.get("sha256_hash") or "",
            state="REGISTERED",
        )
        cur = get_lifecycle_state(source_id)

    old_state = cur["state"]
    if old_state != new_state:
        allowed_next = ALLOWED_TRANSITIONS.get(old_state, set())
        if new_state not in allowed_next:
            raise ValueError(f"Invalid lifecycle transition for {source_id}: {old_state} -> {new_state}")

    now = db_manager._now()
    with db_manager.get_db_connection() as conn:
        conn.execute(
            "UPDATE evidence_lifecycle SET state = ?, updated_at = ?, last_reason = ? WHERE source_id = ?",
            (new_state, now, reason, source_id),
        )
    record_custody_event(
        cur["case_id"],
        source_id,
        "EvidenceGatekeeper",
        f"TRANSITION:{old_state}->{new_state}",
        sha256_before=cur.get("sha256", ""),
        sha256_after=cur.get("sha256", ""),
        details=reason,
    )
    return get_lifecycle_state(source_id) or {}


def escalate_hash_mismatch(
    source_id: str,
    expected_sha256: str,
    actual_sha256: str,
    stage: str,
    exam_id: str = "",
    case_id: str = "",
    actor: str = "EvidenceGatekeeper",
    incident_id: Optional[str] = None,
    reason: str = "",
) -> Dict[str, Any]:
    """Quarantine evidence and record an idempotent chain-of-custody integrity incident.

    Never overwrites the original expected hash and never deletes/modifies the file.
    """
    src = db_manager.get_source_by_id(source_id) if source_id else None
    resolved_case = case_id or (src.get("investigation_id") if src else "") or ""
    exp = (expected_sha256 or (src.get("sha256_hash") if src else "") or "").strip()
    act = (actual_sha256 or "").strip()

    # Idempotency: avoid duplicate custody incidents for the same (source_id, exam_id, actual_sha256)
    if source_id:
        try:
            with db_manager.get_db_connection() as conn:
                existing = conn.execute(
                    "SELECT event_id, details FROM chain_of_custody_events "
                    "WHERE source_id = ? AND action = 'INTEGRITY_MISMATCH' AND sha256_after = ? "
                    "ORDER BY timestamp DESC LIMIT 5",
                    (source_id, act),
                ).fetchall()
                for row in existing:
                    det = str(row["details"] or "")
                    if (exam_id and f"exam_id={exam_id}" in det) or (not exam_id and f"stage={stage}" in det):
                        cur = get_lifecycle_state(source_id)
                        return {
                            "incident_id": row["event_id"],
                            "source_id": source_id,
                            "case_id": resolved_case,
                            "expected_sha256": exp,
                            "actual_sha256": act,
                            "stage": stage,
                            "exam_id": exam_id,
                            "quarantined": bool(cur and cur.get("state") == "QUARANTINED"),
                            "quarantine_error": "",
                            "custody_logged": True,
                            "custody_error": "",
                            "blocked": True,
                            "duplicate": True,
                        }
        except Exception:
            pass

    inc_id = incident_id or f"INC-{uuid.uuid4().hex[:10].upper()}"
    msg = reason or f"SHA-256 integrity mismatch detected at {stage}"
    quarantined = False
    quarantine_error = ""

    if src and source_id:
        try:
            cur = get_lifecycle_state(source_id)
            if cur is None:
                register_evidence_lifecycle(source_id, resolved_case or "INV-2026-HQ-0941", exp, "QUARANTINED", msg)
            elif cur.get("state") != "QUARANTINED":
                transition_lifecycle(source_id, "QUARANTINED", msg)
        except Exception as exc:
            quarantine_error = f"{type(exc).__name__}: {exc}"
        try:
            after_lc = get_lifecycle_state(source_id)
            quarantined = bool(after_lc and after_lc.get("state") == "QUARANTINED")
            if quarantined:
                quarantine_error = ""
            elif not quarantine_error:
                quarantine_error = f"Lifecycle state remained {after_lc.get('state') if after_lc else 'MISSING'}"
        except Exception as exc2:
            if not quarantine_error:
                quarantine_error = f"{type(exc2).__name__}: {exc2}"
    else:
        quarantine_error = "Unregistered source_id; lifecycle quarantine skipped"

    detail_str = (
        f"incident_id={inc_id}; stage={stage}; exam_id={exam_id}; "
        f"quarantined={quarantined}; error={quarantine_error}; msg={msg}"
    )
    custody_logged = False
    custody_error = ""
    ev_id = inc_id
    try:
        ev_id = record_custody_event(
            resolved_case,
            source_id or "",
            actor,
            "INTEGRITY_MISMATCH",
            sha256_before=exp,
            sha256_after=act,
            details=detail_str,
        )
        custody_logged = True
    except Exception as exc:
        custody_error = f"{type(exc).__name__}: {exc}"

    if quarantine_error and src and source_id and custody_logged:
        try:
            record_custody_event(
                resolved_case,
                source_id,
                actor,
                "INTEGRITY_QUARANTINE_FAILURE",
                sha256_before=exp,
                sha256_after=act,
                details=detail_str,
            )
        except Exception as exc:
            if not custody_error:
                custody_error = f"{type(exc).__name__}: {exc}"

    return {
        "incident_id": ev_id,
        "source_id": source_id,
        "case_id": resolved_case,
        "expected_sha256": exp,
        "actual_sha256": act,
        "stage": stage,
        "exam_id": exam_id,
        "quarantined": quarantined,
        "quarantine_error": quarantine_error,
        "custody_logged": custody_logged,
        "custody_error": custody_error,
        "blocked": True,
        "duplicate": False,
    }


def validate_evidence_file(
    file_path: str | Path,
    expected_modality: Optional[str] = None,
    expected_sha256: Optional[str] = None,
) -> Tuple[bool, str, Dict[str, Any]]:
    """Verify existence, non-zero size, container/header readability, and SHA-256."""
    p = Path(file_path)
    details: Dict[str, Any] = {"path": str(p)}
    if not p.is_file():
        return False, f"Evidence file missing on disk: {p.name}", details
    size = p.stat().st_size
    details["size_bytes"] = size
    if size <= 0:
        return False, f"Evidence file is empty (0 bytes): {p.name}", details

    actual_sha = compute_sha256(p)
    details["sha256"] = actual_sha
    if expected_sha256 and actual_sha.lower() != expected_sha256.lower():
        return False, f"SHA-256 integrity mismatch for {p.name}", details

    mod = (expected_modality or "").upper()
    if mod == "CCTV":
        cap = cv2.VideoCapture(str(p))
        ok = cap.isOpened()
        frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0) if ok else 0
        fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0) if ok else 0.0
        cap.release()
        details.update({"frames": frames, "fps": fps})
        if not ok or frames <= 0:
            return False, f"Corrupt or unreadable video container: {p.name}", details
    elif mod == "PHOTO":
        try:
            with Image.open(p) as im:
                im.verify()
        except Exception as exc:
            return False, f"Corrupt or unreadable image file {p.name}: {exc}", details
    elif mod == "AUDIO":
        if size < 16:
            return False, f"Audio file too small to contain valid stream: {p.name}", details

    return True, "Validated", details


def _record_decision(dec: GatekeeperDecision) -> None:
    with db_manager.get_db_connection() as conn:
        conn.execute(
            """
            INSERT INTO gatekeeper_decisions (
                decision_id, case_id, source_id, operation, allowed, state_at_check, reason, details_json, created_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                f"GK-{uuid.uuid4().hex[:10].upper()}",
                dec.case_id,
                dec.source_id,
                dec.operation,
                1 if dec.allowed else 0,
                dec.state,
                dec.reason,
                json.dumps(dec.details, default=str),
                db_manager._now(),
            ),
        )


def authorize_operation(
    source_id: str,
    operation: str,
    case_id: Optional[str] = None,
    strict_forensic_clearance: bool = False,
) -> GatekeeperDecision:
    """Backend gatekeeper enforcing case scope, file integrity, SHA-256, and lifecycle clearance."""
    src = db_manager.get_source_by_id(source_id)
    if not src:
        dec = GatekeeperDecision(False, operation, source_id, case_id or "", "MISSING", "Evidence ID not registered")
        _record_decision(dec)
        return dec

    ev_case = src.get("investigation_id") or "INV-2026-HQ-0941"
    if case_id and ev_case != case_id:
        dec = GatekeeperDecision(
            False,
            operation,
            source_id,
            case_id,
            "WRONG_CASE",
            f"Evidence {source_id} belongs to case {ev_case}, not active case {case_id}",
        )
        _record_decision(dec)
        return dec

    lc = get_lifecycle_state(source_id)
    if lc is None:
        register_evidence_lifecycle(
            source_id=source_id,
            case_id=ev_case,
            sha256=src.get("sha256_hash") or "",
            state="REGISTERED",
            reason="Backfilled lifecycle on gatekeeper check",
        )
        lc = get_lifecycle_state(source_id)

    state = lc["state"]
    if state in BLOCKED_STATES:
        dec = GatekeeperDecision(
            False,
            operation,
            source_id,
            ev_case,
            state,
            f"Operation {operation} blocked: evidence state is {state} ({lc.get('last_reason', '')})",
        )
        _record_decision(dec)
        return dec

    ok, reason, details = validate_evidence_file(
        src.get("file_path", ""),
        expected_modality=src.get("modality"),
        expected_sha256=src.get("sha256_hash") or None,
    )
    if not ok:
        actual_sha = str(details.get("sha256") or "")
        exp_sha = str(src.get("sha256_hash") or "")
        if exp_sha and actual_sha and actual_sha.lower() != exp_sha.lower():
            inc = escalate_hash_mismatch(
                source_id=source_id,
                expected_sha256=exp_sha,
                actual_sha256=actual_sha,
                stage=f"GATEKEEPER:{operation}",
                case_id=ev_case,
                reason=reason,
            )
            state_out = "QUARANTINED" if inc.get("quarantined") else "INTEGRITY_BLOCKED"
            details["integrity_incident"] = inc
            dec = GatekeeperDecision(False, operation, source_id, ev_case, state_out, reason, details)
        else:
            try:
                transition_lifecycle(source_id, "QUARANTINED", reason)
            except Exception:
                register_evidence_lifecycle(source_id, ev_case, exp_sha, "QUARANTINED", reason)
            dec = GatekeeperDecision(False, operation, source_id, ev_case, "QUARANTINED", reason, details)
        _record_decision(dec)
        return dec

    if strict_forensic_clearance and state not in ("CLEARED_FOR_PROCESSING", "PROCESSED"):
        dec = GatekeeperDecision(
            False,
            operation,
            source_id,
            ev_case,
            state,
            f"Strict forensic clearance required before {operation} (current state: {state})",
            details,
        )
        _record_decision(dec)
        return dec

    dec = GatekeeperDecision(True, operation, source_id, ev_case, state, "Authorized", details)
    _record_decision(dec)
    return dec


# ---------------------------------------------------------------------------
# Durable Processing Jobs
# ---------------------------------------------------------------------------
def create_job(
    case_id: str,
    operation: str,
    source_id: str = "",
    payload: Optional[Dict[str, Any]] = None,
    allow_duplicate: bool = False,
) -> str:
    _recover_once()
    job_id = f"JOB-{uuid.uuid4().hex[:10].upper()}"
    now = db_manager._now()
    with _JOB_CREATE_LOCK:
        with db_manager.get_db_connection() as conn:
            if not allow_duplicate:
                existing = conn.execute(
                    """
                    SELECT job_id, status FROM processing_jobs
                    WHERE case_id = ? AND source_id = ? AND operation = ? AND status IN ('QUEUED', 'RUNNING')
                    ORDER BY created_at DESC LIMIT 1
                    """,
                    (case_id, source_id or "", operation),
                ).fetchone()
                if existing:
                    raise DuplicateJobError(
                        f"Duplicate active job blocked for ({case_id}, {source_id}, {operation}): "
                        f"{existing['job_id']} ({existing['status']})"
                    )
            conn.execute(
                """
                INSERT INTO processing_jobs (
                    job_id, case_id, source_id, operation, status, progress, payload_json, created_at, updated_at
                ) VALUES (?, ?, ?, ?, 'QUEUED', 0.0, ?, ?, ?)
                """,
                (job_id, case_id, source_id or "", operation, json.dumps(payload or {}, default=str), now, now),
            )
    return job_id


def update_job(job_id: str, status: str = "RUNNING", progress: float = 0.0) -> None:
    with db_manager.get_db_connection() as conn:
        conn.execute(
            "UPDATE processing_jobs SET status = ?, progress = ?, updated_at = ? WHERE job_id = ?",
            (status, round(float(progress), 3), db_manager._now(), job_id),
        )


def complete_job(job_id: str, result: Optional[Dict[str, Any]] = None) -> None:
    now = db_manager._now()
    with db_manager.get_db_connection() as conn:
        conn.execute(
            "UPDATE processing_jobs SET status = 'COMPLETED', progress = 1.0, result_json = ?, updated_at = ?, finished_at = ? WHERE job_id = ?",
            (json.dumps(result or {}, default=str), now, now, job_id),
        )


def fail_job(job_id: str, error: str) -> None:
    now = db_manager._now()
    with db_manager.get_db_connection() as conn:
        conn.execute(
            "UPDATE processing_jobs SET status = 'FAILED', error = ?, updated_at = ?, finished_at = ? WHERE job_id = ?",
            ((error or "")[:2000], now, now, job_id),
        )


def cancel_job(job_id: str, reason: str = "Cancelled by investigator") -> None:
    now = db_manager._now()
    with db_manager.get_db_connection() as conn:
        conn.execute(
            "UPDATE processing_jobs SET status = 'CANCELLED', error = ?, updated_at = ?, finished_at = ? WHERE job_id = ?",
            (reason[:500], now, now, job_id),
        )


def recover_interrupted_jobs(before_iso: Optional[str] = None) -> int:
    """Mark stale QUEUED/RUNNING jobs from an interrupted run as FAILED."""
    cutoff = before_iso or db_manager._now()
    with db_manager.get_db_connection() as conn:
        cur = conn.execute(
            """
            UPDATE processing_jobs
            SET status = 'FAILED',
                error = 'Interrupted by application restart; safe to re-run.',
                updated_at = ?,
                finished_at = ?
            WHERE status IN ('QUEUED', 'RUNNING') AND created_at <= ?
            """,
            (cutoff, cutoff, cutoff),
        )
        return cur.rowcount


def list_jobs(case_id: Optional[str] = None, status: Optional[str] = None, limit: int = 100) -> List[Dict[str, Any]]:
    _recover_once()
    q = "SELECT * FROM processing_jobs WHERE 1=1"
    params: List[Any] = []
    if case_id:
        q += " AND case_id = ?"
        params.append(case_id)
    if status:
        q += " AND status = ?"
        params.append(status)
    q += " ORDER BY created_at DESC LIMIT ?"
    params.append(limit)
    with db_manager.get_db_connection() as conn:
        rows = conn.execute(q, tuple(params)).fetchall()
        return [dict(r) for r in rows]
