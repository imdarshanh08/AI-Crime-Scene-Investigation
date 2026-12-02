"""Persistence for the Digital Forensics Core (tables from migration 14)."""

from __future__ import annotations

import json
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Dict, List, Optional

import pandas as pd

from storage import db_manager


@contextmanager
def _store_db(db_path: Optional[Path | str] = None):
    if db_path is not None:
        with db_manager.scoped_master_db(db_path):
            yield
    else:
        yield


def _now() -> str:
    return db_manager._now()


def create_examination(exam: Dict[str, Any], db_path: Optional[Path | str] = None) -> None:
    cols = ["exam_id", "batch_id", "context", "context_ref", "is_simulation", "file_name", "file_path",
            "file_size_bytes", "sha256_at_intake", "status", "stage", "progress", "engine_version", "created_at"]
    exam = {**exam, "created_at": exam.get("created_at") or _now()}
    with _store_db(db_path):
        with db_manager.get_db_connection() as conn:
            conn.execute(f"INSERT INTO forensic_examinations ({', '.join(cols)}) VALUES ({', '.join('?' * len(cols))})",
                         [exam.get(c) for c in cols])
        db_manager.log_investigator_action("Forensic examination queued", "ForensicExamination", exam["exam_id"],
                                           f"{exam['file_name']} ({exam['context']}), SHA-256 {exam['sha256_at_intake']}")


def update_progress(exam_id: str, stage: str, progress: float, status: str = "RUNNING",
                    db_path: Optional[Path | str] = None) -> None:
    with _store_db(db_path):
        with db_manager.get_db_connection() as conn:
            conn.execute("UPDATE forensic_examinations SET stage = ?, progress = ?, status = ?, "
                         "started_at = CASE WHEN started_at = '' THEN ? ELSE started_at END WHERE exam_id = ?",
                         (stage, round(progress, 3), status, _now(), exam_id))


def claim_for_run(exam_id: str, db_path: Optional[Path | str] = None) -> bool:
    """QUEUED -> RUNNING in one guarded update; False if it was not queued (for example cancelled)."""
    with _store_db(db_path):
        with db_manager.get_db_connection() as conn:
            cur = conn.execute("UPDATE forensic_examinations SET status = 'RUNNING', stage = 'Starting', "
                               "started_at = CASE WHEN started_at = '' THEN ? ELSE started_at END "
                               "WHERE exam_id = ? AND status = 'QUEUED'", (_now(), exam_id))
            return cur.rowcount == 1


def cancel_if_queued(exam_id: str, reason: str, db_path: Optional[Path | str] = None) -> bool:
    """QUEUED -> CANCELLED in one guarded update; a running or finished examination is never touched."""
    with _store_db(db_path):
        with db_manager.get_db_connection() as conn:
            cur = conn.execute("UPDATE forensic_examinations SET status = 'CANCELLED', stage = 'Cancelled before start', "
                               "assessment = 'INCONCLUSIVE', error = ?, finished_at = ? "
                               "WHERE exam_id = ? AND status = 'QUEUED'", (reason, _now(), exam_id))
            return cur.rowcount == 1


def save_results(exam_id: str, tests: List[Any], assessment: str, reason: str, summary: Dict[str, Any],
                 sha_verified: str, hash_status: str, db_path: Optional[Path | str] = None) -> None:
    findings = [f for t in tests for f in t.findings]
    with _store_db(db_path):
        with db_manager.get_db_connection() as conn:
            conn.execute("DELETE FROM forensic_test_results WHERE exam_id = ?", (exam_id,))
            conn.execute("DELETE FROM forensic_findings WHERE exam_id = ?", (exam_id,))
            for t in tests:
                conn.execute("INSERT INTO forensic_test_results (exam_id, test_key, title, status, summary, metrics_json, "
                             "duration_s) VALUES (?, ?, ?, ?, ?, ?, ?)",
                             (exam_id, t.test_key, t.title, t.status, t.summary, json.dumps(t.metrics, default=str),
                              t.duration_s))
            for i, f in enumerate(findings, 1):
                conn.execute("INSERT INTO forensic_findings (finding_id, exam_id, test_key, kind, strength, t_start, t_end, "
                             "frame_start, frame_end, metric_name, metric_value, threshold, explanation, image_path) "
                             "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                             (f"{exam_id}-F{i:03d}", exam_id, f.test_key, f.kind, f.strength, f.t_start, f.t_end,
                              f.frame_start, f.frame_end, f.metric_name, f.metric_value, f.threshold, f.explanation,
                              f.image_path))
            conn.execute("UPDATE forensic_examinations SET status = 'COMPLETED', stage = 'Done', progress = 1, "
                         "assessment = ?, assessment_reason = ?, findings_count = ?, summary_json = ?, sha256_verified = ?, "
                         "hash_status = ?, finished_at = ? WHERE exam_id = ?",
                         (assessment, reason, sum(1 for f in findings if f.strength in ("moderate", "strong")),
                          json.dumps(summary, default=str), sha_verified, hash_status, _now(), exam_id))
        db_manager.log_investigator_action("Forensic examination completed", "ForensicExamination", exam_id,
                                           f"{assessment}: {reason}; hash {hash_status}")


def mark_failed(exam_id: str, error: str, db_path: Optional[Path | str] = None) -> None:
    with _store_db(db_path):
        with db_manager.get_db_connection() as conn:
            conn.execute("UPDATE forensic_examinations SET status = 'FAILED', assessment = 'INCONCLUSIVE', stage = 'Failed', "
                         "error = ?, finished_at = ? WHERE exam_id = ?", (error[:2000], _now(), exam_id))
        db_manager.log_investigator_action("Forensic examination failed", "ForensicExamination", exam_id, error[:300])


def recover_interrupted(before: str) -> int:
    """Examinations left QUEUED/RUNNING by a previous process can never finish; mark them so."""
    with db_manager.get_db_connection() as conn:
        cur = conn.execute("UPDATE forensic_examinations SET status = 'FAILED', assessment = 'INCONCLUSIVE', "
                           "error = 'Interrupted: the application stopped before the examination finished. Re-run it.', "
                           "stage = 'Interrupted' WHERE status IN ('QUEUED', 'RUNNING') AND created_at < ?", (before,))
        return cur.rowcount


def get_examination(exam_id: str) -> Optional[Dict[str, Any]]:
    with db_manager.get_db_connection() as conn:
        r = conn.execute("SELECT * FROM forensic_examinations WHERE exam_id = ?", (exam_id,)).fetchone()
    if r is None:
        return None
    d = dict(r)
    d["summary"] = json.loads(d.get("summary_json") or "{}")
    return d


def list_examinations(context: Optional[str] = None, batch_id: Optional[str] = None,
                      context_ref: Optional[str] = None, limit: int = 500) -> pd.DataFrame:
    q, p = "SELECT * FROM forensic_examinations WHERE 1=1", []
    for col, val in (("context", context), ("batch_id", batch_id), ("context_ref", context_ref)):
        if val:
            q += f" AND {col} = ?"
            p.append(val)
    q += " ORDER BY created_at DESC LIMIT ?"
    p.append(limit)
    with db_manager.get_db_connection() as conn:
        return pd.read_sql_query(q, conn, params=p)


def get_tests(exam_id: str) -> List[Dict[str, Any]]:
    with db_manager.get_db_connection() as conn:
        rows = conn.execute("SELECT * FROM forensic_test_results WHERE exam_id = ? ORDER BY test_key", (exam_id,)).fetchall()
    out = []
    for r in rows:
        d = dict(r)
        d["metrics"] = json.loads(d.get("metrics_json") or "{}")
        out.append(d)
    return out


def get_findings(exam_id: str) -> pd.DataFrame:
    with db_manager.get_db_connection() as conn:
        return pd.read_sql_query("SELECT * FROM forensic_findings WHERE exam_id = ? ORDER BY t_start, test_key",
                                 conn, params=(exam_id,))


def latest_for_hash(sha256: str) -> Optional[Dict[str, Any]]:
    with db_manager.get_db_connection() as conn:
        r = conn.execute("SELECT exam_id FROM forensic_examinations WHERE sha256_at_intake = ? AND status = 'COMPLETED' "
                         "ORDER BY created_at DESC LIMIT 1", (sha256,)).fetchone()
    return get_examination(r["exam_id"]) if r else None


def set_review(exam_id: str, status: str, notes: str) -> None:
    if status not in db_manager.REVIEW_STATUSES:
        raise ValueError(f"Invalid review status {status}")
    with db_manager.get_db_connection() as conn:
        old = conn.execute("SELECT review_status FROM forensic_examinations WHERE exam_id = ?", (exam_id,)).fetchone()
        conn.execute("UPDATE forensic_examinations SET review_status = ?, reviewer_notes = ?, reviewed_at = ? "
                     "WHERE exam_id = ?", (status, notes, _now(), exam_id))
    db_manager.log_investigator_action(f"Forensic review: {old['review_status'] if old else '?'} -> {status}",
                                       "ForensicExamination", exam_id, notes)


def record_hash_check(exam_id: str, sha_now: str, status: str) -> None:
    with db_manager.get_db_connection() as conn:
        conn.execute("UPDATE forensic_examinations SET sha256_verified = ?, hash_status = ? WHERE exam_id = ?",
                     (sha_now, status, exam_id))
    db_manager.log_investigator_action("Evidence hash re-verified", "ForensicExamination", exam_id, status)


def latest_for_path(file_path: str) -> Optional[Dict[str, Any]]:
    with db_manager.get_db_connection() as conn:
        r = conn.execute("SELECT exam_id FROM forensic_examinations WHERE file_path = ? ORDER BY created_at DESC LIMIT 1",
                         (str(file_path),)).fetchone()
    return get_examination(r["exam_id"]) if r else None
