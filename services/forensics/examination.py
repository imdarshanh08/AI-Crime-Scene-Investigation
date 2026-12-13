"""Digital Forensics Core: examination orchestrator shared by FIND, INVESTIGATE and PROTECT.

    submit_files(paths, context=...)   -> exam ids, hashed immediately, queued
    a single background worker          -> runs all 11 tests, writes results
    examine_now(path, ...)              -> synchronous run (tests, benchmarks, CLI)

The original file is opened read-only for hashing, probing and decoding. Derived
artefacts (review frames, spectrograms) go to outputs/forensics/<exam_id>/. The
SHA-256 is computed before analysis and re-computed afterwards; any difference is
reported as FILE INTEGRITY MISMATCH, separately from the tampering assessment.
"""

from __future__ import annotations

import hashlib
import threading
import time
import uuid
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, List, Optional, Tuple

import cv2
import numpy as np

from core.config import OUTPUT_DIR, get_logger
from services.forensics import audio_tests, video_tests
from services.forensics.findings import (ASSESS_INCONCLUSIVE, COMPLETED, FAILED, HIGH_CONCERN, INCONCLUSIVE,
                                         MODERATE, NO_ANOMALY, POTENTIAL_TAMPERING, SKIPPED, STRONG, TestResult)
from services.forensics.frame_features import extract_features, extract_frame
from services.forensics.probe import probe
from storage import forensic_store as store

log = get_logger("forensics")
ENGINE_VERSION = "dfc-1.0"
FORENSICS_DIR = OUTPUT_DIR / "forensics"
MAX_REVIEW_FRAMES = 12
MIN_DURATION_S = 1.0

STAGES = ["Hashing", "Metadata", "Timestamps", "Decoding frames", "Frame tests", "Audio", "Review frames",
          "Assessment"]


def sha256_file(path: str | Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


# ---------------------------------------------------------------------------
# Assessment
# ---------------------------------------------------------------------------
def assess(tests: List[TestResult]) -> Tuple[str, str]:
    """Map test outcomes to one of four outcomes with a stated reason.

    INCONCLUSIVE  timestamp test and frame decoding both unusable
    HIGH_CONCERN  >= 2 strong findings from different tests, or any corroborated splice indicator
    POTENTIAL     >= 1 strong finding, or >= 2 moderate findings
    NO_ANOMALY    otherwise (info/weak context only)
    """
    by = {t.test_key: t for t in tests}
    core_failed = all(by.get(k) is None or by[k].status in (FAILED, INCONCLUSIVE)
                      for k in ("T05_timestamps", "T03_continuity"))
    if core_failed:
        return ASSESS_INCONCLUSIVE, "Timestamps and frames could not be examined."
    findings = [f for t in tests for f in t.findings]
    strong = [f for f in findings if f.strength == STRONG]
    moderate = [f for f in findings if f.strength == MODERATE]
    # Co-located T06 encoding regime shift within 4.0 s of an abrupt scene change reflects the
    # scene cut's bitrate shift rather than independent corroborating manipulation evidence.
    cut_times = [f.t_start for f in moderate if f.kind == "ABRUPT_SCENE_CHANGE" and f.t_start is not None]
    eff_moderate = [
        f for f in moderate
        if not (
            f.kind == "ENCODING_REGIME_CHANGE"
            and f.t_start is not None
            and any(abs(f.t_start - ct) <= 4.0 for ct in cut_times)
        )
    ]
    strong_tests = {f.test_key for f in strong}
    kinds = sorted({f.kind for f in strong + eff_moderate})
    if any(f.kind in ("SPLICE_INDICATOR", "CORROBORATED_INDICATORS", "INSERTED_SEGMENT") for f in strong) or len(strong_tests) >= 2:
        return HIGH_CONCERN, (f"{len(strong)} strong indicator(s) from {len(strong_tests)} independent test(s): "
                              f"{', '.join(kinds)}.")
    if strong or len(eff_moderate) >= 2:
        return POTENTIAL_TAMPERING, f"{len(strong)} strong and {len(eff_moderate)} moderate indicator(s): {', '.join(kinds)}."
    if eff_moderate or moderate:
        obs = eff_moderate[0] if eff_moderate else moderate[0]
        return NO_ANOMALY, f"One isolated moderate observation ({obs.kind}) below the reporting threshold."
    return NO_ANOMALY, "No moderate or strong indicators in any test."


# ---------------------------------------------------------------------------
# Test 10: frames for investigator review (originals untouched)
# ---------------------------------------------------------------------------
def _review_frames(path: str, exam_dir: Path, tests: List[TestResult], fps_hint: float) -> TestResult:
    t0 = time.perf_counter()
    findings = sorted([f for t in tests for f in t.findings if f.strength in (MODERATE, STRONG)
                       and f.t_start is not None], key=lambda f: (f.strength != STRONG, f.t_start))
    exam_dir.mkdir(parents=True, exist_ok=True)
    made = 0
    for f in findings[:MAX_REVIEW_FRAMES]:
        step = 1.0 / max(fps_hint, 1.0)
        times = [max(f.t_start - step, 0), f.t_start, (f.t_end or f.t_start) + step]
        tiles = []
        for t, label in zip(times, ("before", "at finding", "after")):
            img = extract_frame(path, t)
            if img is None:
                continue
            img = cv2.resize(img, (426, int(426 * img.shape[0] / img.shape[1])))
            cv2.putText(img, f"{label} {t:.2f}s", (8, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)
            tiles.append(img)
        if len(tiles) >= 2:
            h = min(t.shape[0] for t in tiles)
            out = exam_dir / f"finding_{made + 1:02d}_{f.kind.lower()}_{f.t_start:.2f}s.jpg"
            cv2.imwrite(str(out), np.hstack([t[:h] for t in tiles]))
            f.image_path = str(out)
            made += 1
    return TestResult("T10_media", COMPLETED,
                      f"{made} before/at/after frame comparison(s) saved for the strongest findings. Use the "
                      "enhancement studio on extracted frames; enhancement never alters the original video.",
                      {"review_images": made, "folder": str(exam_dir)}, [], round(time.perf_counter() - t0, 3))


# ---------------------------------------------------------------------------
# Core run
# ---------------------------------------------------------------------------
def run_tests(path: str, exam_dir: Path, progress: Callable[[str, float], None] = lambda s, p: None,
              classify_audio: bool = True, verified_recording_start: str = "") -> Dict[str, Any]:
    progress("Metadata", 0.08)
    pr = probe(path)
    tests: List[TestResult] = [video_tests.test_metadata(pr, verified_recording_start)]
    progress("Timestamps", 0.15)
    ts = video_tests.test_timestamps(pr)
    tests.append(ts)
    ff = None
    if pr.ok:
        progress("Decoding frames", 0.2)
        try:
            ff = extract_features(path, progress=lambda f: progress("Decoding frames", 0.2 + 0.45 * f))
        except Exception as exc:
            log.warning("frame decode failed for %s: %s", path, exc)
    progress("Frame tests", 0.66)
    tests += [video_tests.test_continuity(pr, ff), video_tests.test_duplicates(ff), video_tests.test_compression(pr)]
    tests.append(video_tests.test_tampering(ff, tests))
    tests.append(video_tests.test_coverage(ff, ts))
    progress("Audio", 0.75)
    audio, wav = audio_tests.run_audio_test(path, pr, exam_dir / "spectrogram.png", classify=classify_audio)
    tests.append(audio)
    tests.append(audio_tests.run_av_sync_test(pr, wav))
    progress("Review frames", 0.88)
    fps = (ts.metrics or {}).get("nominal_fps") or 25.0
    tests.append(_review_frames(path, exam_dir, tests, fps))
    duration = (tests[0].metrics or {}).get("duration_s") or 0
    if pr.ok and duration and duration < MIN_DURATION_S:
        for t in tests:
            if t.status == COMPLETED and t.test_key in ("T03_continuity", "T04_duplicates", "T07_tampering"):
                t.status = INCONCLUSIVE
                t.summary += f" Video shorter than {MIN_DURATION_S} s; too short for a reliable assessment."
    assessment, reason = assess(tests)
    return {"tests": tests, "assessment": assessment, "reason": reason, "probe_ok": pr.ok,
            "probe_error": pr.error, "frames": len(ff) if ff is not None else 0}


def _resolve_source_id(path: str, context_ref: str = "") -> Optional[str]:
    """Best-effort lookup of a registered source_id without inventing one."""
    try:
        from storage import db_manager

        if context_ref:
            src = db_manager.get_source_by_id(context_ref)
            if src:
                return str(src["source_id"])
        norm = str(Path(path).resolve()) if Path(path).exists() else str(path)
        for s in db_manager.get_all_sources():
            sp = s.get("file_path") or ""
            if sp == path or (sp and Path(sp).exists() and str(Path(sp).resolve()) == norm):
                return str(s["source_id"])
    except Exception:
        pass
    return None


def _hash_test(sha_intake: str, sha_after: str, expected: Optional[str]) -> Tuple[TestResult, str]:
    status = "MATCH" if sha_after == sha_intake else "MISMATCH"
    if expected and (expected.lower() != sha_intake.lower() or expected.lower() != sha_after.lower()):
        status = "MISMATCH"
    summary = (f"SHA-256 {sha_intake}. Re-computed after analysis: {'identical' if sha_after == sha_intake else 'DIFFERENT'}."
               + (f" Previously registered hash {'matches' if expected.lower() == sha_intake.lower() and expected.lower() == sha_after.lower() else 'DOES NOT match'}."
                  if expected else "")
               + " A hash proves the file is unchanged since hashing, not that it was genuine before upload.")
    metrics = {"sha256_at_intake": sha_intake, "sha256_after_analysis": sha_after,
               "previously_registered_sha256": expected or "", "hash_status": status}
    return TestResult("T01_hash", COMPLETED, summary, metrics, []), status


def _summary(res: Dict[str, Any]) -> Dict[str, Any]:
    tests = res["tests"]
    meta = next((t.metrics for t in tests if t.test_key == "T02_metadata"), {})
    return {
        "tests": {t.test_key: t.status for t in tests},
        "strong": sum(1 for t in tests for f in t.findings if f.strength == STRONG),
        "moderate": sum(1 for t in tests for f in t.findings if f.strength == MODERATE),
        "duration_s": meta.get("duration_s"), "resolution": meta.get("resolution"), "codec": meta.get("video_codec"),
        "has_audio": bool(meta.get("audio")), "frames": res.get("frames"),
        "failed_or_skipped": [t.test_key for t in tests if t.status in (FAILED, SKIPPED, INCONCLUSIVE)],
    }


@dataclass(frozen=True)
class WorkerExecutionContext:
    """Immutable snapshot of database and output targets captured at submission time."""
    exam_id: str
    master_db_path: Path
    forensics_dir: Path
    source_path: Path
    sha256_at_intake: str
    expected_sha256: Optional[str]
    classify_audio: bool
    recorded_start: str
    source_id: Optional[str] = None
    is_simulation: bool = False


_LAST_WORKER_ERRORS: List[Tuple[str, str]] = []
_ACTIVE_FUTURES: List[Any] = []
_FUTURES_LOCK = threading.Lock()


def get_worker_errors() -> List[Tuple[str, str]]:
    """Return recorded (exam_id, error_message) pairs from failed worker error-logging."""
    with _FUTURES_LOCK:
        return list(_LAST_WORKER_ERRORS)


def clear_worker_errors() -> None:
    with _FUTURES_LOCK:
        _LAST_WORKER_ERRORS.clear()


def _execute(ctx: WorkerExecutionContext) -> None:
    from storage import db_manager

    exam_id = ctx.exam_id
    path = str(ctx.source_path)
    sha_intake = ctx.sha256_at_intake
    expected_sha = ctx.expected_sha256
    classify_audio = ctx.classify_audio
    recorded_start = ctx.recorded_start
    source_id = ctx.source_id
    captured_db = ctx.master_db_path
    exam_dir = ctx.forensics_dir / exam_id

    def _safe_mark_failed(msg: str) -> None:
        try:
            store.mark_failed(exam_id, msg, db_path=captured_db)
        except Exception as mark_exc:
            err_detail = f"{msg} | secondary failure logging error: {type(mark_exc).__name__}: {mark_exc}"
            log.error("examination %s: failed to record failure in captured DB %s: %s", exam_id, captured_db, mark_exc)
            with _FUTURES_LOCK:
                _LAST_WORKER_ERRORS.append((exam_id, err_detail))

    with db_manager.scoped_master_db(captured_db):
        # Claim the job atomically: a cancel and a start can never both succeed.
        if not store.claim_for_run(exam_id, db_path=captured_db):
            current = store.get_examination(exam_id) or {}
            if current.get("status") == "CANCELLED":
                log.info("examination %s was cancelled before it started", exam_id)
                return
        try:
            from services.gatekeeper.gatekeeper import escalate_hash_mismatch

            def prog(stage, p):
                store.update_progress(exam_id, stage, p, db_path=captured_db)

            sha_pre = sha256_file(path)
            if expected_sha and (sha_pre.lower() != expected_sha.lower() or sha_intake.lower() != expected_sha.lower()):
                inc = escalate_hash_mismatch(
                    source_id=source_id or "",
                    expected_sha256=expected_sha,
                    actual_sha256=sha_pre,
                    stage="PRE_EXAMINATION",
                    exam_id=exam_id,
                    reason="File hash mismatch before forensic examination; normal processing halted.",
                )
                hash_result, _ = _hash_test(sha_intake, sha_pre, expected_sha)
                hash_result.metrics["integrity_incident"] = inc
                store.save_results(
                    exam_id, [hash_result], ASSESS_INCONCLUSIVE,
                    "Pre-examination SHA-256 mismatch detected; file quarantined and examination halted.",
                    {"tests": {"T01_hash": COMPLETED}, "strong": 0, "moderate": 0, "failed_or_skipped": []},
                    sha_pre, "MISMATCH", db_path=captured_db,
                )
                return

            prog("Metadata", 0.05)
            res = run_tests(path, exam_dir, prog, classify_audio, recorded_start)
            prog("Assessment", 0.95)
            sha_after = sha256_file(path)
            hash_result, hash_status = _hash_test(sha_intake, sha_after, expected_sha)
            if hash_status == "MISMATCH":
                inc = escalate_hash_mismatch(
                    source_id=source_id or "",
                    expected_sha256=expected_sha or sha_intake,
                    actual_sha256=sha_after,
                    stage="POST_EXAMINATION",
                    exam_id=exam_id,
                    reason="File hash changed during or after forensic examination.",
                )
                hash_result.metrics["integrity_incident"] = inc
            tests = [hash_result] + res["tests"]
            store.save_results(
                exam_id, tests, res["assessment"], res["reason"], _summary(res), sha_after, hash_status,
                db_path=captured_db,
            )
        except FileNotFoundError as exc:
            log.warning("examination %s: file/DB missing (%s)", exam_id, exc)
            _safe_mark_failed(
                f"The video file or captured database was unavailable before the examination finished ({exc})."
            )
        except Exception as exc:
            log.exception("examination %s failed", exam_id)
            _safe_mark_failed(f"The examination could not be completed ({type(exc).__name__}: {exc}).")


# ---------------------------------------------------------------------------
# Queue
# ---------------------------------------------------------------------------
_executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="forensics")
FINISHED_STATES = ("COMPLETED", "FAILED", "CANCELLED")


def cancel_queued(exam_id: str, actor: str = "Self-declared Investigator", reason: str = "") -> bool:
    """Cancel an examination that has not started yet; audited, and recorded in the custody chain of its case."""
    from storage import db_manager

    ex = store.get_examination(exam_id)
    if not ex:
        raise ValueError(f"Unknown examination {exam_id}")
    why = reason.strip() or "Cancelled by the investigator before it started."
    if not store.cancel_if_queued(exam_id, why):
        return False
    source_id = _resolve_source_id(str(ex.get("file_path") or ""), str(ex.get("context_ref") or ""))
    db_manager.log_investigator_action("Forensic examination cancelled before it started", "ForensicExamination",
                                       exam_id, f"{ex.get('file_name')}: {why} ({actor}, self-declared)")
    src = db_manager.get_source_by_id(source_id) if source_id else None
    if src and src.get("investigation_id"):
        from services.gatekeeper.gatekeeper import record_custody_event

        record_custody_event(src["investigation_id"], source_id, f"{actor} (self-declared)", "EXAM_CANCELLED",
                             sha256_before=str(ex.get("sha256_at_intake") or ""), details=f"{exam_id}: {why}")
    return True
_PROCESS_START = datetime.now().astimezone().strftime("%Y-%m-%d %H:%M:%S %Z")
_recover_lock = threading.Lock()
_recovered = False


def _recover_once() -> None:
    global _recovered
    with _recover_lock:
        if not _recovered:
            n = store.recover_interrupted(_PROCESS_START)
            if n:
                log.info("marked %d interrupted examination(s)", n)
            _recovered = True


def new_batch_id() -> str:
    return "BATCH-" + datetime.now().strftime("%Y%m%d-%H%M%S-") + uuid.uuid4().hex[:4].upper()


def submit_file(path: str | Path, context: str, context_ref: str = "", batch_id: Optional[str] = None,
                is_simulation: bool = False, expected_sha256: Optional[str] = None, classify_audio: bool = True,
                recorded_start: str = "") -> str:
    """Hash the file now (chain of custody starts here), record it, and queue the full examination."""
    from storage import db_manager

    _recover_once()
    p = Path(path)
    if not p.is_file():
        raise FileNotFoundError(str(p))
    sha = sha256_file(p)
    source_id = _resolve_source_id(str(p), context_ref)
    if not expected_sha256 and source_id:
        src = db_manager.get_source_by_id(source_id)
        if src and src.get("sha256_hash"):
            expected_sha256 = str(src["sha256_hash"])
    captured_db = Path(db_manager.MASTER_DB_PATH).resolve()
    captured_dir = Path(FORENSICS_DIR).resolve()
    exam_id = f"FX-{datetime.now().strftime('%Y%m%d%H%M%S')}-{uuid.uuid4().hex[:6].upper()}"
    store.create_examination({
        "exam_id": exam_id, "batch_id": batch_id or "", "context": context, "context_ref": context_ref,
        "is_simulation": int(is_simulation), "file_name": p.name, "file_path": str(p),
        "file_size_bytes": p.stat().st_size, "sha256_at_intake": sha, "status": "QUEUED", "stage": "Queued",
        "progress": 0.0, "engine_version": ENGINE_VERSION,
    }, db_path=captured_db)
    ctx = WorkerExecutionContext(
        exam_id=exam_id,
        master_db_path=captured_db,
        forensics_dir=captured_dir,
        source_path=p.resolve(),
        sha256_at_intake=sha,
        expected_sha256=expected_sha256,
        classify_audio=classify_audio,
        recorded_start=recorded_start,
        source_id=source_id,
        is_simulation=bool(is_simulation),
    )
    fut = _executor.submit(_execute, ctx)
    with _FUTURES_LOCK:
        _ACTIVE_FUTURES[:] = [f for f in _ACTIVE_FUTURES if not f.done()]
        _ACTIVE_FUTURES.append(fut)
    return exam_id


def submit_files(paths: Iterable[Tuple[str, str]], context: str, is_simulation: bool = False) -> Tuple[str, List[str]]:
    """paths: (file_path, context_ref). Returns (batch_id, exam_ids)."""
    batch = new_batch_id()
    ids = [submit_file(p, context, ref, batch, is_simulation) for p, ref in paths]
    return batch, ids


def examine_now(path: str | Path, out_dir: Optional[Path] = None, classify_audio: bool = True,
                expected_sha256: Optional[str] = None, source_id: Optional[str] = None) -> Dict[str, Any]:
    """Synchronous examination without database writes (validation, CLI)."""
    from services.gatekeeper.gatekeeper import escalate_hash_mismatch

    p = Path(path)
    if not p.is_file():
        raise FileNotFoundError(str(p))
    sha = sha256_file(p)
    sid = source_id or _resolve_source_id(str(p))
    if expected_sha256 and sha.lower() != expected_sha256.lower():
        inc = escalate_hash_mismatch(
            source_id=sid or "",
            expected_sha256=expected_sha256,
            actual_sha256=sha,
            stage="STANDALONE_PRE_EXAMINATION",
            reason="Standalone examination detected SHA-256 mismatch before analysis.",
        )
        hash_result, _ = _hash_test(sha, sha, expected_sha256)
        return {
            "tests": [hash_result], "assessment": ASSESS_INCONCLUSIVE,
            "reason": "Pre-examination SHA-256 mismatch detected; examination halted.",
            "hash_status": "MISMATCH", "integrity_incident": inc,
            "summary": {"tests": {"T01_hash": COMPLETED}, "strong": 0, "moderate": 0, "failed_or_skipped": []},
        }
    out_dir = out_dir or (FORENSICS_DIR / "adhoc" / p.stem)
    res = run_tests(str(p), out_dir, classify_audio=classify_audio)
    sha_after = sha256_file(p)
    hash_result, hash_status = _hash_test(sha, sha_after, expected_sha256)
    if hash_status == "MISMATCH":
        res["integrity_incident"] = escalate_hash_mismatch(
            source_id=sid or "",
            expected_sha256=expected_sha256 or sha,
            actual_sha256=sha_after,
            stage="STANDALONE_POST_EXAMINATION",
            reason="Standalone examination detected SHA-256 mismatch after analysis.",
        )
    res["tests"] = [hash_result] + res["tests"]
    res["hash_status"] = hash_status
    res["summary"] = _summary(res)
    return res


def verify_hash(exam_id: str) -> str:
    """Re-hash the stored file against the intake hash (chain-of-custody check)."""
    from services.gatekeeper.gatekeeper import escalate_hash_mismatch

    ex = store.get_examination(exam_id)
    if ex is None:
        raise ValueError("Unknown examination")
    p = Path(ex["file_path"])
    if not p.is_file():
        store.record_hash_check(exam_id, "", "FILE_MISSING")
        return "FILE_MISSING"
    now = sha256_file(p)
    status = "MATCH" if now == ex["sha256_at_intake"] else "MISMATCH"
    store.record_hash_check(exam_id, now, status)
    if status == "MISMATCH":
        sid = _resolve_source_id(str(p), ex.get("context_ref") or "")
        escalate_hash_mismatch(
            source_id=sid or "",
            expected_sha256=ex["sha256_at_intake"],
            actual_sha256=now,
            stage="VERIFY_HASH",
            exam_id=exam_id,
            reason="Post-examination hash verification mismatch.",
        )
    return status


def wait_for(exam_ids: List[str], timeout: float = 600.0) -> None:
    """Block until the given examinations finish (tests/CLI only)."""
    end = time.time() + timeout
    while time.time() < end:
        states = [store.get_examination(e)["status"] for e in exam_ids]
        if all(s in FINISHED_STATES for s in states):
            return
        time.sleep(0.5)
    raise TimeoutError("examinations did not finish")


def drain(timeout: float = 600.0) -> None:
    """Wait until every queued examination has finished; raises TimeoutError on timeout."""
    deadline = time.time() + timeout
    with _FUTURES_LOCK:
        pending = list(_ACTIVE_FUTURES)
    for fut in pending:
        remaining = max(0.01, deadline - time.time())
        fut.result(timeout=remaining)
    remaining = max(0.01, deadline - time.time())
    _executor.submit(lambda: None).result(timeout=remaining)
    with _FUTURES_LOCK:
        _ACTIVE_FUTURES[:] = [f for f in _ACTIVE_FUTURES if not f.done()]
