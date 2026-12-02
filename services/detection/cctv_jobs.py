"""CCTV detection and tracking as a cancellable background job (X-JOBS for INVESTIGATE video analysis).

Before, the CCTV page ran detection inside the page script: the page was blocked for the whole
run, leaving the page abandoned the work, and there was no cancel. A job here captures the case,
the recordings, the settings and the database path when it is submitted, runs on one worker
thread (GPU work still goes through ``gpu_coordinator``), and saves, marks and audits each
recording exactly as the page did.

Cancel takes effect within a few frames, even in the middle of a recording. A recording that is
cancelled part-way saves NO observations (results are only stored for a complete pass), and its
partial annotated video stays under a ``.partial.mp4`` name that is never listed as a result;
recordings finished before the cancel keep their results. A small status file per job
(``<outputs>/cctv_analysis_jobs/``) survives restarts: a job whose server process stopped is
reported as INTERRUPTED. Status files are never deleted.
"""
from __future__ import annotations

import json
import logging
import os
import threading
import uuid
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional

log = logging.getLogger(__name__)

ACTIVE = {"QUEUED", "RUNNING", "CANCELLING"}
_EXECUTOR = ThreadPoolExecutor(max_workers=1, thread_name_prefix="cctv_analysis")
_LOCK = threading.Lock()
_JOBS: Dict[str, Dict[str, Any]] = {}
_CANCEL: Dict[str, threading.Event] = {}
_FUTURES: Dict[str, Any] = {}


class AnalysisCancelled(Exception):
    """Raised from the progress callback to stop a recording part-way."""


def _identity() -> Dict[str, Any]:
    try:
        import psutil

        me = psutil.Process()
        return {"pid": me.pid, "process_started": me.create_time()}
    except Exception:
        return {"pid": os.getpid(), "process_started": None}


def _alive(rec: Dict[str, Any]) -> bool:
    try:
        import psutil

        return abs(psutil.Process(int(rec.get("pid"))).create_time() - float(rec.get("process_started"))) < 1.0
    except Exception:
        return False


def _folder(output_dir: Optional[Path] = None) -> Path:
    from core import config

    return Path(output_dir or config.OUTPUT_DIR) / "cctv_analysis_jobs"


def _save(job: Dict[str, Any]) -> None:
    rec = {k: v for k, v in job.items() if not k.startswith("_")}
    rec.update(_identity())
    folder = Path(job["_folder"])
    try:
        folder.mkdir(parents=True, exist_ok=True)
        tmp = folder / f"{job['job_id']}.json.tmp"
        tmp.write_text(json.dumps(rec, indent=1, default=str), encoding="utf-8")
        os.replace(tmp, folder / f"{job['job_id']}.json")
    except OSError as exc:
        log.warning("CCTV analysis status not written for %s: %s", job["job_id"], exc)


def _now() -> str:
    return datetime.now().isoformat(timespec="seconds")


def submit_analysis(case_id: str, source_ids: List[str], conf_threshold: float = 0.35, frame_interval_sec: float = 1.0,
                    target_classes: Optional[List[str]] = None, tracker: str = "bytetrack") -> str:
    """Queue detection and tracking for the given recordings of the case; returns the job ID."""
    from core import config
    from storage import db_manager

    if not case_id or not db_manager.get_investigation(case_id):
        raise ValueError("Select an existing investigation first; nothing was queued.")
    if not source_ids:
        raise ValueError("Select at least one recording; nothing was queued.")
    sources = []
    for sid in source_ids:
        src = db_manager.assert_source_in_case(sid, case_id)       # refuses another case's recording
        if src.get("modality") != "CCTV":
            raise ValueError(f"{sid} is not a CCTV recording; nothing was queued.")
        sources.append(src)
    with _LOCK:
        busy = {s["source_id"] for j in _JOBS.values() if j["status"] in ACTIVE for s in j["_sources"]}
        clash = sorted(busy & set(source_ids))
        if clash:
            raise ValueError(f"Already queued or running: {', '.join(clash)}; nothing was queued.")
    job_id = f"CCTVJOB-{datetime.now().strftime('%Y%m%d%H%M%S')}-{uuid.uuid4().hex[:4].upper()}"
    job = {"job_id": job_id, "case_id": case_id, "status": "QUEUED", "total": len(sources), "done": 0,
           "current": "", "progress": 0.0, "message": "", "results": [], "conf_threshold": float(conf_threshold),
           "frame_interval_sec": float(frame_interval_sec), "target_classes": list(target_classes or []),
           "tracker": tracker,
           "submitted_at": _now(), "started_at": None, "finished_at": None, "error": None,
           "_db": str(Path(db_manager.MASTER_DB_PATH).resolve()), "_folder": str(_folder(config.OUTPUT_DIR)),
           "_sources": [{"source_id": s["source_id"], "source_name": s["source_name"], "camera_id": s["camera_id"],
                         "file_path": s["file_path"]} for s in sources]}
    with _LOCK:
        _JOBS[job_id] = job
        _CANCEL[job_id] = threading.Event()
        _save(job)
        _FUTURES[job_id] = _EXECUTOR.submit(_run, job_id)
    db_manager.log_investigator_action("CCTV analysis queued", "Investigation", case_id,
                                       f"{job_id}: {len(sources)} recording(s), conf>={conf_threshold}, "
                                       f"interval {frame_interval_sec}s")
    return job_id


def _run(job_id: str) -> None:
    from services.detection import yolo_detector
    from storage import db_manager

    with _LOCK:
        job = _JOBS[job_id]
        cancel = _CANCEL[job_id]
        job.update(status="CANCELLING" if cancel.is_set() else "RUNNING", started_at=_now())
        _save(job)
    case_id = job["case_id"]
    try:
        with db_manager.scoped_master_db(job["_db"]):
            for src in job["_sources"]:
                if cancel.is_set():
                    break
                with _LOCK:
                    job.update(current=src["source_name"], progress=0.0, message="starting")
                    _save(job)
                entry = {"source_id": src["source_id"], "source_name": src["source_name"], "camera_id": src["camera_id"]}

                def progress(pct, msg, _src=src):
                    if cancel.is_set():
                        raise AnalysisCancelled(f"cancelled at {pct:.0%} of {_src['source_name']}")
                    with _LOCK:
                        job.update(progress=round(float(pct), 3), message=str(msg))
                        if int(pct * 100) % 5 == 0:
                            _save(job)

                try:
                    db_manager.assert_source_in_case(src["source_id"], case_id)
                    detections, annotated, _previews = yolo_detector.run_cctv_detection_tracking(
                        video_path=src["file_path"], video_id=src["source_id"], source_name=src["source_name"],
                        camera_id=src["camera_id"], conf_threshold=job["conf_threshold"],
                        frame_interval_sec=job["frame_interval_sec"],
                        target_classes=job["target_classes"] or None, progress_callback=progress,
                        tracker=job.get("tracker", "bytetrack"))
                    db_manager.assert_source_in_case(src["source_id"], case_id)
                    db_manager.save_observations_batch(detections, investigation_id=case_id)
                    db_manager.set_processing_status(src["source_id"], "Processed", investigation_id=case_id)
                    db_manager.log_investigator_action(
                        action="Ran YOLO detection", entity_type="CCTV", entity_id=src["source_id"],
                        details=f"{src['camera_id']}: {len(detections)} observation(s), conf>={job['conf_threshold']}, "
                                f"interval {job['frame_interval_sec']}s, tracker {job.get('tracker', 'bytetrack')} (job {job_id})")
                    entry.update(outcome="analysed", observations=len(detections), annotated_video=annotated)
                except AnalysisCancelled as exc:
                    entry.update(outcome="cancelled part-way: nothing saved for this recording", observations=0,
                                 error=str(exc))
                except Exception as exc:          # one bad recording does not stop the job
                    entry.update(outcome="failed", observations=0, error=f"{type(exc).__name__}: {exc}")
                with _LOCK:
                    job["results"].append(entry)
                    job["done"] += 1
                    _save(job)
        analysed = sum(1 for r in job["results"] if r["outcome"] == "analysed")
        failed = sum(1 for r in job["results"] if r["outcome"] == "failed")
        status = "CANCELLED" if cancel.is_set() else ("COMPLETED" if not failed else "COMPLETED_WITH_ERRORS")
        with _LOCK:
            job.update(status=status, current="", finished_at=_now())
            _save(job)
        db_manager.log_investigator_action("CCTV analysis finished", "Investigation", case_id,
                                           f"{job_id}: {status}, {analysed} of {job['total']} recording(s) analysed")
    except Exception as exc:
        with _LOCK:
            job.update(status="FAILED", error=f"{type(exc).__name__}: {exc}", finished_at=_now())
            _save(job)


def active_sources() -> set:
    """Source IDs queued or being analysed by a background job in this server process."""
    with _LOCK:
        return {s["source_id"] for j in _JOBS.values() if j["status"] in ACTIVE for s in j["_sources"]}


def cancel_analysis(job_id: str, case_id: str) -> bool:
    """Request a cancel; only the job's own case can cancel it."""
    with _LOCK:
        job = _JOBS.get(job_id)
        if not job or job["case_id"] != case_id or job["status"] not in ("QUEUED", "RUNNING"):
            return False
        _CANCEL[job_id].set()
        job["status"] = "CANCELLING"
        _save(job)
    try:
        from storage import db_manager

        with db_manager.scoped_master_db(job["_db"]):
            db_manager.log_investigator_action("CCTV analysis cancel requested", "Investigation", case_id, job_id)
    except Exception:
        pass
    return True


def list_jobs(case_id: str, output_dir: Optional[Path] = None) -> List[Dict[str, Any]]:
    """This case's CCTV analysis jobs, newest first; jobs whose server process stopped are INTERRUPTED."""
    folder = _folder(output_dir)
    if not folder.is_dir():
        return []
    out = []
    for path in sorted(folder.glob("CCTVJOB-*.json"), reverse=True):
        try:
            rec = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue
        if rec.get("case_id") != case_id:
            continue
        with _LOCK:
            live = _JOBS.get(rec["job_id"])
            if live is not None:
                rec = {k: v for k, v in live.items() if not k.startswith("_")}
        if live is None and rec.get("status") in ACTIVE and not _alive(rec):
            rec.update(status="INTERRUPTED", error="The server stopped before the analysis finished; run it again.")
        out.append({k: v for k, v in rec.items() if k not in ("pid", "process_started")})
    return out


def drain(timeout: float = 600.0) -> None:
    with _LOCK:
        pending = list(_FUTURES.values())
    for fut in pending:
        fut.result(timeout=timeout)
