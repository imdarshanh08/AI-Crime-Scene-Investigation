"""Transcribe every recording of an investigation as one background job (AUD-BATCH).

One worker thread; each job captures the case, its recordings and the database path when it is
submitted, re-checks that every recording still belongs to the case before working on it, and
saves, marks and audits each recording exactly as the single-recording button does. Cancel takes
effect between recordings (a running Whisper transcription is not interrupted). A small status
file per job (``<outputs>/audio_batch_jobs/``) survives restarts: a job whose server process
stopped first is reported as INTERRUPTED. Status files are never deleted.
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
_EXECUTOR = ThreadPoolExecutor(max_workers=1, thread_name_prefix="audio_batch")
_LOCK = threading.Lock()
_JOBS: Dict[str, Dict[str, Any]] = {}
_CANCEL: Dict[str, threading.Event] = {}
_FUTURES: Dict[str, Any] = {}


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

    return Path(output_dir or config.OUTPUT_DIR) / "audio_batch_jobs"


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
        log.warning("audio batch status not written for %s: %s", job["job_id"], exc)


def _now() -> str:
    return datetime.now().isoformat(timespec="seconds")


def submit_batch(case_id: str, model_size: str = "tiny", device: str = "cpu",
                 vocabulary: Optional[List[str]] = None) -> str:
    """Queue transcription of all the case's audio and CCTV recordings; returns the job ID."""
    from core import config
    from storage import db_manager

    if not case_id or not db_manager.get_investigation(case_id):
        raise ValueError("Select an existing investigation first; nothing was queued.")
    with _LOCK:
        if any(j["case_id"] == case_id and j["status"] in ACTIVE for j in _JOBS.values()):
            raise ValueError("A transcription batch is already running for this investigation.")
    sources = sorted(
        (s for s in db_manager.get_sources_for_case(case_id, exclude_test=True)
         if s.get("modality") in ("Audio", "CCTV")),
        key=lambda s: (str(s.get("upload_time") or ""), str(s.get("source_id") or "")),
    )
    if not sources:
        raise ValueError("This investigation has no audio or CCTV recordings.")
    job_id = f"ABATCH-{datetime.now().strftime('%Y%m%d%H%M%S')}-{uuid.uuid4().hex[:4].upper()}"
    job = {"job_id": job_id, "case_id": case_id, "status": "QUEUED", "model_size": model_size,
           "vocabulary": list(vocabulary or []), "total": len(sources), "done": 0, "current": "",
           "results": [], "submitted_at": _now(), "started_at": None, "finished_at": None, "error": None,
           "_db": str(Path(db_manager.MASTER_DB_PATH).resolve()), "_folder": str(_folder(config.OUTPUT_DIR)),
           "_sources": [{"source_id": s["source_id"], "source_name": s["source_name"], "camera_id": s["camera_id"],
                         "modality": s["modality"], "file_path": s["file_path"]} for s in sources],
           "_device": device}
    with _LOCK:
        _JOBS[job_id] = job
        _CANCEL[job_id] = threading.Event()
        _save(job)
        _FUTURES[job_id] = _EXECUTOR.submit(_run, job_id)
    db_manager.log_investigator_action("Speech transcription batch queued", "Investigation", case_id,
                                       f"{job_id}: {len(sources)} recording(s), model {model_size}")
    return job_id


def _run(job_id: str) -> None:
    from services.audio import whisper_transcriber as WT
    from services.media import media_processor
    from storage import db_manager

    with _LOCK:
        job = _JOBS[job_id]
        cancel = _CANCEL[job_id]
        job.update(status="CANCELLING" if cancel.is_set() else "RUNNING", started_at=_now())
        _save(job)
    case_id = job["case_id"]
    model = WT.model_in_use(job["model_size"])
    try:
        with db_manager.scoped_master_db(job["_db"]):
            for src in job["_sources"]:
                if cancel.is_set():
                    break
                with _LOCK:
                    job["current"] = src["source_name"]
                    _save(job)
                entry = {"source_id": src["source_id"], "source_name": src["source_name"]}
                try:
                    db_manager.assert_source_in_case(src["source_id"], case_id)
                    path = (media_processor.extract_audio_from_cctv(src["file_path"]) if src["modality"] == "CCTV"
                            else src["file_path"])
                    if not path:
                        entry.update(outcome="no audio track", segments=0)
                    else:
                        rows = WT.transcribe_and_translate_audio(
                            audio_file_path=path, source_id=src["source_id"], source_name=src["source_name"],
                            camera_id=src["camera_id"], model_size=job["model_size"], device=job["_device"],
                            vocabulary=job["vocabulary"])
                        db_manager.assert_source_in_case(src["source_id"], case_id)
                        db_manager.save_observations_batch(rows, investigation_id=case_id)
                        if src["modality"] == "Audio":
                            db_manager.set_processing_status(src["source_id"], "Processed", investigation_id=case_id)
                        db_manager.log_investigator_action(
                            "Ran speech transcription", "Audio", src["source_id"],
                            f"{len(rows)} segment(s), model {model}, vocabulary: {', '.join(job['vocabulary']) or 'none'}"
                            f" (batch {job_id})")
                        entry.update(outcome="transcribed" if rows else "no speech detected", segments=len(rows))
                except Exception as exc:          # one bad recording does not stop the batch
                    entry.update(outcome="failed", segments=0, error=f"{type(exc).__name__}: {exc}")
                with _LOCK:
                    job["results"].append(entry)
                    job["done"] += 1
                    _save(job)
        status = "CANCELLED" if cancel.is_set() and job["done"] < job["total"] else "COMPLETED"
        with _LOCK:
            job.update(status=status, current="", finished_at=_now())
            _save(job)
        db_manager.log_investigator_action("Speech transcription batch finished", "Investigation", case_id,
                                           f"{job_id}: {status}, {job['done']} of {job['total']} recording(s)")
    except Exception as exc:
        with _LOCK:
            job.update(status="FAILED", error=f"{type(exc).__name__}: {exc}", finished_at=_now())
            _save(job)


def cancel_batch(job_id: str) -> bool:
    with _LOCK:
        job = _JOBS.get(job_id)
        if not job or job["status"] not in ("QUEUED", "RUNNING"):
            return False
        _CANCEL[job_id].set()
        job["status"] = "CANCELLING"
        _save(job)
        return True


def list_batches(case_id: str, output_dir: Optional[Path] = None) -> List[Dict[str, Any]]:
    """This case's batch jobs, newest first; jobs whose server process stopped are INTERRUPTED."""
    folder = _folder(output_dir)
    if not folder.is_dir():
        return []
    out = []
    for path in sorted(folder.glob("ABATCH-*.json"), reverse=True):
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
        elif rec.get("status") in ACTIVE and not _alive(rec):
            rec.update(status="INTERRUPTED", error="The server stopped before the batch finished; run it again.")
        out.append({k: v for k, v in rec.items() if k not in ("pid", "process_started")})
    return out


def drain(timeout: float = 600.0) -> None:
    with _LOCK:
        pending = list(_FUTURES.values())
    for fut in pending:
        fut.result(timeout=timeout)
