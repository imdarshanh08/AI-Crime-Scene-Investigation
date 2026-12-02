"""One process-wide policy for using the 4 GB GPU.

Long-running GPU work ("batch jobs": CCTV analysis, FIND searches, dense trajectories) shares a
bounded number of GPU slots (``TRACE_AI_GPU_BATCH_SLOTS``, default 1). A job that cannot get a
slot within ``TRACE_AI_GPU_WAIT_S`` seconds (default 120) runs on the CPU instead and says so.
Real-time PROTECT monitoring never waits for a slot; like every caller it gets the CPU when less
than ``TRACE_AI_GPU_MIN_FREE_MB`` (default 400) of GPU memory is free.

``choose_device()`` is the single decision point; ``yolo_detector.get_optimal_device()``
delegates to it. ``run_with_cpu_retry()`` repeats a whole job on the CPU once if the GPU runs
out of memory, so a job is never resumed half-way on a different device (ByteTrack state
would not carry over). Every slot use and CPU fallback is kept in a short in-memory log for
the Settings page.

Not covered: OSNet re-identification chooses its device when its model is first loaded, and
Faster-Whisper and PANNs run on the CPU by configuration.
"""

from __future__ import annotations

import functools
import os
import threading
import time
import uuid
from collections import deque
from contextlib import contextmanager
from datetime import datetime
from typing import Any, Callable, Dict, List, Optional, Tuple

from core.config import get_logger

log = get_logger("gpu_coordinator")


def _env_float(name: str, default: float) -> float:
    try:
        return float(os.environ.get(name) or default)
    except ValueError:
        return default


BATCH_SLOTS = max(1, int(_env_float("TRACE_AI_GPU_BATCH_SLOTS", 1)))
_SLOTS = threading.BoundedSemaphore(BATCH_SLOTS)
_LOCAL = threading.local()
_LOCK = threading.Lock()
_ACTIVE: Dict[str, Dict[str, Any]] = {}
_EVENTS: deque = deque(maxlen=50)


def wait_seconds() -> float:
    return max(0.0, _env_float("TRACE_AI_GPU_WAIT_S", 120.0))


def min_free_mb() -> float:
    return max(0.0, _env_float("TRACE_AI_GPU_MIN_FREE_MB", 400.0))


def cuda_available() -> bool:
    try:
        import torch

        return bool(torch.cuda.is_available())
    except Exception:  # torch missing or a broken driver: the CPU is the safe answer
        return False


def free_vram_mb() -> Optional[float]:
    try:
        import torch

        free, _total = torch.cuda.mem_get_info()
        return free / (1024 * 1024)
    except Exception:
        return None


def device_name() -> str:
    try:
        import torch

        return torch.cuda.get_device_name(0)
    except Exception:
        return "CUDA device"


def release_cached_memory() -> None:
    if cuda_available():
        try:
            import torch

            torch.cuda.empty_cache()
        except Exception:
            pass


def is_cuda_oom(exc: BaseException) -> bool:
    try:
        import torch

        if isinstance(exc, torch.cuda.OutOfMemoryError):
            return True
    except Exception:
        pass
    text = str(exc).lower()
    return "out of memory" in text and ("cuda" in text or "gpu" in text)


def _record(kind: str, owner: str, detail: str) -> None:
    with _LOCK:
        _EVENTS.append({"time": datetime.now().isoformat(timespec="seconds"), "event": kind,
                        "owner": owner, "detail": detail})
    log.info("GPU %s: %s (%s)", kind, owner, detail)


def recent_events() -> List[Dict[str, Any]]:
    with _LOCK:
        return list(_EVENTS)


def active_jobs() -> List[Dict[str, Any]]:
    with _LOCK:
        return [dict(v) for v in _ACTIVE.values()]


def choose_device() -> Tuple[Any, str]:
    """(device, description) for the calling thread, following the policy above."""
    forced = getattr(_LOCAL, "force_cpu", None)
    if forced:
        return "cpu", f"CPU ({forced})"
    if not cuda_available():
        return "cpu", "CPU (no CUDA device)"
    free = free_vram_mb()
    if free is not None and free < min_free_mb():
        return "cpu", f"CPU (only {free:.0f} MB of GPU memory free)"
    return 0, f"NVIDIA GPU ({device_name()})"


@contextmanager
def cpu_only(reason: str):
    """Force every device choice in this thread to the CPU."""
    previous = getattr(_LOCAL, "force_cpu", None)
    _LOCAL.force_cpu = reason
    try:
        yield
    finally:
        _LOCAL.force_cpu = previous


@contextmanager
def gpu_job(owner: str, wait_s: Optional[float] = None, on_wait: Optional[Callable[[], None]] = None):
    """Hold a GPU batch slot for this thread, or run on the CPU if none frees in time.

    Nested use in the same thread reuses the slot already held. Yields a record whose
    ``device`` says which device the job's choices will resolve to.
    """
    if getattr(_LOCAL, "job_depth", 0):
        _LOCAL.job_depth += 1
        try:
            yield {"owner": owner, "nested": True, "device": choose_device()[1]}
        finally:
            _LOCAL.job_depth -= 1
        return

    job_id = uuid.uuid4().hex[:8]
    acquired = False
    forced = None
    if cuda_available():
        acquired = _SLOTS.acquire(blocking=False)
        if not acquired:
            if on_wait:
                try:
                    on_wait()
                except Exception:
                    pass
            _record("waiting", owner, "all GPU slots busy")
            acquired = _SLOTS.acquire(timeout=wait_seconds() if wait_s is None else wait_s)
        if not acquired:
            forced = "the GPU was busy with another job"
            _record("cpu_fallback", owner, forced)
    previous = getattr(_LOCAL, "force_cpu", None)
    if forced:
        _LOCAL.force_cpu = forced
    _LOCAL.job_depth = 1
    record = {"job_id": job_id, "owner": owner, "slot": acquired, "started": time.time(),
              "device": choose_device()[1]}
    with _LOCK:
        _ACTIVE[job_id] = record
    try:
        yield record
    finally:
        with _LOCK:
            _ACTIVE.pop(job_id, None)
        _LOCAL.force_cpu = previous
        _LOCAL.job_depth = 0
        if acquired:
            release_cached_memory()
            _SLOTS.release()


def run_with_cpu_retry(owner: str, fn: Callable[..., Any], *args, **kwargs) -> Any:
    """Run ``fn`` as a batch GPU job; if the GPU runs out of memory, run it again from the start on the CPU."""
    with gpu_job(owner) as job:
        try:
            return fn(*args, **kwargs)
        except Exception as exc:
            if not is_cuda_oom(exc) or job["device"].startswith("CPU"):
                raise
            _record("cpu_fallback", owner, f"GPU out of memory ({str(exc)[:120]}); repeating the whole job on the CPU")
    release_cached_memory()
    with cpu_only("repeated on the CPU after the GPU ran out of memory"):
        return fn(*args, **kwargs)


def batch_job(owner: str, cpu_retry: bool = False):
    """Decorator form of ``gpu_job`` / ``run_with_cpu_retry``."""
    def wrap(fn):
        @functools.wraps(fn)
        def inner(*args, **kwargs):
            if cpu_retry:
                return run_with_cpu_retry(owner, fn, *args, **kwargs)
            with gpu_job(owner):
                return fn(*args, **kwargs)
        return inner
    return wrap
