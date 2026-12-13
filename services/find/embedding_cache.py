"""Lightweight Disk + Memory Detection & Feature Cache for FIND Video Searches.

Caches per-frame COCO detections (all classes above min_confidence) and optional
attribute/embedding metadata under `<output_dir>/find_cache` (dynamically resolved
per call so TempDatabaseCase and isolated worker outputs never collide).
"""

from __future__ import annotations

import hashlib
import json
import logging
import threading
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

logger = logging.getLogger(__name__)

_MEM_CACHE_LOCK = threading.Lock()
_MEM_CACHE: Dict[str, Dict[str, Any]] = {}
_MAX_MEM_ENTRIES = 16


def compute_video_fingerprint(video_path: Path) -> str:
    """Compute SHA-256 of video_path (fast chunked read; falls back to head+tail+stat for >512 MB)."""
    p = Path(video_path)
    st = p.stat()
    if st.st_size <= 512 * 1024 * 1024:
        h = hashlib.sha256()
        with open(p, "rb") as f:
            for chunk in iter(lambda: f.read(1 << 20), b""):
                h.update(chunk)
        return h.hexdigest()
    h = hashlib.sha256()
    h.update(f"{st.st_size}:{int(st.st_mtime_ns)}:{p.name}".encode("utf-8"))
    with open(p, "rb") as f:
        h.update(f.read(2 << 20))
        if st.st_size > (4 << 20):
            f.seek(st.st_size - (2 << 20))
            h.update(f.read(2 << 20))
    return h.hexdigest()


def build_cache_key(
    video_path: Path,
    *,
    sample_every_n_frames: int,
    min_confidence: float,
    tracker: str,
    model_id: str,
    track_continuous: bool = False,
    motion_gating: bool = False,
    max_frames: Optional[int] = None,
) -> str:
    """Build deterministic cache key covering video content and detector settings."""
    fp = compute_video_fingerprint(video_path)
    payload = (
        f"{fp}|stride={int(sample_every_n_frames)}|conf={float(min_confidence):.4f}"
        f"|trk={tracker}|model={model_id}|cont={int(bool(track_continuous))}"
        f"|mg={int(bool(motion_gating))}|maxf={max_frames if max_frames is not None else 'all'}"
    )
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:32]


def resolve_cache_dir(output_dir: Optional[Path] = None) -> Path:
    """Resolve `<output_dir>/find_cache` dynamically (never frozen at import time)."""
    if output_dir is not None:
        return Path(output_dir) / "find_cache"
    from core import config as _cfg

    return Path(_cfg.OUTPUT_DIR) / "find_cache"


class FindDetectionCache:
    """Thread-safe two-tier (in-memory LRU + JSON disk) cache for frame detections."""

    def __init__(self, output_dir: Optional[Path] = None) -> None:
        self.cache_dir = resolve_cache_dir(output_dir)

    def _entry_path(self, key: str) -> Path:
        safe = "".join(c if c.isalnum() or c in "._-" else "_" for c in str(key or "cache"))[:80] or "cache"
        return self.cache_dir / f"{safe}.json"

    def _mem_key(self, key: str) -> str:
        return f"{self.cache_dir.resolve()}::{key}"

    def get(self, key: str) -> Optional[Dict[str, Any]]:
        mk = self._mem_key(key)
        with _MEM_CACHE_LOCK:
            hit = _MEM_CACHE.get(mk)
            if hit is not None:
                return hit
        p = self._entry_path(key)
        if not p.is_file():
            return None
        try:
            data = json.loads(p.read_text(encoding="utf-8"))
        except Exception as exc:
            logger.debug("Ignoring unreadable FIND cache file %s: %s", p, exc)
            return None
        with _MEM_CACHE_LOCK:
            if len(_MEM_CACHE) >= _MAX_MEM_ENTRIES:
                oldest = next(iter(_MEM_CACHE))
                _MEM_CACHE.pop(oldest, None)
            _MEM_CACHE[mk] = data
        return data

    def put(self, key: str, payload: Dict[str, Any]) -> Path:
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        p = self._entry_path(key)
        tmp = p.with_name(p.name + ".tmp")
        tmp.write_text(json.dumps(payload, separators=(",", ":")), encoding="utf-8")
        tmp.replace(p)
        mk = self._mem_key(key)
        with _MEM_CACHE_LOCK:
            if len(_MEM_CACHE) >= _MAX_MEM_ENTRIES:
                oldest = next(iter(_MEM_CACHE))
                _MEM_CACHE.pop(oldest, None)
            _MEM_CACHE[mk] = payload
        return p


def clear_memory_cache() -> None:
    """Clear the process-wide in-memory cache (helpful in isolated tests)."""
    with _MEM_CACHE_LOCK:
        _MEM_CACHE.clear()
