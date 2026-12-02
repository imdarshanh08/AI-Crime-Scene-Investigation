"""Write an uploaded file to disk in chunks, hashing as it goes, and publish it atomically.

What this guarantees:
- The upload is read in fixed-size chunks: no second full copy of the file is made in memory
  (``getvalue()`` would duplicate it). Streamlit itself still holds each upload in memory
  before the page sees it; that is a limit of ``st.file_uploader`` and is not removed here.
- SHA-256 and size are computed from the same bytes that are written.
- Data goes to a temporary ``*.tracepart`` file in the destination folder and is renamed into
  place with ``os.replace`` only after the last byte is written and flushed to disk, so a
  half-written file never appears under an evidence name.
- An existing file is never overwritten. If the chosen name is taken, a numbered name is used.
- Oversized, empty or interrupted uploads leave no file behind (the temporary file is removed).
"""

from __future__ import annotations

import hashlib
import os
import time
import uuid
from pathlib import Path
from typing import Any, Callable, Dict, Optional

from core.config import get_logger

log = get_logger("safe_upload")

CHUNK_BYTES = 1024 * 1024
PART_SUFFIX = ".tracepart"
DEFAULT_MAX_MB = 2048  # matches server.maxUploadSize in .streamlit/config.toml


class UploadTooLargeError(ValueError):
    """The upload exceeds the configured size limit."""


class EmptyUploadError(ValueError):
    """The upload contains no data."""


def max_upload_bytes() -> int:
    """Upper limit for one upload, from TRACE_AI_MAX_UPLOAD_MB (default 2048 MB)."""
    try:
        mb = float(os.environ.get("TRACE_AI_MAX_UPLOAD_MB") or DEFAULT_MAX_MB)
    except ValueError:
        mb = DEFAULT_MAX_MB
    return int(max(1.0, mb) * 1024 * 1024)


def _free_name(dest: Path) -> Path:
    if not dest.exists():
        return dest
    for n in range(2, 10_000):
        candidate = dest.with_name(f"{dest.stem}_{n}{dest.suffix}")
        if not candidate.exists():
            return candidate
    raise FileExistsError(f"No free file name for {dest}")


def sweep_stale_parts(folder: Path, older_than_s: float = 24 * 3600) -> int:
    """Remove this module's own temporary files left by a crash. Never touches other files."""
    removed = 0
    if not folder.is_dir():
        return 0
    cutoff = time.time() - older_than_s
    for part in folder.glob(f"*{PART_SUFFIX}"):
        try:
            if part.is_file() and part.stat().st_mtime < cutoff:
                part.unlink()
                removed += 1
        except OSError as exc:  # locked by another process on Windows: leave it
            log.warning("could not remove stale temporary upload %s: %s", part, exc)
    return removed


def stream_upload_to_disk(uploaded_file, dest: Path, max_bytes: Optional[int] = None,
                          chunk_bytes: int = CHUNK_BYTES,
                          name_for_hash: Optional[Callable[[str], Path]] = None,
                          reuse_identical: bool = False) -> Dict[str, Any]:
    """Copy ``uploaded_file`` to ``dest`` (or a numbered free name next to it).

    ``name_for_hash`` chooses the final path from the SHA-256 once it is known. With
    ``reuse_identical``, a file already at that path is reused only if its content hashes to the
    same value; a different file there is left untouched and a numbered name is used instead.

    Returns ``{"path", "sha256", "size_bytes", "reused"}``. Raises UploadTooLargeError,
    EmptyUploadError or the original I/O error; in every failure case nothing new is left behind.
    """
    dest = Path(dest)
    dest.parent.mkdir(parents=True, exist_ok=True)
    limit = max_upload_bytes() if max_bytes is None else int(max_bytes)
    declared = getattr(uploaded_file, "size", None)
    if isinstance(declared, int) and declared > limit:
        raise UploadTooLargeError(f"{getattr(uploaded_file, 'name', 'upload')}: {declared} bytes exceeds the "
                                  f"{limit // (1024 * 1024)} MB upload limit.")
    sweep_stale_parts(dest.parent)
    part = dest.parent / f".{uuid.uuid4().hex}{PART_SUFFIX}"
    hasher = hashlib.sha256()
    size = 0
    try:
        if hasattr(uploaded_file, "seek"):
            uploaded_file.seek(0)
        with open(part, "xb") as out:
            while True:
                chunk = uploaded_file.read(chunk_bytes)
                if not chunk:
                    break
                size += len(chunk)
                if size > limit:
                    raise UploadTooLargeError(f"{getattr(uploaded_file, 'name', 'upload')}: exceeds the "
                                              f"{limit // (1024 * 1024)} MB upload limit.")
                hasher.update(chunk)
                out.write(chunk)
            out.flush()
            os.fsync(out.fileno())
        if size == 0:
            raise EmptyUploadError(f"{getattr(uploaded_file, 'name', 'upload')}: the file is empty.")
        sha = hasher.hexdigest()
        target = Path(name_for_hash(sha)) if name_for_hash else dest
        if reuse_identical and target.is_file() and sha256_of_file(target) == sha:
            return {"path": target, "sha256": sha, "size_bytes": size, "reused": True}
        if target.exists():
            log.warning("%s already exists with different content; keeping it and using a new name", target)
        final = _free_name(target)
        os.replace(part, final)  # atomic on the same volume; the target name was free
        return {"path": final, "sha256": sha, "size_bytes": size, "reused": False}
    finally:
        if part.exists():
            try:
                part.unlink()
            except OSError as exc:
                log.warning("could not remove temporary upload %s: %s", part, exc)
        if hasattr(uploaded_file, "seek"):
            try:
                uploaded_file.seek(0)
            except (OSError, ValueError):
                pass


def quarantine_rejected(path: Path, reason: str, context: str) -> Path:
    """Move a rejected upload, unchanged, into ``outputs/quarantine/<date>/`` and record why.

    The original is kept byte-for-byte (a rename, not a copy) with a ``.rejection.json`` record
    beside it, and the move is written to the audit log. Nothing is deleted.
    """
    import json
    import shutil
    from datetime import datetime

    from core import config
    from storage import db_manager

    path = Path(path)
    digest = sha256_of_file(path)
    folder = Path(config.OUTPUT_DIR) / "quarantine" / datetime.now().strftime("%Y%m%d")
    folder.mkdir(parents=True, exist_ok=True)
    dest = _free_name(folder / path.name)
    try:
        os.replace(path, dest)
    except OSError:  # a different drive: copy, verify, then remove the source
        shutil.copy2(path, dest)
        if sha256_of_file(dest) != digest:
            raise
        path.unlink()
    record = {"original_path": str(path), "quarantined_path": str(dest), "sha256": digest,
              "size_bytes": dest.stat().st_size, "reason": reason, "context": context,
              "time": datetime.now().astimezone().isoformat(timespec="seconds")}
    Path(f"{dest}.rejection.json").write_text(json.dumps(record, indent=1), encoding="utf-8")
    db_manager.log_investigator_action("Upload rejected and quarantined", "QuarantinedUpload", dest.name,
                                       f"{context}: {reason}"[:300] + f" | SHA-256 {digest}")
    return dest


def sha256_of_file(path: Path, chunk_bytes: int = CHUNK_BYTES) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while chunk := f.read(chunk_bytes):
            h.update(chunk)
    return h.hexdigest()
