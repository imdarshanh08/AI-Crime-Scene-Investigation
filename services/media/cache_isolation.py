"""Evidence Cache & Artifact Isolation Helpers.

Ensures every cached or derived artifact is keyed by:
(evidence_id, sha256_hash, tool_version, config_hash)
so same-filename / different-content uploads never collide or leak stale results.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any, Dict, Optional

from core.config import OUTPUT_DIR


def build_evidence_cache_key(
    evidence_id: str,
    sha256_hash: str,
    tool_version: str,
    config: Optional[Dict[str, Any]] = None,
) -> str:
    """Return a deterministic cache key bound to evidence identity, content hash, tool version, and config."""
    cfg_json = json.dumps(config or {}, sort_keys=True, default=str)
    cfg_hash = hashlib.sha256(cfg_json.encode("utf-8")).hexdigest()[:12]
    sha_part = (sha256_hash or "nosha")[:16]
    safe_id = "".join(c if c.isalnum() or c in ("-", "_") else "_" for c in (evidence_id or "unknown"))
    safe_ver = "".join(c if c.isalnum() or c in ("-", "_", ".") else "_" for c in (tool_version or "v1"))
    return f"{safe_id}__{sha_part}__{safe_ver}__{cfg_hash}"


def isolated_artifact_dir(
    case_id: str,
    evidence_id: str,
    sha256_hash: str,
    subsystem: str,
    base_dir: Optional[Path] = None,
) -> Path:
    """Return an isolated directory for derived artifacts scoped to case + evidence + content hash."""
    root = base_dir or (OUTPUT_DIR / "cache")
    safe_case = "".join(c if c.isalnum() or c in ("-", "_") else "_" for c in (case_id or "DEFAULT"))
    safe_ev = "".join(c if c.isalnum() or c in ("-", "_") else "_" for c in (evidence_id or "UNKNOWN"))
    sha_prefix = (sha256_hash or "nosha")[:12]
    target = root / safe_case / f"{safe_ev}_{sha_prefix}" / subsystem
    target.mkdir(parents=True, exist_ok=True)
    return target
