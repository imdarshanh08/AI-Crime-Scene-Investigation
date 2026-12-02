"""Durable identity for evidence-driven 3D reconstructions, without a schema change (KI-14).

A compiled scene is named by its content (``RECON3D-<spec hash>``), so the name changes with the
title, the quality, a review decision, a calibration or a new dense tracker run. That is right for
a cache key and for "exactly this scene", but nothing durable could point at "the reconstruction of
these recordings in this case".

This registry gives each reconstruction a stable reference, ``R3D-<hash of case and recordings>``,
and records every compiled scene as a numbered version of it. A version keeps the content ID, the
spec hash and the GLB's SHA-256 at compile time, so a later check can tell whether the file on
disk is still the one that was recorded. Entries are appended to
``<outputs>/reconstruction_registry/<case>.jsonl`` and never rewritten.

What the reference means: "the scene TRACE-AI built from these recordings of this case". It is not
evidence; a reconstruction is a derived visualisation (OBSERVED only where its markers cite stored
detections) and every version carries the provenance of what it was built from.
"""
from __future__ import annotations

import hashlib
import json
import re
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional

NOTE = ("The reference R3D-… stays the same for the same case and recordings; each rebuild (new title, quality, "
        "review decisions, calibration or tracker run) becomes a new version with its own content ID. A reconstruction "
        "is a derived visualisation, not evidence.")


def _registry_file(case_id: str, output_dir: Optional[Path] = None) -> Path:
    from core import config

    return (Path(output_dir or config.OUTPUT_DIR) / "reconstruction_registry"
            / (re.sub(r"[^A-Za-z0-9._-]", "_", case_id) + ".jsonl"))


def stable_id(case_id: str, sources: List[str]) -> str:
    key = f"{case_id}|{','.join(sorted(set(str(s) for s in sources)))}"
    return "R3D-" + hashlib.sha256(key.encode("utf-8")).hexdigest()[:10].upper()


def read_versions(case_id: str, output_dir: Optional[Path] = None) -> List[Dict[str, Any]]:
    path = _registry_file(case_id, output_dir)
    if not path.is_file():
        return []
    out = []
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            row = json.loads(line)
        except ValueError:
            continue
        if row.get("case_id") == case_id:
            out.append(row)
    return out


def record_version(case_id: str, spec: Dict[str, Any], stats: Dict[str, Any], actor: str = "Self-declared Investigator",
                   output_dir: Optional[Path] = None) -> Dict[str, Any]:
    """Record a compiled scene as a version of its stable reconstruction.

    Idempotent per (content ID, GLB hash): the same compiled file is recorded once; the same content
    recompiled into a different file (a changed compiler) is a new version, so no file swaps silently.
    """
    from services.reconstruction.scene_spec import spec_hash

    sources = list((spec.get("provenance") or {}).get("sources") or [])
    if not case_id or not sources:
        raise ValueError("A reconstruction version needs its case and the recordings it was built from.")
    sid = stable_id(case_id, sources)
    content_id = str(spec["recon_id"])
    glb_sha = str(stats.get("glb_sha256") or "")
    existing = [v for v in read_versions(case_id, output_dir) if v["stable_id"] == sid]
    for v in existing:
        if v["content_id"] == content_id and v.get("glb_sha256", "") == glb_sha:
            return {**v, "new": False}
    entry = {
        "case_id": case_id, "stable_id": sid, "version": len(existing) + 1, "content_id": content_id,
        "spec_hash": spec_hash(spec), "glb_sha256": glb_sha,
        "title": spec.get("title", ""), "quality": spec.get("quality", ""), "sources": sorted(sources),
        "entities": len(spec.get("entities") or []), "time_basis": spec.get("time_basis", ""),
        "spec_generated_at": (spec.get("provenance") or {}).get("generated_at", ""),
        "recorded_at": datetime.now().astimezone().isoformat(timespec="seconds"),
        "recorded_by": f"{actor} (self-declared)",
    }
    path = _registry_file(case_id, output_dir)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(entry, sort_keys=True, ensure_ascii=False) + "\n")
    try:
        from storage import db_manager

        db_manager.log_investigator_action("3D reconstruction version recorded", "Reconstruction3D", sid,
                                           f"version {entry['version']} = {content_id}, GLB sha256 "
                                           f"{entry['glb_sha256'][:16]}, {len(sources)} recording(s)")
    except Exception:
        pass
    return {**entry, "new": True}


def version_of(case_id: str, content_id: str, output_dir: Optional[Path] = None) -> Optional[Dict[str, Any]]:
    """The latest recorded version with this content ID, if any."""
    vs = [v for v in read_versions(case_id, output_dir) if v["content_id"] == content_id]
    return max(vs, key=lambda v: v["version"]) if vs else None


def latest_by_content(case_id: str, output_dir: Optional[Path] = None) -> Dict[str, Dict[str, Any]]:
    out: Dict[str, Dict[str, Any]] = {}
    for v in read_versions(case_id, output_dir):
        if v["content_id"] not in out or v["version"] > out[v["content_id"]]["version"]:
            out[v["content_id"]] = v
    return out


def history(case_id: str, ref: str, output_dir: Optional[Path] = None) -> List[Dict[str, Any]]:
    """All versions of one stable reconstruction, oldest first."""
    return sorted((v for v in read_versions(case_id, output_dir) if v["stable_id"] == ref), key=lambda v: v["version"])


def reconstructions(case_id: str, output_dir: Optional[Path] = None) -> List[Dict[str, Any]]:
    """One row per stable reconstruction: its latest version and how many versions exist."""
    by_id: Dict[str, List[Dict[str, Any]]] = {}
    for v in read_versions(case_id, output_dir):
        by_id.setdefault(v["stable_id"], []).append(v)
    rows = []
    for sid, vs in by_id.items():
        latest = max(vs, key=lambda v: v["version"])
        rows.append({"stable_id": sid, "versions": len(vs), "latest_version": latest["version"],
                     "latest_content_id": latest["content_id"], "title": latest["title"], "sources": latest["sources"],
                     "recorded_at": latest["recorded_at"]})
    return sorted(rows, key=lambda r: r["recorded_at"], reverse=True)


def resolve(case_id: str, ref: str, version: Optional[int] = None,
            output_dir: Optional[Path] = None) -> Optional[Dict[str, Any]]:
    """Stable reference (latest or a given version) or content ID -> the recorded version, else None."""
    vs = [v for v in read_versions(case_id, output_dir) if ref in (v["stable_id"], v["content_id"])]
    if version is not None:
        vs = [v for v in vs if v["version"] == int(version)]
    return max(vs, key=lambda v: v["version"]) if vs else None


def check_files(entry: Dict[str, Any], scenes_dir: Optional[Path] = None) -> Dict[str, Any]:
    """Is the GLB on disk still the one recorded for this version? Read-only."""
    from services.reconstruction import blender_scene_compiler as BSC

    glb = Path(scenes_dir or BSC.SCENES_DIR) / f"{entry['content_id']}.glb"
    if not glb.is_file():
        return {"status": "MISSING", "glb": str(glb), "message": "The compiled scene file is no longer on disk."}
    actual = hashlib.sha256(glb.read_bytes()).hexdigest()
    if not entry.get("glb_sha256"):
        return {"status": "NOT_RECORDED", "glb": str(glb), "actual_sha256": actual,
                "message": "No GLB hash was recorded for this version."}
    if actual != entry["glb_sha256"]:
        return {"status": "CHANGED", "glb": str(glb), "actual_sha256": actual,
                "message": "The compiled scene file differs from the one recorded for this version (recompiled or "
                           "replaced)."}
    return {"status": "MATCHES", "glb": str(glb), "actual_sha256": actual,
            "message": "The compiled scene file matches the recorded SHA-256."}
