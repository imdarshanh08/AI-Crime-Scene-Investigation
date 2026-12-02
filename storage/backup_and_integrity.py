"""WAL-Aware SQLite Backup, Isolated Restoration & Integrity Validation Helpers."""

from __future__ import annotations

import hashlib
import json
import shutil
import sqlite3
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional

from core import config


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def default_database_map() -> Dict[str, Path]:
    return {
        "master": config.MASTER_DB_PATH,
        "events": config.EVENTS_DB_PATH,
        "cross_camera": config.CROSS_CAMERA_DB_PATH,
        "cross_modal": config.CROSS_MODAL_DB_PATH,
    }


def create_verified_backup(
    backup_dir: Path,
    db_paths: Optional[Dict[str, Path]] = None,
) -> Dict[str, Any]:
    """Create WAL-safe backups via SQLite Online Backup API and verify integrity."""
    targets = db_paths or default_database_map()
    backup_dir = Path(backup_dir)
    for name, src in targets.items():
        if src.parent.resolve() == backup_dir.resolve():
            raise ValueError(f"Backup directory must not match source directory for {name}: {backup_dir}")

    backup_dir.mkdir(parents=True, exist_ok=True)
    ts = datetime.now().astimezone().strftime("%Y-%m-%d %H:%M:%S %Z")
    manifest: Dict[str, Any] = {
        "timestamp": ts,
        "sqlite_version": sqlite3.sqlite_version,
        "backup_dir": str(backup_dir),
        "databases": {},
    }

    for name, src in targets.items():
        src = Path(src)
        if not src.is_file():
            manifest["databases"][name] = {"source_path": str(src), "exists": False}
            continue

        dst = backup_dir / src.name
        wal = Path(str(src) + "-wal")
        shm = Path(str(src) + "-shm")
        if wal.is_file():
            shutil.copy2(wal, backup_dir / wal.name)
        if shm.is_file():
            shutil.copy2(shm, backup_dir / shm.name)

        sconn = sqlite3.connect(f"file:{src}?mode=ro", uri=True, timeout=30.0)
        dconn = sqlite3.connect(str(dst))
        try:
            sconn.backup(dconn)
        finally:
            dconn.close()
            sconn.close()

        bconn = sqlite3.connect(str(dst))
        try:
            integ = bconn.execute("PRAGMA integrity_check").fetchone()[0]
            fks = bconn.execute("PRAGMA foreign_key_check").fetchall()
            tables = sorted(
                r[0]
                for r in bconn.execute(
                    "SELECT name FROM sqlite_master WHERE type='table' AND name NOT LIKE 'sqlite_%'"
                ).fetchall()
            )
            counts = {t: bconn.execute(f'SELECT COUNT(*) FROM "{t}"').fetchone()[0] for t in tables}
            schema_ver = None
            if "schema_version" in tables:
                row = bconn.execute("SELECT MAX(version) FROM schema_version").fetchone()
                schema_ver = int(row[0] or 0) if row else 0
        finally:
            bconn.close()

        entry = {
            "db_id": name,
            "exists": True,
            "source_path": str(src),
            "backup_path": str(dst),
            "timestamp": ts,
            "size_bytes": dst.stat().st_size,
            "schema_version": schema_ver,
            "sha256": _sha256_file(dst),
            "wal_copied": wal.is_file(),
            "integrity_check": integ,
            "foreign_key_check_errors": len(fks),
            "tables_count": len(tables),
            "record_counts": counts,
        }
        manifest["databases"][name] = entry
        if integ != "ok":
            raise RuntimeError(f"Backup integrity check failed for {name}: {integ}")

    manifest_path = backup_dir / "backup_manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    manifest["manifest_path"] = str(manifest_path)
    return manifest


def verify_isolated_restoration(
    manifest_path: Path,
    restore_dir: Path,
) -> Dict[str, Any]:
    """Restore backups from manifest into an isolated directory and verify parity."""
    manifest_path = Path(manifest_path)
    restore_dir = Path(restore_dir)
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))

    for name, entry in manifest.get("databases", {}).items():
        if not entry.get("exists"):
            continue
        src_parent = Path(entry["source_path"]).parent.resolve()
        bkp_parent = Path(entry["backup_path"]).parent.resolve()
        if restore_dir.resolve() in (src_parent, bkp_parent):
            raise ValueError(f"Refusing to restore over live or backup directory: {restore_dir}")

    restore_dir.mkdir(parents=True, exist_ok=True)
    results: Dict[str, Any] = {"restore_dir": str(restore_dir), "databases": {}, "all_passed": True}

    for name, entry in manifest.get("databases", {}).items():
        if not entry.get("exists"):
            continue
        bkp = Path(entry["backup_path"])
        if not bkp.is_file():
            results["databases"][name] = {"passed": False, "error": f"Missing backup: {bkp}"}
            results["all_passed"] = False
            continue
        actual_bkp_sha = _sha256_file(bkp)
        if actual_bkp_sha != entry.get("sha256"):
            results["databases"][name] = {"passed": False, "error": "Backup SHA-256 mismatch"}
            results["all_passed"] = False
            continue

        rest_path = restore_dir / bkp.name
        sconn = sqlite3.connect(str(bkp))
        rconn = sqlite3.connect(str(rest_path))
        try:
            sconn.backup(rconn)
        finally:
            rconn.close()
            sconn.close()

        vc = sqlite3.connect(str(rest_path))
        try:
            integ = vc.execute("PRAGMA integrity_check").fetchone()[0]
            fks = vc.execute("PRAGMA foreign_key_check").fetchall()
            tables = sorted(
                r[0]
                for r in vc.execute(
                    "SELECT name FROM sqlite_master WHERE type='table' AND name NOT LIKE 'sqlite_%'"
                ).fetchall()
            )
            counts = {t: vc.execute(f'SELECT COUNT(*) FROM "{t}"').fetchone()[0] for t in tables}
        finally:
            vc.close()

        expected_counts = entry.get("record_counts", {})
        schema_match = tables == sorted(expected_counts.keys())
        counts_match = counts == expected_counts
        passed = integ == "ok" and len(fks) == 0 and schema_match and counts_match
        if not passed:
            results["all_passed"] = False
        results["databases"][name] = {
            "passed": passed,
            "restored_path": str(rest_path),
            "restored_sha256": _sha256_file(rest_path),
            "integrity_check": integ,
            "foreign_key_check_errors": len(fks),
            "schema_match": schema_match,
            "counts_match": counts_match,
        }

    return results


def validate_database_integrity(
    db_path: Optional[Path] = None,
    expected_min_schema: Optional[int] = None,
    required_tables: Optional[List[str]] = None,
) -> Dict[str, Any]:
    """Run separate SQLite, FK, schema, index, orphan, and review-history validations."""
    target = Path(db_path) if db_path else config.MASTER_DB_PATH
    if not target.is_file():
        return {"exists": False, "passed": False, "error": f"Database not found: {target}"}

    conn = sqlite3.connect(f"file:{target}?mode=ro", uri=True, timeout=30.0)
    conn.row_factory = sqlite3.Row
    try:
        integ = conn.execute("PRAGMA integrity_check").fetchone()[0]
        conn.execute("PRAGMA foreign_keys = ON")
        fk_rows = conn.execute("PRAGMA foreign_key_check").fetchall()
        tables = sorted(
            r[0]
            for r in conn.execute(
                "SELECT name FROM sqlite_master WHERE type='table' AND name NOT LIKE 'sqlite_%'"
            ).fetchall()
        )
        indexes = conn.execute(
            "SELECT COUNT(*) FROM sqlite_master WHERE type='index' AND name NOT LIKE 'sqlite_%'"
        ).fetchone()[0]
        schema_ver = None
        if "schema_version" in tables:
            row = conn.execute("SELECT MAX(version) FROM schema_version").fetchone()
            schema_ver = int(row[0] or 0) if row else 0

        req = required_tables or [
            "evidence_sources",
            "observations",
            "observation_reviews",
            "preserved_review_history",
            "audit_logs",
            "evidence_lifecycle",
            "processing_jobs",
            "gatekeeper_decisions",
            "chain_of_custody_events",
        ]
        missing_tables = [t for t in req if t not in tables]

        orphans: Dict[str, int] = {}
        if "observations" in tables and "evidence_sources" in tables:
            orphans["observations_missing_source"] = conn.execute(
                "SELECT COUNT(*) FROM observations o WHERE NOT EXISTS (SELECT 1 FROM evidence_sources s WHERE s.source_id = o.source_id)"
            ).fetchone()[0]
        if "graph_relationships" in tables and "observations" in tables:
            orphans["graph_relationships_missing_endpoint"] = conn.execute(
                """
                SELECT COUNT(*) FROM graph_relationships g
                WHERE NOT EXISTS (SELECT 1 FROM observations o WHERE o.observation_id = g.source_observation)
                   OR NOT EXISTS (SELECT 1 FROM observations o WHERE o.observation_id = g.target_observation)
                """
            ).fetchone()[0]
        if "track_associations" in tables and "evidence_sources" in tables:
            orphans["track_associations_missing_source"] = conn.execute(
                """
                SELECT COUNT(*) FROM track_associations t
                WHERE NOT EXISTS (SELECT 1 FROM evidence_sources s WHERE s.source_id = t.source_a)
                   OR NOT EXISTS (SELECT 1 FROM evidence_sources s WHERE s.source_id = t.source_b)
                """
            ).fetchone()[0]

        prh_count = (
            conn.execute("SELECT COUNT(*) FROM preserved_review_history").fetchone()[0]
            if "preserved_review_history" in tables
            else None
        )

        schema_ok = True if expected_min_schema is None else (schema_ver is not None and schema_ver >= expected_min_schema)
        passed = (
            integ == "ok"
            and len(fk_rows) == 0
            and not missing_tables
            and schema_ok
        )
        return {
            "exists": True,
            "path": str(target),
            "sqlite_integrity": integ,
            "foreign_key_violations": len(fk_rows),
            "schema_version": schema_ver,
            "schema_ok": schema_ok,
            "tables_count": len(tables),
            "indexes_count": indexes,
            "missing_required_tables": missing_tables,
            "orphaned_records": orphans,
            "preserved_review_history_count": prh_count,
            "passed": passed,
        }
    finally:
        conn.close()
