"""Unified Database and Evidence Persistence Manager for AI Crime Scene Investigation Assistant.
Handles persistent storage of:
- Uploaded videos, photo evidence, and audio files
- Camera assignments and metadata
- YOLO object detections and ByteTrack tracking records
- Audio transcripts and translations (Faster-Whisper)
- Reconstructed events and cross-camera candidate links
- Multimodal graph relationships
- Investigator review actions (Human-in-the-loop audit trail)
"""

import hashlib
import json
import os
import re
import sqlite3
import threading
import uuid
from contextlib import contextmanager
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional

import pandas as pd

from core.config import CROSS_CAMERA_DB_PATH, MASTER_DB_PATH, REVIEW_STATUSES
from storage.sqlite_utils import connect as sqlite_connect


def _now() -> str:
    return datetime.now().astimezone().strftime("%Y-%m-%d %H:%M:%S %Z")


_THREAD_DB_OVERRIDE = threading.local()


@contextmanager
def scoped_master_db(db_path: Path | str):
    """Bind the current thread's master DB connection strictly to ``db_path``.

    Fail-closed: never falls back to MASTER_DB_PATH if ``db_path`` is missing.
    """
    target = Path(db_path)
    prev = getattr(_THREAD_DB_OVERRIDE, "path", None)
    _THREAD_DB_OVERRIDE.path = target
    try:
        yield target
    finally:
        if prev is None:
            try:
                delattr(_THREAD_DB_OVERRIDE, "path")
            except AttributeError:
                pass
        else:
            _THREAD_DB_OVERRIDE.path = prev


def get_db_connection():
    """Context-managed connection to the master case database (commits on success, always closes)."""
    override = getattr(_THREAD_DB_OVERRIDE, "path", None)
    if override is not None:
        target = Path(override)
        if not target.parent.is_dir() or not target.is_file():
            raise FileNotFoundError(f"Captured worker database is unavailable: {target}")
        return sqlite_connect(target)
    return sqlite_connect(MASTER_DB_PATH)


def _seed_demo_fixtures() -> bool:
    """The demonstration case and demo cameras/rules are seeded only when the automated test environment asks
    for them (TRACE_AI_SEED_DEMO_FIXTURES=1, set by tests/helpers.py). A new installation starts empty (owner
    decision 2026-12-01). The schema and the migration order are unchanged."""
    return os.environ.get("TRACE_AI_SEED_DEMO_FIXTURES") == "1"


def init_database() -> None:
    """Initialize all master database tables."""
    with get_db_connection() as conn:
        conn.executescript("""
            CREATE TABLE IF NOT EXISTS evidence_sources (
                source_id TEXT PRIMARY KEY,
                source_name TEXT NOT NULL,
                file_path TEXT NOT NULL,
                modality TEXT NOT NULL,          -- 'CCTV', 'Photo', 'Audio'
                camera_id TEXT DEFAULT 'CAM-01', -- Assigned camera identifier
                file_size_bytes INTEGER DEFAULT 0,
                sha256_hash TEXT NOT NULL,
                duration_seconds REAL DEFAULT 0,
                fps REAL DEFAULT 0,
                total_frames INTEGER DEFAULT 0,
                width INTEGER DEFAULT 0,
                height INTEGER DEFAULT 0,
                upload_time TEXT NOT NULL,
                notes TEXT DEFAULT ''
            );

            CREATE TABLE IF NOT EXISTS observations (
                observation_id TEXT PRIMARY KEY,
                modality TEXT NOT NULL,          -- 'CCTV', 'Photo', 'Audio'
                source_id TEXT NOT NULL,
                source_name TEXT NOT NULL,
                camera_id TEXT DEFAULT 'CAM-01',
                timestamp_str TEXT NOT NULL,
                timestamp_seconds REAL DEFAULT 0,
                segment_end_seconds REAL,
                object_class TEXT NOT NULL,
                raw_track_id TEXT DEFAULT 'Untracked',
                track_id TEXT DEFAULT 'Untracked',
                confidence REAL,
                bounding_box TEXT DEFAULT '',
                observation_text TEXT NOT NULL,
                original_transcript TEXT DEFAULT '',
                english_translation TEXT DEFAULT '',
                detected_language TEXT DEFAULT '',
                language_probability REAL,
                evidence_path TEXT DEFAULT '',
                review_status TEXT DEFAULT 'Pending', -- 'Pending', 'Approved', 'Rejected', 'Flagged'
                review_notes TEXT DEFAULT '',
                reviewed_at TEXT DEFAULT '',
                created_at TEXT NOT NULL,
                FOREIGN KEY (source_id) REFERENCES evidence_sources(source_id) ON DELETE CASCADE
            );

            CREATE TABLE IF NOT EXISTS observation_reviews (
                review_id INTEGER PRIMARY KEY AUTOINCREMENT,
                observation_id TEXT NOT NULL,
                previous_status TEXT,
                new_status TEXT NOT NULL,
                reviewer_notes TEXT,
                reviewed_at TEXT NOT NULL,
                FOREIGN KEY (observation_id) REFERENCES observations(observation_id) ON DELETE CASCADE
            );

            CREATE TABLE IF NOT EXISTS graph_relationships (
                relationship_id TEXT PRIMARY KEY,
                source_observation TEXT NOT NULL,
                target_observation TEXT NOT NULL,
                relationship_type TEXT NOT NULL,
                explanation TEXT,
                confidence REAL DEFAULT 0.0,
                status TEXT DEFAULT 'Pending',
                origin TEXT DEFAULT 'AI Proposed',
                reviewer_notes TEXT DEFAULT '',
                reviewed_at TEXT DEFAULT '',
                created_at TEXT NOT NULL
            );

            CREATE TABLE IF NOT EXISTS audit_logs (
                log_id INTEGER PRIMARY KEY AUTOINCREMENT,
                action TEXT NOT NULL,
                entity_type TEXT NOT NULL,
                entity_id TEXT NOT NULL,
                details TEXT,
                timestamp TEXT NOT NULL
            );

            CREATE INDEX IF NOT EXISTS idx_obs_source ON observations(source_id);
            CREATE INDEX IF NOT EXISTS idx_obs_modality ON observations(modality);
            CREATE INDEX IF NOT EXISTS idx_obs_time ON observations(timestamp_seconds);
            CREATE INDEX IF NOT EXISTS idx_sources_modality ON evidence_sources(modality);

            CREATE TABLE IF NOT EXISTS schema_version (
                version INTEGER PRIMARY KEY,
                description TEXT NOT NULL,
                applied_at TEXT NOT NULL
            );
        """)
    _run_migrations()
    _ensure_case_evidence_links()
    _ensure_protect_alert_case_column()
    _ensure_protect_boundaries_table()


def _ensure_protect_alert_case_column() -> None:
    """Add protect_alerts.investigation_id where migration 13 ran before that column joined its list.

    Additive and idempotent (ADD COLUMN only when missing; existing rows get ''). Without it, importing an alert
    into a case could not record the case, and the Event Timeline failed with 'no such column'.
    """
    with get_db_connection() as c:
        cols = {r[1] for r in c.execute("PRAGMA table_info(protect_alerts)").fetchall()}
        if cols and "investigation_id" not in cols:
            c.execute("ALTER TABLE protect_alerts ADD COLUMN investigation_id TEXT DEFAULT ''")


# -------------------------------------------------------------
# CASE EVIDENCE LINKS (additive; no schema_version bump, no existing row touched)
# -------------------------------------------------------------
_CASE_LINKS_DDL = """
    CREATE TABLE IF NOT EXISTS case_evidence_links (
        link_source_id TEXT PRIMARY KEY,      -- this investigation's exhibit row in evidence_sources
        investigation_id TEXT NOT NULL,       -- the investigation the evidence is linked into
        original_source_id TEXT NOT NULL,     -- the registered original (held by another investigation)
        sha256_hash TEXT NOT NULL,            -- identical full SHA-256, re-verified at link time
        linked_at TEXT NOT NULL,
        linked_by TEXT NOT NULL DEFAULT '',
        reason TEXT DEFAULT '',
        UNIQUE (investigation_id, sha256_hash),
        FOREIGN KEY (link_source_id) REFERENCES evidence_sources(source_id) ON DELETE CASCADE
    );
    CREATE INDEX IF NOT EXISTS idx_case_links_sha ON case_evidence_links(sha256_hash);
    CREATE INDEX IF NOT EXISTS idx_case_links_inv ON case_evidence_links(investigation_id);
"""


def _ensure_case_evidence_links(conn: Optional[sqlite3.Connection] = None) -> None:
    """Create the cross-case evidence link table if it is missing (idempotent, additive)."""
    if conn is not None:
        conn.executescript(_CASE_LINKS_DDL)
        return
    with get_db_connection() as c:
        c.executescript(_CASE_LINKS_DDL)


def save_case_evidence_link(link_source_id: str, investigation_id: str, original_source_id: str,
                            sha256_hash: str, linked_by: str = "", reason: str = "") -> Dict[str, Any]:
    """Record that ``link_source_id`` (an exhibit row of ``investigation_id``) is the same verified file as a
    registered original. Plain INSERT: a second link of the same file into the same case fails loudly."""
    _ensure_case_evidence_links()
    with get_db_connection() as conn:
        conn.execute(
            "INSERT INTO case_evidence_links (link_source_id, investigation_id, original_source_id, sha256_hash, "
            "linked_at, linked_by, reason) VALUES (?, ?, ?, ?, ?, ?, ?)",
            (link_source_id, investigation_id, original_source_id, sha256_hash.lower(), _now(), linked_by, reason),
        )
        row = conn.execute("SELECT * FROM case_evidence_links WHERE link_source_id = ?", (link_source_id,)).fetchone()
        return dict(row) if row else {}


def get_case_evidence_links(investigation_id: Optional[str] = None) -> List[Dict[str, Any]]:
    """Cross-case evidence links, optionally only those of one investigation."""
    _ensure_case_evidence_links()
    with get_db_connection() as conn:
        if investigation_id:
            rows = conn.execute("SELECT * FROM case_evidence_links WHERE investigation_id = ? ORDER BY linked_at",
                                (investigation_id,)).fetchall()
        else:
            rows = conn.execute("SELECT * FROM case_evidence_links ORDER BY linked_at").fetchall()
        return [dict(r) for r in rows]


def link_shared_paths() -> Dict[str, set]:
    """Stored files registered by several investigations ONLY through recorded cross-case links.

    Returns {file_path: {investigation_id, ...}}. A path shared any other way (legacy duplicates) is not listed
    and stays ambiguous for path-based ownership.
    """
    links = {l["link_source_id"]: l["original_source_id"] for l in get_case_evidence_links()}
    if not links:
        return {}
    by_path: Dict[str, List[Dict[str, Any]]] = {}
    for s in get_all_sources():
        if s.get("file_path"):
            by_path.setdefault(str(s["file_path"]), []).append(s)
    shared: Dict[str, set] = {}
    for path, rows in by_path.items():
        owners = {str(r.get("investigation_id") or "") for r in rows}
        if len(owners) < 2:
            continue
        originals = {str(r["source_id"]) for r in rows if str(r["source_id"]) not in links}
        if len(originals) == 1 and all(links.get(str(r["source_id"])) in originals
                                       for r in rows if str(r["source_id"]) not in originals):
            shared[path] = owners
    return shared


def get_case_evidence_link(link_source_id: str) -> Optional[Dict[str, Any]]:
    _ensure_case_evidence_links()
    with get_db_connection() as conn:
        row = conn.execute("SELECT * FROM case_evidence_links WHERE link_source_id = ?", (link_source_id,)).fetchone()
        return dict(row) if row else None


# -------------------------------------------------------------
# SCHEMA MIGRATIONS (additive only: no column or row is ever dropped)
# -------------------------------------------------------------

def _column_names(conn: sqlite3.Connection, table: str) -> set:
    return {r["name"] for r in conn.execute(f"PRAGMA table_info({table})").fetchall()}


def _migration_2_source_metadata(conn: sqlite3.Connection) -> None:
    """Add recording-clock, location and processing-status metadata to sources.

    recorded_start replaces the camera "time anchors" that previously lived in the
    separate cross-camera database, so every module shares one timebase. Existing
    anchors are copied across; the old table is left untouched.
    """
    existing = _column_names(conn, "evidence_sources")
    additions = {
        "recorded_start": "TEXT DEFAULT ''",          # ISO local time the recording began (investigator-verified)
        "location": "TEXT DEFAULT ''",                # free-text site/area label, e.g. "North gate"
        "processing_status": "TEXT DEFAULT 'Registered'",
        "processed_at": "TEXT DEFAULT ''",
    }
    for column, ddl in additions.items():
        if column not in existing:
            conn.execute(f"ALTER TABLE evidence_sources ADD COLUMN {column} {ddl}")

    # Sources that already have observations have been processed.
    conn.execute("""
        UPDATE evidence_sources SET processing_status = 'Processed'
        WHERE (processing_status IS NULL OR processing_status = 'Registered')
          AND source_id IN (SELECT DISTINCT source_id FROM observations)
    """)

    if CROSS_CAMERA_DB_PATH.is_file():
        legacy = sqlite3.connect(str(CROSS_CAMERA_DB_PATH))
        try:
            has_table = legacy.execute(
                "SELECT 1 FROM sqlite_master WHERE type='table' AND name='camera_time_anchors'"
            ).fetchone()
            rows = legacy.execute(
                "SELECT source_id, recording_start FROM camera_time_anchors"
            ).fetchall() if has_table else []
        finally:
            legacy.close()
        for source_id, recording_start in rows:
            conn.execute(
                "UPDATE evidence_sources SET recorded_start = ? WHERE source_id = ? AND COALESCE(recorded_start, '') = ''",
                (str(recording_start), str(source_id)),
            )


def _migration_3_relationship_indexes(conn: sqlite3.Connection) -> None:
    conn.executescript("""
        CREATE INDEX IF NOT EXISTS idx_rel_source ON graph_relationships(source_observation);
        CREATE INDEX IF NOT EXISTS idx_rel_target ON graph_relationships(target_observation);
        CREATE INDEX IF NOT EXISTS idx_obs_status ON observations(review_status);
    """)


def _migration_4_association_and_ground_truth(conn: sqlite3.Connection) -> None:
    """Appearance embeddings, track-level cross-camera associations, camera transit
    constraints, and investigator ground-truth labels used for evaluation."""
    conn.executescript("""
        CREATE TABLE IF NOT EXISTS track_embeddings (
            source_id TEXT NOT NULL,
            track_id TEXT NOT NULL,
            backbone TEXT NOT NULL,
            n_crops INTEGER NOT NULL,
            raw_crops INTEGER NOT NULL DEFAULT 0,
            vector BLOB NOT NULL,
            created_at TEXT NOT NULL,
            PRIMARY KEY (source_id, track_id, backbone)
        );

        CREATE TABLE IF NOT EXISTS track_associations (
            association_id TEXT PRIMARY KEY,
            source_a TEXT NOT NULL, track_a TEXT NOT NULL, camera_a TEXT,
            source_b TEXT NOT NULL, track_b TEXT NOT NULL, camera_b TEXT,
            object_class TEXT,
            appearance_similarity REAL,
            colour_similarity REAL,
            backbone TEXT,
            time_order TEXT,              -- a_before_b | b_before_a | overlaps | unknown
            time_gap_seconds REAL,
            time_basis TEXT,              -- anchored | shared-clock | ''
            transit_ok INTEGER,           -- 1 within window, 0 outside, NULL unknown
            band TEXT NOT NULL,           -- Strong candidate | Needs review | Timing conflict
            reasoning TEXT NOT NULL,
            review_status TEXT NOT NULL DEFAULT 'Pending',
            reviewer_notes TEXT DEFAULT '',
            reviewed_at TEXT DEFAULT '',
            created_at TEXT NOT NULL,
            updated_at TEXT NOT NULL
        );
        CREATE INDEX IF NOT EXISTS idx_assoc_status ON track_associations(review_status);

        CREATE TABLE IF NOT EXISTS camera_transitions (
            camera_a TEXT NOT NULL,
            camera_b TEXT NOT NULL,
            min_seconds REAL NOT NULL DEFAULT 0,
            max_seconds REAL NOT NULL,
            overlapping_views INTEGER NOT NULL DEFAULT 0,
            notes TEXT DEFAULT '',
            PRIMARY KEY (camera_a, camera_b)
        );

        CREATE TABLE IF NOT EXISTS gt_track_labels (
            source_id TEXT NOT NULL,
            track_id TEXT NOT NULL,
            gt_identity TEXT,             -- NULL = not a real target (false positive)
            labelled_at TEXT NOT NULL,
            PRIMARY KEY (source_id, track_id)
        );

        CREATE TABLE IF NOT EXISTS gt_appearances (
            gt_identity TEXT NOT NULL,
            camera_id TEXT NOT NULL,
            t_start REAL,
            t_end REAL,
            notes TEXT DEFAULT '',
            PRIMARY KEY (gt_identity, camera_id)
        );
    """)


def _migration_5_merge_duplicate_detections(conn: sqlite3.Connection) -> None:
    """Merge observations that are the same detection stored twice by earlier re-runs.

    Before the tracker-state fix, re-running a video renumbered its tracks, and because
    the observation ID embedded the track number the second run was stored alongside
    the first. For each duplicate group (same source, timestamp, class and box) the
    newest row is kept (its track numbers come from one tracker run); an investigator
    decision on any copy is carried over and references are redirected. A backup of
    the database is written first and the merge is audit-logged.
    """
    groups = conn.execute(
        "SELECT source_id, timestamp_seconds, object_class, bounding_box, COUNT(*) AS n FROM observations "
        "WHERE modality IN ('CCTV', 'Photo') AND COALESCE(bounding_box, '') != '' "
        "GROUP BY source_id, timestamp_seconds, object_class, bounding_box HAVING COUNT(*) > 1"
    ).fetchall()
    if not groups:
        return
    backup_dir = MASTER_DB_PATH.parent / "backups"
    backup_dir.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    backup = backup_dir / f"pre_migration_5_{stamp}.db"
    conn.commit()
    dest = sqlite3.connect(str(backup))
    try:
        conn.backup(dest)
    finally:
        dest.close()

    removed = 0
    for g in groups:
        rows = conn.execute(
            "SELECT * FROM observations WHERE source_id = ? AND timestamp_seconds IS ? AND object_class = ? "
            "AND bounding_box = ? ORDER BY created_at DESC, observation_id",
            (g["source_id"], g["timestamp_seconds"], g["object_class"], g["bounding_box"]),
        ).fetchall()
        keep, drop = rows[0], rows[1:]
        reviewed = next((r for r in rows if (r["review_status"] or "Pending") != "Pending"), None)
        if reviewed is not None and reviewed["observation_id"] != keep["observation_id"]:
            conn.execute(
                "UPDATE observations SET review_status = ?, review_notes = ?, reviewed_at = ? WHERE observation_id = ?",
                (reviewed["review_status"], reviewed["review_notes"], reviewed["reviewed_at"], keep["observation_id"]),
            )
        for d in drop:
            old, new = d["observation_id"], keep["observation_id"]
            conn.execute("UPDATE graph_relationships SET source_observation = ? WHERE source_observation = ?", (new, old))
            conn.execute("UPDATE graph_relationships SET target_observation = ? WHERE target_observation = ?", (new, old))
            conn.execute("UPDATE observation_reviews SET observation_id = ? WHERE observation_id = ?", (new, old))
            conn.execute("DELETE FROM observations WHERE observation_id = ?", (old,))
            removed += 1
    conn.execute(
        "INSERT INTO audit_logs (action, entity_type, entity_id, details, timestamp) "
        "VALUES ('Duplicate detections merged', 'Observation', 'MIGRATION-5', ?, ?)",
        (f"{removed} duplicate row(s) in {len(groups)} group(s) merged; backup {backup.name}", _now()),
    )


def _migration_6_trace_ai_2_0(conn: sqlite3.Connection) -> None:
    """TRACE-AI 2.0 schema: Investigations, Media Authenticity, Acoustic Forensics,
    Camera Coverage Gaps, Hypotheses, Enhanced Media, Document Artifacts."""
    conn.execute("""
        CREATE TABLE IF NOT EXISTS investigations (
            investigation_id TEXT PRIMARY KEY,
            title TEXT NOT NULL,
            case_number TEXT NOT NULL,
            lead_investigator TEXT NOT NULL,
            description TEXT DEFAULT '',
            status TEXT DEFAULT 'Active',
            created_at TEXT NOT NULL,
            updated_at TEXT NOT NULL
        )
    """)
    if _seed_demo_fixtures():   # demonstration case: test fixture only
        conn.execute("""
            INSERT OR IGNORE INTO investigations 
            (investigation_id, title, case_number, lead_investigator, description, status, created_at, updated_at)
            VALUES ('INV-2026-HQ-0941', 'OPERATION TRACE: Multi-Camera CCTV Forensics', 'CR-2026-0941', 'Senior Digital Forensics Detective', 'Multi-camera incident reconstruction and evidence linking case', 'Active', '2026-11-06 10:30:00', '2026-11-19 15:30:00')
        """)

    sources_cols = {r["name"] for r in conn.execute("PRAGMA table_info(evidence_sources)").fetchall()}
    if "investigation_id" not in sources_cols:
        conn.execute("ALTER TABLE evidence_sources ADD COLUMN investigation_id TEXT DEFAULT 'INV-2026-HQ-0941'")
        conn.execute("UPDATE evidence_sources SET investigation_id = 'INV-2026-HQ-0941' WHERE investigation_id IS NULL OR investigation_id = ''")

    obs_cols = {r["name"] for r in conn.execute("PRAGMA table_info(observations)").fetchall()}
    if "investigation_id" not in obs_cols:
        conn.execute("ALTER TABLE observations ADD COLUMN investigation_id TEXT DEFAULT 'INV-2026-HQ-0941'")
        conn.execute("UPDATE observations SET investigation_id = 'INV-2026-HQ-0941' WHERE investigation_id IS NULL OR investigation_id = ''")

    conn.executescript("""
        CREATE TABLE IF NOT EXISTS media_authenticity_reports (
            report_id TEXT PRIMARY KEY,
            investigation_id TEXT NOT NULL DEFAULT 'INV-2026-HQ-0941',
            source_id TEXT NOT NULL,
            anomaly_score REAL NOT NULL,
            duplicate_frames INTEGER NOT NULL,
            pts_discontinuities INTEGER NOT NULL,
            compression_shifts INTEGER NOT NULL,
            motion_anomalies INTEGER NOT NULL,
            total_frames INTEGER NOT NULL,
            summary TEXT NOT NULL,
            created_at TEXT NOT NULL,
            FOREIGN KEY (source_id) REFERENCES evidence_sources(source_id) ON DELETE CASCADE
        );
        CREATE INDEX IF NOT EXISTS idx_auth_source ON media_authenticity_reports(source_id);

        CREATE TABLE IF NOT EXISTS media_authenticity_anomalies (
            anomaly_id TEXT PRIMARY KEY,
            report_id TEXT NOT NULL,
            source_id TEXT NOT NULL,
            frame_idx INTEGER NOT NULL,
            timestamp_sec REAL NOT NULL,
            anomaly_type TEXT NOT NULL,
            confidence REAL NOT NULL,
            metric_value REAL NOT NULL,
            explanation TEXT NOT NULL,
            preview_path TEXT DEFAULT '',
            FOREIGN KEY (report_id) REFERENCES media_authenticity_reports(report_id) ON DELETE CASCADE
        );
        CREATE INDEX IF NOT EXISTS idx_anomaly_report ON media_authenticity_anomalies(report_id);

        CREATE TABLE IF NOT EXISTS acoustic_events (
            event_id TEXT PRIMARY KEY,
            investigation_id TEXT NOT NULL DEFAULT 'INV-2026-HQ-0941',
            source_id TEXT NOT NULL,
            start_sec REAL NOT NULL,
            end_sec REAL NOT NULL,
            event_label TEXT NOT NULL,
            confidence REAL NOT NULL,
            is_impulse INTEGER DEFAULT 0,
            spectral_summary TEXT DEFAULT '',
            review_status TEXT DEFAULT 'Pending',
            reviewer_notes TEXT DEFAULT '',
            created_at TEXT NOT NULL,
            FOREIGN KEY (source_id) REFERENCES evidence_sources(source_id) ON DELETE CASCADE
        );
        CREATE INDEX IF NOT EXISTS idx_acoustic_source ON acoustic_events(source_id);

        CREATE TABLE IF NOT EXISTS camera_coverage_gaps (
            gap_id TEXT PRIMARY KEY,
            investigation_id TEXT NOT NULL DEFAULT 'INV-2026-HQ-0941',
            camera_id TEXT NOT NULL,
            source_id TEXT DEFAULT '',
            start_sec REAL NOT NULL,
            end_sec REAL NOT NULL,
            gap_type TEXT NOT NULL,
            explanation TEXT NOT NULL,
            severity TEXT NOT NULL,
            created_at TEXT NOT NULL
        );
        CREATE INDEX IF NOT EXISTS idx_gap_cam ON camera_coverage_gaps(camera_id);

        CREATE TABLE IF NOT EXISTS hypotheses (
            hypothesis_id TEXT PRIMARY KEY,
            investigation_id TEXT NOT NULL DEFAULT 'INV-2026-HQ-0941',
            title TEXT NOT NULL,
            description TEXT NOT NULL,
            author TEXT NOT NULL,
            status TEXT DEFAULT 'Active',
            created_at TEXT NOT NULL,
            FOREIGN KEY (investigation_id) REFERENCES investigations(investigation_id) ON DELETE CASCADE
        );

        CREATE TABLE IF NOT EXISTS hypothesis_evidence (
            link_id TEXT PRIMARY KEY,
            hypothesis_id TEXT NOT NULL,
            evidence_id TEXT NOT NULL,
            evidence_type TEXT NOT NULL,
            stance TEXT NOT NULL,
            relevance_score REAL NOT NULL,
            explanation TEXT NOT NULL,
            verified INTEGER DEFAULT 0,
            created_at TEXT NOT NULL,
            FOREIGN KEY (hypothesis_id) REFERENCES hypotheses(hypothesis_id) ON DELETE CASCADE
        );
        CREATE INDEX IF NOT EXISTS idx_hyp_link ON hypothesis_evidence(hypothesis_id);

        CREATE TABLE IF NOT EXISTS enhanced_media (
            enhancement_id TEXT PRIMARY KEY,
            investigation_id TEXT NOT NULL DEFAULT 'INV-2026-HQ-0941',
            source_id TEXT NOT NULL,
            original_path TEXT NOT NULL,
            enhanced_path TEXT NOT NULL,
            media_type TEXT NOT NULL,
            method_name TEXT NOT NULL,
            parameters_json TEXT NOT NULL,
            original_sha256 TEXT NOT NULL,
            enhanced_sha256 TEXT NOT NULL,
            created_at TEXT NOT NULL,
            notes TEXT DEFAULT '',
            FOREIGN KEY (source_id) REFERENCES evidence_sources(source_id) ON DELETE CASCADE
        );

        CREATE TABLE IF NOT EXISTS document_artifacts (
            artifact_id TEXT PRIMARY KEY,
            investigation_id TEXT NOT NULL DEFAULT 'INV-2026-HQ-0941',
            source_id TEXT NOT NULL,
            source_path TEXT NOT NULL,
            extracted_text TEXT NOT NULL,
            entity_type TEXT DEFAULT 'Document',
            entities_json TEXT DEFAULT '{}',
            metadata_json TEXT DEFAULT '{}',
            confidence REAL NOT NULL,
            created_at TEXT NOT NULL,
            FOREIGN KEY (source_id) REFERENCES evidence_sources(source_id) ON DELETE CASCADE
        );
        CREATE INDEX IF NOT EXISTS idx_doc_source ON document_artifacts(source_id);
    """)


def _migration_7_find_and_protect_workspaces(conn: sqlite3.Connection) -> None:
    """TRACE-AI Platform Expansion: FIND and PROTECT workspaces schema."""
    conn.executescript("""
        -- FIND WORKSPACE TABLES
        CREATE TABLE IF NOT EXISTS find_sessions (
            session_id TEXT PRIMARY KEY,
            environment TEXT NOT NULL,  -- 'HOME', 'SHOP'
            title TEXT NOT NULL,
            created_at TEXT NOT NULL,
            updated_at TEXT NOT NULL,
            status TEXT DEFAULT 'Active'
        );

        CREATE TABLE IF NOT EXISTS find_searches (
            search_id TEXT PRIMARY KEY,
            session_id TEXT NOT NULL,
            environment TEXT NOT NULL,
            target_object_query TEXT NOT NULL,
            source_video_id TEXT NOT NULL,
            camera_id TEXT DEFAULT 'CAM-01',
            status TEXT DEFAULT 'Completed',
            total_appearances INTEGER DEFAULT 0,
            first_seen_sec REAL,
            last_seen_sec REAL,
            created_at TEXT NOT NULL,
            FOREIGN KEY (session_id) REFERENCES find_sessions(session_id) ON DELETE CASCADE
        );
        CREATE INDEX IF NOT EXISTS idx_find_searches_sess ON find_searches(session_id);

        CREATE TABLE IF NOT EXISTS find_appearances (
            appearance_id TEXT PRIMARY KEY,
            search_id TEXT NOT NULL,
            source_video_id TEXT NOT NULL,
            camera_id TEXT NOT NULL,
            frame_idx INTEGER NOT NULL,
            timestamp_sec REAL NOT NULL,
            object_class TEXT NOT NULL,
            confidence REAL NOT NULL,
            bbox_json TEXT DEFAULT '[]',
            tracking_id TEXT DEFAULT 'Untracked',
            crop_path TEXT DEFAULT '',
            is_last_appearance INTEGER DEFAULT 0,
            created_at TEXT NOT NULL,
            FOREIGN KEY (search_id) REFERENCES find_searches(search_id) ON DELETE CASCADE
        );
        CREATE INDEX IF NOT EXISTS idx_find_appearances_search ON find_appearances(search_id);
        CREATE INDEX IF NOT EXISTS idx_find_appearances_time ON find_appearances(timestamp_sec);

        -- PROTECT WORKSPACE TABLES
        CREATE TABLE IF NOT EXISTS protect_cameras (
            camera_id TEXT PRIMARY KEY,
            name TEXT NOT NULL,
            location TEXT NOT NULL,
            rtsp_url TEXT NOT NULL,
            is_live INTEGER DEFAULT 0,
            is_active INTEGER DEFAULT 1,
            health_status TEXT DEFAULT 'ONLINE',  -- 'ONLINE', 'DISCONNECTED', 'INTERRUPTED', 'DEGRADED'
            last_frame_time TEXT DEFAULT '',
            fps REAL DEFAULT 25.0,
            resolution TEXT DEFAULT '1920x1080',
            created_at TEXT NOT NULL,
            updated_at TEXT NOT NULL
        );

        CREATE TABLE IF NOT EXISTS protect_rules (
            rule_id TEXT PRIMARY KEY,
            camera_id TEXT NOT NULL,
            name TEXT NOT NULL,
            rule_type TEXT NOT NULL, -- 'ZONE_INTRUSION', 'LINE_CROSS', 'DWELL_TIME', 'SCHEDULE_ENTRY', 'ACOUSTIC_IMPULSE'
            parameters_json TEXT NOT NULL DEFAULT '{}',
            priority TEXT NOT NULL DEFAULT 'MEDIUM', -- 'HIGH', 'MEDIUM', 'INFORMATIONAL'
            is_enabled INTEGER DEFAULT 1,
            created_at TEXT NOT NULL,
            FOREIGN KEY (camera_id) REFERENCES protect_cameras(camera_id) ON DELETE CASCADE
        );

        CREATE TABLE IF NOT EXISTS protect_events (
            event_id TEXT PRIMARY KEY,
            camera_id TEXT NOT NULL,
            event_type TEXT NOT NULL,
            visual_observation_id TEXT DEFAULT '',
            acoustic_event_id TEXT DEFAULT '',
            timestamp_str TEXT NOT NULL,
            timestamp_sec REAL NOT NULL,
            confidence REAL NOT NULL,
            multimodal_correlated INTEGER DEFAULT 0,
            details TEXT DEFAULT '',
            created_at TEXT NOT NULL,
            FOREIGN KEY (camera_id) REFERENCES protect_cameras(camera_id) ON DELETE CASCADE
        );

        CREATE TABLE IF NOT EXISTS protect_alerts (
            alert_id TEXT PRIMARY KEY,
            event_id TEXT NOT NULL,
            camera_id TEXT NOT NULL,
            rule_id TEXT DEFAULT '',
            priority TEXT NOT NULL, -- 'HIGH', 'MEDIUM', 'INFORMATIONAL'
            title TEXT NOT NULL,
            description TEXT NOT NULL,
            timestamp_str TEXT NOT NULL,
            timestamp_sec REAL NOT NULL,
            status TEXT NOT NULL DEFAULT 'NEW', -- 'NEW', 'ACKNOWLEDGED', 'UNDER_REVIEW', 'FALSE_POSITIVE', 'RESOLVED'
            snapshot_path TEXT DEFAULT '',
            clip_path TEXT DEFAULT '',
            audio_path TEXT DEFAULT '',
            reviewer_notes TEXT DEFAULT '',
            investigation_id TEXT DEFAULT '',
            created_at TEXT NOT NULL,
            updated_at TEXT NOT NULL,
            FOREIGN KEY (camera_id) REFERENCES protect_cameras(camera_id) ON DELETE CASCADE
        );
        CREATE INDEX IF NOT EXISTS idx_protect_alert_status ON protect_alerts(status);
        CREATE INDEX IF NOT EXISTS idx_protect_alert_cam ON protect_alerts(camera_id);

        CREATE TABLE IF NOT EXISTS protect_notifications (
            notification_id TEXT PRIMARY KEY,
            alert_id TEXT NOT NULL,
            channel TEXT NOT NULL, -- 'IN_APP', 'BROWSER', 'WEBHOOK', 'EMAIL'
            recipient TEXT NOT NULL,
            payload_json TEXT NOT NULL DEFAULT '{}',
            delivery_status TEXT NOT NULL DEFAULT 'DELIVERED', -- 'DELIVERED', 'FAILED', 'PENDING'
            sent_at TEXT NOT NULL,
            FOREIGN KEY (alert_id) REFERENCES protect_alerts(alert_id) ON DELETE CASCADE
        );
    """)

    # Seed default sample protect cameras if empty: test fixture only. Without it, migration 11 still creates the
    # CAM-SIM-01 simulation channel and its rule that RECORDED mode uses.
    cam_count = conn.execute("SELECT COUNT(*) FROM protect_cameras").fetchone()[0]
    if cam_count == 0 and _seed_demo_fixtures():
        now_str = _now()
        conn.executemany("""
            INSERT INTO protect_cameras (camera_id, name, location, rtsp_url, is_live, is_active, health_status, last_frame_time, fps, resolution, created_at, updated_at)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """, [
            ("CAM-LIVE-01", "Front Entrance & Porch", "Zone 1 - Main Gate", "rtsp://demo:stream@192.168.1.101:554/live", 1, 1, "DEMO (Unverified)", now_str, 25.0, "1920x1080", now_str, now_str),
            ("CAM-LIVE-02", "Side Alley & Fire Exit", "Zone 2 - West Perimeter", "rtsp://demo:stream@192.168.1.102:554/live", 1, 1, "DEMO (Unverified)", now_str, 25.0, "1920x1080", now_str, now_str),
            ("CAM-LIVE-03", "Backyard & Rear Entry", "Zone 3 - Rear Courtyard", "rtsp://demo:stream@192.168.1.103:554/live", 0, 1, "OFFLINE (Unreachable)", now_str, 20.0, "1280x720", now_str, now_str),
            ("CAM-SIM-01", "Simulated CCTV Channel 01", "Zone 1 - Main Perimeter", "sim://cctv-channel-1", 0, 1, "ONLINE", now_str, 25.0, "1920x1080", now_str, now_str),
        ])
        conn.executemany("""
            INSERT INTO protect_rules (rule_id, camera_id, name, rule_type, parameters_json, priority, is_enabled, created_at)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?)
        """, [
            ("RULE-01", "CAM-LIVE-01", "Late Night Entry Detection", "SCHEDULE_ENTRY", '{"start_hour": 23, "end_hour": 5, "target_classes": ["person", "car"]}', "HIGH", 1, now_str),
            ("RULE-02", "CAM-LIVE-02", "Restricted Fire Exit Intrusion", "ZONE_INTRUSION", '{"zone_coords": [[100, 150], [500, 150], [500, 400], [100, 400]], "dwell_sec": 3.0}', "HIGH", 1, now_str),
            ("RULE-03", "CAM-LIVE-01", "Impulse Acoustic Shock Alert", "ACOUSTIC_IMPULSE", '{"min_confidence": 0.70, "labels": ["gunshot", "glass_break", "impact"]}', "HIGH", 1, now_str),
            ("RULE-SIM-01", "CAM-SIM-01", "Simulated Intrusion Zone Detection", "ZONE_INTRUSION", '{"zone_coords": [[50, 50], [550, 50], [550, 450], [50, 450]], "dwell_sec": 1.0, "target_classes": ["person", "car", "motorcycle", "bicycle", "backpack"]}', "HIGH", 1, now_str),
        ])


def _migration_8_find_and_protect_footage(conn: sqlite3.Connection) -> None:
    """TRACE-AI Platform: Dedicated footage management for FIND environments and PROTECT simulation."""
    conn.executescript("""
        CREATE TABLE IF NOT EXISTS find_footage (
            footage_id TEXT PRIMARY KEY,
            environment TEXT NOT NULL,
            filename TEXT NOT NULL,
            file_path TEXT NOT NULL,
            file_size_mb REAL NOT NULL,
            duration_sec REAL DEFAULT 0.0,
            camera_id TEXT DEFAULT 'CAM-01',
            created_at TEXT NOT NULL
        );
        CREATE INDEX IF NOT EXISTS idx_find_footage_env ON find_footage(environment);

        CREATE TABLE IF NOT EXISTS protect_sim_footage (
            sim_footage_id TEXT PRIMARY KEY,
            filename TEXT NOT NULL,
            file_path TEXT NOT NULL,
            file_size_mb REAL NOT NULL,
            duration_sec REAL DEFAULT 0.0,
            camera_id TEXT DEFAULT 'CAM-SIM-01',
            created_at TEXT NOT NULL
        );
    """)
    cols = {r["name"] for r in conn.execute("PRAGMA table_info(find_searches)").fetchall()}
    if "reference_image_path" not in cols:
        conn.execute("ALTER TABLE find_searches ADD COLUMN reference_image_path TEXT")

    # Metadata columns for exhaustive recording auditing
    for col_name, col_type in [
        ("recording_name", "TEXT DEFAULT ''"),
        ("start_sec", "REAL DEFAULT 0.0"),
        ("end_sec", "REAL DEFAULT 0.0"),
        ("duration_sec", "REAL DEFAULT 0.0"),
        ("analyzed_duration_sec", "REAL DEFAULT 0.0"),
        ("frames_analyzed", "INTEGER DEFAULT 0"),
        ("frames_total", "INTEGER DEFAULT 0"),
        ("frames_skipped", "INTEGER DEFAULT 0"),
        ("analysis_status", "TEXT DEFAULT 'COMPLETED'"),
    ]:
        if col_name not in cols:
            try:
                conn.execute(f"ALTER TABLE find_searches ADD COLUMN {col_name} {col_type}")
            except Exception:
                pass

    # Normalize demo cameras to unverified if offline
    try:
        conn.execute("UPDATE protect_cameras SET health_status = 'DEMO (Unverified)' WHERE health_status = 'ONLINE' AND rtsp_url LIKE '%demo%'")
    except Exception:
        pass


def _migration_9_search_audit_metadata(conn: sqlite3.Connection) -> None:
    """TRACE-AI Platform: Exhaustive recording audit metadata and RTSP camera status normalization."""
    cols = {r["name"] for r in conn.execute("PRAGMA table_info(find_searches)").fetchall()}
    for col_name, col_type in [
        ("recording_name", "TEXT DEFAULT ''"),
        ("start_sec", "REAL DEFAULT 0.0"),
        ("end_sec", "REAL DEFAULT 0.0"),
        ("duration_sec", "REAL DEFAULT 0.0"),
        ("analyzed_duration_sec", "REAL DEFAULT 0.0"),
        ("frames_analyzed", "INTEGER DEFAULT 0"),
        ("frames_total", "INTEGER DEFAULT 0"),
        ("frames_skipped", "INTEGER DEFAULT 0"),
        ("analysis_status", "TEXT DEFAULT 'COMPLETED'"),
    ]:
        if col_name not in cols:
            conn.execute(f"ALTER TABLE find_searches ADD COLUMN {col_name} {col_type}")

    conn.execute("UPDATE protect_cameras SET health_status = 'DEMO (Unverified)' WHERE health_status = 'ONLINE' AND rtsp_url LIKE '%demo%'")


def _migration_10_find_footage_integrity(conn: sqlite3.Connection) -> None:
    """TRACE-AI Platform: Mandatory footage integrity binding for FIND searches."""
    cols = {r["name"] for r in conn.execute("PRAGMA table_info(find_searches)").fetchall()}
    if "footage_id" not in cols:
        conn.execute("ALTER TABLE find_searches ADD COLUMN footage_id TEXT DEFAULT ''")
    if "file_path" not in cols:
        conn.execute("ALTER TABLE find_searches ADD COLUMN file_path TEXT DEFAULT ''")

    # Backfill footage_id from source_video_id for existing searches
    conn.execute("UPDATE find_searches SET footage_id = source_video_id WHERE footage_id IS NULL OR footage_id = ''")


def _migration_11_protect_simulation_camera_and_fk_safety(conn: sqlite3.Connection) -> None:
    """TRACE-AI Platform: Guarantee CAM-SIM-01 simulation camera and default simulation rules exist."""
    now_str = _now()
    conn.execute("""
        INSERT OR IGNORE INTO protect_cameras (
            camera_id, name, location, rtsp_url, is_live, is_active, health_status, last_frame_time, fps, resolution, created_at, updated_at
        ) VALUES (?, ?, ?, ?, 0, 1, 'ONLINE', ?, 25.0, '1920x1080', ?, ?)
    """, ("CAM-SIM-01", "Simulated CCTV Channel 01", "Zone 1 - Main Perimeter", "sim://cctv-channel-1", now_str, now_str, now_str))

    conn.execute("""
        INSERT OR IGNORE INTO protect_rules (
            rule_id, camera_id, name, rule_type, parameters_json, priority, is_enabled, created_at
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
    """, (
        "RULE-SIM-01",
        "CAM-SIM-01",
        "Simulated Intrusion Zone Detection",
        "ZONE_INTRUSION",
        '{"zone_coords": [[50, 50], [550, 50], [550, 450], [50, 450]], "dwell_sec": 1.0, "target_classes": ["person", "car", "motorcycle", "bicycle", "backpack"]}',
        "HIGH",
        1,
        now_str,
    ))


def _migration_12_backfill_protect_notifications(conn: sqlite3.Connection) -> None:
    """Ensure all persisted protect_alerts have corresponding notifications in protect_notifications."""
    alerts = conn.execute("SELECT * FROM protect_alerts").fetchall()
    now_str = _now()
    for a in alerts:
        aid = a["alert_id"]
        cid = a["camera_id"]
        title = a["title"]
        prio = a["priority"]
        rid = a["rule_id"] or ""
        ts = a["timestamp_str"]
        existing = conn.execute("SELECT 1 FROM protect_notifications WHERE alert_id = ?", (aid,)).fetchone()
        if not existing:
            is_sim = "SIM" in cid.upper() or "[SIMULATION]" in title.upper()
            notif_id = f"NOTIF-{aid}"
            channel = "SIMULATION_SANDBOX" if is_sim else "IN_APP"
            recipient = "Security Operator (Simulation Sandbox - Isolated)" if is_sim else "Security Operator Console"
            delivery_status = "SIMULATED" if is_sim else "LOGGED_LOCAL"   # C2: local only, never DELIVERED
            payload = json.dumps({
                "title": title,
                "priority": prio,
                "camera_id": cid,
                "rule_id": rid,
                "timestamp": ts,
            })
            conn.execute("""
                INSERT OR IGNORE INTO protect_notifications (
                    notification_id, alert_id, channel, recipient, payload_json, delivery_status, sent_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?)
            """, (notif_id, aid, channel, recipient, payload, delivery_status, now_str))


def _migration_13_threat_assessment_and_escalation_engine(conn: sqlite3.Connection) -> None:
    """TRACE-AI PROTECT: Intelligent Threat Assessment, Acknowledgement & Emergency Escalation Schema."""
    # 1. Extend protect_alerts with threat score, acknowledgement lifecycle, and emergency fields
    cols = {r["name"] for r in conn.execute("PRAGMA table_info(protect_alerts)").fetchall()}
    alert_extensions = [
        ("incident_id", "TEXT DEFAULT ''"),
        ("category", "TEXT DEFAULT 'ZONE_INTRUSION'"),
        ("ai_confidence", "REAL DEFAULT 0.0"),
        ("incident_risk_score", "REAL DEFAULT 0.0"),
        ("risk_factors_json", "TEXT DEFAULT '{}'"),
        ("acknowledgement_status", "TEXT DEFAULT 'PENDING'"),
        ("escalation_level", "TEXT DEFAULT 'LEVEL_1_USER'"),
        ("escalation_deadline", "TEXT DEFAULT ''"),
        ("read_at", "TEXT DEFAULT ''"),
        ("acknowledged_at", "TEXT DEFAULT ''"),
        ("acknowledged_by", "TEXT DEFAULT ''"),
        ("escalated_at", "TEXT DEFAULT ''"),
        ("escalated_by", "TEXT DEFAULT ''"),
        ("emergency_approval_status", "TEXT DEFAULT 'NOT_REQUESTED'"),
        ("emergency_approved_by", "TEXT DEFAULT ''"),
        ("emergency_approved_at", "TEXT DEFAULT ''"),
        ("emergency_reason", "TEXT DEFAULT ''"),
        ("investigation_id", "TEXT DEFAULT ''"),
    ]
    for col_name, col_type in alert_extensions:
        if col_name not in cols:
            try:
                conn.execute(f"ALTER TABLE protect_alerts ADD COLUMN {col_name} {col_type}")
            except Exception:
                pass

    # 2. Correlated Multi-Camera Incidents Table
    conn.executescript("""
        CREATE TABLE IF NOT EXISTS protect_incidents (
            incident_id TEXT PRIMARY KEY,
            title TEXT NOT NULL,
            summary TEXT NOT NULL,
            primary_camera_id TEXT NOT NULL,
            participating_cameras_json TEXT NOT NULL DEFAULT '[]',
            related_alert_ids_json TEXT NOT NULL DEFAULT '[]',
            severity TEXT NOT NULL DEFAULT 'MEDIUM',
            incident_risk_score REAL DEFAULT 0.0,
            status TEXT NOT NULL DEFAULT 'ACTIVE',
            human_review_status TEXT DEFAULT 'PENDING',
            assigned_to TEXT DEFAULT '',
            created_at TEXT NOT NULL,
            updated_at TEXT NOT NULL,
            FOREIGN KEY (primary_camera_id) REFERENCES protect_cameras(camera_id) ON DELETE CASCADE
        );
        CREATE INDEX IF NOT EXISTS idx_protect_incidents_status ON protect_incidents(status);

        CREATE TABLE IF NOT EXISTS protect_acknowledgements (
            ack_id TEXT PRIMARY KEY,
            alert_id TEXT NOT NULL,
            user_id TEXT NOT NULL,
            user_name TEXT NOT NULL,
            user_role TEXT NOT NULL DEFAULT 'Operator',
            delivered_at TEXT NOT NULL,
            read_at TEXT DEFAULT '',
            acknowledged_at TEXT DEFAULT '',
            response_time_seconds REAL DEFAULT 0.0,
            action_taken TEXT NOT NULL DEFAULT 'DELIVERED',
            notes TEXT DEFAULT '',
            created_at TEXT NOT NULL,
            FOREIGN KEY (alert_id) REFERENCES protect_alerts(alert_id) ON DELETE CASCADE
        );
        CREATE INDEX IF NOT EXISTS idx_protect_ack_alert ON protect_acknowledgements(alert_id);

        CREATE TABLE IF NOT EXISTS protect_escalations (
            escalation_id TEXT PRIMARY KEY,
            alert_id TEXT NOT NULL,
            incident_id TEXT DEFAULT '',
            camera_id TEXT NOT NULL,
            from_level TEXT NOT NULL,
            to_level TEXT NOT NULL,
            triggered_by TEXT NOT NULL,
            deadline_timestamp TEXT NOT NULL,
            escalated_at TEXT NOT NULL,
            supervisor_name TEXT DEFAULT 'Security Operations Supervisor',
            supervisor_contact TEXT DEFAULT 'ops-sup@security.hq',
            status TEXT NOT NULL DEFAULT 'ESCALATED',
            action_notes TEXT DEFAULT '',
            FOREIGN KEY (alert_id) REFERENCES protect_alerts(alert_id) ON DELETE CASCADE,
            FOREIGN KEY (camera_id) REFERENCES protect_cameras(camera_id) ON DELETE CASCADE
        );
        CREATE INDEX IF NOT EXISTS idx_protect_esc_alert ON protect_escalations(alert_id);

        CREATE TABLE IF NOT EXISTS protect_evidence (
            evidence_pkg_id TEXT PRIMARY KEY,
            alert_id TEXT NOT NULL,
            camera_id TEXT NOT NULL,
            snapshot_path TEXT NOT NULL,
            clip_path TEXT DEFAULT '',
            track_id TEXT DEFAULT 'Untracked',
            object_class TEXT DEFAULT 'person',
            detection_confidence REAL NOT NULL,
            incident_risk_score REAL NOT NULL,
            risk_factors_json TEXT NOT NULL DEFAULT '{}',
            rule_id TEXT DEFAULT '',
            sha256_hash TEXT DEFAULT '',
            operator_notes TEXT DEFAULT '',
            created_at TEXT NOT NULL,
            FOREIGN KEY (alert_id) REFERENCES protect_alerts(alert_id) ON DELETE CASCADE,
            FOREIGN KEY (camera_id) REFERENCES protect_cameras(camera_id) ON DELETE CASCADE
        );
        CREATE INDEX IF NOT EXISTS idx_protect_ev_alert ON protect_evidence(alert_id);

        CREATE TABLE IF NOT EXISTS protect_review_history (
            review_id TEXT PRIMARY KEY,
            alert_id TEXT NOT NULL,
            reviewer_name TEXT NOT NULL,
            reviewer_role TEXT NOT NULL,
            action TEXT NOT NULL,
            reason TEXT NOT NULL,
            dispatch_reference TEXT DEFAULT '',
            timestamp TEXT NOT NULL,
            FOREIGN KEY (alert_id) REFERENCES protect_alerts(alert_id) ON DELETE CASCADE
        );
        CREATE INDEX IF NOT EXISTS idx_protect_rev_alert ON protect_review_history(alert_id);
    """)


def _migration_14_forensic_core(conn: sqlite3.Connection) -> None:
    """Shared Digital Forensics Core used by FIND, INVESTIGATE and PROTECT.

    One examination per (file, run). Every test records its own status
    (completed / failed / skipped / inconclusive) so nothing is silently skipped,
    and every finding is tied to a time range in the video.
    """
    conn.executescript("""
        CREATE TABLE IF NOT EXISTS forensic_examinations (
            exam_id TEXT PRIMARY KEY,
            batch_id TEXT,
            context TEXT NOT NULL,            -- FIND | INVESTIGATE | PROTECT
            context_ref TEXT DEFAULT '',      -- source_id / footage_id / sim_footage_id
            is_simulation INTEGER NOT NULL DEFAULT 0,
            file_name TEXT NOT NULL,
            file_path TEXT NOT NULL,
            file_size_bytes INTEGER,
            sha256_at_intake TEXT NOT NULL,
            sha256_verified TEXT DEFAULT '',
            hash_status TEXT DEFAULT '',      -- MATCH | MISMATCH | FILE_MISSING
            status TEXT NOT NULL,             -- QUEUED | RUNNING | COMPLETED | FAILED
            stage TEXT DEFAULT '',
            progress REAL DEFAULT 0,
            assessment TEXT DEFAULT '',       -- NO_ANOMALY | POTENTIAL_TAMPERING | HIGH_CONCERN | INCONCLUSIVE
            assessment_reason TEXT DEFAULT '',
            findings_count INTEGER DEFAULT 0,
            engine_version TEXT NOT NULL,
            summary_json TEXT DEFAULT '{}',
            error TEXT DEFAULT '',
            review_status TEXT NOT NULL DEFAULT 'Pending',
            reviewer_notes TEXT DEFAULT '',
            reviewed_at TEXT DEFAULT '',
            created_at TEXT NOT NULL,
            started_at TEXT DEFAULT '',
            finished_at TEXT DEFAULT ''
        );
        CREATE INDEX IF NOT EXISTS idx_fexam_batch ON forensic_examinations(batch_id);
        CREATE INDEX IF NOT EXISTS idx_fexam_ref ON forensic_examinations(context, context_ref);
        CREATE INDEX IF NOT EXISTS idx_fexam_sha ON forensic_examinations(sha256_at_intake);

        CREATE TABLE IF NOT EXISTS forensic_test_results (
            exam_id TEXT NOT NULL,
            test_key TEXT NOT NULL,
            title TEXT NOT NULL,
            status TEXT NOT NULL,             -- COMPLETED | FAILED | SKIPPED | INCONCLUSIVE
            summary TEXT NOT NULL,
            metrics_json TEXT DEFAULT '{}',
            duration_s REAL DEFAULT 0,
            PRIMARY KEY (exam_id, test_key),
            FOREIGN KEY (exam_id) REFERENCES forensic_examinations(exam_id) ON DELETE CASCADE
        );

        CREATE TABLE IF NOT EXISTS forensic_findings (
            finding_id TEXT PRIMARY KEY,
            exam_id TEXT NOT NULL,
            test_key TEXT NOT NULL,
            kind TEXT NOT NULL,
            strength TEXT NOT NULL,           -- info | weak | moderate | strong
            t_start REAL,
            t_end REAL,
            frame_start INTEGER,
            frame_end INTEGER,
            metric_name TEXT DEFAULT '',
            metric_value REAL,
            threshold REAL,
            explanation TEXT NOT NULL,
            image_path TEXT DEFAULT '',
            FOREIGN KEY (exam_id) REFERENCES forensic_examinations(exam_id) ON DELETE CASCADE
        );
        CREATE INDEX IF NOT EXISTS idx_ffind_exam ON forensic_findings(exam_id);
    """)


def _migration_15_image_forensics_and_hybrid_3d(conn: sqlite3.Connection) -> None:
    """Digital Forensics 2.0 Image Forensics + Hybrid 3D Incident Reconstruction tables."""
    conn.executescript("""
        CREATE TABLE IF NOT EXISTS image_forensic_reports (
            report_id TEXT PRIMARY KEY,
            investigation_id TEXT NOT NULL DEFAULT 'INV-2026-HQ-0941',
            source_id TEXT NOT NULL,
            file_name TEXT NOT NULL,
            file_format TEXT DEFAULT '',
            width INTEGER DEFAULT 0,
            height INTEGER DEFAULT 0,
            sha256_hash TEXT NOT NULL,
            exif_json TEXT DEFAULT '{}',
            compression_json TEXT DEFAULT '{}',
            ela_mean REAL DEFAULT 0.0,
            ela_max REAL DEFAULT 0.0,
            ela_p95 REAL DEFAULT 0.0,
            noise_variance_std REAL DEFAULT 0.0,
            ela_heatmap_path TEXT DEFAULT '',
            noise_map_path TEXT DEFAULT '',
            screening_status TEXT DEFAULT 'COMPLETED',
            indicators_json TEXT DEFAULT '[]',
            summary TEXT DEFAULT '',
            created_at TEXT NOT NULL,
            FOREIGN KEY (source_id) REFERENCES evidence_sources(source_id) ON DELETE CASCADE
        );
        CREATE INDEX IF NOT EXISTS idx_img_forensic_src ON image_forensic_reports(source_id);

        CREATE TABLE IF NOT EXISTS hybrid_reconstructions (
            recon_id TEXT PRIMARY KEY,
            investigation_id TEXT NOT NULL DEFAULT 'INV-2026-HQ-0941',
            title TEXT NOT NULL,
            mode TEXT NOT NULL,                 -- CCTV | TEXT | VOICE | HYBRID
            scene_type TEXT NOT NULL,           -- Room | Office | Corridor | Entrance | Parking | Outdoor | Custom
            scene_config_json TEXT DEFAULT '{}',
            is_approximate_geometry INTEGER NOT NULL DEFAULT 1,
            narrative_text TEXT DEFAULT '',
            voice_transcript_orig TEXT DEFAULT '',
            voice_transcript_en TEXT DEFAULT '',
            voice_language TEXT DEFAULT '',
            conflicts_json TEXT DEFAULT '[]',
            created_at TEXT NOT NULL,
            updated_at TEXT NOT NULL
        );

        CREATE TABLE IF NOT EXISTS hybrid_events (
            event_id TEXT PRIMARY KEY,
            recon_id TEXT NOT NULL,
            timestamp_sec REAL NOT NULL DEFAULT 0.0,
            end_sec REAL NOT NULL DEFAULT 0.0,
            time_label TEXT DEFAULT '',
            entity_id TEXT NOT NULL,
            entity_label TEXT NOT NULL,
            entity_type TEXT NOT NULL DEFAULT 'person',
            action TEXT NOT NULL,
            location TEXT DEFAULT 'Unknown',
            target_object TEXT DEFAULT '',
            pos_x REAL NOT NULL DEFAULT 0.0,
            pos_y REAL NOT NULL DEFAULT 0.0,
            pos_z REAL NOT NULL DEFAULT 0.0,
            dest_x REAL NOT NULL DEFAULT 0.0,
            dest_y REAL NOT NULL DEFAULT 0.0,
            dest_z REAL NOT NULL DEFAULT 0.0,
            source_type TEXT NOT NULL,          -- CCTV | TEXT_NARRATIVE | VOICE_NARRATIVE | HYBRID
            source_ref TEXT DEFAULT '',
            evidence_id TEXT DEFAULT '',
            camera_id TEXT DEFAULT '',
            confidence REAL DEFAULT 0.5,
            epistemic_status TEXT NOT NULL DEFAULT 'HYPOTHETICAL', -- OBSERVED | INFERRED | HYPOTHETICAL
            uncertainty_reason TEXT DEFAULT '',
            conflict_group TEXT DEFAULT '',
            review_status TEXT NOT NULL DEFAULT 'Pending',
            reviewer_notes TEXT DEFAULT '',
            created_at TEXT NOT NULL,
            FOREIGN KEY (recon_id) REFERENCES hybrid_reconstructions(recon_id) ON DELETE CASCADE
        );
        CREATE INDEX IF NOT EXISTS idx_hybrid_ev_recon ON hybrid_events(recon_id);

        CREATE TABLE IF NOT EXISTS hybrid_event_reviews (
            review_id TEXT PRIMARY KEY,
            event_id TEXT NOT NULL,
            recon_id TEXT NOT NULL,
            action TEXT NOT NULL,               -- APPROVE | REJECT | FLAG | COMMENT | REQUEST_EVIDENCE
            notes TEXT DEFAULT '',
            reviewer TEXT DEFAULT 'Investigator',
            timestamp TEXT NOT NULL,
            FOREIGN KEY (event_id) REFERENCES hybrid_events(event_id) ON DELETE CASCADE
        );
    """)


def _migration_16_gatekeeper_and_durable_jobs(conn: sqlite3.Connection) -> None:
    conn.executescript("""
        CREATE TABLE IF NOT EXISTS evidence_lifecycle (
            source_id TEXT PRIMARY KEY,
            case_id TEXT NOT NULL,
            state TEXT NOT NULL DEFAULT 'REGISTERED',
            sha256 TEXT NOT NULL DEFAULT '',
            updated_at TEXT NOT NULL,
            last_reason TEXT DEFAULT '',
            FOREIGN KEY (source_id) REFERENCES evidence_sources(source_id) ON DELETE CASCADE
        );
        CREATE INDEX IF NOT EXISTS idx_ev_lifecycle_case ON evidence_lifecycle(case_id, state);

        CREATE TABLE IF NOT EXISTS processing_jobs (
            job_id TEXT PRIMARY KEY,
            case_id TEXT NOT NULL,
            source_id TEXT DEFAULT '',
            operation TEXT NOT NULL,
            status TEXT NOT NULL DEFAULT 'QUEUED',
            progress REAL NOT NULL DEFAULT 0.0,
            payload_json TEXT DEFAULT '{}',
            result_json TEXT DEFAULT '{}',
            error TEXT DEFAULT '',
            created_at TEXT NOT NULL,
            updated_at TEXT NOT NULL,
            finished_at TEXT DEFAULT ''
        );
        CREATE INDEX IF NOT EXISTS idx_jobs_status ON processing_jobs(status, created_at);

        CREATE TABLE IF NOT EXISTS gatekeeper_decisions (
            decision_id TEXT PRIMARY KEY,
            case_id TEXT NOT NULL,
            source_id TEXT DEFAULT '',
            operation TEXT NOT NULL,
            allowed INTEGER NOT NULL,
            state_at_check TEXT NOT NULL,
            reason TEXT NOT NULL,
            details_json TEXT DEFAULT '{}',
            created_at TEXT NOT NULL
        );
        CREATE INDEX IF NOT EXISTS idx_gk_dec_source ON gatekeeper_decisions(source_id, created_at);

        CREATE TABLE IF NOT EXISTS chain_of_custody_events (
            event_id TEXT PRIMARY KEY,
            case_id TEXT NOT NULL,
            source_id TEXT DEFAULT '',
            actor TEXT NOT NULL,
            action TEXT NOT NULL,
            sha256_before TEXT DEFAULT '',
            sha256_after TEXT DEFAULT '',
            details TEXT DEFAULT '',
            timestamp TEXT NOT NULL
        );
        CREATE INDEX IF NOT EXISTS idx_coc_source ON chain_of_custody_events(source_id, timestamp);
    """)


def _migration_17_camera_calibration(conn: sqlite3.Connection) -> None:
    """Investigator-entered camera ground-plane calibration for 3D reconstruction.

    image_points (pixels) and floor_points (metres) are corresponding points on the
    floor; the homography maps a person's foot point in the image to floor metres.
    """
    conn.executescript("""
        CREATE TABLE IF NOT EXISTS camera_calibration (
            camera_id TEXT PRIMARY KEY,
            source_id TEXT DEFAULT '',
            image_width INTEGER,
            image_height INTEGER,
            image_points_json TEXT NOT NULL,
            floor_points_json TEXT NOT NULL,
            homography_json TEXT NOT NULL,
            reprojection_rms_m REAL,
            camera_position_json TEXT DEFAULT '',
            method TEXT NOT NULL DEFAULT 'manual_4pt',
            notes TEXT DEFAULT '',
            created_at TEXT NOT NULL,
            updated_at TEXT NOT NULL
        );
    """)


def _migration_18_track_points(conn: sqlite3.Connection) -> None:
    """Dense per-frame tracker output used for 3D trajectories.

    Observations stay the evidence records (one per sampled frame, with keyframes);
    track_points are the tracker's positions on the frames in between, produced by
    re-running the same detector and tracker over the hash-verified original video.
    """
    conn.executescript("""
        CREATE TABLE IF NOT EXISTS trajectory_runs (
            run_id TEXT PRIMARY KEY,
            source_id TEXT NOT NULL,
            source_sha256 TEXT NOT NULL,
            model TEXT NOT NULL,
            tracker TEXT NOT NULL,
            conf_threshold REAL NOT NULL,
            fps REAL,
            frame_stride INTEGER NOT NULL,
            frames_processed INTEGER,
            points INTEGER,
            evidence_match_rate REAL,
            evidence_checked INTEGER,
            elapsed_s REAL,
            created_at TEXT NOT NULL
        );
        CREATE TABLE IF NOT EXISTS track_points (
            run_id TEXT NOT NULL,
            source_id TEXT NOT NULL,
            frame_idx INTEGER NOT NULL,
            timestamp_seconds REAL NOT NULL,
            track_id TEXT NOT NULL,
            object_class TEXT NOT NULL,
            confidence REAL,
            x1 REAL, y1 REAL, x2 REAL, y2 REAL,
            PRIMARY KEY (run_id, frame_idx, track_id)
        );
        CREATE INDEX IF NOT EXISTS idx_track_points_source ON track_points(source_id, track_id, frame_idx);
    """)


def _migration_19_preserved_review_history(conn: sqlite3.Connection) -> None:
    """Append-only review history surviving source/observation deletion and reprocessing."""
    conn.executescript("""
        CREATE TABLE IF NOT EXISTS preserved_review_history (
            history_id TEXT PRIMARY KEY,
            source_id TEXT DEFAULT '',
            observation_id TEXT NOT NULL,
            object_class TEXT DEFAULT '',
            camera_id TEXT DEFAULT '',
            timestamp_seconds REAL,
            previous_status TEXT DEFAULT '',
            new_status TEXT NOT NULL,
            reviewer_name TEXT DEFAULT 'Self-declared Investigator',
            reviewer_identity_mode TEXT NOT NULL DEFAULT 'SELF_DECLARED_UNAUTHENTICATED',
            reviewer_notes TEXT DEFAULT '',
            reviewed_at TEXT NOT NULL,
            preservation_reason TEXT NOT NULL,
            preserved_at TEXT NOT NULL
        );
        CREATE INDEX IF NOT EXISTS idx_prh_source ON preserved_review_history(source_id, observation_id);
        CREATE INDEX IF NOT EXISTS idx_prh_obs ON preserved_review_history(observation_id, preserved_at);
    """)


def _migration_20_case_camera_transitions(conn: sqlite3.Connection) -> None:
    """Additive Migration 20: investigation-scoped camera transit windows.

    Preserves all rows in legacy ``camera_transitions`` untouched without automatic fallback.
    """
    conn.executescript("""
        CREATE TABLE IF NOT EXISTS case_camera_transitions (
            investigation_id TEXT NOT NULL,
            camera_a TEXT NOT NULL,
            camera_b TEXT NOT NULL,
            min_seconds REAL NOT NULL DEFAULT 0,
            max_seconds REAL NOT NULL,
            overlapping_views INTEGER NOT NULL DEFAULT 0,
            notes TEXT DEFAULT '',
            updated_at TEXT NOT NULL,
            PRIMARY KEY (investigation_id, camera_a, camera_b)
        );
        CREATE INDEX IF NOT EXISTS idx_case_cam_trans_inv
            ON case_camera_transitions(investigation_id);
    """)


def apply_migration_20(conn: Optional[sqlite3.Connection] = None) -> None:
    """Explicitly apply Migration 20 on an authorized or isolated temporary database."""
    def _apply(c: sqlite3.Connection) -> None:
        _migration_20_case_camera_transitions(c)
        if not c.execute("SELECT 1 FROM schema_version WHERE version = 20").fetchone():
            c.execute(
                "INSERT INTO schema_version (version, description, applied_at) VALUES (20, ?, ?)",
                ("Investigation-scoped camera_transitions (case_camera_transitions)", _now()),
            )

    if conn is not None:
        _apply(conn)
        return
    with get_db_connection() as c:
        _apply(c)


def rollback_migration_20(conn: Optional[sqlite3.Connection] = None) -> None:
    """Safely roll back Migration 20 without touching legacy camera_transitions."""
    def _rollback(c: sqlite3.Connection) -> None:
        c.executescript("""
            DROP INDEX IF EXISTS idx_case_cam_trans_inv;
            DROP TABLE IF EXISTS case_camera_transitions;
        """)
        c.execute("DELETE FROM schema_version WHERE version = 20")

    if conn is not None:
        _rollback(conn)
        return
    with get_db_connection() as c:
        _rollback(c)


MIGRATIONS = [
    (2, "Source metadata: recorded_start, location, processing status; import camera anchors", _migration_2_source_metadata),
    (3, "Relationship and review-status indexes", _migration_3_relationship_indexes),
    (4, "Track embeddings, cross-camera associations, transit constraints, ground-truth labels",
     _migration_4_association_and_ground_truth),
    (5, "Merge duplicate detections created by earlier re-runs", _migration_5_merge_duplicate_detections),
    (6, "TRACE-AI 2.0: Investigations, Authenticity, Acoustics, Gaps, Hypotheses, Enhancement, Documents", _migration_6_trace_ai_2_0),
    (7, "TRACE-AI Platform: FIND and PROTECT workspaces schema", _migration_7_find_and_protect_workspaces),
    (8, "TRACE-AI Platform: FIND and PROTECT footage schema", _migration_8_find_and_protect_footage),
    (9, "TRACE-AI Platform: Search audit metadata & RTSP camera status normalization", _migration_9_search_audit_metadata),
    (10, "TRACE-AI Platform: Mandatory footage integrity binding", _migration_10_find_footage_integrity),
    (11, "TRACE-AI Platform: Simulation camera and FK safety guarantee", _migration_11_protect_simulation_camera_and_fk_safety),
    (12, "TRACE-AI Platform: Synchronize alert notifications", _migration_12_backfill_protect_notifications),
    (13, "TRACE-AI PROTECT: Intelligent Threat Assessment, Acknowledgement & Escalation", _migration_13_threat_assessment_and_escalation_engine),
    (14, "Digital Forensics Core: examinations, per-test results, timestamped findings", _migration_14_forensic_core),
    (15, "Digital Forensics 2.0 Image Forensics & Hybrid 3D Incident Reconstruction", _migration_15_image_forensics_and_hybrid_3d),
    (16, "Evidence Gatekeeper lifecycle, durable jobs, decisions & chain of custody", _migration_16_gatekeeper_and_durable_jobs),
    (17, "Camera ground-plane calibration for 3D reconstruction", _migration_17_camera_calibration),
    (18, "Dense tracker trajectories (track_points) for 3D reconstruction", _migration_18_track_points),
    (19, "Append-only preserved investigator review history", _migration_19_preserved_review_history),
]


def _run_migrations() -> None:
    with get_db_connection() as conn:
        if not conn.execute("SELECT 1 FROM schema_version WHERE version = 1").fetchone():
            conn.execute(
                "INSERT INTO schema_version (version, description, applied_at) VALUES (1, 'Baseline schema', ?)",
                (_now(),),
            )
        applied = {r["version"] for r in conn.execute("SELECT version FROM schema_version").fetchall()}
        for version, description, migrate in MIGRATIONS:
            if version in applied:
                continue
            migrate(conn)
            conn.execute(
                "INSERT INTO schema_version (version, description, applied_at) VALUES (?, ?, ?)",
                (version, description, _now()),
            )
        if os.environ.get("TRACE_AI_ENABLE_MIGRATION_20") == "1" and 20 not in applied:
            apply_migration_20(conn)


def get_schema_version() -> int:
    with get_db_connection() as conn:
        row = conn.execute("SELECT MAX(version) AS v FROM schema_version").fetchone()
    return int(row["v"] or 0)


# -------------------------------------------------------------
# SHARED INVESTIGATION OWNERSHIP GUARDS (FAIL CLOSED)
# -------------------------------------------------------------

def assert_investigation_exists(investigation_id: Optional[str]) -> Dict[str, Any]:
    cid = str(investigation_id or "").strip()
    if not cid:
        raise ValueError("Investigation ID is required.")
    with get_db_connection() as conn:
        row = conn.execute("SELECT * FROM investigations WHERE investigation_id = ?", (cid,)).fetchone()
    if row is None:
        raise ValueError(f"Unknown or invalid investigation '{cid}'.")
    return dict(row)


def assert_source_in_case(source_id: Optional[str], investigation_id: Optional[str]) -> Dict[str, Any]:
    sid = str(source_id or "").strip()
    cid = str(investigation_id or "").strip()
    if not sid or not cid:
        raise ValueError("Both source_id and investigation_id are required.")
    assert_investigation_exists(cid)
    with get_db_connection() as conn:
        row = conn.execute("SELECT * FROM evidence_sources WHERE source_id = ?", (sid,)).fetchone()
    if row is None:
        raise ValueError(f"Unknown evidence source '{sid}'.")
    owner = str(row["investigation_id"] or "").strip()
    if owner != cid:
        raise ValueError(f"Source '{sid}' belongs to investigation '{owner}', not '{cid}'.")
    return dict(row)


def assert_sources_in_case(source_ids: List[str], investigation_id: Optional[str]) -> List[Dict[str, Any]]:
    cid = str(investigation_id or "").strip()
    assert_investigation_exists(cid)
    return [assert_source_in_case(sid, cid) for sid in source_ids]


def assert_acoustic_event_in_case(event_id: Optional[str], investigation_id: Optional[str]) -> Dict[str, Any]:
    eid = str(event_id or "").strip()
    cid = str(investigation_id or "").strip()
    if not eid or not cid:
        raise ValueError("Both event_id and investigation_id are required.")
    assert_investigation_exists(cid)
    with get_db_connection() as conn:
        row = conn.execute("SELECT * FROM acoustic_events WHERE event_id = ?", (eid,)).fetchone()
    if row is None:
        raise ValueError(f"Unknown acoustic event '{eid}'.")
    owner = str(row["investigation_id"] or "").strip()
    if owner != cid:
        raise ValueError(f"Acoustic event '{eid}' belongs to investigation '{owner}', not '{cid}'.")
    if row["source_id"]:
        assert_source_in_case(row["source_id"], cid)
    return dict(row)


def assert_camera_in_case(camera_id: Optional[str], investigation_id: Optional[str]) -> None:
    cam = str(camera_id or "").strip()
    cid = str(investigation_id or "").strip()
    if not cam or not cid:
        raise ValueError("Both camera_id and investigation_id are required.")
    assert_investigation_exists(cid)
    with get_db_connection() as conn:
        row = conn.execute(
            "SELECT 1 FROM evidence_sources WHERE investigation_id = ? AND camera_id = ? AND modality = 'CCTV' LIMIT 1",
            (cid, cam),
        ).fetchone()
    if row is None:
        raise ValueError(f"Camera '{cam}' does not belong to investigation '{cid}'.")


def assert_derivative_in_case(enhancement_id: Optional[str], investigation_id: Optional[str]) -> Dict[str, Any]:
    enh = str(enhancement_id or "").strip()
    cid = str(investigation_id or "").strip()
    if not enh or not cid:
        raise ValueError("Both enhancement_id and investigation_id are required.")
    assert_investigation_exists(cid)
    with get_db_connection() as conn:
        row = conn.execute("SELECT * FROM enhanced_media WHERE enhancement_id = ?", (enh,)).fetchone()
    if row is None:
        raise ValueError(f"Unknown enhanced derivative '{enh}'.")
    if str(row["investigation_id"] or "").strip() != cid:
        raise ValueError(f"Derivative '{enh}' does not belong to investigation '{cid}'.")
    assert_source_in_case(row["source_id"], cid)
    return dict(row)


def assert_observation_in_case(observation_id: Optional[str], investigation_id: Optional[str]) -> Dict[str, Any]:
    oid = str(observation_id or "").strip()
    cid = str(investigation_id or "").strip()
    if not oid or not cid:
        raise ValueError("Both observation_id and investigation_id are required.")
    assert_investigation_exists(cid)
    with get_db_connection() as conn:
        row = conn.execute("SELECT * FROM observations WHERE observation_id = ?", (oid,)).fetchone()
    if row is None:
        raise ValueError(f"Unknown observation '{oid}'.")
    assert_source_in_case(row["source_id"], cid)
    return dict(row)


# -------------------------------------------------------------
# SOURCE MANAGEMENT
# -------------------------------------------------------------

def update_source_metadata(
    source_id: str,
    location: Optional[str] = None,
    recorded_start: Optional[str] = None,
    investigation_id: Optional[str] = None,
) -> None:
    """Set investigator-supplied location and/or recording start (ISO 'YYYY-MM-DD HH:MM:SS').

    Pass an empty string to clear a value; None leaves it unchanged. Logged to the audit trail.
    """
    if investigation_id is not None:
        assert_source_in_case(source_id, investigation_id)
    if recorded_start and str(source_id).startswith(("PRT-SNAP-", "PRT-CLIP-")):
        # Imported PROTECT records keep the alert's stream-chunk seconds as their observation time; a verified start
        # would place chunk seconds on a wall clock. Refused (the alert's own times stay as recorded).
        raise ValueError("A PROTECT snapshot or clip has no recording start: its times are relative to the sampled "
                         "stream chunk, so a verified start time cannot be set on it.")
    changes = []
    with get_db_connection() as conn:
        old = conn.execute(
            "SELECT location, recorded_start FROM evidence_sources WHERE source_id = ?", (source_id,)
        ).fetchone()
        if old is None:
            raise ValueError(f"Unknown source {source_id}")
        if location is not None and location.strip() != (old["location"] or ""):
            conn.execute("UPDATE evidence_sources SET location = ? WHERE source_id = ?", (location.strip(), source_id))
            changes.append(f"location '{old['location'] or ''}' -> '{location.strip()}'")
        if recorded_start is not None:
            value = recorded_start.strip()
            if value:
                parsed = datetime.fromisoformat(value)
                # Whole seconds as before; keep milliseconds when given (an alignment by sound is that precise).
                value = parsed.isoformat(sep=" ", timespec="milliseconds" if parsed.microsecond else "seconds")
            if value != (old["recorded_start"] or ""):
                conn.execute("UPDATE evidence_sources SET recorded_start = ? WHERE source_id = ?", (value, source_id))
                changes.append(f"recorded_start '{old['recorded_start'] or ''}' -> '{value}'")
        if changes:
            conn.execute("""
                INSERT INTO audit_logs (action, entity_type, entity_id, details, timestamp)
                VALUES ('Source metadata updated', 'EvidenceSource', ?, ?, ?)
            """, (source_id, "; ".join(changes), _now()))


def set_processing_status(source_id: str, status: str, investigation_id: Optional[str] = None) -> None:
    if investigation_id is not None:
        assert_source_in_case(source_id, investigation_id)
    with get_db_connection() as conn:
        conn.execute(
            "UPDATE evidence_sources SET processing_status = ?, processed_at = ? WHERE source_id = ?",
            (status, _now() if status == "Processed" else "", source_id),
        )


def data_version() -> str:
    """Cheap fingerprint of case data; changes whenever evidence, reviews or links change.

    Used as a cache key so expensive derived structures (the evidence graph) are rebuilt
    only when the underlying data actually changed, not on every Streamlit rerun.
    """
    with get_db_connection() as conn:
        parts = [
            conn.execute("SELECT COUNT(*), COALESCE(MAX(upload_time),''), "
                         "COALESCE(GROUP_CONCAT(camera_id || location || recorded_start, '|'),'') FROM evidence_sources").fetchone(),
            conn.execute("SELECT COUNT(*), COALESCE(MAX(created_at),''), COALESCE(MAX(reviewed_at),'') FROM observations").fetchone(),
            conn.execute("SELECT COUNT(*), COALESCE(MAX(created_at),''), COALESCE(MAX(reviewed_at),'') FROM graph_relationships").fetchone(),
            conn.execute("SELECT COALESCE(MAX(log_id), 0) FROM audit_logs").fetchone(),
        ]
    return hashlib.sha1(repr([tuple(p) for p in parts]).encode()).hexdigest()[:16]

def save_source_record(
    source_id: str,
    source_name: str,
    file_path: str,
    modality: str,
    camera_id: str = "CAM-01",
    file_size_bytes: int = 0,
    sha256_hash: str = "",
    duration_seconds: float = 0.0,
    fps: float = 0.0,
    total_frames: int = 0,
    width: int = 0,
    height: int = 0,
    notes: str = "",
    investigation_id: str = "INV-2026-HQ-0941"
) -> None:
    now_str = datetime.now().astimezone().strftime("%Y-%m-%d %H:%M:%S %Z")
    with get_db_connection() as conn:
        conn.execute("""
            INSERT INTO evidence_sources (
                source_id, source_name, file_path, modality, camera_id,
                file_size_bytes, sha256_hash, duration_seconds, fps,
                total_frames, width, height, upload_time, notes, investigation_id
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT(source_id) DO UPDATE SET
                source_name = excluded.source_name,
                file_path = excluded.file_path,
                camera_id = CASE WHEN excluded.camera_id != 'CAM-01' THEN excluded.camera_id ELSE evidence_sources.camera_id END,
                duration_seconds = excluded.duration_seconds,
                fps = excluded.fps,
                total_frames = excluded.total_frames,
                width = excluded.width,
                height = excluded.height,
                investigation_id = excluded.investigation_id
        """, (
            source_id, source_name, str(file_path), modality, camera_id,
            file_size_bytes, sha256_hash, duration_seconds, fps,
            total_frames, width, height, now_str, notes, investigation_id
        ))


def get_all_sources(modality: Optional[str] = None) -> List[Dict[str, Any]]:
    with get_db_connection() as conn:
        if modality:
            rows = conn.execute(
                "SELECT * FROM evidence_sources WHERE modality = ? ORDER BY upload_time DESC",
                (modality,)
            ).fetchall()
        else:
            rows = conn.execute(
                "SELECT * FROM evidence_sources ORDER BY upload_time DESC"
            ).fetchall()
        return [dict(r) for r in rows]


def get_investigations() -> List[Dict[str, Any]]:
    with get_db_connection() as conn:
        rows = conn.execute("SELECT * FROM investigations ORDER BY created_at DESC").fetchall()
        return [dict(r) for r in rows]


def create_investigation(
    title: str,
    case_number: str = "",
    lead_investigator: str = "Senior Digital Forensics Detective",
    description: str = "",
    investigation_id: Optional[str] = None,
    status: str = "Active",
) -> Dict[str, Any]:
    now = _now()
    inv_id = investigation_id or f"INV-{datetime.now().strftime('%Y%m%d-%H%M%S')}-{uuid.uuid4().hex[:4].upper()}"
    cnum = case_number or f"CR-{datetime.now().strftime('%Y-%m%d')}"
    clean_title = (title or "").strip() or inv_id
    with get_db_connection() as conn:
        conn.execute("""
            INSERT INTO investigations (
                investigation_id, title, case_number, lead_investigator, description, status, created_at, updated_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT(investigation_id) DO UPDATE SET
                title = excluded.title,
                case_number = excluded.case_number,
                lead_investigator = excluded.lead_investigator,
                description = excluded.description,
                status = excluded.status,
                updated_at = excluded.updated_at
        """, (inv_id, clean_title, cnum, lead_investigator, description, status, now, now))
        log_investigator_action("Created Investigation Case", "Investigation", inv_id, f"Title: {clean_title} ({cnum})", conn=conn)
        row = conn.execute("SELECT * FROM investigations WHERE investigation_id = ?", (inv_id,)).fetchone()
        return dict(row) if row else {}


def get_sources_for_case(
    investigation_id: str,
    modality: Optional[str] = None,
    exclude_test: bool = True,
) -> List[Dict[str, Any]]:
    with get_db_connection() as conn:
        q = "SELECT * FROM evidence_sources WHERE investigation_id = ?"
        params: list[Any] = [investigation_id]
        if modality:
            q += " AND modality = ?"
            params.append(modality)
        if exclude_test:
            q += " AND source_id NOT LIKE 'src_prot_%' AND UPPER(source_id) NOT LIKE '%TEST%' AND UPPER(source_name) NOT LIKE '%UNITTEST%'"
        q += " ORDER BY upload_time DESC, rowid ASC"
        rows = conn.execute(q, tuple(params)).fetchall()
        return [dict(r) for r in rows]


def get_source_by_id(source_id: str) -> Optional[Dict[str, Any]]:
    with get_db_connection() as conn:
        row = conn.execute(
            "SELECT * FROM evidence_sources WHERE source_id = ?",
            (source_id,)
        ).fetchone()
        return dict(row) if row else None


def next_camera_id(prefix: str = "CAM") -> str:
    """Return the next free camera ID (e.g. CAM-03), based on IDs already in the database.

    Counting session records was unreliable: several files uploaded together all got
    the same ID, and IDs were reused after a deletion.
    """
    with get_db_connection() as conn:
        rows = conn.execute("SELECT camera_id FROM evidence_sources").fetchall()
    used = set()
    pattern = re.compile(rf"^{re.escape(prefix)}-(\d+)$")
    for r in rows:
        m = pattern.match(str(r["camera_id"] or ""))
        if m:
            used.add(int(m.group(1)))
    n = 1
    while n in used:
        n += 1
    return f"{prefix}-{n:02d}"


def update_source_camera_id(source_id: str, camera_id: str) -> None:
    camera_id = camera_id.strip()
    if not camera_id:
        raise ValueError("Camera ID cannot be empty.")
    with get_db_connection() as conn:
        old = conn.execute(
            "SELECT camera_id FROM evidence_sources WHERE source_id = ?", (source_id,)
        ).fetchone()
        conn.execute(
            "UPDATE evidence_sources SET camera_id = ? WHERE source_id = ?",
            (camera_id, source_id)
        )
        conn.execute(
            "UPDATE observations SET camera_id = ? WHERE source_id = ?",
            (camera_id, source_id)
        )
        conn.execute("""
            INSERT INTO audit_logs (action, entity_type, entity_id, details, timestamp)
            VALUES ('Camera ID changed', 'EvidenceSource', ?, ?, ?)
        """, (source_id, f"{old['camera_id'] if old else '?'} -> {camera_id}", _now()))


def _snapshot_reviews_before_delete(
    conn: sqlite3.Connection,
    obs_ids: Optional[List[str]],
    reason: str,
) -> None:
    """Copy observation_reviews and reviewed observation states into preserved_review_history."""
    now = _now()
    if obs_ids is None:
        rev_rows = conn.execute("""
            SELECT r.*, o.source_id, o.object_class, o.camera_id, o.timestamp_seconds
            FROM observation_reviews r
            LEFT JOIN observations o ON r.observation_id = o.observation_id
        """).fetchall()
    elif obs_ids:
        marks = ",".join("?" * len(obs_ids))
        rev_rows = conn.execute(
            f"""
            SELECT r.*, o.source_id, o.object_class, o.camera_id, o.timestamp_seconds
            FROM observation_reviews r
            LEFT JOIN observations o ON r.observation_id = o.observation_id
            WHERE r.observation_id IN ({marks})
            """,
            obs_ids,
        ).fetchall()
    else:
        rev_rows = []

    for r in rev_rows:
        hid = f"PRH-{uuid.uuid4().hex[:12].upper()}"
        conn.execute(
            """
            INSERT INTO preserved_review_history (
                history_id, source_id, observation_id, object_class, camera_id, timestamp_seconds,
                previous_status, new_status, reviewer_name, reviewer_identity_mode, reviewer_notes,
                reviewed_at, preservation_reason, preserved_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, 'Self-declared Investigator', 'SELF_DECLARED_UNAUTHENTICATED', ?, ?, ?, ?)
            """,
            (
                hid, r["source_id"] or "", r["observation_id"], r["object_class"] or "",
                r["camera_id"] or "", r["timestamp_seconds"], r["previous_status"] or "",
                r["new_status"], r["reviewer_notes"] or "", r["reviewed_at"] or now, reason, now,
            ),
        )


def get_preserved_review_history(
    source_id: Optional[str] = None,
    observation_id: Optional[str] = None,
) -> List[Dict[str, Any]]:
    with get_db_connection() as conn:
        q = "SELECT * FROM preserved_review_history WHERE 1=1"
        params: List[Any] = []
        if source_id:
            q += " AND source_id = ?"
            params.append(source_id)
        if observation_id:
            q += " AND observation_id = ?"
            params.append(observation_id)
        q += " ORDER BY preserved_at DESC, reviewed_at DESC"
        return [dict(r) for r in conn.execute(q, tuple(params)).fetchall()]


def delete_source_record(source_id: str, investigation_id: Optional[str] = None) -> None:
    """Remove a source and its observations from the case while preserving review history."""
    if investigation_id is not None:
        assert_source_in_case(source_id, investigation_id)
    with get_db_connection() as conn:
        src = conn.execute(
            "SELECT source_name, sha256_hash FROM evidence_sources WHERE source_id = ?", (source_id,)
        ).fetchone()
        obs_ids = [r["observation_id"] for r in conn.execute(
            "SELECT observation_id FROM observations WHERE source_id = ?", (source_id,)
        ).fetchall()]
        if obs_ids:
            _snapshot_reviews_before_delete(conn, obs_ids, f"BEFORE_SOURCE_DELETE:{source_id}")
            marks = ",".join("?" * len(obs_ids))
            conn.execute(
                f"DELETE FROM graph_relationships WHERE source_observation IN ({marks}) OR target_observation IN ({marks})",
                obs_ids + obs_ids,
            )
            conn.execute(f"DELETE FROM observation_reviews WHERE observation_id IN ({marks})", obs_ids)
        conn.execute("DELETE FROM observations WHERE source_id = ?", (source_id,))
        conn.execute("DELETE FROM evidence_sources WHERE source_id = ?", (source_id,))
        details = (
            f"{src['source_name']} (SHA-256 {src['sha256_hash'][:16]}...), "
            f"{len(obs_ids)} observation(s) removed; file retained on disk"
            if src else "Source not found"
        )
        conn.execute("""
            INSERT INTO audit_logs (action, entity_type, entity_id, details, timestamp)
            VALUES ('Evidence source removed', 'EvidenceSource', ?, ?, ?)
        """, (source_id, details, _now()))


# -------------------------------------------------------------
# OBSERVATION MANAGEMENT
# -------------------------------------------------------------

_INSERT_OBSERVATION = """
    INSERT INTO observations (
        observation_id, modality, source_id, source_name, camera_id,
        timestamp_str, timestamp_seconds, segment_end_seconds, object_class,
        raw_track_id, track_id, confidence, bounding_box, observation_text,
        original_transcript, english_translation, detected_language,
        language_probability, evidence_path, review_status, review_notes,
        reviewed_at, created_at, investigation_id
    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
    ON CONFLICT(observation_id) DO UPDATE SET
        raw_track_id = excluded.raw_track_id,
        track_id = excluded.track_id,
        confidence = excluded.confidence,
        bounding_box = excluded.bounding_box,
        evidence_path = excluded.evidence_path,
        camera_id = excluded.camera_id,
        investigation_id = excluded.investigation_id
"""


def _observation_params(obs: Dict[str, Any], now_str: str, investigation_id: str) -> tuple:
    return (
        obs.get("Observation ID"), obs.get("Modality", "CCTV"), obs.get("Source ID"), obs.get("Source", "Unknown"),
        obs.get("Camera ID", "CAM-01"), obs.get("Timestamp", "00:00.00"), obs.get("Timestamp (seconds)", 0.0),
        obs.get("Segment End (seconds)"), obs.get("Object", "Unknown"), obs.get("Raw Track ID", "Untracked"),
        obs.get("Track ID", "Untracked"), obs.get("Confidence"), obs.get("Bounding Box", ""),
        obs.get("Observation", ""), obs.get("Original Transcript", ""), obs.get("English Translation", ""),
        obs.get("Detected Language", ""), obs.get("Language Probability"), obs.get("Evidence Path", ""),
        obs.get("Review Status", "Pending"), obs.get("Review Notes", ""), obs.get("Reviewed At", ""), now_str,
        investigation_id,
    )


def save_observation(obs_dict: Dict[str, Any], investigation_id: Optional[str] = None) -> None:
    save_observations_batch([obs_dict], investigation_id=investigation_id)


def save_observations_batch(
    observations: List[Dict[str, Any]],
    investigation_id: Optional[str] = None,
) -> Dict[str, int]:
    """Insert AI observations, or refresh the existing row for the same detection.

    Derives ``investigation_id`` from the owning registered source and rejects
    contradictory or unverifiable ownership.
    """
    if not observations:
        return {"inserted": 0, "refreshed": 0}
    now_str = _now()
    inserted = refreshed = 0
    explicit_case = str(investigation_id).strip() if investigation_id is not None else None
    if explicit_case == "":
        raise ValueError("Investigation ID cannot be empty when saving observations.")
    with get_db_connection() as conn:
        for obs in observations:
            sid = str(obs.get("Source ID") or "").strip()
            if not sid:
                raise ValueError("Observation missing Source ID.")
            src_row = conn.execute(
                "SELECT investigation_id FROM evidence_sources WHERE source_id = ?", (sid,)
            ).fetchone()
            if src_row is None:
                raise ValueError(f"Cannot save observation for unregistered source '{sid}'.")
            src_case = str(src_row["investigation_id"] or "").strip()
            if not src_case:
                raise ValueError(f"Source '{sid}' has no investigation ownership.")
            obs_case = str(obs.get("Investigation ID") or "").strip() or None
            for supplied in (explicit_case, obs_case):
                if supplied is not None and supplied != src_case:
                    raise ValueError(
                        f"Ownership conflict for source '{sid}': belongs to '{src_case}', not '{supplied}'."
                    )

            bbox = obs.get("Bounding Box") or ""
            if obs.get("Modality", "CCTV") in ("CCTV", "Photo") and bbox:
                existing = conn.execute(
                    "SELECT observation_id FROM observations WHERE source_id = ? AND timestamp_seconds IS ? "
                    "AND object_class = ? AND bounding_box = ?",
                    (sid, obs.get("Timestamp (seconds)"), obs.get("Object"), bbox),
                ).fetchone()
                if existing and existing["observation_id"] != obs.get("Observation ID"):
                    conn.execute(
                        "UPDATE observations SET raw_track_id = ?, track_id = ?, confidence = ?, evidence_path = ?, "
                        "camera_id = ?, observation_text = ?, investigation_id = ? WHERE observation_id = ?",
                        (obs.get("Raw Track ID", "Untracked"), obs.get("Track ID", "Untracked"), obs.get("Confidence"),
                         obs.get("Evidence Path", ""), obs.get("Camera ID", "CAM-01"), obs.get("Observation", ""),
                         src_case, existing["observation_id"]),
                    )
                    refreshed += 1
                    continue
            conn.execute(_INSERT_OBSERVATION, _observation_params(obs, now_str, src_case))
            inserted += 1
    return {"inserted": inserted, "refreshed": refreshed}


def get_all_observations_df(
    modality: Optional[str] = None,
    investigation_id: Optional[str] = None,
) -> pd.DataFrame:
    with get_db_connection() as conn:
        query = "SELECT o.* FROM observations o"
        clauses = []
        params: list[Any] = []
        if investigation_id:
            query += " INNER JOIN evidence_sources s ON o.source_id = s.source_id"
            clauses.append("s.investigation_id = ?")
            params.append(investigation_id)
        if modality:
            clauses.append("o.modality = ?")
            params.append(modality)
        if clauses:
            query += " WHERE " + " AND ".join(clauses)
        query += " ORDER BY o.timestamp_seconds ASC, o.observation_id ASC"
        df = pd.read_sql_query(query, conn, params=tuple(params))

    if df.empty:
        return pd.DataFrame()

    # Map column names to UI standard
    rename_map = {
        "observation_id": "Observation ID",
        "modality": "Modality",
        "source_name": "Source",
        "source_id": "Source ID",
        "camera_id": "Camera ID",
        "timestamp_str": "Timestamp",
        "timestamp_seconds": "Timestamp (seconds)",
        "segment_end_seconds": "Segment End (seconds)",
        "object_class": "Object",
        "raw_track_id": "Raw Track ID",
        "track_id": "Track ID",
        "confidence": "Confidence",
        "bounding_box": "Bounding Box",
        "observation_text": "Observation",
        "original_transcript": "Original Transcript",
        "english_translation": "English Translation",
        "detected_language": "Detected Language",
        "language_probability": "Language Probability",
        "evidence_path": "Evidence Path",
        "review_status": "Review Status",
        "review_notes": "Review Notes",
        "reviewed_at": "Reviewed At",
        "created_at": "Created At"
    }
    return df.rename(columns=rename_map)


def update_observation_review(
    observation_id: str,
    new_status: str,
    reviewer_notes: str,
    reviewer_name: str = "Self-declared Investigator",
) -> None:
    if new_status not in REVIEW_STATUSES:
        raise ValueError(f"Invalid review status: {new_status}")
    reviewer_notes = reviewer_notes or ""
    clean_reviewer = (reviewer_name or "").strip() or "Self-declared Investigator"
    now_str = datetime.now().astimezone().strftime("%Y-%m-%d %H:%M:%S %Z")
    with get_db_connection() as conn:
        cur = conn.execute(
            "SELECT source_id, object_class, camera_id, timestamp_seconds, review_status FROM observations WHERE observation_id = ?",
            (observation_id,)
        )
        row = cur.fetchone()
        previous_status = row["review_status"] if row else "Pending"

        conn.execute("""
            UPDATE observations
            SET review_status = ?,
                review_notes = ?,
                reviewed_at = ?
            WHERE observation_id = ?
        """, (new_status, reviewer_notes, now_str if new_status != "Pending" else "", observation_id))

        conn.execute("""
            INSERT INTO observation_reviews (
                observation_id, previous_status, new_status, reviewer_notes, reviewed_at
            ) VALUES (?, ?, ?, ?, ?)
        """, (observation_id, previous_status, new_status, reviewer_notes, now_str))

        conn.execute("""
            INSERT INTO preserved_review_history (
                history_id, source_id, observation_id, object_class, camera_id, timestamp_seconds,
                previous_status, new_status, reviewer_name, reviewer_identity_mode, reviewer_notes,
                reviewed_at, preservation_reason, preserved_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, 'SELF_DECLARED_UNAUTHENTICATED', ?, ?, 'REVIEW_RECORDED', ?)
        """, (
            f"PRH-{uuid.uuid4().hex[:12].upper()}",
            row["source_id"] if row else "",
            observation_id,
            row["object_class"] if row else "",
            row["camera_id"] if row else "",
            row["timestamp_seconds"] if row else None,
            previous_status,
            new_status,
            clean_reviewer,
            reviewer_notes,
            now_str,
            now_str,
        ))

        # Log action
        conn.execute("""
            INSERT INTO audit_logs (action, entity_type, entity_id, details, timestamp)
            VALUES (?, 'Observation', ?, ?, ?)
        """, (f"Review changed: {previous_status} -> {new_status}", observation_id, reviewer_notes, now_str))



def clear_case_observations(investigation_id: str) -> int:
    """Delete derived observations and graph links for one investigation only.

    Preserves original sources, hashes, preserved_review_history, and audit_logs.
    """
    cid = str(investigation_id or "").strip()
    assert_investigation_exists(cid)
    with get_db_connection() as conn:
        obs_ids = [
            r["observation_id"]
            for r in conn.execute(
                "SELECT o.observation_id FROM observations o "
                "INNER JOIN evidence_sources s ON o.source_id = s.source_id "
                "WHERE s.investigation_id = ?",
                (cid,),
            ).fetchall()
        ]
        if obs_ids:
            _snapshot_reviews_before_delete(conn, obs_ids, f"BEFORE_CASE_RESET:{cid}")
            marks = ",".join("?" * len(obs_ids))
            conn.execute(
                f"DELETE FROM graph_relationships WHERE source_observation IN ({marks}) OR target_observation IN ({marks})",
                obs_ids + obs_ids,
            )
            conn.execute(f"DELETE FROM observation_reviews WHERE observation_id IN ({marks})", obs_ids)
            conn.execute(f"DELETE FROM observations WHERE observation_id IN ({marks})", obs_ids)
        conn.execute("""
            INSERT INTO audit_logs (action, entity_type, entity_id, details, timestamp)
            VALUES ('Case observations cleared', 'Investigation', ?, ?, ?)
        """, (cid, f"{len(obs_ids)} observation(s) cleared for case {cid}; review history & originals preserved", _now()))
    return len(obs_ids)


def clear_all_observations(allow_global: bool = False) -> int:
    """Delete every observation (and links between them) while preserving review history."""
    if not allow_global:
        raise ValueError("Global observation wipe requires allow_global=True; use clear_case_observations(investigation_id).")
    with get_db_connection() as conn:
        count = conn.execute("SELECT COUNT(*) FROM observations").fetchone()[0]
        _snapshot_reviews_before_delete(conn, None, "BEFORE_CLEAR_ALL_OBSERVATIONS")
        conn.execute("DELETE FROM observations")
        conn.execute("DELETE FROM observation_reviews")
        conn.execute("DELETE FROM graph_relationships")
        conn.execute("""
            INSERT INTO audit_logs (action, entity_type, entity_id, details, timestamp)
            VALUES ('All observations cleared', 'Observation', 'ALL', ?, ?)
        """, (f"{count} observation(s) deleted by investigator", _now()))
    return count


def log_investigator_action(action: str, entity_type: str, entity_id: str, details: str = "", conn: Optional[sqlite3.Connection] = None) -> None:
    now_str = datetime.now().astimezone().strftime("%Y-%m-%d %H:%M:%S %Z")
    if conn is not None:
        conn.execute("""
            INSERT INTO audit_logs (action, entity_type, entity_id, details, timestamp)
            VALUES (?, ?, ?, ?, ?)
        """, (action, entity_type, entity_id, details, now_str))
        return
    with get_db_connection() as c:
        c.execute("""
            INSERT INTO audit_logs (action, entity_type, entity_id, details, timestamp)
            VALUES (?, ?, ?, ?, ?)
        """, (action, entity_type, entity_id, details, now_str))


def get_audit_logs(limit: Optional[int] = 500) -> pd.DataFrame:
    """Most recent audit entries first. Pass limit=None for the complete trail."""
    query = "SELECT * FROM audit_logs ORDER BY log_id DESC"
    params: tuple = ()
    if limit is not None:
        query += " LIMIT ?"
        params = (int(limit),)
    with get_db_connection() as conn:
        return pd.read_sql_query(query, conn, params=params)


def get_record_cases(record_ids) -> Dict[str, set]:
    """Investigations that own each observation, source or track-association ID.

    IDs that match no stored record are left out of the result.
    """
    ids = sorted({str(i) for i in record_ids if i})
    owners: Dict[str, set] = {}
    with get_db_connection() as conn:
        for start in range(0, len(ids), 300):
            chunk = ids[start:start + 300]
            marks = ",".join("?" * len(chunk))
            rows = conn.execute(f"""
                SELECT source_id AS record_id, investigation_id FROM evidence_sources WHERE source_id IN ({marks})
                UNION ALL
                SELECT o.observation_id, s.investigation_id FROM observations o
                    JOIN evidence_sources s ON s.source_id = o.source_id WHERE o.observation_id IN ({marks})
                UNION ALL
                SELECT a.association_id, s.investigation_id FROM track_associations a
                    JOIN evidence_sources s ON s.source_id IN (a.source_a, a.source_b)
                    WHERE a.association_id IN ({marks})
            """, chunk * 3).fetchall()
            for row in rows:
                owners.setdefault(str(row["record_id"]), set()).add(str(row["investigation_id"] or ""))
    return owners


def records_span_cases(*record_ids) -> bool:
    """True if the records, taken together, belong to more than one investigation."""
    return len(set().union(*get_record_cases(record_ids).values())) > 1


def records_outside_case(record_ids, investigation_id: str) -> set:
    """The IDs that are stored under an investigation other than ``investigation_id``."""
    return {rid for rid, owners in get_record_cases(record_ids).items() if owners - {investigation_id}}


def record_graph_relationship(
    source_observation: str,
    target_observation: str,
    relationship_type: str,
    explanation: str = "",
    confidence: float = 1.0,
    status: str = "Pending",
    origin: str = "Investigator Linked",
    reviewer_notes: str = ""
) -> str:
    """Record an investigator or AI-proposed relationship between two evidence observations."""
    if records_span_cases(source_observation, target_observation):
        raise ValueError("These two records belong to different investigations; no link was recorded.")
    rel_id = hashlib.sha256(f"{source_observation}_{target_observation}_{relationship_type}_{datetime.now().isoformat()}".encode()).hexdigest()[:12]
    now_str = datetime.now().astimezone().strftime("%Y-%m-%d %H:%M:%S %Z")
    with get_db_connection() as conn:
        conn.execute("""
            INSERT OR REPLACE INTO graph_relationships (
                relationship_id, source_observation, target_observation, relationship_type,
                explanation, confidence, status, origin, reviewer_notes, reviewed_at, created_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """, (
            rel_id, source_observation, target_observation, relationship_type,
            explanation, confidence, status, origin, reviewer_notes,
            now_str if status != "Pending" else "", now_str
        ))
        conn.execute("""
            INSERT INTO audit_logs (action, entity_type, entity_id, details, timestamp)
            VALUES (?, 'GraphRelationship', ?, ?, ?)
        """, (f"Relationship recorded: {relationship_type}", rel_id, f"{source_observation} -> {target_observation} ({status})", now_str))
    return rel_id


def get_graph_relationships() -> pd.DataFrame:
    """Retrieve all recorded evidence graph relationships."""
    with get_db_connection() as conn:
        df = pd.read_sql_query(
            "SELECT * FROM graph_relationships ORDER BY created_at DESC",
            conn
        )
        return df



# -------------------------------------------------------------
# INVESTIGATION MANAGEMENT & CASE ISOLATION
# (create_investigation defined above with full upsert support)
# -------------------------------------------------------------


def get_all_investigations() -> List[Dict[str, Any]]:
    with get_db_connection() as conn:
        rows = conn.execute("SELECT * FROM investigations ORDER BY updated_at DESC").fetchall()
        return [dict(r) for r in rows]


def get_investigation(investigation_id: str) -> Optional[Dict[str, Any]]:
    with get_db_connection() as conn:
        row = conn.execute("SELECT * FROM investigations WHERE investigation_id = ?", (investigation_id,)).fetchone()
        return dict(row) if row else None


# -------------------------------------------------------------
# MEDIA AUTHENTICITY & TAMPERING FORENSICS
# -------------------------------------------------------------

def save_authenticity_report(
    report_id: str,
    source_id: str,
    anomaly_score: float,
    duplicate_frames: int,
    pts_discontinuities: int,
    compression_shifts: int,
    motion_anomalies: int,
    total_frames: int,
    summary: str,
    investigation_id: Optional[str] = None,
) -> None:
    src = get_source_by_id(source_id)
    if src is None:
        raise ValueError(f"Unknown evidence source '{source_id}'.")
    src_case = str(src.get("investigation_id") or "").strip()
    if not src_case:
        raise ValueError(f"Source '{source_id}' has no investigation ownership.")
    if investigation_id is not None:
        cid = str(investigation_id).strip()
        if not cid or cid != src_case:
            raise ValueError(f"Source '{source_id}' belongs to '{src_case}', not '{cid}'.")
    inv_id = src_case
    now = _now()
    with get_db_connection() as conn:
        conn.execute("""
            INSERT INTO media_authenticity_reports (
                report_id, investigation_id, source_id, anomaly_score, duplicate_frames,
                pts_discontinuities, compression_shifts, motion_anomalies, total_frames, summary, created_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT(report_id) DO UPDATE SET
                anomaly_score = excluded.anomaly_score, duplicate_frames = excluded.duplicate_frames,
                pts_discontinuities = excluded.pts_discontinuities, compression_shifts = excluded.compression_shifts,
                motion_anomalies = excluded.motion_anomalies, total_frames = excluded.total_frames,
                summary = excluded.summary, created_at = excluded.created_at
        """, (report_id, inv_id, source_id, float(anomaly_score), int(duplicate_frames),
              int(pts_discontinuities), int(compression_shifts), int(motion_anomalies), int(total_frames), summary, now))
        log_investigator_action("Media authenticity analysis completed", "MediaAuthenticity", report_id,
                               f"Source: {source_id}, Anomaly Score: {anomaly_score:.2f}", conn=conn)


def save_authenticity_anomalies(anomalies: List[Dict[str, Any]]) -> int:
    if not anomalies:
        return 0
    with get_db_connection() as conn:
        for a in anomalies:
            conn.execute("""
                INSERT OR REPLACE INTO media_authenticity_anomalies (
                    anomaly_id, report_id, source_id, frame_idx, timestamp_sec,
                    anomaly_type, confidence, metric_value, explanation, preview_path
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """, (
                a["anomaly_id"], a["report_id"], a["source_id"], int(a["frame_idx"]),
                float(a["timestamp_sec"]), a["anomaly_type"], float(a["confidence"]),
                float(a.get("metric_value", 0.0)), a.get("explanation", ""), a.get("preview_path", "")
            ))
    return len(anomalies)


def get_authenticity_reports(source_id: Optional[str] = None, investigation_id: Optional[str] = None) -> List[Dict[str, Any]]:
    with get_db_connection() as conn:
        q = "SELECT * FROM media_authenticity_reports WHERE 1=1"
        params = []
        if source_id:
            q += " AND source_id = ?"
            params.append(source_id)
        if investigation_id:
            q += " AND investigation_id = ?"
            params.append(investigation_id)
        q += " ORDER BY created_at DESC"
        return [dict(r) for r in conn.execute(q, tuple(params)).fetchall()]


def get_authenticity_anomalies(report_id: str) -> List[Dict[str, Any]]:
    with get_db_connection() as conn:
        rows = conn.execute("""
            SELECT * FROM media_authenticity_anomalies WHERE report_id = ? ORDER BY timestamp_sec ASC
        """, (report_id,)).fetchall()
        return [dict(r) for r in rows]


# -------------------------------------------------------------
# ADVANCED ACOUSTIC FORENSICS
# -------------------------------------------------------------

_ACOUSTIC_CONFIDENCE_SENTINELS = {
    "UNAVAILABLE": -1.0,
    "NOT_CALCULATED": -2.0,
    "NOT_APPLICABLE": -3.0,
}
_ACOUSTIC_SENTINEL_TO_STATUS = {v: k for k, v in _ACOUSTIC_CONFIDENCE_SENTINELS.items()}


def save_acoustic_events(events: List[Dict[str, Any]]) -> int:
    if not events:
        return 0
    now = _now()
    with get_db_connection() as conn:
        for ev in events:
            raw_conf = ev.get("confidence")
            if raw_conf is not None:
                stored_conf = float(raw_conf)
            else:
                c_status = str(ev.get("confidence_status") or "NOT_APPLICABLE").strip().upper()
                stored_conf = _ACOUSTIC_CONFIDENCE_SENTINELS.get(c_status, -1.0)
            # Upsert (was INSERT OR REPLACE, which reset reviewer verdicts on every re-analysis). An investigator's
            # review is kept when the re-detected event is the same (same window and label); if the detection under
            # this id changed, the old verdict does not transfer and the event returns to Pending.
            conn.execute("""
                INSERT INTO acoustic_events (
                    event_id, investigation_id, source_id, start_sec, end_sec,
                    event_label, confidence, is_impulse, spectral_summary,
                    review_status, reviewer_notes, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(event_id) DO UPDATE SET
                    review_status = CASE WHEN acoustic_events.start_sec = excluded.start_sec
                        AND acoustic_events.end_sec = excluded.end_sec
                        AND acoustic_events.event_label = excluded.event_label
                        AND acoustic_events.source_id = excluded.source_id
                        AND acoustic_events.investigation_id = excluded.investigation_id
                        THEN acoustic_events.review_status ELSE excluded.review_status END,
                    reviewer_notes = CASE WHEN acoustic_events.start_sec = excluded.start_sec
                        AND acoustic_events.end_sec = excluded.end_sec
                        AND acoustic_events.event_label = excluded.event_label
                        AND acoustic_events.source_id = excluded.source_id
                        AND acoustic_events.investigation_id = excluded.investigation_id
                        THEN acoustic_events.reviewer_notes ELSE excluded.reviewer_notes END,
                    investigation_id = excluded.investigation_id, source_id = excluded.source_id,
                    start_sec = excluded.start_sec, end_sec = excluded.end_sec, event_label = excluded.event_label,
                    confidence = excluded.confidence, is_impulse = excluded.is_impulse,
                    spectral_summary = excluded.spectral_summary, created_at = excluded.created_at
            """, (
                ev["event_id"], ev.get("investigation_id", "INV-2026-HQ-0941"),
                ev["source_id"], float(ev["start_sec"]), float(ev["end_sec"]),
                ev["event_label"], stored_conf,
                int(ev.get("is_impulse", 0)),
                ev.get("spectral_summary", ""), ev.get("review_status", "Pending"),
                ev.get("reviewer_notes", ""), now
            ))
    return len(events)


def get_acoustic_events(source_id: Optional[str] = None, investigation_id: Optional[str] = None) -> List[Dict[str, Any]]:
    with get_db_connection() as conn:
        q = "SELECT * FROM acoustic_events WHERE 1=1"
        params = []
        if source_id:
            q += " AND source_id = ?"
            params.append(source_id)
        if investigation_id:
            q += " AND investigation_id = ?"
            params.append(investigation_id)
        q += " ORDER BY start_sec ASC"
        out: List[Dict[str, Any]] = []
        for r in conn.execute(q, tuple(params)).fetchall():
            d = dict(r)
            raw_conf = d.get("confidence")
            if raw_conf in _ACOUSTIC_SENTINEL_TO_STATUS:
                d["confidence"] = None
                d["confidence_status"] = _ACOUSTIC_SENTINEL_TO_STATUS[raw_conf]
            else:
                d["confidence_status"] = "AVAILABLE" if raw_conf is not None else "UNAVAILABLE"
            out.append(d)
        return out


def update_acoustic_event_review(
    event_id: str,
    status: str,
    notes: str = "",
    investigation_id: Optional[str] = None,
) -> None:
    if investigation_id is not None:
        assert_acoustic_event_in_case(event_id, investigation_id)
    now = _now()
    with get_db_connection() as conn:
        conn.execute("UPDATE acoustic_events SET review_status = ?, reviewer_notes = ? WHERE event_id = ?",
                     (status, notes, event_id))
        log_investigator_action("Acoustic event review updated", "AcousticEvent", event_id, f"Status: {status}", conn=conn)


# -------------------------------------------------------------
# CAMERA BLIND-SPOT & COVERAGE GAPS
# -------------------------------------------------------------

def save_coverage_gaps(gaps: List[Dict[str, Any]], replace_investigation: Optional[str] = None) -> int:
    """Store coverage gaps. Requires a valid investigation_id and never defaults to HQ."""
    cid = str(replace_investigation or "").strip()
    if cid:
        assert_investigation_exists(cid)
    else:
        raise ValueError("replace_investigation (valid investigation_id) is required when saving coverage gaps.")
    for g in gaps:
        g_inv = str(g.get("investigation_id") or cid).strip()
        if g_inv != cid:
            raise ValueError(f"Coverage gap '{g.get('gap_id')}' belongs to '{g_inv}', not '{cid}'.")
        sid = str(g.get("source_id") or "").strip()
        if sid:
            assert_source_in_case(sid, cid)
    now = _now()
    with get_db_connection() as conn:
        conn.execute("DELETE FROM camera_coverage_gaps WHERE investigation_id = ?", (cid,))
        for g in gaps:
            conn.execute("""
                INSERT OR REPLACE INTO camera_coverage_gaps (
                    gap_id, investigation_id, camera_id, source_id, start_sec, end_sec,
                    gap_type, explanation, severity, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """, (
                g["gap_id"], cid,
                g["camera_id"], g.get("source_id", ""), float(g["start_sec"]),
                float(g["end_sec"]), g["gap_type"], g["explanation"],
                g["severity"], now
            ))
    return len(gaps)


def get_coverage_gaps(camera_id: Optional[str] = None, investigation_id: Optional[str] = None) -> List[Dict[str, Any]]:
    with get_db_connection() as conn:
        q = "SELECT * FROM camera_coverage_gaps WHERE 1=1"
        params = []
        if camera_id:
            q += " AND camera_id = ?"
            params.append(camera_id)
        if investigation_id:
            q += " AND investigation_id = ?"
            params.append(investigation_id)
        q += " ORDER BY start_sec ASC"
        return [dict(r) for r in conn.execute(q, tuple(params)).fetchall()]


# -------------------------------------------------------------
# INVESTIGATIVE HYPOTHESIS LAB
# -------------------------------------------------------------

def create_hypothesis(
    hypothesis_id: str,
    title: str,
    description: str,
    author: str = "Lead Investigator",
    investigation_id: str = "INV-2026-HQ-0941"
) -> Dict[str, Any]:
    now = _now()
    with get_db_connection() as conn:
        conn.execute("""
            INSERT OR REPLACE INTO hypotheses (hypothesis_id, investigation_id, title, description, author, status, created_at)
            VALUES (?, ?, ?, ?, ?, 'Active', ?)
        """, (hypothesis_id, investigation_id, title, description, author, now))
        log_investigator_action("Hypothesis formulated", "Hypothesis", hypothesis_id, title, conn=conn)
        row = conn.execute("SELECT * FROM hypotheses WHERE hypothesis_id = ?", (hypothesis_id,)).fetchone()
        return dict(row) if row else {}


def get_hypotheses(investigation_id: Optional[str] = None) -> List[Dict[str, Any]]:
    with get_db_connection() as conn:
        q = "SELECT * FROM hypotheses WHERE 1=1"
        params = []
        if investigation_id:
            q += " AND investigation_id = ?"
            params.append(investigation_id)
        q += " ORDER BY created_at DESC"
        return [dict(r) for r in conn.execute(q, tuple(params)).fetchall()]


def link_hypothesis_evidence(
    link_id: str,
    hypothesis_id: str,
    evidence_id: str,
    evidence_type: str,
    stance: str,
    relevance_score: float,
    explanation: str,
    verified: bool = False
) -> None:
    now = _now()
    with get_db_connection() as conn:
        conn.execute("""
            INSERT OR REPLACE INTO hypothesis_evidence (
                link_id, hypothesis_id, evidence_id, evidence_type, stance,
                relevance_score, explanation, verified, created_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
        """, (link_id, hypothesis_id, evidence_id, evidence_type, stance,
              float(relevance_score), explanation, int(verified), now))


def get_hypothesis_evidence(hypothesis_id: str) -> List[Dict[str, Any]]:
    with get_db_connection() as conn:
        rows = conn.execute("""
            SELECT * FROM hypothesis_evidence WHERE hypothesis_id = ? ORDER BY relevance_score DESC
        """, (hypothesis_id,)).fetchall()
        return [dict(r) for r in rows]


def delete_hypothesis(hypothesis_id: str) -> None:
    with get_db_connection() as conn:
        conn.execute("DELETE FROM hypothesis_evidence WHERE hypothesis_id = ?", (hypothesis_id,))
        conn.execute("DELETE FROM hypotheses WHERE hypothesis_id = ?", (hypothesis_id,))
        log_investigator_action("Hypothesis removed", "Hypothesis", hypothesis_id, "Deleted by investigator", conn=conn)


# -------------------------------------------------------------
# FORENSIC MEDIA ENHANCEMENT STUDIO
# -------------------------------------------------------------

def save_enhanced_media(
    enhancement_id: str,
    source_id: str,
    original_path: str,
    enhanced_path: str,
    media_type: str,
    method_name: str,
    parameters_json: str,
    original_sha256: str,
    enhanced_sha256: str,
    notes: str = "",
    investigation_id: Optional[str] = None,
) -> None:
    src = get_source_by_id(source_id)
    if src is None:
        raise ValueError(f"Cannot save enhanced media for unregistered source '{source_id}'.")
    src_case = str(src.get("investigation_id") or "").strip()
    if not src_case:
        raise ValueError(f"Source '{source_id}' has no investigation ownership.")
    if investigation_id is not None:
        cid = str(investigation_id).strip()
        if not cid or cid != src_case:
            raise ValueError(f"Source '{source_id}' belongs to '{src_case}', not '{cid}'.")
    inv_id = src_case
    now = _now()
    with get_db_connection() as conn:
        conn.execute("""
            INSERT OR REPLACE INTO enhanced_media (
                enhancement_id, investigation_id, source_id, original_path, enhanced_path,
                media_type, method_name, parameters_json, original_sha256, enhanced_sha256,
                created_at, notes
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """, (enhancement_id, inv_id, source_id, str(original_path), str(enhanced_path),
              media_type, method_name, parameters_json, original_sha256, enhanced_sha256, now, notes))
        log_investigator_action("Forensic media enhancement saved", "EnhancedMedia", enhancement_id,
                               f"Method: {method_name}, Output: {Path(enhanced_path).name}", conn=conn)


def get_enhanced_media(investigation_id: Optional[str] = None, source_id: Optional[str] = None) -> List[Dict[str, Any]]:
    with get_db_connection() as conn:
        q = "SELECT * FROM enhanced_media WHERE 1=1"
        params = []
        if investigation_id:
            q += " AND investigation_id = ?"
            params.append(investigation_id)
        if source_id:
            q += " AND source_id = ?"
            params.append(source_id)
        q += " ORDER BY created_at DESC"
        return [dict(r) for r in conn.execute(q, tuple(params)).fetchall()]


# -------------------------------------------------------------
# DOCUMENT & DIGITAL ARTIFACT FORENSICS
# -------------------------------------------------------------

def save_document_artifact(
    artifact_id: str,
    source_id: str,
    source_path: str,
    extracted_text: str,
    entity_type: str = "Document",
    entities_json: str = "{}",
    metadata_json: str = "{}",
    confidence: float = 0.9,
    investigation_id: str = "INV-2026-HQ-0941"
) -> None:
    now = _now()
    with get_db_connection() as conn:
        conn.execute("""
            INSERT OR REPLACE INTO document_artifacts (
                artifact_id, investigation_id, source_id, source_path, extracted_text,
                entity_type, entities_json, metadata_json, confidence, created_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """, (artifact_id, investigation_id, source_id, str(source_path), extracted_text,
              entity_type, entities_json, metadata_json, float(confidence), now))
        log_investigator_action("Document artifact extracted", "DocumentArtifact", artifact_id,
                               f"Source: {source_id}, Extracted length: {len(extracted_text)} chars", conn=conn)


def get_document_artifacts(investigation_id: Optional[str] = None, source_id: Optional[str] = None) -> List[Dict[str, Any]]:
    with get_db_connection() as conn:
        q = "SELECT * FROM document_artifacts WHERE 1=1"
        params = []
        if investigation_id:
            q += " AND investigation_id = ?"
            params.append(investigation_id)
        if source_id:
            q += " AND source_id = ?"
            params.append(source_id)
        q += " ORDER BY created_at DESC"
        return [dict(r) for r in conn.execute(q, tuple(params)).fetchall()]


def search_document_artifacts(query_term: str, investigation_id: Optional[str] = None) -> List[Dict[str, Any]]:
    with get_db_connection() as conn:
        q = "SELECT * FROM document_artifacts WHERE extracted_text LIKE ?"
        params = [f"%{query_term}%"]
        if investigation_id:
            q += " AND investigation_id = ?"
            params.append(investigation_id)
        q += " ORDER BY created_at DESC"
        return [dict(r) for r in conn.execute(q, tuple(params)).fetchall()]

# Explicit initialization only: callers (app.py / tests) invoke init_database() directly
# so importing storage.db_manager never mutates or migrates a database on import.




# -------------------------------------------------------------
# FIND WORKSPACE PERSISTENCE
# -------------------------------------------------------------

def create_find_session(environment: str, title: str) -> Dict[str, Any]:
    session_id = f"FIND-{environment[:4]}-{datetime.now().strftime('%Y%m%d%H%M%S%f')}"
    now = _now()
    with get_db_connection() as conn:
        conn.execute("""
            INSERT INTO find_sessions (session_id, environment, title, created_at, updated_at, status)
            VALUES (?, ?, ?, ?, ?, 'Active')
        """, (session_id, environment.upper(), title, now, now))
        log_investigator_action("FIND session created", "FindSession", session_id, f"Env: {environment}, Title: {title}", conn=conn)
        row = conn.execute("SELECT * FROM find_sessions WHERE session_id = ?", (session_id,)).fetchone()
        return dict(row) if row else {}


def get_find_sessions(environment: Optional[str] = None) -> List[Dict[str, Any]]:
    with get_db_connection() as conn:
        q = "SELECT * FROM find_sessions WHERE 1=1"
        params = []
        if environment:
            q += " AND environment = ?"
            params.append(environment.upper())
        q += " ORDER BY updated_at DESC"
        return [dict(r) for r in conn.execute(q, tuple(params)).fetchall()]


def record_find_search(
    search_id: str,
    session_id: str,
    environment: str,
    target_object_query: str,
    source_video_id: str,
    camera_id: str = "CAM-HOME-01",
    total_appearances: int = 0,
    first_seen_sec: Optional[float] = None,
    last_seen_sec: Optional[float] = None,
    reference_image_path: Optional[str] = None,
    recording_name: str = "",
    start_sec: float = 0.0,
    end_sec: float = 0.0,
    duration_sec: float = 0.0,
    analyzed_duration_sec: float = 0.0,
    frames_analyzed: int = 0,
    frames_total: int = 0,
    frames_skipped: int = 0,
    analysis_status: str = "COMPLETED",
    footage_id: Optional[str] = None,
    file_path: str = "",
) -> None:
    now = _now()
    fid = footage_id or source_video_id
    with get_db_connection() as conn:
        conn.execute("""
            INSERT OR REPLACE INTO find_searches (
                search_id, session_id, environment, target_object_query, source_video_id,
                camera_id, status, total_appearances, first_seen_sec, last_seen_sec, reference_image_path,
                recording_name, start_sec, end_sec, duration_sec, analyzed_duration_sec,
                frames_analyzed, frames_total, frames_skipped, analysis_status,
                footage_id, file_path, created_at
            ) VALUES (?, ?, ?, ?, ?, ?, 'Completed', ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """, (search_id, session_id, environment.upper(), target_object_query, source_video_id,
              camera_id, total_appearances, first_seen_sec, last_seen_sec, reference_image_path,
              recording_name, start_sec, end_sec, duration_sec, analyzed_duration_sec,
              frames_analyzed, frames_total, frames_skipped, analysis_status,
              fid, file_path, now))
        log_investigator_action("FIND search executed", "FindSearch", search_id,
                               f"Query: {target_object_query}, Appearances: {total_appearances}, Footage: {fid}", conn=conn)


def _find_meta_path(search_id: str, output_dir: Optional[Path | str] = None) -> Path:
    if output_dir is not None:
        base_out = Path(output_dir)
    else:
        from core import config as _cfg

        base_out = Path(_cfg.OUTPUT_DIR)
    out_dir = base_out / "find_crops"
    out_dir.mkdir(parents=True, exist_ok=True)
    return out_dir / f"{search_id}_metadata.json"


def record_find_appearances(appearances: List[Dict[str, Any]], output_dir: Optional[Path | str] = None) -> int:
    if not appearances:
        return 0
    import json

    now = _now()
    meta_by_search: Dict[str, Dict[str, Any]] = {}
    with get_db_connection() as conn:
        for a in appearances:
            det_conf = a.get("detector_confidence")
            if det_conf is None:
                det_conf = a["confidence"]
            conn.execute("""
                INSERT OR REPLACE INTO find_appearances (
                    appearance_id, search_id, source_video_id, camera_id, frame_idx,
                    timestamp_sec, object_class, confidence, bbox_json, tracking_id,
                    crop_path, is_last_appearance, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """, (
                a["appearance_id"], a["search_id"], a["source_video_id"], a["camera_id"],
                int(a["frame_idx"]), float(a["timestamp_sec"]), a["object_class"],
                float(det_conf), a.get("bbox_json", "[]"), a.get("tracking_id", "Untracked"),
                a.get("crop_path", ""), int(a.get("is_last_appearance", 0)), now
            ))
            meta_by_search.setdefault(a["search_id"], {})[a["appearance_id"]] = {
                "detector_confidence": float(det_conf),
                "similarity_score": a.get("similarity_score"),
                "similarity_method": a.get("similarity_method", ""),
                "candidate_type": a.get("candidate_type", "UNCERTAIN"),
                "match_limitations": a.get("match_limitations", []),
                "review_status": a.get("review_status", "Pending"),
                "track_segment_id": a.get("track_segment_id", a.get("tracking_id", "Untracked")),
                "match_reason": a.get("match_reason", ""),
                "is_keyframe": bool(a.get("is_keyframe", bool(a.get("crop_path")))),
                "keyframe_reason": a.get("keyframe_reason", ""),
            }
    for sid, m in meta_by_search.items():
        try:
            _find_meta_path(sid, output_dir=output_dir).write_text(json.dumps(m, indent=2), encoding="utf-8")
        except Exception:
            pass
    return len(appearances)


def get_find_searches(
    session_id: Optional[str] = None,
    environment: Optional[str] = None,
    exclude_test: bool = True,
) -> List[Dict[str, Any]]:
    with get_db_connection() as conn:
        q = "SELECT * FROM find_searches WHERE 1=1"
        params = []
        if session_id:
            q += " AND session_id = ?"
            params.append(session_id)
        if environment:
            q += " AND environment = ?"
            params.append(environment.upper())
        if exclude_test:
            q += " AND search_id NOT LIKE '%UNITTEST%' AND target_object_query NOT IN ('airplane', 'UNITTEST_OBJECT')"
        q += " ORDER BY created_at DESC"
        return [dict(r) for r in conn.execute(q, tuple(params)).fetchall()]


def get_find_appearances(search_id: str, output_dir: Optional[Path | str] = None) -> List[Dict[str, Any]]:
    import json

    meta: Dict[str, Any] = {}
    mp = _find_meta_path(search_id, output_dir=output_dir)
    if mp.is_file():
        try:
            meta = json.loads(mp.read_text(encoding="utf-8"))
        except Exception:
            meta = {}
    with get_db_connection() as conn:
        rows = conn.execute("""
            SELECT * FROM find_appearances WHERE search_id = ? ORDER BY timestamp_sec ASC
        """, (search_id,)).fetchall()
        out: List[Dict[str, Any]] = []
        for r in rows:
            d = dict(r)
            ext = meta.get(d["appearance_id"], {})
            d.setdefault("detector_confidence", ext.get("detector_confidence", d["confidence"]))
            d["similarity_score"] = ext.get("similarity_score")
            d["similarity_method"] = ext.get("similarity_method", "")
            d["candidate_type"] = ext.get("candidate_type", "UNCERTAIN")
            d["match_limitations"] = ext.get("match_limitations", [])
            d["review_status"] = ext.get("review_status", "Pending")
            d["track_segment_id"] = ext.get("track_segment_id", d.get("tracking_id", "Untracked"))
            d["match_reason"] = ext.get("match_reason", "")
            d["is_keyframe"] = bool(ext.get("is_keyframe", bool(d.get("crop_path"))))
            d["keyframe_reason"] = ext.get("keyframe_reason", "")
            out.append(d)
        return out


def save_find_footage(
    environment: str,
    filename: str,
    file_path: str,
    file_size_mb: float,
    duration_sec: float = 0.0,
    camera_id: str = "CAM-01",
) -> Dict[str, Any]:
    footage_id = f"FF-{environment.upper()[:4]}-{datetime.now().strftime('%Y%m%d%H%M%S%f')}"
    now = _now()
    with get_db_connection() as conn:
        conn.execute("""
            INSERT OR REPLACE INTO find_footage (
                footage_id, environment, filename, file_path, file_size_mb, duration_sec, camera_id, created_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
        """, (footage_id, environment.upper(), filename, file_path, file_size_mb, duration_sec, camera_id, now))
        log_investigator_action("FIND footage registered", "FindFootage", footage_id,
                               f"Env: {environment}, File: {filename}", conn=conn)
        row = conn.execute("SELECT * FROM find_footage WHERE footage_id = ?", (footage_id,)).fetchone()
        return dict(row) if row else {}


def get_find_footage(environment: str) -> List[Dict[str, Any]]:
    with get_db_connection() as conn:
        rows = conn.execute("""
            SELECT * FROM find_footage WHERE environment = ? ORDER BY created_at DESC
        """, (environment.upper(),)).fetchall()
        return [dict(r) for r in rows]


def get_find_footage_by_id(footage_id: str) -> Optional[Dict[str, Any]]:
    """Retrieve exact footage record by unique footage_id."""
    with get_db_connection() as conn:
        row = conn.execute("SELECT * FROM find_footage WHERE footage_id = ?", (footage_id,)).fetchone()
        return dict(row) if row else None


def delete_find_footage(footage_id: str) -> bool:
    with get_db_connection() as conn:
        row = conn.execute("SELECT file_path FROM find_footage WHERE footage_id = ?", (footage_id,)).fetchone()
        if row and row["file_path"]:
            p = Path(row["file_path"])
            if p.exists():
                try:
                    p.unlink()
                except Exception:
                    pass
        conn.execute("DELETE FROM find_footage WHERE footage_id = ?", (footage_id,))
        log_investigator_action("FIND footage removed", "FindFootage", footage_id, "Deleted footage file and entry", conn=conn)
        return True


def save_protect_sim_footage(
    filename: str,
    file_path: str,
    file_size_mb: float,
    duration_sec: float = 0.0,
    camera_id: str = "CAM-SIM-01",
) -> Dict[str, Any]:
    # Unique per upload: the old one-second ID with INSERT OR REPLACE let two uploads in the same second
    # overwrite each other's row. A plain INSERT now fails loudly instead of replacing anything.
    sim_footage_id = f"SIM-VID-{datetime.now().strftime('%Y%m%d%H%M%S')}-{uuid.uuid4().hex[:6].upper()}"
    now = _now()
    with get_db_connection() as conn:
        conn.execute("""
            INSERT INTO protect_sim_footage (
                sim_footage_id, filename, file_path, file_size_mb, duration_sec, camera_id, created_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?)
        """, (sim_footage_id, filename, file_path, file_size_mb, duration_sec, camera_id, now))
        log_investigator_action("PROTECT sim footage registered", "ProtectSimFootage", sim_footage_id,
                               f"File: {filename}", conn=conn)
        row = conn.execute("SELECT * FROM protect_sim_footage WHERE sim_footage_id = ?", (sim_footage_id,)).fetchone()
        return dict(row) if row else {}


def get_protect_sim_footage() -> List[Dict[str, Any]]:
    with get_db_connection() as conn:
        rows = conn.execute("""
            SELECT * FROM protect_sim_footage ORDER BY created_at DESC
        """).fetchall()
        return [dict(r) for r in rows]


def delete_protect_sim_footage(sim_footage_id: str) -> bool:
    with get_db_connection() as conn:
        row = conn.execute("SELECT file_path FROM protect_sim_footage WHERE sim_footage_id = ?", (sim_footage_id,)).fetchone()
        if row and row["file_path"]:
            p = Path(row["file_path"])
            if p.exists():
                try:
                    p.unlink()
                except Exception:
                    pass
        conn.execute("DELETE FROM protect_sim_footage WHERE sim_footage_id = ?", (sim_footage_id,))
        log_investigator_action("PROTECT sim footage removed", "ProtectSimFootage", sim_footage_id, "Deleted simulation footage", conn=conn)
        return True


# -------------------------------------------------------------
# PROTECT WORKSPACE PERSISTENCE
# -------------------------------------------------------------

def get_protect_cameras(active_only: bool = False) -> List[Dict[str, Any]]:
    with get_db_connection() as conn:
        q = "SELECT * FROM protect_cameras"
        if active_only:
            q += " WHERE is_active = 1"
        q += " ORDER BY camera_id ASC"
        return [dict(r) for r in conn.execute(q).fetchall()]


def save_protect_camera(
    camera_id: str,
    name: str,
    location: str,
    rtsp_url: str,
    is_live: int = 1,
    is_active: int = 1,
    health_status: str = "ONLINE",
    fps: float = 25.0,
    resolution: str = "1920x1080",
) -> None:
    now = _now()
    with get_db_connection() as conn:
        conn.execute("""
            INSERT INTO protect_cameras (camera_id, name, location, rtsp_url, is_live, is_active, health_status, last_frame_time, fps, resolution, created_at, updated_at)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT(camera_id) DO UPDATE SET
                name = excluded.name, location = excluded.location, rtsp_url = excluded.rtsp_url,
                is_live = excluded.is_live, is_active = excluded.is_active, health_status = excluded.health_status,
                fps = excluded.fps, resolution = excluded.resolution, updated_at = excluded.updated_at
        """, (camera_id, name, location, rtsp_url, is_live, is_active, health_status, now, fps, resolution, now, now))
        log_investigator_action("PROTECT Camera updated", "ProtectCamera", camera_id, f"{name} ({location})", conn=conn)


def get_protect_rules(camera_id: Optional[str] = None) -> List[Dict[str, Any]]:
    with get_db_connection() as conn:
        q = "SELECT * FROM protect_rules WHERE 1=1"
        params = []
        if camera_id:
            q += " AND camera_id = ?"
            params.append(camera_id)
        q += " ORDER BY created_at DESC"
        return [dict(r) for r in conn.execute(q, tuple(params)).fetchall()]


def _ensure_protect_camera_exists(conn: sqlite3.Connection, camera_id: str) -> None:
    """Guarantee camera_id exists in protect_cameras to satisfy foreign key constraints."""
    if not camera_id:
        return
    row = conn.execute("SELECT 1 FROM protect_cameras WHERE camera_id = ?", (camera_id,)).fetchone()
    if not row:
        now_str = _now()
        is_sim = "SIM" in camera_id.upper()
        conn.execute("""
            INSERT OR IGNORE INTO protect_cameras (
                camera_id, name, location, rtsp_url, is_live, is_active, health_status, last_frame_time, fps, resolution, created_at, updated_at
            ) VALUES (?, ?, ?, ?, ?, 1, 'ONLINE', ?, 25.0, '1920x1080', ?, ?)
        """, (
            camera_id,
            f"Simulated CCTV Channel ({camera_id})" if is_sim else f"Monitored Camera ({camera_id})",
            "Zone 1 - Main Perimeter" if is_sim else "Monitored Zone",
            f"sim://{camera_id.lower()}" if is_sim else f"rtsp://127.0.0.1:554/{camera_id.lower()}",
            0 if is_sim else 1,
            now_str,
            now_str,
            now_str,
        ))


_PROTECT_BOUNDARIES_DDL = """
    CREATE TABLE IF NOT EXISTS protect_boundaries (
        boundary_id TEXT PRIMARY KEY,
        camera_id TEXT NOT NULL,
        name TEXT NOT NULL,
        description TEXT DEFAULT '',
        boundary_type TEXT NOT NULL,
        geometry_json TEXT NOT NULL,
        direction_mode TEXT NOT NULL DEFAULT 'BOTH',
        dwell_threshold_sec REAL NOT NULL DEFAULT 0.0,
        target_classes_json TEXT NOT NULL DEFAULT '["person"]',
        cooldown_sec REAL NOT NULL DEFAULT 5.0,
        priority TEXT NOT NULL DEFAULT 'MEDIUM',
        color_hex TEXT NOT NULL DEFAULT '#38BDF8',
        is_enabled INTEGER NOT NULL DEFAULT 1,
        source_mode TEXT NOT NULL DEFAULT 'manual',
        rule_id TEXT DEFAULT '',
        created_at TEXT NOT NULL,
        updated_at TEXT NOT NULL,
        FOREIGN KEY (camera_id) REFERENCES protect_cameras(camera_id) ON DELETE CASCADE
    );
    CREATE INDEX IF NOT EXISTS idx_protect_boundaries_cam ON protect_boundaries(camera_id);
    CREATE INDEX IF NOT EXISTS idx_protect_boundaries_type ON protect_boundaries(boundary_type);
"""


def _ensure_protect_boundaries_table(conn: Optional[sqlite3.Connection] = None) -> None:
    """Create protect_boundaries table additively if missing (idempotent, preserves schema_version=19)."""
    if conn is not None:
        conn.executescript(_PROTECT_BOUNDARIES_DDL)
        cols = {r[1] for r in conn.execute("PRAGMA table_info(protect_boundaries)").fetchall()}
        if cols and "description" not in cols:
            conn.execute("ALTER TABLE protect_boundaries ADD COLUMN description TEXT DEFAULT ''")
        return
    with get_db_connection() as c:
        c.executescript(_PROTECT_BOUNDARIES_DDL)
        cols = {r[1] for r in c.execute("PRAGMA table_info(protect_boundaries)").fetchall()}
        if cols and "description" not in cols:
            c.execute("ALTER TABLE protect_boundaries ADD COLUMN description TEXT DEFAULT ''")


def save_protect_boundary(
    *,
    boundary_id: str,
    camera_id: str,
    name: str,
    boundary_type: str,
    geometry: List[List[float]],
    direction_mode: str = "BOTH",
    dwell_threshold_sec: float = 0.0,
    target_classes: Optional[List[str]] = None,
    cooldown_sec: float = 5.0,
    priority: str = "MEDIUM",
    color_hex: str = "",
    description: str = "",
    is_enabled: int = 1,
    source_mode: str = "manual",
    rule_id: str = "",
) -> Dict[str, Any]:
    """Validate and upsert a normalized [0.0, 1.0] visual monitoring boundary in SQLite."""
    from services.protect.boundary_geometry import (
        DEFAULT_BOUNDARY_COLORS,
        validate_boundary_geometry,
    )

    bid = str(boundary_id or "").strip()
    cid = str(camera_id or "").strip()
    bname = str(name or "").strip()
    btype = str(boundary_type or "").strip().upper()
    if not bid:
        raise ValueError("boundary_id is required.")
    if not cid:
        raise ValueError("camera_id is required.")
    if not bname:
        raise ValueError("Boundary name is required.")

    dir_norm = str(direction_mode or ("DWELL" if btype == "DWELL_ZONE" else "BOTH")).strip().upper()
    dwell_s = float(dwell_threshold_sec or 0.0)
    cooldown = max(0.0, float(cooldown_sec if cooldown_sec is not None else 5.0))
    pts = validate_boundary_geometry(
        btype,
        geometry,
        direction_mode=dir_norm,
        dwell_threshold_sec=dwell_s,
        require_normalized=True,
    )
    classes = [str(c).strip().lower() for c in (target_classes or ["person"]) if str(c).strip()]
    if not classes:
        raise ValueError("At least one target object class is required.")
    prio = str(priority or "MEDIUM").strip().upper()
    if prio not in ("CRITICAL", "HIGH", "MEDIUM", "LOW", "INFORMATIONAL"):
        prio = "MEDIUM"
    c_hex = str(color_hex or DEFAULT_BOUNDARY_COLORS.get(btype, "#38BDF8")).strip()
    src_mode = str(source_mode or "manual").strip().lower()
    if src_mode not in ("manual", "editor", "nlp"):
        src_mode = "manual"
    enabled_int = 1 if int(is_enabled) else 0
    now = _now()

    geom_json = json.dumps(pts)
    cls_json = json.dumps(classes)
    with get_db_connection() as conn:
        _ensure_protect_boundaries_table(conn)
        _ensure_protect_camera_exists(conn, cid)
        conn.execute(
            """
            INSERT INTO protect_boundaries (
                boundary_id, camera_id, name, description, boundary_type, geometry_json,
                direction_mode, dwell_threshold_sec, target_classes_json, cooldown_sec,
                priority, color_hex, is_enabled, source_mode, rule_id, created_at, updated_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT(boundary_id) DO UPDATE SET
                camera_id = excluded.camera_id,
                name = excluded.name,
                description = excluded.description,
                boundary_type = excluded.boundary_type,
                geometry_json = excluded.geometry_json,
                direction_mode = excluded.direction_mode,
                dwell_threshold_sec = excluded.dwell_threshold_sec,
                target_classes_json = excluded.target_classes_json,
                cooldown_sec = excluded.cooldown_sec,
                priority = excluded.priority,
                color_hex = excluded.color_hex,
                is_enabled = excluded.is_enabled,
                source_mode = excluded.source_mode,
                rule_id = excluded.rule_id,
                updated_at = excluded.updated_at
            """,
            (
                bid, cid, bname, str(description or "").strip(), btype, geom_json,
                dir_norm, dwell_s, cls_json, cooldown, prio, c_hex, enabled_int,
                src_mode, str(rule_id or "").strip(), now, now,
            ),
        )
        log_investigator_action(
            "PROTECT Boundary configured",
            "ProtectBoundary",
            bid,
            f"{btype} '{bname}' ({dir_norm}) on {cid}",
            conn=conn,
        )
        row = conn.execute("SELECT * FROM protect_boundaries WHERE boundary_id = ?", (bid,)).fetchone()
    return _hydrate_boundary_row(dict(row)) if row else {}


def _hydrate_boundary_row(row: Dict[str, Any]) -> Dict[str, Any]:
    out = dict(row)
    try:
        out["geometry"] = json.loads(out.get("geometry_json") or "[]")
    except ValueError:
        out["geometry"] = []
    try:
        out["target_classes"] = json.loads(out.get("target_classes_json") or '["person"]')
    except ValueError:
        out["target_classes"] = ["person"]
    return out


def get_protect_boundaries(
    camera_id: Optional[str] = None,
    boundary_type: Optional[str] = None,
    enabled_only: bool = False,
) -> List[Dict[str, Any]]:
    _ensure_protect_boundaries_table()
    with get_db_connection() as conn:
        q = "SELECT * FROM protect_boundaries WHERE 1=1"
        params: List[Any] = []
        if camera_id:
            q += " AND camera_id = ?"
            params.append(camera_id)
        if boundary_type:
            q += " AND boundary_type = ?"
            params.append(str(boundary_type).strip().upper())
        if enabled_only:
            q += " AND is_enabled = 1"
        q += " ORDER BY created_at DESC, boundary_id ASC"
        return [_hydrate_boundary_row(dict(r)) for r in conn.execute(q, tuple(params)).fetchall()]


def get_protect_boundary_by_id(boundary_id: str) -> Optional[Dict[str, Any]]:
    _ensure_protect_boundaries_table()
    with get_db_connection() as conn:
        row = conn.execute(
            "SELECT * FROM protect_boundaries WHERE boundary_id = ?",
            (str(boundary_id or "").strip(),),
        ).fetchone()
    return _hydrate_boundary_row(dict(row)) if row else None


def set_protect_boundary_enabled(boundary_id: str, is_enabled: bool) -> Dict[str, Any]:
    _ensure_protect_boundaries_table()
    bid = str(boundary_id or "").strip()
    now = _now()
    enabled_int = 1 if is_enabled else 0
    with get_db_connection() as conn:
        row = conn.execute("SELECT * FROM protect_boundaries WHERE boundary_id = ?", (bid,)).fetchone()
        if row is None:
            raise ValueError(f"Boundary '{bid}' not found.")
        conn.execute(
            "UPDATE protect_boundaries SET is_enabled = ?, updated_at = ? WHERE boundary_id = ?",
            (enabled_int, now, bid),
        )
        log_investigator_action(
            "PROTECT Boundary toggled",
            "ProtectBoundary",
            bid,
            f"is_enabled={enabled_int}",
            conn=conn,
        )
        updated = conn.execute("SELECT * FROM protect_boundaries WHERE boundary_id = ?", (bid,)).fetchone()
    return _hydrate_boundary_row(dict(updated)) if updated else {}


def delete_protect_boundary(boundary_id: str) -> bool:
    _ensure_protect_boundaries_table()
    bid = str(boundary_id or "").strip()
    with get_db_connection() as conn:
        cur = conn.execute("DELETE FROM protect_boundaries WHERE boundary_id = ?", (bid,))
        if cur.rowcount:
            log_investigator_action("PROTECT Boundary deleted", "ProtectBoundary", bid, "Deleted boundary", conn=conn)
            return True
    return False


def save_protect_rule(
    rule_id: str,
    camera_id: str,
    name: str,
    rule_type: str,
    parameters_json: str,
    priority: str = "MEDIUM",
    is_enabled: int = 1,
) -> None:
    now = _now()
    with get_db_connection() as conn:
        _ensure_protect_camera_exists(conn, camera_id)
        conn.execute("""
            INSERT OR REPLACE INTO protect_rules (rule_id, camera_id, name, rule_type, parameters_json, priority, is_enabled, created_at)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?)
        """, (rule_id, camera_id, name, rule_type, parameters_json, priority, is_enabled, now))
        log_investigator_action("PROTECT Rule configured", "ProtectRule", rule_id, f"{name} on {camera_id}", conn=conn)


def create_protect_alert(
    alert_id: str,
    event_id: str,
    camera_id: str,
    rule_id: str,
    priority: str,
    title: str,
    description: str,
    timestamp_str: str,
    timestamp_sec: float,
    snapshot_path: str = "",
    clip_path: str = "",
    audio_path: str = "",
    category: str = "ZONE_INTRUSION",
    ai_confidence: float = 0.0,
    incident_risk_score: float = 0.0,
    risk_factors_json: str = "{}",
    incident_id: str = "",
    escalation_deadline_sec: Optional[int] = None,
) -> Dict[str, Any]:
    now = _now()
    from datetime import datetime, timedelta

    # Determine escalation deadline based on severity policy
    if escalation_deadline_sec is None:
        prio_upper = priority.upper()
        if prio_upper == "CRITICAL":
            escalation_deadline_sec = 30
        elif prio_upper == "HIGH":
            escalation_deadline_sec = 120
        elif prio_upper == "MEDIUM":
            escalation_deadline_sec = 300
        else:
            escalation_deadline_sec = 0

    if escalation_deadline_sec > 0:
        deadline_dt = datetime.now() + timedelta(seconds=escalation_deadline_sec)
        deadline_str = deadline_dt.strftime("%Y-%m-%d %H:%M:%S")
    else:
        deadline_str = ""

    with get_db_connection() as conn:
        _ensure_protect_camera_exists(conn, camera_id)
        conn.execute("""
            INSERT OR REPLACE INTO protect_alerts (
                alert_id, event_id, camera_id, rule_id, priority, title, description,
                timestamp_str, timestamp_sec, status, snapshot_path, clip_path, audio_path,
                category, ai_confidence, incident_risk_score, risk_factors_json, incident_id,
                escalation_deadline, created_at, updated_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, 'NEW', ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """, (alert_id, event_id, camera_id, rule_id, priority, title, description,
              timestamp_str, timestamp_sec, snapshot_path, clip_path, audio_path,
              category, float(ai_confidence), float(incident_risk_score), risk_factors_json, incident_id,
              deadline_str, now, now))
        log_investigator_action("PROTECT Alert triggered", "ProtectAlert", alert_id,
                               f"[{priority}] {title} on {camera_id} (Risk: {incident_risk_score:.0f}/100, AI: {ai_confidence*100:.0f}%)", conn=conn)

        # 1. Automatically associate and record an in-app notification for every valid alert
        existing_notif = conn.execute(
            "SELECT 1 FROM protect_notifications WHERE alert_id = ?", (alert_id,)
        ).fetchone()
        if not existing_notif:
            is_sim = "SIM" in camera_id.upper() or "[SIMULATION]" in title.upper()
            notif_id = f"NOTIF-{alert_id}"
            channel = "SIMULATION_SANDBOX" if is_sim else "IN_APP"
            recipient = "Security Operator (Simulation Sandbox - Isolated)" if is_sim else "Security Operator Console"
            delivery_status = "SIMULATED" if is_sim else "LOGGED_LOCAL"   # C2: local only, never DELIVERED
            payload = json.dumps({
                "title": title,
                "priority": priority,
                "camera_id": camera_id,
                "rule_id": rule_id,
                "category": category,
                "ai_confidence": round(ai_confidence, 3),
                "incident_risk_score": round(incident_risk_score, 1),
                "timestamp": timestamp_str,
            })
            conn.execute("""
                INSERT OR IGNORE INTO protect_notifications (
                    notification_id, alert_id, channel, recipient, payload_json, delivery_status, sent_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?)
            """, (notif_id, alert_id, channel, recipient, payload, delivery_status, now))

        # 2. Initialize acknowledgement lifecycle tracking record
        conn.execute("""
            INSERT OR IGNORE INTO protect_acknowledgements (
                ack_id, alert_id, user_id, user_name, user_role, delivered_at, action_taken, notes, created_at
            ) VALUES (?, ?, 'OP-CONSOLE', 'Security Console Operator', 'Console Operator', ?, 'DELIVERED', 'Alert dispatched to console', ?)
        """, (f"ACK-{alert_id}", alert_id, now, now))

        # 3. Schedule escalation timer if alert priority requires supervisor escalation
        if escalation_deadline_sec > 0:
            conn.execute("""
                INSERT OR IGNORE INTO protect_escalations (
                    escalation_id, alert_id, incident_id, camera_id, from_level, to_level,
                    triggered_by, deadline_timestamp, escalated_at, supervisor_name, status, action_notes
                ) VALUES (?, ?, ?, ?, 'LEVEL_1_USER', 'LEVEL_2_SUPERVISOR', ?, ?, '', 'Security Operations Supervisor', 'PENDING', 'Awaiting operator acknowledgement')
            """, (f"ESC-{alert_id}", alert_id, incident_id, camera_id,
                  "CRITICAL_AUTO" if priority.upper() == "CRITICAL" else "TIMER_TIMEOUT",
                  deadline_str))

        # 4. Save evidence package if snapshot is present
        if snapshot_path:
            sha256 = ""
            if Path(snapshot_path).is_file():
                try:
                    import hashlib
                    sha256 = hashlib.sha256(Path(snapshot_path).read_bytes()).hexdigest()
                except Exception:
                    pass
            conn.execute("""
                INSERT OR REPLACE INTO protect_evidence (
                    evidence_pkg_id, alert_id, camera_id, snapshot_path, clip_path,
                    object_class, detection_confidence, incident_risk_score, risk_factors_json,
                    rule_id, sha256_hash, operator_notes, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 'Automated Evidence Package', ?)
            """, (f"EVP-{alert_id}", alert_id, camera_id, snapshot_path, clip_path,
                  category.lower(), float(ai_confidence), float(incident_risk_score),
                  risk_factors_json, rule_id, sha256, now))

        row = conn.execute("SELECT * FROM protect_alerts WHERE alert_id = ?", (alert_id,)).fetchone()
        return dict(row) if row else {}


def get_protect_alerts(
    status: Optional[str] = None,
    priority: Optional[str] = None,
    camera_id: Optional[str] = None,
    is_simulation: Optional[bool] = None,
    category: Optional[str] = None,
    exclude_test: bool = True,
) -> List[Dict[str, Any]]:
    with get_db_connection() as conn:
        q = "SELECT * FROM protect_alerts WHERE 1=1"
        params = []
        if exclude_test:
            q += " AND alert_id NOT LIKE 'ALT-UNITTEST%'"
        if is_simulation is True:
            q += " AND (title LIKE '[SIMULATION]%' OR camera_id LIKE '%SIM%' OR rule_id LIKE '%SIM%')"
        elif is_simulation is False:
            q += " AND (title NOT LIKE '[SIMULATION]%' AND camera_id NOT LIKE '%SIM%' AND rule_id NOT LIKE '%SIM%')"
        if status and status != "ALL":
            q += " AND status = ?"
            params.append(status)
        if priority and priority != "ALL":
            q += " AND priority = ?"
            params.append(priority)
        if camera_id and camera_id != "ALL":
            q += " AND camera_id = ?"
            params.append(camera_id)
        if category and category != "ALL":
            cat_upper = category.upper()
            if "HEALTH" in cat_upper or "DISCONNECT" in cat_upper or "SYSTEM" in cat_upper:
                q += " AND (rule_id = 'SYS-CONN' OR title LIKE '%Disconnection%' OR title LIKE '%Stream%' OR priority = 'INFORMATIONAL')"
            elif "INTRUSION" in cat_upper or "ZONE" in cat_upper:
                q += " AND (rule_id LIKE '%INTRUSION%' OR rule_id = 'RULE-SIM-01' OR rule_id = 'RULE-02' OR title LIKE '%Intrusion%')"
            elif "SCHEDULE" in cat_upper or "NIGHT" in cat_upper:
                q += " AND (rule_id = 'RULE-01' OR title LIKE '%Night%' OR title LIKE '%Lockdown%')"
            elif "ACOUSTIC" in cat_upper or "SHOCK" in cat_upper:
                q += " AND (rule_id = 'RULE-03' OR title LIKE '%Acoustic%')"
        q += " ORDER BY timestamp_sec DESC, created_at DESC"
        return [dict(r) for r in conn.execute(q, tuple(params)).fetchall()]


def get_protect_alert_by_id(alert_id: str) -> Optional[Dict[str, Any]]:
    """Retrieve exact alert record by alert_id directly from the database."""
    with get_db_connection() as conn:
        row = conn.execute("SELECT * FROM protect_alerts WHERE alert_id = ?", (alert_id,)).fetchone()
        return dict(row) if row else None


def update_protect_alert_status(
    alert_id: str,
    status: str,
    notes: str = "",
    operator_id: str = "SEC-OPERATOR-CURRENT",
) -> Optional[Dict[str, Any]]:
    now = _now()
    status_upper = status.upper()
    with get_db_connection() as conn:
        updated = conn.execute("""
            UPDATE protect_alerts SET status = ?, reviewer_notes = ?, updated_at = ? WHERE alert_id = ?
        """, (status_upper, notes, now, alert_id))
        if updated.rowcount == 0:
            return None

        rev_id = f"REV-{alert_id[:8]}-{uuid.uuid4().hex[:8].upper()}"
        conn.execute("""
            INSERT INTO protect_review_history (
                review_id, alert_id, reviewer_name, reviewer_role, action, reason, timestamp
            ) VALUES (?, ?, ?, 'Security Operator', ?, ?, ?)
        """, (rev_id, alert_id, operator_id, status_upper, notes or f"Marked {status_upper}", now))

        log_investigator_action("PROTECT Alert status updated", "ProtectAlert", alert_id,
                               f"Status: {status_upper} by {operator_id}", conn=conn)
        row = conn.execute("SELECT * FROM protect_alerts WHERE alert_id = ?", (alert_id,)).fetchone()
        return dict(row) if row else None


def increase_protect_alert_priority(
    alert_id: str,
    operator_id: str = "SEC-OPERATOR-CURRENT",
    reason: str = "Operator threat reassessment",
) -> Optional[Dict[str, Any]]:
    """Escalate alert priority to the next severity tier with complete audit trail."""
    now = _now()
    tier_map = {"INFORMATIONAL": "LOW", "LOW": "MEDIUM", "MEDIUM": "HIGH", "HIGH": "CRITICAL", "CRITICAL": "CRITICAL"}
    with get_db_connection() as conn:
        row = conn.execute("SELECT priority, incident_risk_score FROM protect_alerts WHERE alert_id = ?", (alert_id,)).fetchone()
        if not row:
            return None
        cur_prio = row["priority"].upper()
        new_prio = tier_map.get(cur_prio, "HIGH")
        new_risk = max(float(row["incident_risk_score"]), 88.0 if new_prio == "CRITICAL" else (72.0 if new_prio == "HIGH" else 50.0))

        conn.execute("""
            UPDATE protect_alerts SET priority = ?, incident_risk_score = ?, updated_at = ? WHERE alert_id = ?
        """, (new_prio, new_risk, now, alert_id))

        rev_id = f"REV-{alert_id[:8]}-{uuid.uuid4().hex[:8].upper()}"
        conn.execute("""
            INSERT INTO protect_review_history (
                review_id, alert_id, reviewer_name, reviewer_role, action, reason, timestamp
            ) VALUES (?, ?, ?, 'Security Operator', 'INCREASE_PRIORITY', ?, ?)
        """, (rev_id, alert_id, operator_id, f"Elevated {cur_prio} -> {new_prio}: {reason}", now))

        log_investigator_action("PROTECT Priority Increased", "ProtectAlert", alert_id,
                               f"From {cur_prio} to {new_prio}", conn=conn)
        res = conn.execute("SELECT * FROM protect_alerts WHERE alert_id = ?", (alert_id,)).fetchone()
        return dict(res) if res else None


def assign_protect_alert_operator(
    alert_id: str,
    operator_id: str = "SEC-OPERATOR-CURRENT",
) -> Optional[Dict[str, Any]]:
    """Assign alert and incident investigation ownership to the current operator."""
    now = _now()
    with get_db_connection() as conn:
        conn.execute("""
            UPDATE protect_alerts SET acknowledged_by = ?, updated_at = ? WHERE alert_id = ?
        """, (operator_id, now, alert_id))

        conn.execute("""
            UPDATE protect_incidents SET assigned_to = ?, updated_at = ?
            WHERE incident_id = (SELECT incident_id FROM protect_alerts WHERE alert_id = ?)
        """, (operator_id, now, alert_id))

        rev_id = f"REV-{alert_id[:8]}-{uuid.uuid4().hex[:8].upper()}"
        conn.execute("""
            INSERT INTO protect_review_history (
                review_id, alert_id, reviewer_name, reviewer_role, action, reason, timestamp
            ) VALUES (?, ?, ?, 'Security Operator', 'ASSIGN_OPERATOR', ?, ?)
        """, (rev_id, alert_id, operator_id, f"Assigned case to {operator_id}", now))

        res = conn.execute("SELECT * FROM protect_alerts WHERE alert_id = ?", (alert_id,)).fetchone()
        return dict(res) if res else None


def save_protect_event(
    event_id: str,
    camera_id: str,
    event_type: str,
    timestamp_str: str,
    timestamp_sec: float,
    confidence: float = 0.85,
    visual_observation_id: str = "",
    acoustic_event_id: str = "",
    details: str = "",
    multimodal_correlated: int = 0,
) -> Dict[str, Any]:
    """Persist an individual surveillance detection or acoustic event into protect_events."""
    now = _now()
    with get_db_connection() as conn:
        _ensure_protect_camera_exists(conn, camera_id)
        conn.execute("""
            INSERT OR REPLACE INTO protect_events (
                event_id, camera_id, event_type, visual_observation_id, acoustic_event_id,
                timestamp_str, timestamp_sec, confidence, multimodal_correlated, details, created_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """, (
            event_id, camera_id, event_type, visual_observation_id, acoustic_event_id,
            timestamp_str, float(timestamp_sec), float(confidence), int(multimodal_correlated),
            details, now
        ))
        row = conn.execute("SELECT * FROM protect_events WHERE event_id = ?", (event_id,)).fetchone()
        return dict(row) if row else {}


def get_protect_events(camera_id: Optional[str] = None, limit: int = 100) -> List[Dict[str, Any]]:
    """Retrieve surveillance events from protect_events table."""
    with get_db_connection() as conn:
        q = "SELECT * FROM protect_events WHERE 1=1"
        params = []
        if camera_id and camera_id != "ALL":
            q += " AND camera_id = ?"
            params.append(camera_id)
        q += " ORDER BY timestamp_sec DESC, created_at DESC LIMIT ?"
        params.append(limit)
        return [dict(r) for r in conn.execute(q, tuple(params)).fetchall()]


def record_protect_notification(
    notification_id: str,
    alert_id: str,
    channel: str,
    recipient: str,
    payload_json: str = "{}",
    delivery_status: str = "LOGGED_LOCAL",   # C2: nothing is sent outside the application
) -> None:
    now = _now()
    with get_db_connection() as conn:
        conn.execute("""
            INSERT OR REPLACE INTO protect_notifications (
                notification_id, alert_id, channel, recipient, payload_json, delivery_status, sent_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?)
        """, (notification_id, alert_id, channel, recipient, payload_json, delivery_status, now))


def get_protect_notifications(alert_id: Optional[str] = None) -> List[Dict[str, Any]]:
    with get_db_connection() as conn:
        # Self-healing synchronization: guarantee every alert has its associated notification
        unnotified = conn.execute("""
            SELECT a.* FROM protect_alerts a
            LEFT JOIN protect_notifications n ON a.alert_id = n.alert_id
            WHERE n.notification_id IS NULL
        """).fetchall()
        if unnotified:
            now_str = _now()
            for a in unnotified:
                aid = a["alert_id"]
                cid = a["camera_id"]
                title = a["title"]
                prio = a["priority"]
                rid = a["rule_id"] or ""
                ts = a["timestamp_str"]
                is_sim = "SIM" in cid.upper() or "[SIMULATION]" in title.upper()
                notif_id = f"NOTIF-{aid}"
                channel = "SIMULATION_SANDBOX" if is_sim else "IN_APP"
                recipient = "Security Operator (Simulation Sandbox - Isolated)" if is_sim else "Security Operator Console"
                delivery_status = "SIMULATED" if is_sim else "LOGGED_LOCAL"   # C2: local only, never DELIVERED
                payload = json.dumps({
                    "title": title,
                    "priority": prio,
                    "camera_id": cid,
                    "rule_id": rid,
                    "timestamp": ts,
                })
                conn.execute("""
                    INSERT OR IGNORE INTO protect_notifications (
                        notification_id, alert_id, channel, recipient, payload_json, delivery_status, sent_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?)
                """, (notif_id, aid, channel, recipient, payload, delivery_status, now_str))

        q = "SELECT * FROM protect_notifications WHERE 1=1"
        params = []
        if alert_id:
            q += " AND alert_id = ?"
            params.append(alert_id)
        q += " ORDER BY sent_at DESC"
        return [dict(r) for r in conn.execute(q, tuple(params)).fetchall()]


# -------------------------------------------------------------
# THREAT ASSESSMENT, ACKNOWLEDGEMENT & ESCALATION PERSISTENCE
# -------------------------------------------------------------

def update_protect_alert_read_status(
    alert_id: str,
    user_id: str = "OP-CONSOLE",
    user_name: str = "Security Operator",
) -> Dict[str, Any]:
    """Record that an investigator opened/read an alert notification. Does NOT acknowledge responsibility."""
    now = _now()
    with get_db_connection() as conn:
        conn.execute("""
            UPDATE protect_alerts
            SET read_at = CASE WHEN read_at = '' OR read_at IS NULL THEN ? ELSE read_at END,
                acknowledgement_status = CASE WHEN acknowledgement_status = 'PENDING' OR acknowledgement_status = 'GENERATED' THEN 'READ' ELSE acknowledgement_status END,
                updated_at = ?
            WHERE alert_id = ?
        """, (now, now, alert_id))

        conn.execute("""
            UPDATE protect_acknowledgements
            SET read_at = CASE WHEN read_at = '' OR read_at IS NULL THEN ? ELSE read_at END,
                action_taken = CASE WHEN action_taken = 'DELIVERED' THEN 'READ' ELSE action_taken END
            WHERE alert_id = ?
        """, (now, alert_id))

        row = conn.execute("SELECT * FROM protect_alerts WHERE alert_id = ?", (alert_id,)).fetchone()
        return dict(row) if row else {}


def record_protect_acknowledgement(
    alert_id: str,
    user_id: Optional[str] = None,
    user_name: Optional[str] = None,
    user_role: str = "Security Operator",
    action: str = "ACKNOWLEDGED",
    notes: str = "",
    operator_id: Optional[str] = None,
) -> Dict[str, Any]:
    """Explicit human operator acknowledgement or resolution of an alert. Stops escalation timers."""
    now = _now()
    action_upper = action.upper()
    u_id = operator_id or user_id or "SEC-OPERATOR"
    u_name = user_name or u_id or "Security Operator"

    new_status = "RESOLVED" if action_upper == "RESOLVED" else ("FALSE_POSITIVE" if action_upper == "FALSE_POSITIVE" else "ACKNOWLEDGED")

    with get_db_connection() as conn:
        conn.execute("BEGIN IMMEDIATE")   # the repeat check below and the writes are one atomic step
        alert = conn.execute("SELECT * FROM protect_alerts WHERE alert_id = ?", (alert_id,)).fetchone()
        if not alert:
            return {}
        if (alert["status"], alert["acknowledgement_status"], alert["acknowledged_by"],
                alert["reviewer_notes"]) == (new_status, action_upper, u_id, notes):
            return dict(alert)            # the same response submitted twice is recorded once

        delivered_at_str = alert["created_at"]
        resp_sec = 0.0
        try:
            t_deliv = datetime.strptime(delivered_at_str[:19], "%Y-%m-%d %H:%M:%S")
            t_ack = datetime.strptime(now[:19], "%Y-%m-%d %H:%M:%S")
            resp_sec = max(0.0, (t_ack - t_deliv).total_seconds())
        except Exception:
            pass

        # 1. Update protect_acknowledgements
        conn.execute("""
            INSERT INTO protect_acknowledgements (
                ack_id, alert_id, user_id, user_name, user_role, delivered_at, read_at,
                acknowledged_at, response_time_seconds, action_taken, notes, created_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT(ack_id) DO UPDATE SET
                acknowledged_at = excluded.acknowledged_at,
                action_taken = excluded.action_taken,
                response_time_seconds = excluded.response_time_seconds,
                notes = excluded.notes
        """, (f"ACK-{alert_id}", alert_id, u_id, u_name, user_role,
              alert["created_at"], now, now, resp_sec, action_upper, notes, now))

        # 2. Update protect_alerts status
        conn.execute("""
            UPDATE protect_alerts
            SET status = ?,
                acknowledgement_status = ?,
                acknowledged_at = ?,
                acknowledged_by = ?,
                reviewer_notes = ?,
                updated_at = ?
            WHERE alert_id = ?
        """, (new_status, action_upper, now, u_id, notes, now, alert_id))

        # 3. Stop and acknowledge any pending escalation timer
        conn.execute("""
            UPDATE protect_escalations
            SET status = 'CANCELLED_ACKNOWLEDGED',
                action_notes = ?
            WHERE alert_id = ? AND status = 'PENDING'
        """, (f"Escalation cancelled: Acknowledged by {u_name}", alert_id))

        # 4. Record human-in-the-loop review history
        conn.execute("""
            INSERT INTO protect_review_history (
                review_id, alert_id, reviewer_name, reviewer_role, action, reason, timestamp
            ) VALUES (?, ?, ?, ?, ?, ?, ?)
        """, (f"REV-{alert_id[:8]}-{uuid.uuid4().hex[:8].upper()}",
              alert_id, u_name, user_role, action_upper, notes, now))

        log_investigator_action(
            f"PROTECT Alert {action_upper}", "ProtectAlert", alert_id,
            f"By {u_name} ({user_role}): {notes}", conn=conn
        )

        row = conn.execute("SELECT * FROM protect_alerts WHERE alert_id = ?", (alert_id,)).fetchone()
        return dict(row) if row else {}


def approve_emergency_escalation(
    alert_id: str,
    approved_by: Optional[str] = None,
    reviewer_role: str = "Authorized Security Operator",
    reason: str = "",
    protocol_reference: str = "EOP-SEC-01",
    is_simulation: bool = False,
    operator_id: Optional[str] = None,
) -> Dict[str, Any]:
    """Authorized operator approval for emergency service communication. Strictly audited."""
    now = _now()
    officer = operator_id or approved_by or "SEC-OFFICER-HQ"
    dispatch_ref = f"SIM-DISP-{alert_id[:8]}" if is_simulation else f"EMERG-SEC-{alert_id[:8]}-{datetime.now().strftime('%H%M%S')}"

    with get_db_connection() as conn:
        conn.execute("BEGIN IMMEDIATE")
        alert = conn.execute("SELECT * FROM protect_alerts WHERE alert_id = ?", (alert_id,)).fetchone()
        if not alert:
            return {}
        if alert["emergency_approval_status"] == "APPROVED":   # a stale tab or double click: first decision stands
            first = conn.execute(
                "SELECT dispatch_reference FROM protect_review_history "
                "WHERE alert_id = ? AND action = 'EMERGENCY_DISPATCH_APPROVED'", (alert_id,)).fetchone()
            return {**dict(alert), "dispatch_reference": first["dispatch_reference"] if first else "",
                    "protocol": protocol_reference}

        conn.execute("""
            UPDATE protect_alerts
            SET emergency_approval_status = 'APPROVED',
                emergency_approved_by = ?,
                emergency_approved_at = ?,
                emergency_reason = ?,
                escalation_level = 'LEVEL_3_EMERGENCY',
                status = 'UNDER_REVIEW',
                updated_at = ?
            WHERE alert_id = ?
        """, (officer, now, reason, now, alert_id))

        conn.execute("""
            INSERT INTO protect_escalations (
                escalation_id, alert_id, incident_id, camera_id, from_level, to_level,
                triggered_by, deadline_timestamp, escalated_at, supervisor_name, status, action_notes
            ) VALUES (?, ?, ?, ?, 'LEVEL_2_SUPERVISOR', 'LEVEL_3_EMERGENCY', 'MANUAL_OPERATOR', ?, ?, ?, 'ESCALATED', ?)
        """, (f"ESC-EMERG-{alert_id}", alert_id, alert["incident_id"] or "", alert["camera_id"],
              now, now, officer, f"Emergency Dispatch Approved ({dispatch_ref}): {reason}"))

        conn.execute("""
            INSERT INTO protect_review_history (
                review_id, alert_id, reviewer_name, reviewer_role, action, reason, dispatch_reference, timestamp
            ) VALUES (?, ?, ?, ?, 'EMERGENCY_DISPATCH_APPROVED', ?, ?, ?)
        """, (f"REV-EMERG-{alert_id}", alert_id, officer, reviewer_role, reason, dispatch_ref, now))

        log_investigator_action(
            "PROTECT Emergency Escalation Approved", "ProtectAlert", alert_id,
            f"Approved by {officer} ({reviewer_role}) under protocol {protocol_reference}. Ref: {dispatch_ref}",
            conn=conn
        )

        row = conn.execute("SELECT * FROM protect_alerts WHERE alert_id = ?", (alert_id,)).fetchone()
        res = dict(row) if row else {}
        res["dispatch_reference"] = dispatch_ref
        res["protocol"] = protocol_reference
        return res


class EscalationProcessingError(RuntimeError):
    """Some overdue alerts could not be escalated. Each failed one was rolled back; `escalated` were committed."""

    def __init__(self, escalated: int, failures: List[tuple]):
        self.escalated = escalated
        self.failures = failures
        super().__init__("; ".join(f"alert {aid}: {type(exc).__name__}: {exc}" for aid, exc in failures))


# A person has already responded, so a timer must not overwrite their decision. Reading an alert or marking it
# UNDER_REVIEW is not a response: only acknowledging stops the clock for those.
_RESPONDED_ALERT_STATUSES = ("ACKNOWLEDGED", "RESOLVED", "FALSE_POSITIVE", "ESCALATED")


def _process_overdue_escalation(escalation_id: str) -> int:
    """Process one overdue timer in its own transaction. Returns 1 if the alert was escalated, otherwise 0."""
    with get_db_connection() as conn:
        # Take the write lock before reading: another session or a reviewer cannot change the row in between.
        conn.execute("BEGIN IMMEDIATE")
        esc = conn.execute("""
            SELECT e.alert_id, e.supervisor_name, a.title, a.priority, a.camera_id AS cam_id,
                   a.status AS alert_status, a.acknowledged_at, a.emergency_approval_status
            FROM protect_escalations e
            JOIN protect_alerts a ON e.alert_id = a.alert_id
            WHERE e.escalation_id = ? AND e.status = 'PENDING'
        """, (escalation_id,)).fetchone()
        if esc is None:       # already processed, cancelled or removed
            return 0

        now_str = _now()
        if (esc["alert_status"] in _RESPONDED_ALERT_STATUSES or esc["acknowledged_at"]
                or esc["emergency_approval_status"] == "APPROVED"):
            conn.execute("""
                UPDATE protect_escalations
                SET status = 'CANCELLED_ALREADY_HANDLED', action_notes = ?
                WHERE escalation_id = ?
            """, (f"Deadline passed after a response was recorded (alert status {esc['alert_status']}); "
                  "alert left unchanged", escalation_id))
            return 0

        aid = esc["alert_id"]
        cid = esc["cam_id"]
        title = esc["title"]

        # Mark escalated in protect_escalations
        conn.execute("""
            UPDATE protect_escalations
            SET status = 'ESCALATED',
                escalated_at = ?,
                action_notes = 'Response deadline exceeded: Escalated to Designated Supervisor'
            WHERE escalation_id = ?
        """, (now_str, escalation_id))

        # Update alert escalation level
        conn.execute("""
            UPDATE protect_alerts
            SET escalation_level = 'LEVEL_2_SUPERVISOR',
                escalated_at = ?,
                escalated_by = 'SYSTEM_TIMEOUT_ENGINE',
                status = 'ESCALATED',
                updated_at = ?
            WHERE alert_id = ?
        """, (now_str, now_str, aid))

        # Insert supervisor notification
        is_sim = "SIM" in cid.upper() or "[SIMULATION]" in title.upper()
        conn.execute("""
            INSERT OR IGNORE INTO protect_notifications (
                notification_id, alert_id, channel, recipient, payload_json, delivery_status, sent_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?)
        """, (
            f"NOTIF-ESC-{aid}", aid,
            "SIMULATION_SANDBOX" if is_sim else "SUPERVISOR_CONSOLE",
            f"{esc['supervisor_name']} (Emergency Escalation Desk)",
            json.dumps({
                "title": f"🚨 ESCALATED UNACKNOWLEDGED ALERT: {title}",
                "priority": esc["priority"],
                "camera_id": cid,
                "escalation_reason": "Operator response deadline exceeded without acknowledgement",
            }),
            "SIMULATED" if is_sim else "LOGGED_LOCAL",   # C2: local only, never DELIVERED
            now_str,
        ))

        # Review history log. One row per timer: the ID is built from the whole escalation ID.
        conn.execute("""
            INSERT INTO protect_review_history (
                review_id, alert_id, reviewer_name, reviewer_role, action, reason, timestamp
            ) VALUES (?, ?, 'SYSTEM_TIMEOUT_ENGINE', 'Automated Escalation Daemon', 'ESCALATED_TO_SUPERVISOR_TIMEOUT',
                      'Response deadline exceeded without operator acknowledgement', ?)
        """, (f"REV-TIMEOUT-{escalation_id}", aid, now_str))
        return 1


def check_and_process_escalation_deadlines() -> int:
    """Scan and process expired escalation timers. Safe to invoke on every turn and across restarts.

    Returns the number of alerts escalated. Each alert is processed atomically; if any fail, the rest are still
    processed and EscalationProcessingError is raised afterwards."""
    now_dt = datetime.now()
    with get_db_connection() as conn:
        pending = conn.execute("""
            SELECT escalation_id, alert_id, deadline_timestamp FROM protect_escalations
            WHERE status = 'PENDING' AND deadline_timestamp != ''
        """).fetchall()

    escalated_count = 0
    failures: List[tuple] = []
    for row in pending:
        try:
            deadline_dt = datetime.strptime(row["deadline_timestamp"][:19], "%Y-%m-%d %H:%M:%S")
        except ValueError:
            continue
        if now_dt < deadline_dt:
            continue
        try:
            escalated_count += _process_overdue_escalation(row["escalation_id"])
        except sqlite3.Error as exc:
            failures.append((row["alert_id"], exc))

    if failures:
        raise EscalationProcessingError(escalated_count, failures) from failures[0][1]
    return escalated_count


def get_or_create_active_incident(
    camera_id: str,
    event_type: str,
    track_id: str = "Untracked",
    confidence: float = 0.85,
    risk_score: float = 65.0,
    window_sec: float = 30.0,
    title_prefix: str = "",
) -> Dict[str, Any]:
    """Find an active ongoing incident for this camera and track, or create a new parent incident."""
    now = _now()
    with get_db_connection() as conn:
        _ensure_protect_camera_exists(conn, camera_id)
        recent = conn.execute("""
            SELECT * FROM protect_incidents
            WHERE primary_camera_id = ? AND status = 'ACTIVE'
            ORDER BY updated_at DESC LIMIT 1
        """, (camera_id,)).fetchone()

        if recent:
            inc_d = dict(recent)
            try:
                rel_alerts = json.loads(inc_d.get("related_alert_ids_json", "[]"))
            except Exception:
                rel_alerts = []
            try:
                part_cams = json.loads(inc_d.get("participating_cameras_json", "[]"))
            except Exception:
                part_cams = [camera_id]

            new_risk = max(float(inc_d.get("incident_risk_score", 0.0)), float(risk_score))
            conn.execute("""
                UPDATE protect_incidents
                SET incident_risk_score = ?, updated_at = ?
                WHERE incident_id = ?
            """, (new_risk, now, inc_d["incident_id"]))

            inc_d["incident_risk_score"] = new_risk
            inc_d["related_alert_ids"] = rel_alerts
            inc_d["participating_cameras"] = part_cams
            return inc_d

        ts_tag = datetime.now().strftime("%Y%m%d_%H%M%S")
        inc_id = f"INC-{camera_id}-{ts_tag}"
        sev = "CRITICAL" if risk_score >= 85 else ("HIGH" if risk_score >= 65 else "MEDIUM")
        inc_title = f"{title_prefix or 'Security Incident'}: {event_type} on {camera_id}"
        inc_summary = f"Continuous {event_type} activity detected on {camera_id} [{track_id}]."

        conn.execute("""
            INSERT INTO protect_incidents (
                incident_id, title, summary, primary_camera_id, participating_cameras_json,
                related_alert_ids_json, severity, incident_risk_score, status, human_review_status,
                assigned_to, created_at, updated_at
            ) VALUES (?, ?, ?, ?, ?, '[]', ?, ?, 'ACTIVE', 'PENDING', '', ?, ?)
        """, (
            inc_id, inc_title, inc_summary, camera_id, json.dumps([camera_id]),
            sev, float(risk_score), now, now
        ))
        row = conn.execute("SELECT * FROM protect_incidents WHERE incident_id = ?", (inc_id,)).fetchone()
        d = dict(row) if row else {}
        d["related_alert_ids"] = []
        d["participating_cameras"] = [camera_id]
        return d


def save_protect_incident(
    incident_id: str,
    title: str,
    summary: str,
    primary_camera_id: str,
    participating_cameras: List[str],
    related_alert_ids: List[str],
    severity: str = "MEDIUM",
    incident_risk_score: float = 0.0,
    status: str = "ACTIVE",
    assigned_to: str = "",
) -> Dict[str, Any]:
    """Persist a multi-camera correlated security incident."""
    now = _now()
    with get_db_connection() as conn:
        _ensure_protect_camera_exists(conn, primary_camera_id)
        conn.execute("""
            INSERT OR REPLACE INTO protect_incidents (
                incident_id, title, summary, primary_camera_id, participating_cameras_json,
                related_alert_ids_json, severity, incident_risk_score, status, human_review_status,
                assigned_to, created_at, updated_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, 'PENDING', ?, ?, ?)
        """, (
            incident_id, title, summary, primary_camera_id,
            json.dumps(participating_cameras), json.dumps(related_alert_ids),
            severity, float(incident_risk_score), status, assigned_to, now, now
        ))

        # Associate incident_id back to participating alerts
        for aid in related_alert_ids:
            conn.execute("UPDATE protect_alerts SET incident_id = ? WHERE alert_id = ?", (incident_id, aid))

        row = conn.execute("SELECT * FROM protect_incidents WHERE incident_id = ?", (incident_id,)).fetchone()
        if not row:
            return {}
        d = dict(row)
        d["participating_cameras"] = participating_cameras
        d["related_alert_ids"] = related_alert_ids
        return d


def get_protect_incidents(status: Optional[str] = None, exclude_test: bool = True) -> List[Dict[str, Any]]:
    with get_db_connection() as conn:
        q = "SELECT * FROM protect_incidents WHERE 1=1"
        params = []
        if status and status != "ALL":
            q += " AND status = ?"
            params.append(status)
        if exclude_test:
            q += " AND incident_id NOT LIKE '%TEST%'"
        q += " ORDER BY incident_risk_score DESC, created_at DESC"
        rows = [dict(r) for r in conn.execute(q, tuple(params)).fetchall()]
        for d in rows:
            try:
                d["participating_cameras"] = json.loads(d.get("participating_cameras_json", "[]"))
            except Exception:
                d["participating_cameras"] = []
            try:
                d["related_alert_ids"] = json.loads(d.get("related_alert_ids_json", "[]"))
            except Exception:
                d["related_alert_ids"] = []
        return rows


def get_protect_incident_by_id(incident_id: str) -> Optional[Dict[str, Any]]:
    with get_db_connection() as conn:
        row = conn.execute("SELECT * FROM protect_incidents WHERE incident_id = ?", (incident_id,)).fetchone()
        if not row:
            return None
        d = dict(row)
        try:
            d["participating_cameras"] = json.loads(d.get("participating_cameras_json", "[]"))
        except Exception:
            d["participating_cameras"] = []
        try:
            d["related_alert_ids"] = json.loads(d.get("related_alert_ids_json", "[]"))
        except Exception:
            d["related_alert_ids"] = []
        return d


def get_protect_review_history(alert_id: Optional[str] = None) -> List[Dict[str, Any]]:
    with get_db_connection() as conn:
        q = "SELECT * FROM protect_review_history WHERE 1=1"
        params = []
        if alert_id:
            q += " AND alert_id = ?"
            params.append(alert_id)
        q += " ORDER BY timestamp DESC"
        rows = [dict(r) for r in conn.execute(q, tuple(params)).fetchall()]
        for r in rows:
            r["action_taken"] = r.get("action", "")
            r["performed_by"] = r.get("reviewer_name", "")
            r["reason_or_notes"] = r.get("reason", "")
            r["created_at"] = r.get("timestamp", "")
        return rows


# ---------------------------------------------------------------------------
# Digital Forensics 2.0: Image Forensic Reports
# ---------------------------------------------------------------------------
def save_image_forensic_report(report: Dict[str, Any]) -> None:
    now = _now()
    with get_db_connection() as conn:
        conn.execute("""
            INSERT OR REPLACE INTO image_forensic_reports (
                report_id, investigation_id, source_id, file_name, file_format,
                width, height, sha256_hash, exif_json, compression_json,
                ela_mean, ela_max, ela_p95, noise_variance_std,
                ela_heatmap_path, noise_map_path, screening_status,
                indicators_json, summary, created_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """, (
            report["report_id"],
            report.get("investigation_id", "INV-2026-HQ-0941"),
            report["source_id"],
            report["file_name"],
            report.get("file_format", ""),
            int(report.get("width", 0)),
            int(report.get("height", 0)),
            report["sha256_hash"],
            json.dumps(report.get("exif", {})),
            json.dumps(report.get("compression", {})),
            float(report.get("ela_mean", 0.0)),
            float(report.get("ela_max", 0.0)),
            float(report.get("ela_p95", 0.0)),
            float(report.get("noise_variance_std", 0.0)),
            report.get("ela_heatmap_path", ""),
            report.get("noise_map_path", ""),
            report.get("screening_status", "COMPLETED"),
            json.dumps(report.get("indicators", [])),
            report.get("summary", ""),
            report.get("created_at", now),
        ))


def get_image_forensic_reports(source_id: Optional[str] = None) -> List[Dict[str, Any]]:
    with get_db_connection() as conn:
        if source_id:
            rows = conn.execute(
                "SELECT * FROM image_forensic_reports WHERE source_id = ? ORDER BY created_at DESC",
                (source_id,),
            ).fetchall()
        else:
            rows = conn.execute(
                "SELECT * FROM image_forensic_reports ORDER BY created_at DESC"
            ).fetchall()
        return [dict(r) for r in rows]


# ---------------------------------------------------------------------------
# Hybrid 3D Incident Reconstruction CRUD
# ---------------------------------------------------------------------------
def save_hybrid_reconstruction(recon: Dict[str, Any], events: List[Dict[str, Any]]) -> str:
    now = _now()
    recon_id = recon.get("recon_id") or f"RECON-{uuid.uuid4().hex[:10].upper()}"
    case_id = str(recon.get("investigation_id") or "").strip()
    if not case_id or not get_investigation(case_id):
        raise ValueError("A reconstruction can only be saved to an existing, named investigation.")
    if records_outside_case([e.get("evidence_id") for e in events], case_id):
        raise ValueError("These events cite evidence from another investigation; nothing was saved.")
    with get_db_connection() as conn:
        owner = conn.execute("SELECT investigation_id FROM hybrid_reconstructions WHERE recon_id = ?",
                             (recon_id,)).fetchone()
        if owner and owner["investigation_id"] != case_id:
            raise ValueError("This reconstruction belongs to another investigation; nothing was saved.")
        conn.execute("""
            INSERT OR REPLACE INTO hybrid_reconstructions (
                recon_id, investigation_id, title, mode, scene_type, scene_config_json,
                is_approximate_geometry, narrative_text, voice_transcript_orig,
                voice_transcript_en, voice_language, conflicts_json, created_at, updated_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """, (
            recon_id,
            case_id,
            recon.get("title", "Hybrid 3D Reconstruction"),
            recon.get("mode", "HYBRID"),
            recon.get("scene_type", "Room"),
            json.dumps(recon.get("scene_config", {})),
            1 if recon.get("is_approximate_geometry", True) else 0,
            recon.get("narrative_text", ""),
            recon.get("voice_transcript_orig", ""),
            recon.get("voice_transcript_en", ""),
            recon.get("voice_language", ""),
            json.dumps(recon.get("conflicts", [])),
            recon.get("created_at", now),
            now,
        ))
        conn.execute("DELETE FROM hybrid_events WHERE recon_id = ?", (recon_id,))
        for ev in events:
            conn.execute("""
                INSERT INTO hybrid_events (
                    event_id, recon_id, timestamp_sec, end_sec, time_label,
                    entity_id, entity_label, entity_type, action, location, target_object,
                    pos_x, pos_y, pos_z, dest_x, dest_y, dest_z,
                    source_type, source_ref, evidence_id, camera_id,
                    confidence, epistemic_status, uncertainty_reason, conflict_group,
                    review_status, reviewer_notes, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """, (
                ev["event_id"],
                recon_id,
                float(ev.get("timestamp_sec", 0.0)),
                float(ev.get("end_sec", ev.get("timestamp_sec", 0.0))),
                ev.get("time_label", ""),
                ev.get("entity_id", "ENT-1"),
                ev.get("entity_label", "Person"),
                ev.get("entity_type", "person"),
                ev.get("action", "appears"),
                ev.get("location", "Unknown"),
                ev.get("target_object", ""),
                float(ev.get("pos_x", 0.0)),
                float(ev.get("pos_y", 0.0)),
                float(ev.get("pos_z", 0.0)),
                float(ev.get("dest_x", ev.get("pos_x", 0.0))),
                float(ev.get("dest_y", ev.get("pos_y", 0.0))),
                float(ev.get("dest_z", ev.get("pos_z", 0.0))),
                ev.get("source_type", "HYBRID"),
                ev.get("source_ref", ""),
                ev.get("evidence_id", ""),
                ev.get("camera_id", ""),
                float(ev.get("confidence", 0.5)),
                ev.get("epistemic_status", "HYPOTHETICAL"),
                ev.get("uncertainty_reason", ""),
                ev.get("conflict_group", ""),
                ev.get("review_status", "Pending"),
                ev.get("reviewer_notes", ""),
                now,
            ))
        log_investigator_action(
            "Saved Hybrid 3D Reconstruction", "HybridReconstruction", recon_id,
            f"Mode: {recon.get('mode')}, Scene: {recon.get('scene_type')}, Events: {len(events)}",
            conn=conn,
        )
    return recon_id


def get_hybrid_reconstructions() -> List[Dict[str, Any]]:
    with get_db_connection() as conn:
        rows = conn.execute("SELECT * FROM hybrid_reconstructions ORDER BY updated_at DESC").fetchall()
        return [dict(r) for r in rows]


def get_hybrid_events(recon_id: str) -> List[Dict[str, Any]]:
    with get_db_connection() as conn:
        rows = conn.execute(
            "SELECT * FROM hybrid_events WHERE recon_id = ? ORDER BY timestamp_sec ASC, event_id ASC",
            (recon_id,),
        ).fetchall()
        return [dict(r) for r in rows]


def review_hybrid_event(
    event_id: str,
    recon_id: str,
    action: str,
    notes: str = "",
    reviewer: str = "Investigator",
    investigation_id: Optional[str] = None,
) -> None:
    """Record a decision on one event. Pass ``investigation_id`` to require that it owns the event."""
    now = _now()
    status_map = {
        "APPROVE": "Approved",
        "REJECT": "Rejected",
        "FLAG": "Flagged",
        "REQUEST_EVIDENCE": "Further Evidence Requested",
    }
    rev_id = f"HREV-{uuid.uuid4().hex[:10].upper()}"
    with get_db_connection() as conn:
        if investigation_id is not None and not conn.execute(
                "SELECT 1 FROM hybrid_events e JOIN hybrid_reconstructions r ON r.recon_id = e.recon_id "
                "WHERE e.event_id = ? AND e.recon_id = ? AND r.investigation_id = ?",
                (event_id, recon_id, investigation_id)).fetchone():
            raise ValueError("That event does not belong to the selected investigation; nothing was changed.")
        if action.upper() in status_map:
            conn.execute(
                "UPDATE hybrid_events SET review_status = ?, reviewer_notes = ? WHERE event_id = ?",
                (status_map[action.upper()], notes, event_id),
            )
        elif notes:
            conn.execute(
                "UPDATE hybrid_events SET reviewer_notes = ? WHERE event_id = ?",
                (notes, event_id),
            )
        conn.execute("""
            INSERT INTO hybrid_event_reviews (review_id, event_id, recon_id, action, notes, reviewer, timestamp)
            VALUES (?, ?, ?, ?, ?, ?, ?)
        """, (rev_id, event_id, recon_id, action.upper(), notes, reviewer, now))
        log_investigator_action(
            f"3D Event Review ({action.upper()})", "HybridEvent", event_id,
            f"Recon: {recon_id}, Notes: {notes[:120]}", conn=conn,
        )


def get_hybrid_event_reviews(recon_id: str) -> List[Dict[str, Any]]:
    with get_db_connection() as conn:
        rows = conn.execute(
            "SELECT * FROM hybrid_event_reviews WHERE recon_id = ? ORDER BY timestamp DESC",
            (recon_id,),
        ).fetchall()
        return [dict(r) for r in rows]


def get_protect_acknowledgements(alert_id: Optional[str] = None) -> List[Dict[str, Any]]:
    with get_db_connection() as conn:
        q = "SELECT * FROM protect_acknowledgements WHERE 1=1"
        params = []
        if alert_id:
            q += " AND alert_id = ?"
            params.append(alert_id)
        q += " ORDER BY created_at DESC"
        return [dict(r) for r in conn.execute(q, tuple(params)).fetchall()]


def get_protect_escalations(alert_id: Optional[str] = None) -> List[Dict[str, Any]]:
    with get_db_connection() as conn:
        q = "SELECT * FROM protect_escalations WHERE 1=1"
        params = []
        if alert_id:
            q += " AND alert_id = ?"
            params.append(alert_id)
        q += " ORDER BY deadline_timestamp ASC"
        return [dict(r) for r in conn.execute(q, tuple(params)).fetchall()]


def get_protect_evidence_package(alert_id: str) -> Optional[Dict[str, Any]]:
    with get_db_connection() as conn:
        row = conn.execute("SELECT * FROM protect_evidence WHERE alert_id = ?", (alert_id,)).fetchone()
        if not row:
            return None
        d = dict(row)
        d["ai_confidence"] = d.get("detection_confidence", 0.0)
        d["evidence_id"] = d.get("evidence_pkg_id", "")
        return d
