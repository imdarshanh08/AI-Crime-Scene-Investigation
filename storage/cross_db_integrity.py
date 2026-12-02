"""Read-only referential-integrity check across TRACE-AI's four databases (DB-RI; KI-02, KI-03).

The event, cross-camera and relationship databases refer to the master database by plain IDs
(SQLite cannot enforce foreign keys across files). This module only READS (mode=ro) and reports,
for each kind of reference, how many point at records that no longer exist, with examples. It
never deletes or repairs anything: a dangling reference may be the only trace of removed
evidence and is for the investigator to judge.
"""
from __future__ import annotations

import sqlite3
from pathlib import Path
from typing import Any, Dict, List, Optional, Set

EXAMPLES = 5


def _ro(path: Path) -> Optional[sqlite3.Connection]:
    if not Path(path).is_file():
        return None
    return sqlite3.connect(Path(path).resolve().as_uri() + "?mode=ro", uri=True)


def _ids(conn: Optional[sqlite3.Connection], sql: str) -> Set[str]:
    if conn is None:
        return set()
    try:
        return {str(r[0]) for r in conn.execute(sql).fetchall() if r[0] not in (None, "")}
    except sqlite3.Error:
        return set()


def _check(name: str, db: str, refs: List[str], valid: Set[str], meaning: str) -> Dict[str, Any]:
    dangling = [r for r in refs if r not in valid]
    return {"check": name, "database": db, "references": len(refs), "dangling": len(dangling),
            "examples": sorted(set(dangling))[:EXAMPLES], "meaning": meaning}


def check_all(master: Optional[Path] = None, events: Optional[Path] = None, cross: Optional[Path] = None,
              relationships: Optional[Path] = None) -> Dict[str, Any]:
    if None in (master, events, cross, relationships):   # app defaults only when a path is not given
        from core import config
        from storage import db_manager

        master = master or db_manager.MASTER_DB_PATH
        events = events or config.EVENTS_DB_PATH
        cross = cross or config.CROSS_CAMERA_DB_PATH
        relationships = relationships or config.CROSS_MODAL_DB_PATH
    paths = {"master": Path(master), "events": Path(events), "cross": Path(cross), "relationships": Path(relationships)}
    conns = {k: _ro(p) for k, p in paths.items()}
    try:
        sources = _ids(conns["master"], "SELECT source_id FROM evidence_sources")
        observations = _ids(conns["master"], "SELECT observation_id FROM observations")
        events_ids = _ids(conns["events"], "SELECT event_id FROM reconstructed_events")

        def refs(key, sql):
            conn = conns[key]
            if conn is None:
                return []
            try:
                return [str(r[0]) for r in conn.execute(sql).fetchall() if r[0] not in (None, "")]
            except sqlite3.Error:
                return []

        checks = [
            _check("Event → recording", "event_reconstruction", refs("events", "SELECT source_id FROM reconstructed_events"),
                   sources, "Candidate events built from a recording that is no longer registered."),
            _check("Event member → observation", "event_reconstruction",
                   refs("events", "SELECT observation_id FROM event_observations"), observations,
                   "Event members whose observation no longer exists."),
            _check("Event member → event", "event_reconstruction",
                   refs("events", "SELECT event_id FROM event_observations"), events_ids,
                   "Membership rows of an event that no longer exists."),
            _check("Cross-camera link → recording", "cross_camera_links",
                   refs("cross", "SELECT source_a FROM cross_camera_links UNION ALL SELECT source_b FROM cross_camera_links"),
                   sources, "Links between cameras whose recording is no longer registered."),
            _check("Time anchor → recording", "cross_camera_links",
                   refs("cross", "SELECT source_id FROM camera_time_anchors"), sources,
                   "Old recording start times for recordings no longer registered."),
            _check("Relationship → observation", "evidence_graph_relationships",
                   refs("relationships", "SELECT source_observation FROM graph_relationships UNION ALL "
                                         "SELECT target_observation FROM graph_relationships"),
                   observations | sources, "Stored graph relationships whose end point no longer exists."),
            _check("Track association → recording", "master",
                   refs("master", "SELECT source_a FROM track_associations UNION ALL SELECT source_b FROM track_associations"),
                   sources, "Cross-camera track proposals for recordings no longer registered."),
        ]
        missing = [k for k, c in conns.items() if c is None]
        return {"checks": checks, "dangling_total": sum(c["dangling"] for c in checks),
                "databases_missing": missing, "paths": {k: str(p) for k, p in paths.items()}}
    finally:
        for c in conns.values():
            if c is not None:
                c.close()
