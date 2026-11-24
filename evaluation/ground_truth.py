"""Investigator ground truth for the case's own footage.

Two kinds of labels, both entered in the Evaluation page:

* Track labels: for each ByteTrack track, the real-world identity it shows
  (e.g. "red backpack", "person in grey hoodie") or "not a real target".
* Appearances: for each identity and camera, when it is actually visible
  (seconds from the start of that recording). Used to measure missed
  detections, timestamp deviation and event ordering.

Labels are stored in the master database (tables gt_track_labels, gt_appearances)
and are never used by the analysis itself, only by evaluation.
"""

from __future__ import annotations

from datetime import datetime
from typing import Dict, Optional, Tuple

import pandas as pd

from storage import db_manager


def _now() -> str:
    return datetime.now().astimezone().strftime("%Y-%m-%d %H:%M:%S %Z")


def get_track_labels() -> Dict[Tuple[str, str], Optional[str]]:
    with db_manager.get_db_connection() as conn:
        rows = conn.execute("SELECT source_id, track_id, gt_identity FROM gt_track_labels").fetchall()
    return {(r["source_id"], r["track_id"]): r["gt_identity"] for r in rows}


def save_track_label(source_id: str, track_id: str, identity: Optional[str]) -> None:
    """identity=None marks the track as not a real target; use clear_track_label to unlabel."""
    with db_manager.get_db_connection() as conn:
        conn.execute("""
            INSERT INTO gt_track_labels (source_id, track_id, gt_identity, labelled_at) VALUES (?, ?, ?, ?)
            ON CONFLICT(source_id, track_id) DO UPDATE SET gt_identity = excluded.gt_identity,
                labelled_at = excluded.labelled_at
        """, (source_id, track_id, identity.strip() if identity else None, _now()))


def clear_track_label(source_id: str, track_id: str) -> None:
    with db_manager.get_db_connection() as conn:
        conn.execute("DELETE FROM gt_track_labels WHERE source_id = ? AND track_id = ?", (source_id, track_id))


def get_appearances() -> pd.DataFrame:
    with db_manager.get_db_connection() as conn:
        return pd.read_sql_query("SELECT * FROM gt_appearances ORDER BY gt_identity, camera_id", conn)


def save_appearances(df: pd.DataFrame) -> int:
    """Replace all appearance annotations with the given table (identity, camera, t_start, t_end, notes)."""
    rows = []
    for r in df.to_dict("records"):
        ident = str(r.get("gt_identity") or "").strip()
        cam = str(r.get("camera_id") or "").strip()
        if not ident or not cam:
            continue
        t0 = pd.to_numeric(r.get("t_start"), errors="coerce")
        t1 = pd.to_numeric(r.get("t_end"), errors="coerce")
        rows.append((ident, cam, None if pd.isna(t0) else float(t0), None if pd.isna(t1) else float(t1),
                     str(r.get("notes") or "")))
    with db_manager.get_db_connection() as conn:
        conn.execute("DELETE FROM gt_appearances")
        conn.executemany("INSERT OR REPLACE INTO gt_appearances (gt_identity, camera_id, t_start, t_end, notes) "
                         "VALUES (?, ?, ?, ?, ?)", rows)
    db_manager.log_investigator_action("Ground-truth appearances saved", "Evaluation", "gt_appearances",
                                       f"{len(rows)} row(s)")
    return len(rows)
