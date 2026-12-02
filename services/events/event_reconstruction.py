
import hashlib
from datetime import datetime

import pandas as pd


# =========================================================
# EVENT RECONSTRUCTION ENGINE v1.0
# =========================================================

from core.config import EVENTS_DB_PATH
from storage.sqlite_utils import connect as sqlite_connect

DATABASE_PATH = EVENTS_DB_PATH

MIN_OBSERVATIONS = 2
DEFAULT_MAX_GAP_SECONDS = 30


# =========================================================
# DATABASE
# =========================================================

def get_connection():
    return sqlite_connect(DATABASE_PATH)


def initialise_database():
    with get_connection() as connection:

        connection.execute("""
            CREATE TABLE IF NOT EXISTS reconstructed_events (
                event_id TEXT PRIMARY KEY,
                event_title TEXT,
                event_type TEXT,
                source TEXT,
                source_id TEXT,
                modality TEXT,
                object_category TEXT,
                start_seconds REAL,
                end_seconds REAL,
                observation_count INTEGER,
                average_confidence REAL,
                event_explanation TEXT,
                review_status TEXT DEFAULT 'Pending',
                reviewer_notes TEXT DEFAULT '',
                created_at TEXT,
                reviewed_at TEXT,
                active INTEGER DEFAULT 1
            )
        """)

        connection.execute("""
            CREATE TABLE IF NOT EXISTS event_observations (
                event_id TEXT,
                observation_id TEXT,
                PRIMARY KEY (event_id, observation_id),
                FOREIGN KEY (event_id)
                    REFERENCES reconstructed_events(event_id)
            )
        """)

        connection.execute("""
            CREATE TABLE IF NOT EXISTS event_review_history (
                history_id INTEGER PRIMARY KEY AUTOINCREMENT,
                event_id TEXT,
                previous_status TEXT,
                new_status TEXT,
                reviewer_notes TEXT,
                reviewed_at TEXT
            )
        """)

        connection.commit()


# =========================================================
# DATA NORMALISATION
# =========================================================

def normalise_observations(observations):

    if observations is None or observations.empty:
        return pd.DataFrame()

    df = observations.copy()

    column_aliases = {
        "observation_id": "Observation ID",
        "source": "Source",
        "source_id": "Source ID",
        "modality": "Modality",
        "timestamp_seconds": "Timestamp (seconds)",
        "object": "Object",
        "track_id": "Track ID",
        "raw_track_id": "Raw Track ID",
        "confidence": "Confidence",
        "observation": "Observation",
        "evidence_path": "Evidence Path",
    }

    for column in column_aliases.values():
        if column not in df.columns:
            df[column] = None

    df["Timestamp (seconds)"] = pd.to_numeric(
        df["Timestamp (seconds)"], errors="coerce"
    )

    df["Confidence"] = pd.to_numeric(
        df["Confidence"], errors="coerce"
    )

    df["Observation ID"] = df["Observation ID"].fillna("").astype(str)
    df["Source ID"] = df["Source ID"].fillna("").astype(str)
    df["Source"] = df["Source"].fillna("Unknown source").astype(str)
    df["Modality"] = df["Modality"].fillna("Unknown").astype(str)
    df["Object"] = df["Object"].fillna("unknown").astype(str)

    df["Track ID"] = df["Track ID"].fillna("").astype(str)

    # Use Raw Track ID only when Track ID is unavailable.
    missing_track = df["Track ID"].isin(["", "None", "nan"])
    df.loc[missing_track, "Track ID"] = (
        df.loc[missing_track, "Raw Track ID"].fillna("").astype(str)
    )

    df = df[
        (df["Observation ID"] != "")
        & (df["Timestamp (seconds)"].notna())
    ].copy()

    df = df.drop_duplicates(subset=["Observation ID"])

    return df


# =========================================================
# STABLE EVENT IDENTIFIERS
# =========================================================

def generate_event_id(observation_ids):

    combined = "|".join(sorted(observation_ids))

    digest = hashlib.sha256(
        combined.encode("utf-8")
    ).hexdigest()[:12]

    return f"EVT-{digest.upper()}"


# =========================================================
# EVENT GROUPING
# =========================================================

def identify_track_events(
    observations,
    max_gap_seconds=DEFAULT_MAX_GAP_SECONDS,
    min_observations=MIN_OBSERVATIONS
):

    df = normalise_observations(observations)

    if df.empty:
        return []

    # Only CCTV observations with a usable track ID.
    cctv = df[
        (df["Modality"].str.lower() == "cctv")
        & (~df["Track ID"].isin(["", "None", "nan"]))
    ].copy()

    if cctv.empty:
        return []

    candidates = []

    # Track IDs are only compared within their own source.
    grouped = cctv.groupby(
        ["Source ID", "Track ID"],
        dropna=False
    )

    for (source_id, track_id), track_rows in grouped:

        track_rows = track_rows.sort_values(
            "Timestamp (seconds)"
        )

        current_group = []

        for _, row in track_rows.iterrows():

            if not current_group:
                current_group.append(row)
                continue

            previous_time = float(
                current_group[-1]["Timestamp (seconds)"]
            )

            current_time = float(
                row["Timestamp (seconds)"]
            )

            time_gap = current_time - previous_time

            if 0 <= time_gap <= max_gap_seconds:
                current_group.append(row)

            else:
                if len(current_group) >= min_observations:
                    candidates.append(current_group)

                current_group = [row]

        if len(current_group) >= min_observations:
            candidates.append(current_group)

    return candidates


# =========================================================
# EVENT DESCRIPTION
# =========================================================

def describe_event(rows):

    df = pd.DataFrame(rows)

    source = str(df["Source"].iloc[0])
    source_id = str(df["Source ID"].iloc[0])
    track_id = str(df["Track ID"].iloc[0])

    object_category = (
        df["Object"]
        .mode()
        .iloc[0]
        if not df["Object"].mode().empty
        else "unknown"
    )

    start_time = float(df["Timestamp (seconds)"].min())
    end_time = float(df["Timestamp (seconds)"].max())

    confidence = df["Confidence"].dropna()

    average_confidence = (
        float(confidence.mean())
        if not confidence.empty
        else None
    )

    observation_ids = df["Observation ID"].tolist()

    event_id = generate_event_id(observation_ids)

    event_title = (
        f"{object_category.title()} tracking event"
    )

    explanation = (
        f"{len(df)} observations associated with track "
        f"{track_id} in source {source}. "
        f"The observations span {end_time - start_time:.2f} "
        f"seconds of this source's recorded timeline. "
        "This is an AI-generated candidate event requiring "
        "investigator verification."
    )

    return {
        "event_id": event_id,
        "event_title": event_title,
        "event_type": "TRACK_CONTINUITY",
        "source": source,
        "source_id": source_id,
        "modality": "CCTV",
        "object_category": str(object_category),
        "start_seconds": start_time,
        "end_seconds": end_time,
        "observation_count": len(df),
        "average_confidence": average_confidence,
        "event_explanation": explanation,
        "observation_ids": observation_ids
    }


# =========================================================
# RECONSTRUCTION AND STORAGE
# =========================================================

def reconstruct_events(
    observations,
    max_gap_seconds=DEFAULT_MAX_GAP_SECONDS,
    min_observations=MIN_OBSERVATIONS,
    *,
    authorized_source_ids=None,
    investigation_id=None,
):
    if authorized_source_ids is None or isinstance(authorized_source_ids, (str, bytes)):
        raise ValueError(
            "authorized_source_ids must be a non-empty sequence of source IDs; "
            "unscoped global event reconstruction is forbidden."
        )

    raw_scope = list(authorized_source_ids)
    if not raw_scope:
        raise ValueError("authorized_source_ids cannot be empty; unscoped global event reconstruction is forbidden.")

    scope_sids = []
    for sid in raw_scope:
        clean = str(sid).strip() if sid is not None else ""
        if not clean or clean.lower() in {"none", "nan"}:
            raise ValueError("authorized_source_ids contains an empty or invalid source ID.")
        if clean not in scope_sids:
            scope_sids.append(clean)
    scope_set = set(scope_sids)

    if investigation_id is not None:
        from storage import db_manager

        db_manager.assert_sources_in_case(scope_sids, investigation_id)

    df = normalise_observations(observations)
    if df.empty:
        return pd.DataFrame()

    obs_sources = {str(s).strip() for s in df["Source ID"].tolist()}
    if "" in obs_sources or not obs_sources.issubset(scope_set):
        foreign = sorted(obs_sources - scope_set)
        raise ValueError(
            f"Observation batch contains source IDs outside authorized scope: {foreign}"
        )

    initialise_database()

    groups = identify_track_events(
        df,
        max_gap_seconds=max_gap_seconds,
        min_observations=min_observations
    )

    event_records = []
    marks = ",".join("?" * len(scope_sids))

    with get_connection() as connection:

        # Mark old candidates inactive strictly within the authorized source scope.
        connection.execute(
            f"UPDATE reconstructed_events SET active = 0 WHERE active = 1 AND source_id IN ({marks})",
            tuple(scope_sids),
        )

        for rows in groups:

            event = describe_event(rows)
            if event["source_id"] not in scope_set:
                raise ValueError(
                    f"Reconstructed event source_id '{event['source_id']}' is outside authorized scope."
                )

            connection.execute("""
                INSERT INTO reconstructed_events (
                    event_id,
                    event_title,
                    event_type,
                    source,
                    source_id,
                    modality,
                    object_category,
                    start_seconds,
                    end_seconds,
                    observation_count,
                    average_confidence,
                    event_explanation,
                    created_at,
                    active
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 1)

                ON CONFLICT(event_id) DO UPDATE SET
                    event_title = excluded.event_title,
                    event_type = excluded.event_type,
                    source = excluded.source,
                    source_id = excluded.source_id,
                    modality = excluded.modality,
                    object_category = excluded.object_category,
                    start_seconds = excluded.start_seconds,
                    end_seconds = excluded.end_seconds,
                    observation_count = excluded.observation_count,
                    average_confidence = excluded.average_confidence,
                    event_explanation = excluded.event_explanation,
                    active = 1
            """, (
                event["event_id"],
                event["event_title"],
                event["event_type"],
                event["source"],
                event["source_id"],
                event["modality"],
                event["object_category"],
                event["start_seconds"],
                event["end_seconds"],
                event["observation_count"],
                event["average_confidence"],
                event["event_explanation"],
                datetime.now().isoformat(timespec="seconds")
            ))

            connection.execute("""
                DELETE FROM event_observations
                WHERE event_id = ?
            """, (event["event_id"],))

            for observation_id in event["observation_ids"]:

                connection.execute("""
                    INSERT OR IGNORE INTO event_observations (
                        event_id,
                        observation_id
                    )
                    VALUES (?, ?)
                """, (
                    event["event_id"],
                    observation_id
                ))

            event_records.append(event)

        connection.commit()

    return pd.DataFrame(event_records)


# =========================================================
# OWNERSHIP SCOPE RESOLUTION
# =========================================================

_EVENT_COLUMNS = [
    "event_id",
    "event_title",
    "event_type",
    "source",
    "source_id",
    "modality",
    "object_category",
    "start_seconds",
    "end_seconds",
    "observation_count",
    "average_confidence",
    "event_explanation",
    "review_status",
    "reviewer_notes",
    "created_at",
    "reviewed_at",
    "active",
]


def _resolve_scope(
    *,
    authorized_source_ids=None,
    investigation_id=None,
    allow_global: bool = False,
    require_non_empty: bool = False,
):
    """Validate and resolve an explicit source-ID scope.

    Returns ``None`` only when ``allow_global=True`` and no scope was given.
    Otherwise returns a deduplicated list of authorized source IDs (which may be
    empty for read operations when an empty list or source-less case is given,
    unless ``require_non_empty=True``).
    """
    if authorized_source_ids is None and investigation_id is None:
        if allow_global:
            return None
        raise ValueError(
            "An explicit investigation_id or authorized_source_ids scope is required."
        )

    if authorized_source_ids is not None:
        if isinstance(authorized_source_ids, (str, bytes)):
            raise ValueError(
                "authorized_source_ids must be a sequence/set of source IDs, not a string."
            )
        raw_scope = list(authorized_source_ids)
        scope_sids = []
        for sid in raw_scope:
            clean = str(sid).strip() if sid is not None else ""
            if not clean or clean.lower() in {"none", "nan"}:
                raise ValueError(
                    "authorized_source_ids contains an empty or invalid source ID."
                )
            if clean not in scope_sids:
                scope_sids.append(clean)

        if require_non_empty and not scope_sids:
            raise ValueError("authorized_source_ids cannot be empty.")

        if investigation_id is not None:
            from storage import db_manager

            db_manager.assert_investigation_exists(investigation_id)
            if scope_sids:
                db_manager.assert_sources_in_case(scope_sids, investigation_id)
        return scope_sids

    # investigation_id provided without explicit authorized_source_ids
    from storage import db_manager

    db_manager.assert_investigation_exists(investigation_id)
    case_sources = db_manager.get_sources_for_case(investigation_id, exclude_test=False)
    scope_sids = [
        str(s["source_id"]).strip()
        for s in case_sources
        if s.get("source_id") and str(s["source_id"]).strip()
    ]
    if require_non_empty and not scope_sids:
        raise ValueError(
            f"Investigation '{investigation_id}' has no authorized sources in scope."
        )
    return scope_sids


# =========================================================
# RETRIEVE EVENTS
# =========================================================

def get_reconstructed_events(
    active_only=True,
    *,
    authorized_source_ids=None,
    investigation_id=None,
    allow_global: bool = False,
):
    scope_sids = _resolve_scope(
        authorized_source_ids=authorized_source_ids,
        investigation_id=investigation_id,
        allow_global=allow_global,
        require_non_empty=False,
    )
    if scope_sids is not None and not scope_sids:
        return pd.DataFrame(columns=_EVENT_COLUMNS)

    initialise_database()

    clauses = []
    params = []
    if active_only:
        clauses.append("active = 1")
    if scope_sids is not None:
        marks = ",".join("?" * len(scope_sids))
        clauses.append(f"source_id IN ({marks})")
        params.extend(scope_sids)

    query = "SELECT * FROM reconstructed_events"
    if clauses:
        query += " WHERE " + " AND ".join(clauses)
    query += " ORDER BY source_id, start_seconds"

    with get_connection() as connection:
        return pd.read_sql_query(query, connection, params=tuple(params))


def get_event_observations(
    event_id,
    *,
    authorized_source_ids=None,
    investigation_id=None,
    allow_global: bool = False,
):
    scope_sids = _resolve_scope(
        authorized_source_ids=authorized_source_ids,
        investigation_id=investigation_id,
        allow_global=allow_global,
        require_non_empty=False,
    )
    if scope_sids is not None and not scope_sids:
        return pd.DataFrame(columns=["event_id", "observation_id"])

    initialise_database()

    clauses = ["eo.event_id = ?"]
    params = [event_id]
    if scope_sids is not None:
        marks = ",".join("?" * len(scope_sids))
        clauses.append(f"re.source_id IN ({marks})")
        params.extend(scope_sids)

    query = f"""
        SELECT
            eo.event_id,
            eo.observation_id
        FROM event_observations eo
        JOIN reconstructed_events re ON re.event_id = eo.event_id
        WHERE {" AND ".join(clauses)}
        ORDER BY eo.rowid
    """

    with get_connection() as connection:
        return pd.read_sql_query(
            query,
            connection,
            params=tuple(params),
        )


def get_all_event_memberships(
    active_only=True,
    *,
    authorized_source_ids=None,
    investigation_id=None,
    allow_global: bool = False,
):
    """Return (event_id, observation_id) pairs, used to wire events into the evidence graph."""
    scope_sids = _resolve_scope(
        authorized_source_ids=authorized_source_ids,
        investigation_id=investigation_id,
        allow_global=allow_global,
        require_non_empty=False,
    )
    if scope_sids is not None and not scope_sids:
        return pd.DataFrame(columns=["event_id", "observation_id"])

    initialise_database()

    clauses = []
    params = []
    if active_only:
        clauses.append("re.active = 1")
    if scope_sids is not None:
        marks = ",".join("?" * len(scope_sids))
        clauses.append(f"re.source_id IN ({marks})")
        params.extend(scope_sids)

    query = """
        SELECT eo.event_id, eo.observation_id
        FROM event_observations eo
        JOIN reconstructed_events re ON re.event_id = eo.event_id
    """
    if clauses:
        query += " WHERE " + " AND ".join(clauses)

    with get_connection() as connection:
        return pd.read_sql_query(query, connection, params=tuple(params))


def deactivate_case_events(source_ids: list) -> int:
    """Retire active candidate events belonging strictly to the given case source IDs."""
    sids = [str(s).strip() for s in (source_ids or []) if str(s).strip()]
    if not sids:
        return 0
    initialise_database()
    marks = ",".join("?" * len(sids))
    with get_connection() as connection:
        cur = connection.execute(
            f"UPDATE reconstructed_events SET active = 0 WHERE active = 1 AND source_id IN ({marks})",
            tuple(sids),
        )
        connection.commit()
        return int(cur.rowcount or 0)


def deactivate_all_events(allow_global: bool = False):
    """Retire every active candidate event (history and reviews are kept)."""
    if not allow_global:
        raise ValueError("Global event deactivation requires allow_global=True; use deactivate_case_events(source_ids).")

    initialise_database()

    with get_connection() as connection:
        connection.execute("UPDATE reconstructed_events SET active = 0")
        connection.commit()


# =========================================================
# INVESTIGATOR REVIEW
# =========================================================

def review_event(
    event_id,
    new_status,
    reviewer_notes="",
    *,
    authorized_source_ids=None,
    investigation_id=None,
):

    allowed_statuses = [
        "Pending",
        "Approved",
        "Rejected",
        "Flagged"
    ]

    if new_status not in allowed_statuses:
        raise ValueError("Invalid event review status.")

    scope_sids = _resolve_scope(
        authorized_source_ids=authorized_source_ids,
        investigation_id=investigation_id,
        allow_global=False,
        require_non_empty=True,
    )
    scope_set = set(scope_sids)

    initialise_database()

    reviewed_at = datetime.now().isoformat(
        timespec="seconds"
    )

    with get_connection() as connection:

        existing = connection.execute("""
            SELECT source_id, review_status
            FROM reconstructed_events
            WHERE event_id = ?
        """, (event_id,)).fetchone()

        if existing is None:
            raise ValueError("Event not found.")

        event_source_id = str(existing["source_id"] or "").strip()
        if not event_source_id or event_source_id not in scope_set:
            raise ValueError(
                f"Event '{event_id}' does not belong to the authorized investigation scope."
            )

        previous_status = existing["review_status"]

        connection.execute("""
            UPDATE reconstructed_events
            SET
                review_status = ?,
                reviewer_notes = ?,
                reviewed_at = ?
            WHERE event_id = ?
        """, (
            new_status,
            reviewer_notes,
            reviewed_at,
            event_id
        ))

        connection.execute("""
            INSERT INTO event_review_history (
                event_id,
                previous_status,
                new_status,
                reviewer_notes,
                reviewed_at
            )
            VALUES (?, ?, ?, ?, ?)
        """, (
            event_id,
            previous_status,
            new_status,
            reviewer_notes,
            reviewed_at
        ))

        connection.commit()


# =========================================================
# REVIEW HISTORY
# =========================================================

def get_event_review_history(
    event_id,
    *,
    authorized_source_ids=None,
    investigation_id=None,
    allow_global: bool = False,
):
    scope_sids = _resolve_scope(
        authorized_source_ids=authorized_source_ids,
        investigation_id=investigation_id,
        allow_global=allow_global,
        require_non_empty=False,
    )
    if scope_sids is not None and not scope_sids:
        return pd.DataFrame(
            columns=[
                "history_id",
                "event_id",
                "previous_status",
                "new_status",
                "reviewer_notes",
                "reviewed_at",
            ]
        )

    initialise_database()

    clauses = ["h.event_id = ?"]
    params = [event_id]
    if scope_sids is not None:
        marks = ",".join("?" * len(scope_sids))
        clauses.append(f"re.source_id IN ({marks})")
        params.extend(scope_sids)

    query = f"""
        SELECT h.*
        FROM event_review_history h
        JOIN reconstructed_events re ON re.event_id = h.event_id
        WHERE {" AND ".join(clauses)}
        ORDER BY h.reviewed_at DESC, h.history_id DESC
    """

    with get_connection() as connection:
        return pd.read_sql_query(
            query,
            connection,
            params=tuple(params),
        )


# =========================================================
# SUMMARY
# =========================================================

def get_event_summary(
    *,
    authorized_source_ids=None,
    investigation_id=None,
    allow_global: bool = False,
):

    events = get_reconstructed_events(
        authorized_source_ids=authorized_source_ids,
        investigation_id=investigation_id,
        allow_global=allow_global,
    )

    if events.empty:
        return {
            "total_events": 0,
            "pending_events": 0,
            "approved_events": 0,
            "rejected_events": 0,
            "flagged_events": 0
        }

    return {
        "total_events": len(events),
        "pending_events": int(
            (events["review_status"] == "Pending").sum()
        ),
        "approved_events": int(
            (events["review_status"] == "Approved").sum()
        ),
        "rejected_events": int(
            (events["review_status"] == "Rejected").sum()
        ),
        "flagged_events": int(
            (events["review_status"] == "Flagged").sum()
        )
    }


# =========================================================
# MODULE TEST
# =========================================================

if __name__ == "__main__":

    initialise_database()

    print("=" * 55)
    print("EVENT RECONSTRUCTION ENGINE v1.0")
    print("=" * 55)

    print("Database:", DATABASE_PATH)
    print("Database initialised successfully.")

    print("\nCurrent stored events:")

    events = get_reconstructed_events(allow_global=True)

    if events.empty:
        print("No events reconstructed yet.")
        print(
            "The engine is ready to receive observations "
            "from app.py."
        )
    else:
        print(
            events[
                [
                    "event_id",
                    "event_title",
                    "source",
                    "object_category",
                    "observation_count",
                    "review_status"
                ]
            ].to_string(index=False)
        )

    print("\nEngine initialisation completed.")
