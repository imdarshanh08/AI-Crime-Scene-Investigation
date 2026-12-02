"""Session state and small shared helpers for the Streamlit pages."""

from __future__ import annotations

from typing import Optional

import pandas as pd
import streamlit as st

from core import config as _config
from services.detection import yolo_detector
from storage import db_manager

REVIEW_STATUSES = _config.REVIEW_STATUSES


def active_investigation_id() -> str:
    """ID of the selected investigation, or "" when nothing valid is selected.

    The session value is trusted only if it exists in the investigations table. Callers must
    not query case data for "": the data helpers treat an empty ID as "all investigations".
    """
    raw = st.session_state.get("active_investigation_id")
    case_id = str(raw).strip() if raw else ""
    if not case_id or db_manager.get_investigation(case_id) is None:
        return ""
    return case_id


def reset_case_scoped_state(case_id: str) -> None:
    """Drop CCTV previews that belong to a previously selected investigation."""
    if st.session_state.get("case_state_owner") == case_id:
        return
    st.session_state.preview_images = []
    st.session_state.active_annotated_video = ""
    st.session_state.case_state_owner = case_id


def sync_session_from_database() -> None:
    """Refresh the per-modality records in session state for the selected investigation only."""
    case_id = active_investigation_id()
    db_sources = db_manager.get_sources_for_case(case_id, exclude_test=True) if case_id else []
    obs_df = db_manager.get_all_observations_df(investigation_id=case_id) if case_id else pd.DataFrame()
    _store_records(db_sources, obs_df)


def _store_records(db_sources: list, obs_df: pd.DataFrame) -> None:
    st.session_state.video_records = {s["source_id"]: s for s in db_sources if s["modality"] == "CCTV"}
    st.session_state.photo_records = {s["source_id"]: s for s in db_sources if s["modality"] == "Photo"}
    st.session_state.audio_records = {s["source_id"]: s for s in db_sources if s["modality"] == "Audio"}

    if not obs_df.empty:
        st.session_state.detection_rows = obs_df[obs_df["Modality"] == "CCTV"].to_dict(orient="records")
        st.session_state.photo_rows = obs_df[obs_df["Modality"] == "Photo"].to_dict(orient="records")
        st.session_state.audio_rows = obs_df[obs_df["Modality"] == "Audio"].to_dict(orient="records")
    else:
        st.session_state.detection_rows = []
        st.session_state.photo_rows = []
        st.session_state.audio_rows = []


def init_session() -> None:
    if "initialized" in st.session_state:
        return
    st.session_state.initialized = True
    st.session_state.preview_images = []
    st.session_state.last_report_path = ""
    st.session_state.active_annotated_video = ""
    # No case data is read at start-up: no investigation is selected until the user picks one.
    _store_records([], pd.DataFrame())


@st.cache_resource(show_spinner=False)
def device_info():
    """(device id for Ultralytics, human-readable description). Probed once per process."""
    return yolo_detector.get_optimal_device()


def clean_text(value) -> str:
    """Normalise None/NaN to '' so edited and stored notes compare correctly."""
    if value is None:
        return ""
    try:
        if pd.isna(value):
            return ""
    except (TypeError, ValueError):
        pass
    return str(value)


def fmt_pct(value) -> str:
    try:
        v = float(value)
    except (TypeError, ValueError):
        return "N/A"
    return "N/A" if pd.isna(v) else f"{v:.0%}"


def fmt_secs(value) -> str:
    try:
        v = float(value)
    except (TypeError, ValueError):
        return "N/A"
    return "N/A" if pd.isna(v) else f"{v:.2f}s"


def unprocessed_uploads(files, state_key):
    """Uploaded files not yet handled in this session.

    The uploader keeps its files across reruns, so without this every rerun re-read and
    re-hashed every uploaded file (up to 2 GB each).
    """
    seen = st.session_state.setdefault(state_key, set())
    return [f for f in files if getattr(f, "file_id", f.name) not in seen], seen


# ---------------------------------------------------------------------------
# Evidence graph, rebuilt only when case data changes
# ---------------------------------------------------------------------------
@st.cache_resource(show_spinner=False, max_entries=2)
def _graph_for(fingerprint: str, _data):
    from services.evidence_graph.engine import build_evidence_graph

    return build_evidence_graph(_data)


def get_evidence_graph(
    source_id: Optional[str] = None,
    investigation_id: Optional[str] = None,
    allow_global: bool = False,
):
    """Current evidence graph. Supports single-video and case-level isolation."""
    from services.evidence_graph.engine import load_case_data

    data = load_case_data(source_id=source_id, investigation_id=investigation_id, allow_global=allow_global)
    return _graph_for(data.fingerprint(), data)
