"""Which stored records belong to the selected investigation.

One definition shared by every page, so that two screens cannot disagree about ownership.
Nothing here writes to a database; the only state kept is per-investigation draft text in
the Streamlit session.

Every function fails closed. With no investigation ID it returns nothing, because
``db_manager.get_all_observations_df(investigation_id="")`` would return every case. A
record that cannot be tied to an investigation is treated as belonging to none.
"""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Set

import pandas as pd
import streamlit as st

from storage import db_manager, forensic_store

AUDIT_SCOPE_NOTE = ("Only audit entries that can be tied to this investigation's own records are listed. "
                    "The audit table has no case column, so this trail may be incomplete.")


# ---------------------------------------------------------------- evidence
def sources(case_id: str, modality: Optional[str] = None, include_test: bool = False) -> List[Dict[str, Any]]:
    if not case_id:
        return []
    return db_manager.get_sources_for_case(case_id, modality, exclude_test=not include_test)


def source_ids(case_id: str) -> Set[str]:
    """Every source owned by the case, including ones hidden from lists as test records."""
    return {str(s["source_id"]) for s in sources(case_id, include_test=True)}


def observations(case_id: str, modality: Optional[str] = None) -> pd.DataFrame:
    if not case_id:
        return pd.DataFrame()
    return db_manager.get_all_observations_df(modality=modality, investigation_id=case_id)


def observation_ids(case_id: str) -> Set[str]:
    frame = observations(case_id)
    return set() if frame.empty else set(frame["Observation ID"].astype(str))


def rows_within(frame: pd.DataFrame, columns: Iterable[str], allowed: Set[str]) -> pd.DataFrame:
    """Rows whose every listed column is in ``allowed`` (both ends of a link, for example)."""
    columns = list(columns)
    if frame is None or frame.empty:
        return pd.DataFrame(columns=getattr(frame, "columns", columns))
    if not set(columns).issubset(frame.columns):
        return frame.iloc[0:0]
    mask = pd.Series(True, index=frame.index)
    for column in columns:
        mask &= frame[column].astype(str).isin(allowed)
    return frame[mask]


def events(case_id: str, active_only: bool = True) -> pd.DataFrame:
    from services.events.event_reconstruction import get_reconstructed_events

    if not case_id:
        return pd.DataFrame()
    sids = sorted(source_ids(case_id))
    return get_reconstructed_events(
        active_only=active_only,
        authorized_source_ids=sids,
        investigation_id=case_id,
    )


# ---------------------------------------------------------------- hybrid reconstructions
def reconstructions(case_id: str) -> List[Dict[str, Any]]:
    if not case_id:
        return []
    return [r for r in db_manager.get_hybrid_reconstructions() if r.get("investigation_id") == case_id]


def references_other_case(hybrid_events: Iterable[Dict[str, Any]], case_id: str) -> bool:
    """True if any event cites evidence registered in another investigation."""
    return bool(db_manager.records_outside_case([e.get("evidence_id") for e in hybrid_events], case_id))


# ---------------------------------------------------------------- forensic examinations
def _source_index():
    by_id: Dict[str, str] = {}
    by_path: Dict[str, Set[str]] = {}
    for s in db_manager.get_all_sources():
        by_id[str(s["source_id"])] = str(s.get("investigation_id") or "")
        if s.get("file_path"):
            by_path.setdefault(str(s["file_path"]), set()).add(str(s.get("investigation_id") or ""))
    # A file shared by several cases only through recorded cross-case links (same verified SHA-256) is owned by
    # each of them; any other shared path stays ambiguous and owned by none.
    return by_id, by_path, db_manager.link_shared_paths()


def _examination_owners(context_ref, file_path, by_id, by_path, shared) -> Set[str]:
    """The examinations table has no case column: ownership comes from the registered source."""
    if str(context_ref or "") in by_id:
        return {by_id[str(context_ref)]}
    path = str(file_path or "")
    if path in shared:
        return set(shared[path])
    owners = by_path.get(path, set())
    return set(owners) if len(owners) == 1 else set()


def _examination_owner(context_ref, file_path, by_id, by_path, shared=None) -> str:
    owners = _examination_owners(context_ref, file_path, by_id, by_path, shared or {})
    return next(iter(owners)) if len(owners) == 1 else ""


def examination_in_case(exam_id: str, case_id: str) -> bool:
    if not case_id or not exam_id:
        return False
    exam = forensic_store.get_examination(exam_id)
    if not exam:
        return False
    return case_id in _examination_owners(exam.get("context_ref"), exam.get("file_path"), *_source_index())


def filter_examinations(frame: pd.DataFrame, case_id: str) -> pd.DataFrame:
    if frame is None or frame.empty or not case_id:
        return pd.DataFrame(columns=getattr(frame, "columns", None))
    index = _source_index()
    mask = [case_id in _examination_owners(r.context_ref, r.file_path, *index) for r in frame.itertuples()]
    return frame[pd.Series(mask, index=frame.index)]


def examinations(case_id: str) -> pd.DataFrame:
    return filter_examinations(forensic_store.list_examinations(limit=1_000_000), case_id)


# ---------------------------------------------------------------- audit trail
def _record_ids(case_id: str) -> Set[str]:
    from services.correlation import cross_camera_linking, cross_modal_correlation
    from services.correlation.track_association import get_associations

    own_sources, own_observations = source_ids(case_id), observation_ids(case_id)
    ids: Set[str] = {case_id} | own_sources | own_observations

    exams = examinations(case_id)
    if not exams.empty:
        ids |= set(exams["exam_id"].astype(str))
    for recon in reconstructions(case_id):
        recon_events = db_manager.get_hybrid_events(recon["recon_id"])
        if not references_other_case(recon_events, case_id):
            ids.add(str(recon["recon_id"]))
            ids |= {str(e["event_id"]) for e in recon_events}

    # Links count only when both ends are inside this case.
    def _add(loader, id_column, ends, allowed):
        try:
            frame = loader()
            frame = pd.DataFrame(frame) if isinstance(frame, list) else frame
            ids.update(rows_within(frame, ends, allowed)[id_column].astype(str))
        except Exception:  # an auxiliary store that cannot be read contributes nothing
            pass

    _add(get_associations, "association_id", ["source_a", "source_b"], own_sources)
    _add(db_manager.get_graph_relationships, "relationship_id",
         ["source_observation", "target_observation"], own_observations)
    _add(cross_modal_correlation.get_cross_modal_relationships, "relationship_id",
         ["source_observation", "target_observation"], own_observations)
    case_events = events(case_id, active_only=False)
    if not case_events.empty:
        _add(
            lambda: cross_camera_linking.get_links(
                active_events_only=False,
                authorized_source_ids=sorted(own_sources),
                investigation_id=case_id,
            ),
            "link_id",
            ["event_a", "event_b"],
            set(case_events["event_id"].astype(str)),
        )
    return ids


def audit_trail(case_id: str) -> pd.DataFrame:
    """Audit entries about this case's records, newest first. See AUDIT_SCOPE_NOTE."""
    logs = db_manager.get_audit_logs(limit=None)
    if logs.empty or not case_id:
        return logs.iloc[0:0]
    mine = logs[logs["entity_id"].astype(str).isin(_record_ids(case_id))]
    foreign = {str(i["investigation_id"]) for i in db_manager.get_investigations()} - {case_id}
    foreign |= {str(s["source_id"]) for s in db_manager.get_all_sources()
                if str(s.get("investigation_id") or "") != case_id}
    if foreign and not mine.empty:
        # An entry that is filed under this case but names another one is left out.
        pattern = "|".join(re.escape(token) for token in sorted(foreign, key=len, reverse=True))
        mine = mine[~mine["details"].fillna("").astype(str).str.contains(pattern, regex=True)]
    return mine


def evidence_identity(case_id: str, source_id: str) -> Dict[str, Any]:
    """Everything TRACE-AI holds that derives from one original file of this case (X-EVID), read-only.

    The file is identified by its registered source ID and its SHA-256 at intake. A file of another
    investigation is refused.
    """
    src = db_manager.get_source_by_id(source_id)
    if not case_id or not src or str(src.get("investigation_id") or "") != case_id:
        raise ValueError("That file is not part of the selected investigation.")
    from services.audio import speech_regions
    from services.audio import whisper_transcriber as WT
    from services.gatekeeper.gatekeeper import get_chain_of_custody, list_jobs

    obs = observations(case_id)
    mine = obs[obs["Source ID"].astype(str) == source_id] if not obs.empty else obs
    exams = examinations(case_id)
    if not exams.empty:
        exams = exams[(exams["context_ref"].astype(str) == source_id)
                      | (exams["file_path"].astype(str) == str(src.get("file_path") or ""))]
    ids = {source_id} | (set(mine["Observation ID"].astype(str)) if not mine.empty else set())
    trail = audit_trail(case_id)
    if not trail.empty:
        trail = trail[trail["entity_id"].astype(str).isin(ids)]
    derived = [(label, path) for label, path in (("Word timings", WT.word_timings_path(source_id)),
                                                 ("Speech regions", speech_regions.regions_path(source_id)))
               if Path(path).is_file()]
    return {
        "source": src,
        "file_present": Path(str(src.get("file_path") or "")).is_file(),
        "observations": mine,
        "examinations": exams,
        "custody": get_chain_of_custody(source_id=source_id, case_id=case_id),
        "jobs": [j for j in list_jobs(case_id=case_id, limit=500) if str(j.get("source_id") or "") == source_id],
        "audit": trail,
        "derived_files": derived,
    }


def report_count(case_id: str) -> int:
    """Case reports recorded in the audit log under this investigation's ID."""
    if not case_id:
        return 0
    logs = db_manager.get_audit_logs(limit=None)
    if logs.empty:
        return 0
    return int(((logs["action"] == "Generated PDF report") & (logs["entity_id"] == case_id)).sum())


# ---------------------------------------------------------------- per-case draft text
def case_draft(widget, label: str, case_id: str, name: str, *, initial: str = "", in_form: bool = False, **kwargs):
    """A text widget whose draft belongs to one investigation and returns with it.

    The widget key includes the case, so another case gets a different, separate widget. The
    draft is mirrored outside widget state because Streamlit discards the state of widgets
    that are not drawn.
    """
    key = f"{name}_{case_id or 'none'}"
    drafts = st.session_state.setdefault("case_drafts", {})
    if key not in st.session_state:
        st.session_state[key] = drafts.get(key, initial)
    if not in_form:  # widgets inside a form cannot have change callbacks
        kwargs["on_change"] = _keep_draft
        kwargs["args"] = (key,)
    value = widget(label, key=key, **kwargs)
    drafts[key] = value
    return value


def _keep_draft(key: str) -> None:
    st.session_state.setdefault("case_drafts", {})[key] = st.session_state.get(key, "")


def case_cameras(case_id: str) -> List[str]:
    """Sorted CCTV camera identifiers belonging strictly to ``case_id``."""
    return sorted({str(s["camera_id"]) for s in sources(case_id, modality="CCTV") if s.get("camera_id")})


def transitions(case_id: str) -> pd.DataFrame:
    """Investigation-specific camera transit windows (never falls back to global)."""
    if not case_id:
        return pd.DataFrame()
    from services.correlation import track_association as TA

    return TA.get_transitions(investigation_id=case_id)


def case_frames(case_id: str) -> List[Dict[str, str]]:
    """Registered keyframe files owned by ``case_id``'s observations only (fail-closed)."""
    if not case_id:
        return []
    obs = observations(case_id)
    if obs.empty or "Evidence Path" not in obs.columns:
        return []
    src_by_id = {str(s["source_id"]): s for s in sources(case_id, include_test=True)}
    seen: Set[str] = set()
    frames: List[Dict[str, str]] = []
    for rec in obs.to_dict("records"):
        ep = str(rec.get("Evidence Path") or "").strip()
        sid = str(rec.get("Source ID") or "").strip()
        if not ep or ep in seen or sid not in src_by_id:
            continue
        p = Path(ep)
        if not p.is_file():
            continue
        seen.add(ep)
        src = src_by_id[sid]
        frames.append({
            "label": f"Frame: {p.name} ({src.get('camera_id', sid)} · {src.get('source_name', '')})",
            "path": str(p),
            "source_id": sid,
        })
    return frames


def is_file(path: str) -> bool:
    return bool(path) and Path(path).is_file()
