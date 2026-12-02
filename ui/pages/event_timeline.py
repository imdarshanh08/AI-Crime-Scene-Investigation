"""Event timeline: candidate events (with investigator review) and the unified chronology."""

import pandas as pd
import streamlit as st

from services.events import timeline_sources as TS
from ui import case_scope
from ui.components import page_header
from ui.state import active_investigation_id
from ui.views.event_review_view import render_event_reconstruction
from ui.views.timeline_view import render_unified_evidence_timeline


_MD_SPECIAL = set(r"\`*_{}[]()<>#+-.!|~$:")


def _md(text) -> str:
    """Escape a stored value for a Markdown-rendered label (expander titles render Markdown)."""
    return "".join("\\" + ch if ch in _MD_SPECIAL else ch for ch in str(text or ""))


def _item_rows(items, columns):
    rows = []
    for it in items:
        rows.append({
            "Recording": it.source_id,
            "Recording name": it.provenance.get("source_name", ""),
            "Absolute time (derived)": it.display_time or "",
            "Start (s, recording clock)": it.offset_sec,
            "End (s, recording clock)": it.end_offset_sec,
            "Label": it.label,
            "Epistemic class": it.epistemic_class,
            "Confidence": it.confidence_note,
            "Review": it.review_status,
            "Clock basis": it.clock_basis,
            "Verified recording start": it.anchor_start,
            "Uncertainty": it.uncertainty,
            "Record": f"{it.provenance.get('table', '')}:{it.record_id}",
        })
    return pd.DataFrame(rows, columns=columns)


def _alert_rows(items):
    return pd.DataFrame([{
        "Alert": it.record_id,
        "Title": it.label,
        "Simulation": "yes" if it.is_simulation else "no",
        "timestamp_str (pass wall clock, unverified)": it.original_time.get("timestamp_str"),
        "timestamp_sec (stream chunk clock)": it.original_time.get("timestamp_sec"),
        "Priority": it.provenance.get("priority", ""),
        "Status": it.review_status,
        "Epistemic class": it.epistemic_class,
        "Note": it.confidence_note,
        "Camera": it.provenance.get("camera_id", ""),
        "Rule": it.provenance.get("rule_id", ""),
        "Case records from the import": ", ".join(it.provenance.get("linked_sources") or []) or "none in this case",
    } for it in items])


def render_alerts_and_acoustic_events(case_id: str) -> None:
    """Acoustic events and imported PROTECT alerts of one case, grouped by clock basis."""
    if not case_id:
        st.info("No active investigation selected.")
        return
    st.subheader("Alerts and acoustic events")
    st.caption(
        "Grouped by clock. Anchored items share one axis because their recordings have an investigator-verified "
        "start time. Source-relative items are seconds from the start of their own recording and are listed per "
        "recording. PROTECT alerts keep their original stored times and are never merged with recording times."
    )
    try:
        data = TS.collect_case_timeline(case_id)
    except Exception as exc:  # keep the other tabs usable; say what failed
        st.error(f"Could not read acoustic events or PROTECT alerts for this case ({type(exc).__name__}).")
        return
    for note in data.notes:
        st.warning(note)

    anchored = sorted(data.by_basis(TS.CLOCK_ANCHORED), key=lambda i: (i.display_time or "", i.item_id))
    relative = data.by_basis(TS.CLOCK_SOURCE_RELATIVE)
    alerts = data.by_basis(TS.CLOCK_PROTECT_PASS)
    c1, c2, c3 = st.columns(3)
    c1.metric("Anchored acoustic events", len(anchored))
    c2.metric("Source-relative acoustic events", len(relative))
    c3.metric("Imported PROTECT alerts", len(alerts))

    st.markdown("#### Anchored: shared verified clock")
    if anchored:
        st.dataframe(_item_rows(anchored, [
            "Absolute time (derived)", "Recording", "Recording name", "Start (s, recording clock)",
            "End (s, recording clock)", "Label", "Epistemic class", "Confidence", "Review",
            "Verified recording start", "Uncertainty", "Record"]), hide_index=True, width="stretch")
    else:
        st.caption("No acoustic events from a recording with a verified start time.")

    st.markdown("#### Source-relative: one clock per recording")
    if relative:
        by_source = {}
        for it in relative:
            by_source.setdefault(it.source_id, []).append(it)
        for sid in sorted(by_source):
            group = sorted(by_source[sid], key=lambda i: (i.offset_sec, i.item_id))
            with st.expander(f"Recording {_md(sid)}: {len(group)} acoustic event(s), no verified start time"):
                st.text(f"Recording name: {group[0].provenance.get('source_name', '')}")
                st.dataframe(_item_rows(group, [
                    "Start (s, recording clock)", "End (s, recording clock)", "Label", "Epistemic class",
                    "Confidence", "Review", "Uncertainty", "Record"]), hide_index=True, width="stretch")
    else:
        st.caption("No acoustic events from a recording without a verified start time.")

    st.markdown("#### PROTECT alerts imported into this case: pass wall clock, unverified")
    if alerts:
        st.caption(TS.ALERT_TIME_NOTE)
        st.dataframe(_alert_rows(alerts), hide_index=True, width="stretch")
        if any(a.is_simulation for a in alerts):
            st.caption("Rows marked Simulation come from the PROTECT simulation sandbox, not a live camera.")
    else:
        st.caption("No PROTECT alerts have been imported into this case.")

    st.markdown("#### Co-occurrences (co-occurrence, not causation)")
    window = st.number_input(
        "Window (seconds)", min_value=0.0, max_value=60.0, value=float(TS.DEFAULT_CO_OCCURRENCE_WINDOW_S),
        step=0.5, key=f"tl_sources_cooc_window_{case_id}",
        help="Two acoustic events are paired when their intervals overlap or the gap between them is at most "
             "this many seconds, and only when their clocks are comparable (same recording, or both recordings "
             "anchored). PROTECT alerts and the recording's noise-floor baseline are never paired.",
    )
    result = TS.co_occurrences(data.items, window_sec=window, timebase=data.timebase)
    if result["pairs"]:
        st.caption(f"Pairs within {result['window_sec']:g} s on a comparable clock. A pair says two things "
                   "happened close in time; it does not say one caused the other.")
        st.dataframe(pd.DataFrame(result["pairs"]), hide_index=True, width="stretch")
        if result["truncated"]:
            st.warning(f"Only the first {TS.MAX_CO_OCCURRENCE_PAIRS} pairs are listed.")
    else:
        st.caption("No co-occurrences on a comparable clock within the window.")


def render():
    page_header(
        "Event timeline",
        "Group tracked observations into candidate events, review them, and browse every timestamped item in order.",
        eyebrow="Analysis",
    )
    case_id = active_investigation_id()
    if not case_id:
        st.info("No active investigation selected. Select an investigation in Evidence Upload to view or reconstruct case events.")
        return
    obs = case_scope.observations(case_id)
    t_events, t_timeline, t_sources = st.tabs(["Candidate events", "Unified timeline", "Alerts and acoustic events"])
    with t_events:
        render_event_reconstruction(obs, investigation_id=case_id)
    with t_timeline:
        render_unified_evidence_timeline(obs)
    with t_sources:
        render_alerts_and_acoustic_events(case_id)


if __name__ == "__main__":
    render()
