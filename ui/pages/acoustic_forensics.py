"""TRACE-AI 2.0: Advanced Acoustic Forensics Workstation.

Forensic sound event detection, Mel-spectrogram spectral profiling,
impulse/transient classification, and Human-in-the-Loop review.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List

import pandas as pd
import streamlit as st

from core.config import ACOUSTIC_DIR
from services.audio.acoustic_forensics import run_acoustic_forensic_audit
from storage.db_manager import (
    get_acoustic_events,
    update_acoustic_event_review,
)
from ui import case_scope
from ui.state import active_investigation_id
from ui.theme import forensic_card, inject_theme, render_hero_header, status_badge


def render() -> None:
    inject_theme()
    render_hero_header(
        "ADVANCED ACOUSTIC FORENSICS WORKSTATION",
        "SOUND EVENT DETECTION • MEL-SPECTROGRAM VISUALIZATION • IMPULSE & TRANSIENT CLASSIFICATION",
        badge_text="ACOUSTIC INTEL V2.0",
    )

    st.markdown(
        """
        > [!NOTE]
        > **Acoustic Intelligence Scope**: Evaluates non-speech auditory evidence including gunshots, door operations,
        > glass fractures, alarms, and percussive impacts. All automated classifications remain **advisory** pending ballistic
        > or acoustic specialist validation.
        """
    )

    case_id = active_investigation_id()
    if not case_id:
        st.info("No active investigation selected. Select or create an investigation in Evidence Upload.")
        st.page_link("ui/pages/evidence_upload.py", label="Select or create investigation", icon=":material/folder_open:")
        return

    sources = case_scope.sources(case_id)
    if not sources:
        st.warning(f"⚠️ No evidence sources registered for investigation `{case_id}`.")
        return

    col1, col2 = st.columns([3, 1])
    with col1:
        source_map = {
            f"{s.get('source_name', 'Unknown')} ({s.get('modality', 'Media')} - {s['source_id'][:8]})": s
            for s in sources
        }
        chosen_label = st.selectbox(
            "Select Evidence File for Acoustic Forensics",
            list(source_map.keys()),
            key=f"ac_source_pick_{case_id}",
        )
        source_rec = source_map[chosen_label]

    with col2:
        st.write("")
        st.write("")
        run_btn = st.button("⚡ Analyze Acoustics", type="primary", use_container_width=True, key=f"ac_run_btn_{case_id}")

    source_id = source_rec["source_id"]
    file_path = source_rec["file_path"]

    if run_btn:
        with st.spinner("Extracting 16kHz audio stream, computing Mel-Spectrogram, and identifying transients..."):
            try:
                res = run_acoustic_forensic_audit(file_path, source_id, investigation_id=case_id)
                if not res.get("has_audio"):
                    st.warning("⚠️ Selected evidence file contains no decodeable audio stream (silent CCTV feed).")
                else:
                    st.success(f"Acoustic analysis complete! Detected {res['events_detected']} sound events.")
                    st.rerun()
            except Exception as e:
                st.error(f"Error executing acoustic analysis: {e}")

    _render_sound_events(case_id, source_rec)
    st.divider()
    _render_integrity_examination(case_id, source_rec, sources)


def _render_sound_events(case_id: str, source_rec: Dict[str, Any]) -> None:
    """Sound-event profile and its review station (unchanged behaviour; early returns stay local)."""
    source_id = source_rec["source_id"]

    # Load existing acoustic events (strictly scoped to active case)
    events = get_acoustic_events(source_id=source_id, investigation_id=case_id)
    spec_path = ACOUSTIC_DIR / f"{source_id}_spectrogram.png"

    if not events and not spec_path.exists():
        st.info("ℹ️ No acoustic profile generated yet for this source. Click **Analyze Acoustics** to start processing.")
        return

    # Spectrogram Display
    if spec_path.exists():
        st.subheader("Mel-Frequency Spectrogram Heatmap")
        st.image(
            str(spec_path),
            caption=f"Forensic Mel-Spectrogram (0 - 8000 Hz) — Source: {source_rec.get('source_name')}",
            use_container_width=True,
        )

    if not events:
        st.info("No distinct acoustic events identified above baseline noise floor.")
        return

    # Summary Metrics
    non_amb = [e for e in events if e["event_label"] != "AMBIENT_NOISE_FLOOR"]
    impulses = [e for e in events if int(e.get("is_impulse", 0)) == 1]
    pending = [e for e in events if e.get("review_status") == "Pending"]

    m1, m2, m3, m4 = st.columns(4)
    with m1:
        st.metric("Total Events Detected", len(events))
    with m2:
        st.metric("Salient Transients", len(non_amb))
    with m3:
        st.metric("High-Energy Impulses", len(impulses))
    with m4:
        st.metric("Pending Human Review", len(pending))

    st.write("")
    st.subheader(f"Detected Sound Events Timeline ({len(events)})")

    # Table of Events
    def _fmt_conf(ev: dict) -> str:
        val = ev.get("confidence")
        if val is not None:
            return f"{float(val) * 100:.0f}%"
        st_lbl = str(ev.get("confidence_status") or "").lower().replace("_", " ")
        return f"N/A ({st_lbl})" if st_lbl else "N/A"

    rows = []
    for e in events:
        rows.append({
            "Event ID": e["event_id"],
            "Time Interval": f"{float(e['start_sec']):.2f}s - {float(e['end_sec']):.2f}s",
            "Duration": f"{float(e['end_sec']) - float(e['start_sec']):.2f}s",
            "Classification": e["event_label"],
            "Confidence": _fmt_conf(e),
            "Is Impulse": "⚡ YES" if int(e.get("is_impulse", 0)) == 1 else "NO",
            "Spectral Characteristics": e.get("spectral_summary", ""),
            "Review Status": e.get("review_status", "Pending"),
        })

    st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)

    # Human-In-The-Loop Review Module
    st.write("")
    st.subheader("Investigator Review & Annotation Station")
    st.caption("Review automated acoustic detections, record human-reviewed status, or attach forensic examination notes.")

    event_ids = [e["event_id"] for e in events]
    selected_event_id = st.selectbox("Select Event ID to Review", event_ids, key=f"ac_event_pick_{case_id}_{source_id}")
    curr_event = next(e for e in events if e["event_id"] == selected_event_id)

    rc1, rc2, rc3 = st.columns([2, 1, 1])
    with rc1:
        st.markdown(
            f"""
            **Event Details**: `{curr_event['event_id']}`  
            - **Classification**: `{curr_event['event_label']}` (Confidence: {_fmt_conf(curr_event)})  
            - **Timestamp**: `{float(curr_event['start_sec']):.2f}s` to `{float(curr_event['end_sec']):.2f}s`  
            - **Spectral Parameters**: {curr_event.get('spectral_summary')}
            """
        )
    with rc2:
        current_status = curr_event.get("review_status", "Pending")
        status_choice = st.selectbox(
            "Review Verdict",
            ["Pending", "Approved", "Flagged for Expert", "Rejected / False Alarm"],
            index=["Pending", "Approved", "Flagged for Expert", "Rejected / False Alarm"].index(current_status)
            if current_status in ["Pending", "Approved", "Flagged for Expert", "Rejected / False Alarm"]
            else 0,
            key=f"ac_verdict_{case_id}_{selected_event_id}",
        )
    with rc3:
        notes_input = st.text_input(
            "Investigator Notes",
            value=curr_event.get("reviewer_notes", "") or "",
            key=f"ac_notes_{case_id}_{selected_event_id}",
        )
        st.write("")
        if st.button("💾 Save Verdict", use_container_width=True, key=f"ac_save_{case_id}_{selected_event_id}"):
            update_acoustic_event_review(selected_event_id, status_choice, notes_input, investigation_id=case_id)
            st.success(f"Updated verdict for {selected_event_id} to '{status_choice}'!")
            st.rerun()


# ---------------------------------------------------------------------------------------------------------
# Audio integrity examination (services/forensics/audio_examination.py)
# ---------------------------------------------------------------------------------------------------------
_ASSESSMENT_VARIANT = {"NO_ANOMALY": "success", "POTENTIAL_TAMPERING": "warning", "HIGH_CONCERN": "danger",
                       "INCONCLUSIVE": "neutral"}
_EXAMINED_STATUSES = {"COMPLETED"}


def _fmt_t(seconds: Any) -> str:
    if seconds is None:
        return "-"
    m, s = divmod(max(float(seconds), 0.0), 60)
    return f"{int(m):02d}:{s:06.3f}"


def _render_integrity_examination(case_id: str, source_rec: Dict[str, Any], sources: List[Dict[str, Any]]) -> None:
    from services.forensics import audio_examination as AX

    source_id = source_rec["source_id"]
    st.subheader("Audio integrity examination")
    st.caption(
        "Read-only examination of the selected recording: container and metadata, waveform discontinuities, "
        "noise-floor and spectral change points, digital silence and duplicated segments, each with its method, "
        "measurements and limitations. Findings are indicators for an examiner, not proof of editing; "
        "INCONCLUSIVE is a valid result. " + AX.HASH_NOTE
    )

    others = [s for s in sources if s["source_id"] != source_id]
    ref_options: Dict[str, Any] = {"None (reference offset not examined)": None}
    for s in others:
        ref_options[f"{s.get('source_name', 'Unknown')} ({s['source_id'][:8]})"] = s["source_id"]
    c1, c2 = st.columns([3, 1])
    with c1:
        ref_label = st.selectbox(
            "Reference recording of the same scene (optional, for the audio offset measurement)",
            list(ref_options.keys()),
            key=f"ax_ref_{case_id}_{source_id}",
        )
    with c2:
        st.write("")
        st.write("")
        run = st.button("Run integrity examination", type="primary", use_container_width=True,
                        key=f"ax_run_{case_id}_{source_id}")
    if run:
        with st.spinner("Examining the recording (the original is only read)..."):
            try:
                rep = AX.examine_audio(source_id, case_id, reference_source_id=ref_options[ref_label])
            except Exception as exc:
                rep = None
                st.error(f"Audio integrity examination failed: {exc}")
        if rep and rep.get("status") == "REFUSED":
            st.error(f"The Gatekeeper refused the examination ({rep.get('gatekeeper_state')}): {rep.get('reason')}")
        elif rep:
            st.success(f"Examination stored: {Path(rep['report_path']).name} ({rep['assessment_label']}).")

    reports = AX.list_reports(source_id, case_id)
    if not reports:
        st.info("No integrity examination stored for this recording yet.")
        return
    labels = [f"{r.get('created_at', '?')} - {r.get('assessment_label', '?')} (engine {r.get('engine_version', '?')})"
              for r in reports]
    pick = st.selectbox("Stored examination", list(range(len(reports))), format_func=lambda i: labels[i],
                        key=f"ax_pick_{case_id}_{source_id}")
    rep = reports[pick]

    # Overall assessment with reasons
    st.markdown(
        f"**Overall assessment:** {status_badge(rep.get('assessment_label', ''), _ASSESSMENT_VARIANT.get(rep.get('assessment'), 'neutral'))}",
        unsafe_allow_html=True,
    )
    st.caption(rep.get("assessment_meaning", ""))
    for reason in rep.get("assessment_reasons", []):
        st.markdown(f"- {reason}")
    hash_status = rep.get("hash_status", "")
    if hash_status == "MATCH":
        st.caption(f"SHA-256 before and after the examination: `{rep.get('sha256_after', '')}` (unchanged). "
                   f"{rep.get('hash_note', '')}")
    else:
        st.error(f"SHA-256 changed during the examination (before `{rep.get('sha256_before')}`, after "
                 f"`{rep.get('sha256_after')}`). This is an integrity incident, reported separately from the "
                 "assessment.")
    with st.expander("Assessment rules"):
        st.write(rep.get("rules", ""))

    # Findings table
    rows = []
    for chk in rep.get("checks", []):
        for f in chk.get("findings", []):
            rows.append({
                "Check": chk.get("title", chk.get("key")),
                "Finding": f.get("kind"),
                "Strength": f.get("strength"),
                "Start": _fmt_t(f.get("t_start")),
                "End": _fmt_t(f.get("t_end")),
                "Measured": f"{f.get('metric_name')} = {f.get('metric_value')}" if f.get("metric_name") else "",
                "Threshold": f.get("threshold"),
                "Explanation": f.get("explanation"),
            })
    st.markdown("**Findings**")
    if rows:
        st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)
    else:
        st.caption("No findings were reported by the checks that ran.")

    # Suspicious intervals with an audio player that starts at the chosen interval
    intervals = rep.get("suspicious_intervals", [])
    st.markdown("**Suspicious intervals**")
    if intervals:
        iv_rows = [{"#": i + 1, "Start": _fmt_t(iv.get("t_start")), "End": _fmt_t(iv.get("t_end")),
                    "Strongest": iv.get("max_strength"), "Corroborated by another check": iv.get("corroborated"),
                    "Checks": ", ".join(iv.get("checks", [])), "Findings": iv.get("description")}
                   for i, iv in enumerate(intervals)]
        st.dataframe(pd.DataFrame(iv_rows), use_container_width=True, hide_index=True)
    else:
        st.caption("No suspicious interval.")
    pairs = rep.get("duplicate_pairs", [])
    if pairs:
        st.markdown("**Repeated segments**")
        st.dataframe(pd.DataFrame([{
            "First": f"{_fmt_t(p['first'][0])} - {_fmt_t(p['first'][1])}",
            "Second": f"{_fmt_t(p['second'][0])} - {_fmt_t(p['second'][1])}",
            "Strength": p.get("strength"), "Sample-identical": p.get("sample_identical"),
        } for p in pairs]), use_container_width=True, hide_index=True)

    jump_points = [("Start of recording", 0.0)]
    for i, iv in enumerate(intervals):
        jump_points.append((f"Interval {i + 1} at {_fmt_t(iv.get('t_start'))}", float(iv.get("t_start") or 0.0)))
    for i, p in enumerate(pairs):
        jump_points.append((f"Repeat {i + 1}, first copy at {_fmt_t(p['first'][0])}", float(p["first"][0] or 0.0)))
        jump_points.append((f"Repeat {i + 1}, second copy at {_fmt_t(p['second'][0])}", float(p["second"][0] or 0.0)))
    jp = st.selectbox("Listen from", list(range(len(jump_points))), format_func=lambda i: jump_points[i][0],
                      key=f"ax_jump_{case_id}_{source_id}_{pick}")
    file_path = Path(source_rec.get("file_path", ""))
    if file_path.is_file():
        start = max(0, int(jump_points[jp][1]) - 1)       # one second of context before the interval
        st.audio(str(file_path), start_time=start)
        st.caption(f"Playback of the original (read-only) from {start} s. Listen to confirm every indicator.")

    # Checks not performed, limitations
    not_done = rep.get("not_examined", [])
    st.markdown("**Checks not performed or not conclusive**")
    if not_done:
        for n in not_done:
            st.markdown(f"- **{n.get('check')}** ({n.get('status')}): {n.get('reason')}")
    else:
        st.caption("Every check ran.")
    with st.expander("Methods, measurements and limitations of each check"):
        for chk in rep.get("checks", []):
            st.markdown(f"**{chk.get('title')}** - {chk.get('status')}: {chk.get('summary', '')}")
            st.caption(chk.get("method", ""))
            if chk.get("thresholds"):
                st.json(chk["thresholds"], expanded=False)
            if chk.get("measurements"):
                st.json(chk["measurements"], expanded=False)
            for lim in chk.get("limitations", []):
                st.markdown(f"- {lim}")
    st.markdown("**Limitations**")
    for lim in rep.get("limitations", []):
        st.markdown(f"- {lim}")
    st.caption(f"Report file: `{Path(rep['report_path']).name}` - engine {rep.get('engine_version')} - "
               f"custody event {rep.get('custody_event_id', 'recorded')}.")

    # Reviewer notes (append-only, stored next to the report; the name is self-declared)
    st.markdown("**Reviewer notes**")
    for n in AX.read_reviewer_notes(rep["report_path"]):
        st.text(f"- {n.get('timestamp')} - {n.get('reviewer_name')} (self-declared): {n.get('note')}")
    n1, n2 = st.columns([1, 3])
    with n1:
        reviewer = st.text_input("Reviewer name (self-declared, not authenticated)",
                                 key=f"ax_reviewer_{case_id}_{source_id}")
    with n2:
        note = st.text_area("Reviewer note", key=f"ax_note_{case_id}_{source_id}_{pick}", height=80)
    if st.button("Add reviewer note", key=f"ax_note_save_{case_id}_{source_id}_{pick}"):
        try:
            AX.add_reviewer_note(rep["report_path"], case_id, reviewer, note)
            st.success("Note appended. Earlier notes are never changed.")
            st.rerun()
        except Exception as exc:
            st.error(f"Note not saved: {exc}")


if __name__ == "__main__":
    render()

