"""TRACE-AI 2.0: Advanced Acoustic Forensics Workstation.

Forensic sound event detection, Mel-spectrogram spectral profiling,
impulse/transient classification, and Human-in-the-Loop review.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Optional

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
                res = run_acoustic_forensic_audit(file_path, source_id, investigation_id=case_id,
                                                  check_gatekeeper=True)
                if not res.get("has_audio"):
                    st.warning("⚠️ Selected evidence file contains no decodeable audio stream (silent CCTV feed).")
                else:
                    st.success(f"Acoustic analysis complete! Detected {res['events_detected']} sound events.")
                    st.rerun()
            except PermissionError as e:
                st.error(f"The Gatekeeper refused the acoustic analysis: {e}")
            except Exception as e:
                st.error(f"Error executing acoustic analysis: {e}")

    _render_sound_events(case_id, source_rec)
    st.divider()
    _render_integrity_examination(case_id, source_rec, sources)
    st.divider()
    _render_segment_comparison(case_id, source_rec, sources)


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


# ---------------------------------------------------------------------------------------------------------
# Alerted segment inspection and comparison (services/audio/segment_comparison.py)
# ---------------------------------------------------------------------------------------------------------
_SC_AUDIO_MODALITIES = ("Audio", "CCTV")
_SC_MANUAL = "__manual__"
_SC_NORM = {"Not normalised (full scale, -1 to +1)": None, "Peak-normalised for display only": "peak"}
_SC_AXIS = ("Recording time (s)", "Seconds from window start")
_SC_INTRO = (
    "Look closely at a segment this page has flagged (a rule-based acoustic event, or a finding, suspicious interval "
    "or repeated segment of the newest integrity examination), or compare two segments on the same time scale. "
    "Samples are read from the original file at its own sample rate, one channel at a time; nothing is written and "
    "nothing is resampled unless you ask. Every number is measured on the raw samples. Differences are measurements "
    "for an examiner: they are not proof of editing and they never show who is speaking or whether two segments "
    "come from the same source."
)


def _sc_candidates(case_id: str, src: Dict[str, Any]) -> List[Dict[str, Any]]:
    from services.audio import segment_comparison as SC
    from services.forensics import audio_examination as AX

    events = get_acoustic_events(source_id=src["source_id"], investigation_id=case_id)
    reports = AX.list_reports(src["source_id"], case_id)
    return SC.collect_flagged_segments(src, case_id, events, reports)


def _sc_label(seg: Dict[str, Any]) -> str:
    when = (f"at {_fmt_t(seg['t_start'])}" if seg["is_boundary"]
            else f"{_fmt_t(seg['t_start'])} - {_fmt_t(seg['t_end'])}")
    strength = f" [{seg['strength']}]" if seg.get("strength") else ""
    return f"{when} · {seg['label']}{strength} · {seg['origin_title']}"


def _sc_pick(case_id: str, src: Dict[str, Any], cands: List[Dict[str, Any]], key: str, label: str,
             default_id: Optional[str] = None) -> Optional[Dict[str, Any]]:
    """Selectbox over the flagged segments of one recording plus a manual time range."""
    from services.audio import segment_comparison as SC

    by_id = {c["segment_id"]: c for c in cands}
    ids = list(by_id) + [_SC_MANUAL]
    pick = st.selectbox(label, ids, index=ids.index(default_id) if default_id in ids else 0, key=key,
                        format_func=lambda i: "Manual time range" if i == _SC_MANUAL else _sc_label(by_id[i]))
    if pick != _SC_MANUAL:
        return by_id[pick]
    c1, c2 = st.columns(2)
    with c1:
        t0 = float(st.number_input("From (s)", min_value=0.0, value=0.0, step=0.1, key=f"{key}_from"))
    with c2:
        t1 = float(st.number_input("To (s)", min_value=0.0, value=2.0, step=0.1, key=f"{key}_to"))
    if t1 <= t0:
        st.warning("The end of the manual range must be after its start.")
        return None
    return SC.manual_segment(src, case_id, t0, t1)


def _sc_load(case_id: str, mode: str, picks: List[Any], context_s: float, resample: bool) -> Dict[str, Any]:
    """Gatekeeper per source, read-only decode of each window, SHA-256 before and after, measurement record."""
    from services.audio import segment_comparison as SC
    from services.gatekeeper import gatekeeper as GK

    decisions: Dict[str, Any] = {}
    items: List[Dict[str, Any]] = []
    for role, src, seg in picks:
        sid = src["source_id"]
        if sid not in decisions:
            dec = GK.authorize_operation(sid, SC.OPERATION, case_id=case_id)
            if not dec.allowed:
                return {"error": f"The Gatekeeper refused {src.get('source_name', sid)} ({dec.state}): {dec.reason}"}
            decisions[sid] = dec
        dec = decisions[sid]
        try:
            t0, t1 = SC.window_for(seg, context_s)
            rate = items[0]["audio"]["sample_rate"] if (resample and role == "B" and items) else None
            audio = SC.load_segment(src.get("file_path", ""), t0, t1, target_rate=rate)
        except Exception as exc:
            return {"error": f"Segment {role} could not be loaded: {exc}"}
        items.append({"role": role, "segment": seg, "audio": audio,
                      "sha256_before": str(dec.details.get("sha256") or ""),
                      "gatekeeper": {"state": dec.state, "reason": dec.reason}})
    incidents = []
    for it in items:
        it["sha256_after"] = SC.file_sha256(it["audio"]["path"])
        if it["sha256_before"] and it["sha256_after"] != it["sha256_before"]:
            incidents.append(GK.escalate_hash_mismatch(
                source_id=it["segment"]["source_id"], expected_sha256=it["sha256_before"],
                actual_sha256=it["sha256_after"], stage=f"POST:{SC.OPERATION}", case_id=case_id,
                reason="SHA-256 changed while segments were read"))
    comparison = SC.compare_pair(items[0]["audio"], items[1]["audio"]) if len(items) == 2 else None
    record = SC.build_record(mode, case_id, items, comparison,
                             display={"context_s": context_s, "resample_requested": bool(resample)})
    return {"mode": mode, "items": items, "comparison": comparison, "record": record, "context_s": context_s,
            "incidents": incidents}


def _sc_waveform_chart(items: List[Dict[str, Any]], relative: bool, norm_mode: Optional[str]):
    """One panel per segment and channel: min/max envelope of the real samples, same seconds-per-pixel in every
    panel, the flagged span shaded, flagged boundaries as red rules, clipping guides at +/-0.999."""
    import altair as alt
    from services.audio import segment_comparison as SC

    span = max(it["audio"]["end_s"] - it["audio"]["start_s"] for it in items)
    panels, notes = [], []
    for it in items:
        au, seg = it["audio"], it["segment"]
        offset = au["start_s"] if relative else 0.0
        x0 = au["start_s"] - offset
        shown, _factor, note = SC.normalise_for_display(au["samples"], norm_mode)
        for env in SC.envelope(shown, au["sample_rate"], start_s=x0):
            df = pd.DataFrame({"t": env["t_start"], "min": env["min"], "max": env["max"]})
            x_enc = alt.X("t:Q", title=_SC_AXIS[1] if relative else _SC_AXIS[0],
                          scale=alt.Scale(domain=[x0, x0 + span], nice=False, zero=False))
            y_title = "Amplitude (display-normalised)" if norm_mode else "Amplitude (full scale)"
            y_enc = alt.Y("min:Q", title=y_title, scale=alt.Scale(domain=[-1.0, 1.0]))
            if env["raw"]:
                wave = alt.Chart(df).mark_line(color="#38bdf8", strokeWidth=1).encode(
                    x=x_enc, y=alt.Y("max:Q", title=y_title, scale=alt.Scale(domain=[-1.0, 1.0])))
            else:
                wave = alt.Chart(df).mark_area(color="#38bdf8", opacity=0.85, interpolate="step-after").encode(
                    x=x_enc, y=y_enc, y2="max:Q")
            layers = [wave]
            f0, f1 = seg["t_start"] - offset, seg["t_end"] - offset
            if not seg["is_boundary"]:
                layers.insert(0, alt.Chart(pd.DataFrame({"a": [f0], "b": [f1]})).mark_rect(
                    color="#f59e0b", opacity=0.18).encode(x="a:Q", x2="b:Q"))
            marks = sorted({round(f0, 6), round(f1, 6)})
            layers.append(alt.Chart(pd.DataFrame({"t": marks, "what": ["flagged" for _ in marks]})).mark_rule(
                color="#ef4444", strokeDash=[4, 3]).encode(x="t:Q", tooltip=["what:N", "t:Q"]))
            if not norm_mode:
                layers.append(alt.Chart(pd.DataFrame({"y": [-SC.CLIP_LEVEL, SC.CLIP_LEVEL]})).mark_rule(
                    color="#64748b", strokeDash=[2, 2]).encode(y="y:Q"))
            title = f"{it['role']} · {seg['source_name']} · channel {env['channel']} of {au['channels']}"
            panels.append(alt.layer(*layers).properties(height=140, title=title).configure_view(strokeWidth=0))
            notes.append(f"{it['role']} channel {env['channel']}: "
                         + ("every sample drawn" if env["raw"] else
                            f"each column is the true minimum and maximum of {env['bucket_samples']} consecutive "
                            f"samples at {au['sample_rate']} Hz") + (f". {note}" if norm_mode else "."))
    return panels, notes


def _sc_spectrogram_chart(items: List[Dict[str, Any]], relative: bool, channel: int):
    import altair as alt
    from services.audio import segment_comparison as SC

    span = max(it["audio"]["end_s"] - it["audio"]["start_s"] for it in items)
    cells_by_item = []
    for it in items:
        au = it["audio"]
        ch = min(channel, au["channels"]) - 1
        offset = au["start_s"] if relative else 0.0
        spec = SC.spectrogram(au["samples"][ch], au["sample_rate"], start_s=au["start_s"] - offset)
        cells_by_item.append((it, ch, pd.DataFrame(SC.spectrogram_cells(spec)), spec))
    lo = max(SC.DB_FLOOR, min(float(c["db"].min()) for _, _, c, _ in cells_by_item))
    panels = []
    for it, ch, cells, spec in cells_by_item:
        x0 = it["audio"]["start_s"] - (it["audio"]["start_s"] if relative else 0.0)
        panels.append(alt.Chart(cells).mark_rect().encode(
            x=alt.X("t0:Q", title=_SC_AXIS[1] if relative else _SC_AXIS[0],
                    scale=alt.Scale(domain=[x0, x0 + span], nice=False, zero=False)),
            x2="t1:Q", y=alt.Y("f0:Q", title="Frequency (Hz)"), y2="f1:Q",
            color=alt.Color("db:Q", title="dB re full scale", scale=alt.Scale(scheme="inferno", domain=[lo, 0.0])),
            tooltip=[alt.Tooltip("t0:Q", format=".3f"), alt.Tooltip("f0:Q", format=".0f"),
                     alt.Tooltip("db:Q", format=".1f")],
        ).properties(height=170,
                     title=f"{it['role']} · {it['segment']['source_name']} · channel {ch + 1} · "
                           f"{it['audio']['sample_rate']} Hz, FFT {spec['n_fft']}, hop {spec['hop']}"
        ).configure_view(strokeWidth=0))
    return panels


def _sc_show(res: Dict[str, Any], case_id: str, source_id: str, relative: bool, norm_mode: Optional[str]) -> None:
    import json as _json

    from services.audio import segment_comparison as SC

    items = res["items"]
    for inc in res.get("incidents", []):
        st.error(f"SHA-256 changed while the segments were read: integrity incident {inc}.")
    st.dataframe(pd.DataFrame([{
        "Segment": it["role"], "Recording": it["segment"]["source_name"], "Flag": it["segment"]["origin_title"],
        "Label": it["segment"]["label"],
        "Flagged": (f"at {_fmt_t(it['segment']['t_start'])}" if it["segment"]["is_boundary"] else
                    f"{_fmt_t(it['segment']['t_start'])} - {_fmt_t(it['segment']['t_end'])}"),
        "Window loaded": f"{_fmt_t(it['audio']['start_s'])} - {_fmt_t(it['audio']['end_s'])}"
                         + (" (recording ends)" if it["audio"]["truncated"] else ""),
        "Sample rate (Hz)": it["audio"]["sample_rate"], "Native rate (Hz)": it["audio"]["native_sample_rate"],
        "Resampled": it["audio"]["resample_method"] or "no",
        "Channels": f"{it['audio']['channels']} ({it['audio']['layout']})",
        "Codec": f"{it['audio']['codec']} ({'lossless' if it['audio']['lossless'] else 'lossy'})",
        "Original file": "unchanged (SHA-256 before = after)" if it["sha256_before"] and it["sha256_after"] == it["sha256_before"] else "CHANGED",
        "SHA-256": f"{it['sha256_after'][:16]}...",
    } for it in items]), width="stretch", hide_index=True)

    st.markdown("**Waveform**")
    panels, notes = _sc_waveform_chart(items, relative, norm_mode)
    for i, panel in enumerate(panels):
        st.altair_chart(panel, width="stretch", height=260, key=f"sc_wave_{case_id}_{source_id}_{i}")
    st.caption("Shaded: the flagged span. Red dashed lines: flagged times (a boundary has one line). Grey dashed "
               "lines: the clipping level (+/-0.999). Every panel uses the same seconds per pixel. " + " ".join(notes))

    st.markdown("**Measurements (raw samples)**")
    rows = []
    for it in items:
        for part in SC.region_stats(it["audio"], it["segment"]):
            for s in part["stats"]:
                rows.append({"Segment": it["role"], "Part": part["part"],
                             "From": _fmt_t(part["t_start"]), "To": _fmt_t(part["t_end"]), "Channel": s["channel"],
                             "Samples": s["n_samples"], "Peak dBFS": s.get("peak_dbfs"), "RMS dBFS": s.get("rms_dbfs"),
                             "Crest factor (dB)": s.get("crest_factor_db"),
                             "Clipped %": None if s.get("clipped_share") is None else round(100 * s["clipped_share"], 4),
                             "Digital zero %": None if s.get("digital_zero_share") is None
                             else round(100 * s["digital_zero_share"], 4),
                             "DC offset": s.get("dc_offset")})
    st.dataframe(pd.DataFrame(rows), width="stretch", hide_index=True)

    comp = res.get("comparison")
    if comp:
        st.markdown("**Comparison of the two loaded windows (B minus A)**")
        st.dataframe(pd.DataFrame([{"Channel": l["channel"], "RMS dBFS A": l["rms_dbfs_a"],
                                    "RMS dBFS B": l["rms_dbfs_b"], "RMS difference (dB)": l["rms_delta_db"],
                                    "Peak dBFS A": l["peak_dbfs_a"], "Peak dBFS B": l["peak_dbfs_b"],
                                    "Peak difference (dB)": l["peak_delta_db"]} for l in comp["levels"]]),
                     width="stretch", hide_index=True)
        if comp["sample_difference"] is not None:
            st.dataframe(pd.DataFrame([{"Channel": d["channel"], "Sample-identical": "identical" if d["identical"] else "not identical",
                                        "Differing samples": d["differing_samples"],
                                        "Largest difference": d["max_abs_difference"],
                                        "Difference RMS dBFS": d["difference_rms_dbfs"]}
                                       for d in comp["sample_difference"]]),
                         width="stretch", hide_index=True)
        else:
            st.caption(comp["sample_difference_refused"])
        st.caption(comp["note"])

    if st.toggle("Show spectrograms", key=f"sc_spec_{case_id}_{source_id}"):
        max_ch = max(it["audio"]["channels"] for it in items)
        ch = st.selectbox("Spectrogram channel", list(range(1, max_ch + 1)), key=f"sc_spec_ch_{case_id}_{source_id}")
        for i, panel in enumerate(_sc_spectrogram_chart(items, relative, int(ch))):
            st.altair_chart(panel, width="stretch", height=290, key=f"sc_specchart_{case_id}_{source_id}_{i}")
        st.caption("Linear-frequency STFT (Hann window) in dB relative to full scale, one shared colour scale for "
                   "every panel. Neighbouring frames and frequency bins are merged by their maximum for display.")

    for it in items:
        path = Path(it["audio"]["path"])
        if path.is_file():
            start = max(0, int(it["audio"]["start_s"]))
            st.audio(str(path), start_time=start)
            st.caption(f"Segment {it['role']}: the original {path.name} (read-only) from {start} s. Listen before "
                       "relying on any figure.")
    st.download_button("Download measurement record (JSON)",
                       _json.dumps(res["record"], indent=1, default=str).encode("utf-8"),
                       f"segment_comparison_{source_id}.json", "application/json", key=f"sc_dl_{case_id}_{source_id}")
    with st.expander("Limitations"):
        for line in SC.LIMITATIONS:
            st.markdown(f"- {line}")


def _render_segment_comparison(case_id: str, source_rec: Dict[str, Any], sources: List[Dict[str, Any]]) -> None:
    from services.audio import segment_comparison as SC

    source_id = source_rec["source_id"]
    st.subheader("Alerted segment inspection and comparison")
    st.caption(_SC_INTRO)
    if source_rec.get("modality") not in _SC_AUDIO_MODALITIES:
        st.caption("Select an audio recording or a CCTV file to inspect its audio.")
        return
    cands = _sc_candidates(case_id, source_rec)
    st.caption(f"{len(cands)} flagged segment(s) for this recording, from its acoustic events and its newest "
               "integrity examination. A manual time range is always available.")
    mode = st.radio("Inspection", list(SC.MODES), key=f"sc_mode_{case_id}_{source_id}", horizontal=True)
    seg_a = _sc_pick(case_id, source_rec, cands, f"sc_a_{case_id}_{source_id}", "Segment A (this recording)")
    picks: List[Any] = [("A", source_rec, seg_a)]
    if mode == SC.MODE_SAME:
        seg_b = _sc_pick(case_id, source_rec, cands, f"sc_b_{case_id}_{source_id}", "Segment B (same recording)",
                         default_id=(seg_a or {}).get("partner_segment_id"))
        picks.append(("B", source_rec, seg_b))
    elif mode == SC.MODE_OTHER:
        others = [s for s in sources if s["source_id"] != source_id and s.get("modality") in _SC_AUDIO_MODALITIES]
        if not others:
            st.info("No other audio or CCTV source is registered in this case.")
            return
        opts = {f"{s.get('source_name', 'Unknown')} ({s.get('modality')} - {s['source_id'][:8]})": s for s in others}
        other = opts[st.selectbox("Other source of this case (not a trusted reference)", list(opts),
                                  key=f"sc_b_src_{case_id}_{source_id}")]
        st.caption(SC.LIMITATIONS[2])
        seg_b = _sc_pick(case_id, other, _sc_candidates(case_id, other),
                         f"sc_b_{case_id}_{source_id}_{other['source_id']}", "Segment B (other case source)")
        picks.append(("B", other, seg_b))
    o1, o2, o3 = st.columns(3)
    with o1:
        context = st.number_input("Context before and after (s)", min_value=0.0, max_value=30.0,
                                  value=SC.DEFAULT_CONTEXT_S, step=0.25, key=f"sc_ctx_{case_id}_{source_id}")
    with o2:
        axis = st.radio("Time axis", _SC_AXIS, key=f"sc_axis_{case_id}_{source_id}")
    with o3:
        norm = st.selectbox("Waveform display", list(_SC_NORM), key=f"sc_norm_{case_id}_{source_id}")
    resample = False
    if mode != SC.MODE_SINGLE:
        resample = st.checkbox("If the sample rates differ, resample segment B to segment A's rate (explicit; "
                               "recorded with the result)", key=f"sc_resample_{case_id}_{source_id}")
    ready = all(seg is not None for _, _, seg in picks)
    rkey = f"sc_result_{case_id}_{source_id}"
    if st.button("Load segments", type="primary", key=f"sc_run_{case_id}_{source_id}", disabled=not ready):
        with st.spinner("Reading the segments (the originals are only read)..."):
            st.session_state[rkey] = _sc_load(case_id, mode, picks, float(context), resample)
    res = st.session_state.get(rkey)
    if not res:
        st.caption("Choose the segment(s) and press Load segments.")
        return
    if res.get("error"):
        st.error(res["error"])
        return
    st.caption(f"Loaded: {res['mode']}, context {res['context_s']} s. Change a choice above and load again to "
               "update; the time axis and display options apply immediately.")
    _sc_show(res, case_id, source_id, axis == _SC_AXIS[1], _SC_NORM[norm])


if __name__ == "__main__":
    render()

