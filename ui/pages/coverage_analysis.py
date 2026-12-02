"""TRACE-AI 2.0: Camera Blind-Spot & Evidence Gap Analyzer Workstation.

Forensic surveillance coverage auditing, recording continuity inspection,
and inter-camera unobserved transit gap analysis.
"""

from __future__ import annotations

import html

import altair as alt
import pandas as pd
import streamlit as st

from services.forensics.coverage_analyzer import coverage_timeline, run_coverage_gap_audit
from storage.db_manager import get_coverage_gaps
from ui import case_scope
from ui.state import active_investigation_id
from ui.theme import forensic_card, inject_theme, render_hero_header, render_html


def render() -> None:
    inject_theme()
    render_hero_header(
        "CAMERA BLIND-SPOT & EVIDENCE GAP RADAR",
        "RECORDING CONTINUITY • SURVEILLANCE COVERAGE AUDIT • UNOBSERVED TRANSIT GAPS",
        badge_text="SURVEILLANCE RADAR V2.0",
    )

    st.markdown(
        """
        > [!IMPORTANT]
        > **Forensic Coverage Guideline**: This analyzer calculates strictly empirical continuity gaps based on recorded
        > timestamps and tracking handover intervals. It **does not fabricate or assume** physical camera geometry
        > or coverage when spatial calibration data is absent.
        """
    )

    case_id = active_investigation_id()
    if not case_id:
        st.info("No active investigation selected. Select or create an investigation in Evidence Upload.")
        st.page_link("ui/pages/evidence_upload.py", label="Select or create investigation", icon=":material/folder_open:")
        return

    sources = case_scope.sources(case_id)
    col_btn1, col_btn2 = st.columns([3, 1])
    with col_btn1:
        st.write(f"Scan CCTV feeds and tracking trajectories in case `{case_id}` for blind spots, stream interruptions, and unobserved intervals.")
        if sources:
            st.caption("Sources in audit scope: " + ", ".join(f"{s.get('camera_id', '?')} ({s.get('source_name', s['source_id'])})" for s in sources))
    with col_btn2:
        if st.button("⚡ Audit Coverage Gaps", type="primary", use_container_width=True, key=f"btn_audit_coverage_{case_id}"):
            with st.spinner("Analyzing camera timelines, packet continuity, and inter-camera handovers..."):
                try:
                    res = run_coverage_gap_audit(investigation_id=case_id)
                    st.success(f"Audit complete! Identified {res['total_gaps']} coverage gaps across {len(res['camera_stats'])} cameras ({res['total_sources']} source(s)).")
                    st.rerun()
                except ValueError as e:
                    st.error(str(e))

    gaps = get_coverage_gaps(investigation_id=case_id)

    st.subheader("Recording coverage across cameras")
    tl = coverage_timeline(sources)
    if not tl["assessable"]:
        st.info("No CCTV recording has a verified start time, so coverage across cameras cannot be placed on a clock. "
                "Enter start times in Settings > Evidence sources.")
    else:
        w = pd.DataFrame([{"Camera": x["camera_id"], "Recording": x["source_name"], "start": x["start"], "end": x["end"]}
                          for x in tl["windows"]])
        chart = alt.Chart(w).mark_bar(height=16, cornerRadius=3, color="#3987e5").encode(
            x=alt.X("start:T", title="Wall-clock time"), x2="end:T", y=alt.Y("Camera:N", title=None),
            tooltip=["Camera", "Recording", alt.Tooltip("start:T", format="%H:%M:%S"),
                     alt.Tooltip("end:T", format="%H:%M:%S")])
        layers = chart
        if tl["uncovered"]:
            u = pd.DataFrame(tl["uncovered"])
            layers = alt.Chart(u).mark_rect(color="#ef4444", opacity=0.18).encode(
                x="start:T", x2="end:T", tooltip=[alt.Tooltip("seconds:Q", title="Seconds with no camera recording")]
            ) + chart
        st.altair_chart(layers.properties(height=40 + 26 * w["Camera"].nunique()).configure_view(strokeWidth=0)
                        .configure(background="transparent")
                        .configure_axis(labelColor="#94a3b8", titleColor="#94a3b8", gridColor="#1f2c42"),
                        width="stretch")
        un = sum(x["seconds"] for x in tl["uncovered"])
        st.caption(f"Bars = verified recording windows; red bands = periods when no camera was recording "
                   f"({un:.0f} s in total, {len(tl['uncovered'])} period(s)); {len(tl['overlaps'])} overlap(s). "
                   "Only recordings with a verified start time are placed on the clock.")

    # High-level Surveillance Summary
    cams = {s.get("camera_id", "CAM-01") for s in sources}
    high_sev_gaps = [g for g in gaps if g.get("severity") in ("HIGH", "CRITICAL")]

    m1, m2, m3, m4 = st.columns(4)
    with m1:
        st.metric("Monitored Cameras", len(cams))
    with m2:
        st.metric("Total Video Feeds", len(sources))
    with m3:
        st.metric("Coverage Gaps Flagged", len(gaps))
    with m4:
        st.metric("High-Risk Blind Spots", len(high_sev_gaps))

    st.write("")

    if not gaps:
        st.info("ℹ️ No coverage gaps currently registered. Click **Audit Coverage Gaps** above to analyze case evidence.")
        return

    # Gap Table
    st.subheader(f"Identified Surveillance Blind Spots & Interruption Intervals ({len(gaps)})")

    table_rows = []
    for g in gaps:
        start_t = float(g.get("start_sec", 0.0))
        end_t = float(g.get("end_sec", 0.0))
        dur_t = max(0.0, end_t - start_t)
        table_rows.append({
            "Gap ID": g.get("gap_id"),
            "Camera / Transition": g.get("camera_id"),
            "Interval": f"{start_t:.2f}s - {end_t:.2f}s",
            "Unobserved Duration": f"{dur_t:.2f}s",
            "Gap Classification": g.get("gap_type"),
            "Severity": g.get("severity", "LOW"),
            "Investigative Impact": g.get("explanation"),
        })

    st.dataframe(pd.DataFrame(table_rows), use_container_width=True, hide_index=True)

    st.write("")
    st.subheader("Investigative Continuity Assessment")

    for g in gaps:
        sev = g.get("severity", "LOW")
        variant = "danger" if sev in ("HIGH", "CRITICAL") else ("warning" if sev == "MEDIUM" else "neutral")
        render_html(
            forensic_card(
                html.escape(f"EVIDENCE GAP: {g.get('gap_id')} [{g.get('camera_id')}]"),
                f"""
                <div style="font-family: monospace; font-size: 0.86rem; line-height: 1.6;">
                    <div><b>INTERVAL:</b> {float(g.get('start_sec', 0.0)):.2f}s &rarr; {float(g.get('end_sec', 0.0)):.2f}s</div>
                    <div><b>CLASSIFICATION:</b> {html.escape(str(g.get('gap_type')))} &nbsp;|&nbsp; <b>SEVERITY:</b> {html.escape(str(sev))}</div>
                    <div style="margin-top: 6px; color: #cbd5e1;"><b>FORENSIC NOTE:</b> {html.escape(str(g.get('explanation')))}</div>
                    <div style="margin-top: 8px; color: #38bdf8; font-weight: 600;">
                        ACTION REQUIRED: Verify secondary evidence (e.g. badge swipe logs, cell site records, witness statements) for this unobserved window.
                    </div>
                </div>
                """,
                badge_text=sev,
                badge_type=variant,
            )
        )


if __name__ == "__main__":
    render()

