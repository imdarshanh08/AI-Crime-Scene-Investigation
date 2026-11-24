"""TRACE-AI 2.0: Camera Blind-Spot & Evidence Gap Analyzer Workstation.

Forensic surveillance coverage auditing, recording continuity inspection,
and inter-camera unobserved transit gap analysis.
"""

from __future__ import annotations

import pandas as pd
import streamlit as st

from services.forensics.coverage_analyzer import run_coverage_gap_audit
from storage.db_manager import get_all_sources, get_coverage_gaps
from ui.theme import forensic_card, inject_theme, render_hero_header, render_html, status_badge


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

    col_btn1, col_btn2 = st.columns([3, 1])
    with col_btn1:
        st.write("Scan all registered CCTV feeds and tracking trajectories for blind spots, stream interruptions, and unobserved intervals.")
    with col_btn2:
        if st.button("⚡ Audit Coverage Gaps", type="primary", use_container_width=True):
            with st.spinner("Analyzing camera timelines, packet continuity, and inter-camera handovers..."):
                res = run_coverage_gap_audit()
                st.success(f"Audit complete! Identified {res['total_gaps']} coverage gaps across {len(res['camera_stats'])} cameras.")
                st.rerun()

    gaps = get_coverage_gaps()
    sources = get_all_sources()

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
                f"EVIDENCE GAP: {g.get('gap_id')} [{g.get('camera_id')}]",
                f"""
                <div style="font-family: monospace; font-size: 0.86rem; line-height: 1.6;">
                    <div><b>INTERVAL:</b> {float(g.get('start_sec', 0.0)):.2f}s &rarr; {float(g.get('end_sec', 0.0)):.2f}s</div>
                    <div><b>CLASSIFICATION:</b> {g.get('gap_type')} &nbsp;|&nbsp; <b>SEVERITY:</b> {sev}</div>
                    <div style="margin-top: 6px; color: #cbd5e1;"><b>FORENSIC NOTE:</b> {g.get('explanation')}</div>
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

