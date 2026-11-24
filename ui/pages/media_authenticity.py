"""TRACE-AI 2.0: Media Authenticity & Tampering Detection Workstation.

Court-grade digital forensics analysis for video integrity, frame discontinuities,
packet timestamp anomalies, and visual artifact proofs.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List

import pandas as pd
import streamlit as st

from services.forensics.authenticity import compute_sha256, run_authenticity_audit
from storage.db_manager import (
    get_all_sources,
    get_authenticity_anomalies,
    get_authenticity_reports,
)
from ui.theme import forensic_card, inject_theme, render_hero_header, status_badge, render_html


def render() -> None:
    inject_theme()
    render_hero_header(
        "MEDIA AUTHENTICITY & TAMPERING RADAR",
        "FRAME INTEGRITY • CONTAINER PTS/DTS CONTINUITY • COMPRESSION ANOMALY DETECTION",
        badge_text="FORENSIC INTEGRITY V2.0",
    )

    st.markdown(
        """
        > [!IMPORTANT]
        > **Forensic Advisory Principle**: Statistical anomalies (frame repetitions, compression jumps, PTS packet gaps)
        > indicate potential stream disruption or encoding shifts, but do **not** independently constitute conclusive legal proof
        > of malicious tampering. All findings require investigator verification.
        """
    )

    sources = get_all_sources()
    video_sources = [s for s in sources if s.get("modality") == "CCTV" or str(s.get("file_path", "")).lower().endswith((".mp4", ".avi", ".mov", ".mkv"))]

    if not video_sources:
        st.warning("⚠️ No video evidence sources found in database. Please upload CCTV evidence in the Ingestion module.")
        return

    col_ctrl1, col_ctrl2 = st.columns([3, 1])
    with col_ctrl1:
        source_options = {
            f"{s.get('source_name', 'Unknown')} ({s.get('camera_id', 'CAM')} - {s['source_id'][:8]})": s
            for s in video_sources
        }
        selected_label = st.selectbox("Select Evidence Video File for Forensic Audit", list(source_options.keys()))
        selected_source = source_options[selected_label]

    with col_ctrl2:
        st.write("")
        st.write("")
        run_audit_btn = st.button("⚡ Run Authenticity Audit", type="primary", use_container_width=True)

    source_id = selected_source["source_id"]
    file_path = selected_source["file_path"]

    # If run audit clicked
    if run_audit_btn:
        with st.spinner("Executing container demuxing, PTS continuity check, and frame Laplacian variance analysis..."):
            try:
                res = run_authenticity_audit(file_path, source_id)
                st.success(f"Forensic audit complete! Overall Integrity Score: {res['integrity_score']}/100 ({res['status']})")
                st.rerun()
            except Exception as e:
                st.error(f"Error during forensic authenticity analysis: {e}")

    # Check for existing reports
    existing_reports = get_authenticity_reports(source_id=source_id)

    if not existing_reports:
        st.info("ℹ️ No previous authenticity report exists for this video. Click **Run Authenticity Audit** above to initiate analysis.")
        return

    latest_report = existing_reports[0]
    report_id = latest_report["report_id"]
    anomaly_score = float(latest_report.get("anomaly_score", 0.0))
    integrity_score = round(max(0.0, min(100.0, (1.0 - anomaly_score) * 100.0)), 1)
    status_label = "CLEAN / VERIFIED" if integrity_score >= 85 else ("SUSPICIOUS" if integrity_score >= 60 else "HIGH ANOMALY RISK")
    status_variant = "success" if integrity_score >= 85 else ("warning" if integrity_score >= 60 else "danger")

    # Overview Metrics Row
    m1, m2, m3, m4, m5 = st.columns(5)
    with m1:
        st.metric("Integrity Score", f"{integrity_score}%", delta=f"{status_label}")
    with m2:
        st.metric("Duplicate Sequences", int(latest_report.get("duplicate_frames", 0)))
    with m3:
        st.metric("PTS Discontinuities", int(latest_report.get("pts_discontinuities", 0)))
    with m4:
        st.metric("Compression Shifts", int(latest_report.get("compression_shifts", 0)))
    with m5:
        st.metric("Frame Discontinuities", int(latest_report.get("motion_anomalies", 0)))

    # Provenance Dossier Card
    file_sha256 = compute_sha256(file_path) if Path(file_path).exists() else "File not accessible"
    render_html(
        forensic_card(
            f"FILE FORENSIC PROVENANCE: {Path(file_path).name}",
            f"""
            <div style="font-family: monospace; font-size: 0.85rem; line-height: 1.6;">
                <div><b>SOURCE ID:</b> {source_id} &nbsp;|&nbsp; <b>REPORT ID:</b> {report_id}</div>
                <div><b>AUDIT TIMESTAMP:</b> {latest_report.get('created_at')} &nbsp;|&nbsp; <b>TOTAL FRAMES:</b> {latest_report.get('total_frames')}</div>
                <div style="word-break: break-all; margin-top: 4px;"><b>SHA-256 HASH:</b> <span style="color: #38bdf8;">{file_sha256}</span></div>
                <div style="margin-top: 6px; color: #cbd5e1;"><b>EXECUTIVE SUMMARY:</b> {latest_report.get('summary')}</div>
            </div>
            """,
            badge_text=status_label,
            badge_type=status_variant,
        )
    )

    st.write("")

    # Load Anomaly Records
    anomalies = get_authenticity_anomalies(report_id)

    if not anomalies:
        st.success("✅ Zero anomalies detected. Video exhibits continuous container progression and natural temporal coherence.")
        return

    st.subheader(f"Frame-Level Anomaly Timeline ({len(anomalies)} Flagged Events)")

    # Filters
    fcol1, fcol2 = st.columns([2, 2])
    with fcol1:
        type_options = ["ALL"] + sorted(list({a["anomaly_type"] for a in anomalies}))
        selected_type = st.selectbox("Filter Anomaly Category", type_options)
    with fcol2:
        min_conf = st.slider("Minimum Confidence Threshold", 0.0, 1.0, 0.5, 0.05)

    filtered = [
        a for a in anomalies
        if (selected_type == "ALL" or a["anomaly_type"] == selected_type)
        and float(a.get("confidence", 0.0)) >= min_conf
    ]

    # Display Table
    table_data = []
    for a in filtered:
        table_data.append({
            "Anomaly ID": a["anomaly_id"],
            "Timestamp": f"{float(a['timestamp_sec']):.2f}s",
            "Frame": a["frame_idx"],
            "Anomaly Type": a["anomaly_type"],
            "Confidence": f"{float(a['confidence']) * 100:.0f}%",
            "Metric Delta": a["metric_value"],
            "Technical Explanation": a["explanation"],
            "Has Visual Proof": "📸 YES" if a.get("preview_path") and Path(a["preview_path"]).exists() else "NO",
        })

    st.dataframe(pd.DataFrame(table_data), use_container_width=True, hide_index=True)

    # Visual Proof Inspector
    proof_items = [a for a in filtered if a.get("preview_path") and Path(a["preview_path"]).exists()]
    if proof_items:
        st.subheader("Visual Proof & Difference Heatmaps")
        st.caption("Side-by-side comparison showing raw sampled frame and the computed absolute difference heatmap highlighting anomalous pixel shifts.")

        inspect_labels = [
            f"F:{p['frame_idx']} ({p['timestamp_sec']:.2f}s) - {p['anomaly_type']} [{p['anomaly_id']}]"
            for p in proof_items
        ]
        chosen_inspect = st.selectbox("Select Anomaly to Inspect Visual Proof", inspect_labels)
        chosen_idx = inspect_labels.index(chosen_inspect)
        chosen_item = proof_items[chosen_idx]

        vcol1, vcol2 = st.columns([3, 2])
        with vcol1:
            st.image(
                chosen_item["preview_path"],
                caption=f"Evidence Frame vs Difference Heatmap — Anomaly: {chosen_item['anomaly_type']}",
                use_container_width=True,
            )
        with vcol2:
            st.markdown(
                f"""
                ### Anomaly Forensic Breakdown
                - **Event ID**: `{chosen_item['anomaly_id']}`
                - **Timestamp in Stream**: `{chosen_item['timestamp_sec']:.3f}s` (Frame #{chosen_item['frame_idx']})
                - **Classification**: `{chosen_item['anomaly_type']}`
                - **Algorithm Confidence**: `{chosen_item['confidence'] * 100:.1f}%`
                - **Metric Value**: `{chosen_item['metric_value']}`
                - **Investigator Guidance**:
                  {chosen_item['explanation']}
                """
            )


if __name__ == "__main__":
    render()

