"""TRACE-AI: Media Authenticity & Forensic Screening View.

Displays case-scoped Digital Forensics Core examination records from
`forensic_store` without legacy Integrity Score or CLEAN/VERIFIED claims.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List

import pandas as pd
import streamlit as st

from services.forensics.authenticity import compute_sha256, run_authenticity_audit
from services.forensics.findings import ASSESSMENT_LABELS, ASSESSMENT_MEANING
from storage import forensic_store
from ui import case_scope
from ui.state import active_investigation_id
from ui.theme import forensic_card, inject_theme, render_hero_header, render_html


def render() -> None:
    inject_theme()
    render_hero_header(
        "MEDIA AUTHENTICITY & FORENSIC SCREENING",
        "SHA-256 INTAKE INTEGRITY • CONTAINER PTS/DTS CONTINUITY • DIGITAL FORENSICS CORE",
        badge_text="FORENSIC SCREENING",
    )

    st.info(
        "Forensic principle: File integrity (SHA-256 unchanged since intake) does not prove source "
        "authenticity, and statistical anomalies indicate disruption or encoding shifts rather than "
        "conclusive proof of tampering. Use **Forensic Integrity** for full 11-test examination reports."
    )

    case_id = active_investigation_id()
    if not case_id:
        st.info("No active investigation selected. Select or create an investigation in Evidence Upload.")
        st.page_link("ui/pages/evidence_upload.py", label="Select or create investigation", icon=":material/folder_open:")
        return

    sources = case_scope.sources(case_id)
    video_sources = [
        s for s in sources
        if s.get("modality") == "CCTV" or str(s.get("file_path", "")).lower().endswith((".mp4", ".avi", ".mov", ".mkv"))
    ]

    if not video_sources:
        st.warning(f"No video evidence sources found for investigation `{case_id}`.")
        return

    col_ctrl1, col_ctrl2 = st.columns([3, 1])
    with col_ctrl1:
        source_options = {
            f"{s.get('source_name', 'Unknown')} ({s.get('camera_id', 'CAM')} - {s['source_id'][:8]})": s
            for s in video_sources
        }
        selected_label = st.selectbox(
            "Select Evidence Video File for Forensic Screening",
            list(source_options.keys()),
            key=f"ma_source_pick_{case_id}",
        )
        selected_source = source_options[selected_label]

    with col_ctrl2:
        st.write("")
        st.write("")
        run_audit_btn = st.button("Run Forensic Screening", type="primary", use_container_width=True, key=f"ma_run_btn_{case_id}")

    source_id = selected_source["source_id"]
    file_path = selected_source["file_path"]
    expected_sha = selected_source.get("sha256_hash") or ""

    if run_audit_btn:
        with st.spinner("Running Digital Forensics Core examination..."):
            try:
                res = run_authenticity_audit(
                    file_path,
                    source_id,
                    investigation_id=case_id,
                    expected_sha256=expected_sha or None,
                )
                st.success(f"Forensic screening complete: {res.get('status_label') or res.get('status')} (Hash: {res.get('hash_status', 'UNKNOWN')})")
                st.rerun()
            except Exception as e:
                st.error(f"Error during forensic screening: {e}")

    exams = [
        e for e in case_scope.examinations(case_id)
        if str(e.get("source_id") or "") == str(source_id)
        or (expected_sha and str(e.get("sha256_at_intake") or "") == str(expected_sha))
    ]
    if not exams:
        st.info("No Digital Forensics Core examination exists yet for this video. Click **Run Forensic Screening** above.")
        st.page_link("ui/pages/forensic_integrity.py", label="Open Forensic Integrity", icon=":material/verified_user:")
        return

    latest = exams[0]
    exam_id = latest["exam_id"]
    assessment = str(latest.get("overall_assessment") or latest.get("status") or "INCONCLUSIVE")
    status_label = ASSESSMENT_LABELS.get(assessment, assessment)
    hash_status = str(latest.get("hash_status") or "UNKNOWN")
    variant_map = {
        "NO_ANOMALY_FOUND": "success",
        "POTENTIAL_TAMPERING": "warning",
        "HIGH_CONCERN": "danger",
        "INCONCLUSIVE": "neutral",
    }
    status_variant = variant_map.get(assessment, "neutral")

    m1, m2, m3 = st.columns(3)
    m1.metric("Assessment", status_label)
    m2.metric("Intake SHA-256 Status", hash_status)
    m3.metric("Exam Status", str(latest.get("status") or "UNKNOWN"))

    if assessment in ASSESSMENT_MEANING:
        st.caption(ASSESSMENT_MEANING[assessment])

    file_sha256 = compute_sha256(file_path) if Path(file_path).exists() else "File not accessible"
    render_html(
        forensic_card(
            f"FILE FORENSIC PROVENANCE: {Path(file_path).name}",
            f"""
            <div style="font-family: monospace; font-size: 0.85rem; line-height: 1.6;">
                <div><b>SOURCE ID:</b> {source_id} &nbsp;|&nbsp; <b>EXAM ID:</b> {exam_id}</div>
                <div><b>EXAMINED AT:</b> {latest.get('completed_at') or latest.get('created_at')}</div>
                <div style="word-break: break-all; margin-top: 4px;"><b>CURRENT SHA-256:</b> <span style="color: #38bdf8;">{file_sha256}</span></div>
                <div style="margin-top: 6px; color: #cbd5e1;"><b>SUMMARY:</b> {latest.get('summary') or latest.get('reason') or 'See Forensic Integrity for full breakdown.'}</div>
            </div>
            """,
            badge_text=status_label,
            badge_type=status_variant,
        )
    )

    findings = forensic_store.findings_for_exam(exam_id) if hasattr(forensic_store, "findings_for_exam") else []
    if findings:
        st.subheader(f"Recorded Findings ({len(findings)})")
        rows: List[Dict[str, Any]] = []
        for f in findings:
            rows.append({
                "Test": f.get("test_key", ""),
                "Code": f.get("code", ""),
                "Strength": f.get("strength", ""),
                "Message": f.get("message", ""),
            })
        st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)

    st.page_link("ui/pages/forensic_integrity.py", label="Open Full Forensic Integrity Report", icon=":material/verified_user:")


if __name__ == "__main__":
    render()
