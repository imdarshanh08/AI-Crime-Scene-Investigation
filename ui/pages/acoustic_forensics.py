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
    get_all_sources,
    update_acoustic_event_review,
)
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

    sources = get_all_sources()
    if not sources:
        st.warning("⚠️ No evidence sources registered. Please upload media in the Ingestion module.")
        return

    col1, col2 = st.columns([3, 1])
    with col1:
        source_map = {
            f"{s.get('source_name', 'Unknown')} ({s.get('modality', 'Media')} - {s['source_id'][:8]})": s
            for s in sources
        }
        chosen_label = st.selectbox("Select Evidence File for Acoustic Forensics", list(source_map.keys()))
        source_rec = source_map[chosen_label]

    with col2:
        st.write("")
        st.write("")
        run_btn = st.button("⚡ Analyze Acoustics", type="primary", use_container_width=True)

    source_id = source_rec["source_id"]
    file_path = source_rec["file_path"]

    if run_btn:
        with st.spinner("Extracting 16kHz audio stream, computing Mel-Spectrogram, and identifying transients..."):
            try:
                res = run_acoustic_forensic_audit(file_path, source_id)
                if not res.get("has_audio"):
                    st.warning("⚠️ Selected evidence file contains no decodeable audio stream (silent CCTV feed).")
                else:
                    st.success(f"Acoustic analysis complete! Detected {res['events_detected']} sound events.")
                    st.rerun()
            except Exception as e:
                st.error(f"Error executing acoustic analysis: {e}")

    # Load existing acoustic events
    events = get_acoustic_events(source_id=source_id)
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
    rows = []
    for e in events:
        rows.append({
            "Event ID": e["event_id"],
            "Time Interval": f"{float(e['start_sec']):.2f}s - {float(e['end_sec']):.2f}s",
            "Duration": f"{float(e['end_sec']) - float(e['start_sec']):.2f}s",
            "Classification": e["event_label"],
            "Confidence": f"{float(e['confidence']) * 100:.0f}%",
            "Is Impulse": "⚡ YES" if int(e.get("is_impulse", 0)) == 1 else "NO",
            "Spectral Characteristics": e.get("spectral_summary", ""),
            "Review Status": e.get("review_status", "Pending"),
        })

    st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)

    # Human-In-The-Loop Review Module
    st.write("")
    st.subheader("Investigator Review & Annotation Station")
    st.caption("Review automated acoustic detections, assign court-admissible status, or attach forensic notes.")

    event_ids = [e["event_id"] for e in events]
    selected_event_id = st.selectbox("Select Event ID to Review", event_ids)
    curr_event = next(e for e in events if e["event_id"] == selected_event_id)

    rc1, rc2, rc3 = st.columns([2, 1, 1])
    with rc1:
        st.markdown(
            f"""
            **Event Details**: `{curr_event['event_id']}`  
            - **Classification**: `{curr_event['event_label']}` (Confidence: {float(curr_event['confidence'])*100:.0f}%)  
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
        )
    with rc3:
        notes_input = st.text_input("Investigator Notes", value=curr_event.get("reviewer_notes", "") or "")
        st.write("")
        if st.button("💾 Save Verdict", use_container_width=True):
            update_acoustic_event_review(selected_event_id, status_choice, notes_input)
            st.success(f"Updated verdict for {selected_event_id} to '{status_choice}'!")
            st.rerun()


if __name__ == "__main__":
    render()

