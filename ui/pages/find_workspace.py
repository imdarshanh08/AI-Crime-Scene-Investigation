"""TRACE-AI: FIND Workspace — Smart Home & Shop Object Finder.

Provides independent object tracking across HOME and SHOP environments:
- Environment Selection (HOME vs SHOP)
- Independent CCTV footage upload & management per environment
- Optional Reference Image upload for visual similarity matching
- Natural language query to object detection & ByteTrack tracking
- Chronological Appearance Timeline & Last Visible Appearance Callout
- Structured not-found state ("No matching detection found. Not seen since CCTV recording began.")
- Complete query & session association integrity
- Isolated FIND Evidence Graph
- Search History & Session Persistence
"""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Optional

import pandas as pd
import streamlit as st

logger = logging.getLogger(__name__)

from services.find.finder_engine import (
    build_find_evidence_graph,
    get_find_appearances,
    get_find_footage,
    get_find_searches,
    get_find_sessions,
    save_uploaded_find_video,
    save_uploaded_reference_image,
    search_object_in_video,
)
from services.protect.protect_engine import validate_and_open_image
from storage.db_manager import delete_find_footage, get_all_sources, get_find_footage_by_id
from ui.theme import forensic_card, inject_theme, render_hero_header, render_html, status_badge


def render_environment_selector() -> None:
    """Render the initial environment choice between HOME and SHOP."""
    render_html(
        """
        <div style="text-align: center; margin-bottom: 2rem;">
            <div style="font-family: 'JetBrains Mono', monospace; font-size: 0.82rem; color: #38bdf8; font-weight: 700; letter-spacing: 0.1em; text-transform: uppercase;">
                WORKSPACE 02 // OBJECT LOCALIZATION
            </div>
            <h2 style="font-family: 'JetBrains Mono', monospace; font-size: 2.2rem; font-weight: 800; color: #ffffff; margin-top: 4px;">
                FIND — SMART OBJECT FINDER
            </h2>
            <p style="color: #94a3b8; font-size: 0.95rem; max-width: 650px; margin: 0 auto;">
                Select your monitored physical environment to activate tuned detection categories, camera models, and search logs.
            </p>
        </div>
        """
    )

    c1, c2 = st.columns(2)

    with c1:
        render_html(
            forensic_card(
                "HOME ENVIRONMENT",
                """
                <div style="min-height: 140px; display: flex; flex-direction: column; justify-content: space-between;">
                    <div>
                        <div style="color: #38bdf8; font-weight: 700; font-size: 0.92rem; margin-bottom: 6px;">
                            🏠 Smart Home Object Finder
                        </div>
                        <p style="color: #cbd5e1; font-size: 0.85rem; line-height: 1.5; margin: 0;">
                            Locate misplaced household items: bike keys, mobile phones, TV remotes, spectacles, wallets, and bags using recorded domestic CCTV recordings.
                        </p>
                    </div>
                    <div style="margin-top: 10px; color: #34d399; font-family: monospace; font-size: 0.8rem; font-weight: 700;">
                        STATUS: ACTIVE & AVAILABLE
                    </div>
                </div>
                """,
                badge_text="HOME AVAILABLE",
                badge_type="success",
            )
        )
        if st.button("Enter HOME Environment", type="primary", use_container_width=True, key="btn_enter_home"):
            st.session_state["find_env"] = "HOME"
            st.rerun()

    with c2:
        render_html(
            forensic_card(
                "SHOP ENVIRONMENT",
                """
                <div style="min-height: 140px; display: flex; flex-direction: column; justify-content: space-between;">
                    <div>
                        <div style="color: #38bdf8; font-weight: 700; font-size: 0.92rem; margin-bottom: 6px;">
                            🛍️ Shop & Store Object Finder
                        </div>
                        <p style="color: #cbd5e1; font-size: 0.85rem; line-height: 1.5; margin: 0;">
                            Locate misplaced retail products, barcode scanners, shipment delivery boxes, equipment, tools, and store keys across retail CCTV streams.
                        </p>
                    </div>
                    <div style="margin-top: 10px; color: #34d399; font-family: monospace; font-size: 0.8rem; font-weight: 700;">
                        STATUS: ACTIVE & AVAILABLE
                    </div>
                </div>
                """,
                badge_text="SHOP AVAILABLE",
                badge_type="success",
            )
        )
        if st.button("Enter SHOP Environment", type="primary", use_container_width=True, key="btn_enter_shop"):
            st.session_state["find_env"] = "SHOP"
            st.rerun()


def _render_footage_forensic_status(footage_id: str, video_path: str, env: str) -> None:
    """Forensic status of the selected footage. Searching is never blocked; concerns are stated clearly."""
    from services.forensics import examination as FX
    from services.forensics.findings import ASSESSMENT_LABELS
    from storage import forensic_store

    exams = forensic_store.list_examinations(context="FIND", context_ref=footage_id)
    if exams.empty:
        st.caption("Forensic integrity: not yet examined (footage uploaded before automatic examination).")
        if st.button("Examine this footage now", key=f"fx_find_now_{footage_id}"):
            st.session_state[f"find_exam_ids_{env}"] = [FX.submit_file(video_path, "FIND", footage_id)]
            st.rerun()
        return
    ex = exams.iloc[0]
    if ex["status"] in ("QUEUED", "RUNNING"):
        st.caption(f"Forensic integrity: examination in progress ({ex['stage']}).")
        return
    label = ASSESSMENT_LABELS.get(ex["assessment"], ex["assessment"])
    if ex["hash_status"] == "MISMATCH":
        st.error("FILE INTEGRITY MISMATCH - file differs from its previously hashed version. Search results come from "
                 "a file that changed after intake.")
    if ex["assessment"] in ("POTENTIAL_TAMPERING", "HIGH_CONCERN"):
        st.warning(f"Forensic integrity: **{label}** ({int(ex['findings_count'] or 0)} indicator(s)). You can still "
                   "search, but results from the flagged time ranges may be unreliable. Open the forensic report "
                   "before relying on them.")
    elif ex["assessment"] == "INCONCLUSIVE":
        st.info(f"Forensic integrity: **{label}**. The file could not be fully examined.")
    else:
        st.success(f"Forensic integrity: **{label}** (does not prove authenticity).")
    if st.button("Open forensic report", key=f"fx_find_open_{footage_id}"):
        st.session_state[f"find_exam_ids_{env}"] = [ex["exam_id"]]
        st.rerun()


def render_find_dashboard(env: str) -> None:
    """Render the active FIND dashboard for HOME or SHOP."""
    default_camera_id = "CAM-HOME-01" if env == "HOME" else "CAM-SHOP-01"

    # Top control bar
    top_col1, top_col2, top_col3 = st.columns([3, 1, 1])
    with top_col1:
        render_hero_header(
            f"FIND WORKSPACE — {env} ENVIRONMENT",
            f"SMART {env} OBJECT SEARCH • INDEPENDENT FOOTAGE • LAST VISIBLE APPEARANCE",
            badge_text=f"{env} ACTIVE",
        )
    with top_col2:
        st.write("")
        if st.button("🔄 Switch Env", use_container_width=True, key=f"btn_switch_{env}"):
            st.session_state["find_env"] = None
            st.rerun()
    with top_col3:
        st.write("")
        if st.button("🏠 Platform Hub", use_container_width=True, key=f"btn_hub_{env}"):
            st.session_state["active_workspace"] = "LANDING"
            st.switch_page("ui/pages/landing.py")

    # -------------------------------------------------------------
    # SECTION 1: INDEPENDENT CCTV FOOTAGE UPLOAD & SELECTION
    # -------------------------------------------------------------
    st.write("")
    st.subheader(f"📹 {env} CCTV Footage Repository")

    # Upload sub-accordion
    with st.expander(f"📤 Upload New CCTV Footage for {env}", expanded=False):
        uploaded_video = st.file_uploader(
            f"Select CCTV Video File ({env})",
            type=["mp4", "avi", "mov", "mkv"],
            key=f"video_uploader_{env}",
            help=f"Upload recorded footage specifically for the {env} environment. Maximum recommended size: 500MB.",
        )
        cam_id_input = st.text_input(
            "Camera Channel Identifier",
            value=default_camera_id,
            key=f"cam_id_input_{env}",
        )
        if uploaded_video is not None:
            st.caption(f"Selected: **{uploaded_video.name}** ({uploaded_video.size / (1024*1024):.2f} MB)")
            if st.button("💾 Save Footage to Environment", type="primary", key=f"save_vid_{env}"):
                with st.spinner("Saving and indexing video file..."):
                    try:
                        record = save_uploaded_find_video(uploaded_video, environment=env, camera_id=cam_id_input)
                        st.session_state[f"active_footage_id_{env}"] = record["footage_id"]
                        if record.get("exam_id"):
                            st.session_state[f"find_exam_ids_{env}"] = [record["exam_id"]]
                        if f"select_footage_{env}" in st.session_state:
                            del st.session_state[f"select_footage_{env}"]
                        st.success(f"Video '{uploaded_video.name}' saved and registered with camera '{record.get('camera_id')}'!")
                        st.rerun()
                    except Exception as e:
                        st.error(f"Failed to save footage: {e}")

    if st.session_state.get(f"find_exam_ids_{env}"):
        from ui.views.forensic_check_view import render_integrity_panel

        render_integrity_panel(st.session_state[f"find_exam_ids_{env}"], key=f"find_{env}",
                               title="Forensic integrity check of the uploaded footage")

    # Available Footage in this environment
    env_footage = get_find_footage(env)
    general_sources = get_all_sources()

    selected_video_path: Optional[str] = None
    selected_source_id: str = f"SRC-{env}"
    selected_camera_id: str = default_camera_id
    selected_video_name: str = "Unknown Recording"

    if env_footage:
        f_options = {
            f"📹 [{f['footage_id']}] {f['filename']} ({f.get('camera_id', default_camera_id)} • {f['file_size_mb']:.1f} MB • {float(f.get('duration_sec', 0)):.1f}s)": f
            for f in env_footage
        }
        active_fid = st.session_state.get(f"active_footage_id_{env}")
        default_footage_idx = 0
        labels_list = list(f_options.keys())
        if active_fid:
            for idx, (lbl, f_rec) in enumerate(f_options.items()):
                if f_rec.get("footage_id") == active_fid:
                    default_footage_idx = idx
                    break

        chosen_f_label = st.selectbox(
            f"Select Monitored {env} CCTV Recording",
            labels_list,
            index=default_footage_idx,
            key=f"select_footage_{env}",
        )
        chosen_footage = f_options[chosen_f_label]
        selected_footage_id = chosen_footage["footage_id"]
        selected_video_name = chosen_footage["filename"]
        selected_video_path = chosen_footage["file_path"]
        selected_source_id = chosen_footage["footage_id"]
        selected_camera_id = chosen_footage.get("camera_id") or default_camera_id
        selected_duration = float(chosen_footage.get("duration_sec", 0.0))

        # Always keep active_footage_id in sync with user's current choice
        st.session_state[f"active_footage_id_{env}"] = selected_footage_id

        # STAGE 1 DIAGNOSTIC LOG: Selected dropdown footage ID and filename
        logger.info(
            f"[FIND INTEGRITY PIPELINE - STAGE 1/5] Selected Dropdown Footage ID: '{selected_footage_id}', "
            f"Filename: '{selected_video_name}', Duration: {selected_duration:.2f}s, Path: '{selected_video_path}'"
        )

        col_del1, col_del2 = st.columns([4, 1])
        with col_del1:
            _render_footage_forensic_status(selected_footage_id, selected_video_path, env)
        with col_del2:
            if st.button("🗑️ Remove Footage", key=f"del_footage_{chosen_footage['footage_id']}"):
                delete_find_footage(chosen_footage["footage_id"])
                if f"select_footage_{env}" in st.session_state:
                    del st.session_state[f"select_footage_{env}"]
                if f"active_footage_id_{env}" in st.session_state:
                    del st.session_state[f"active_footage_id_{env}"]
                st.info("Footage removed.")
                st.rerun()
    elif general_sources:
        st.info(f"ℹ️ No dedicated {env} recordings uploaded yet. Showing available surveillance feeds from system storage. You can upload dedicated footage above.")
        src_map = {
            f"📹 [{s['source_id'][:8]}] {s.get('source_name')} ({s.get('camera_id')})": s
            for s in general_sources
        }
        chosen_src_label = st.selectbox(f"Select Monitored CCTV Recording", list(src_map.keys()), key=f"select_gen_source_{env}")
        s = src_map[chosen_src_label]
        selected_footage_id = s["source_id"]
        selected_video_name = s.get("source_name", "Surveillance Feed")
        selected_video_path = s["file_path"]
        selected_source_id = s["source_id"]
        selected_camera_id = s.get("camera_id") or default_camera_id
        selected_duration = float(s.get("duration_seconds") or s.get("duration_sec", 0.0))
        st.session_state[f"active_footage_id_{env}"] = selected_footage_id

        logger.info(
            f"[FIND INTEGRITY PIPELINE - STAGE 1/5 (GENERAL)] Selected Dropdown Footage ID: '{selected_footage_id}', "
            f"Filename: '{selected_video_name}', Duration: {selected_duration:.2f}s"
        )
    else:
        st.warning("⚠️ No CCTV recordings available. Please upload a video file above to begin searching.")
        return

    st.divider()

    # -------------------------------------------------------------
    # SECTION 2: OPTIONAL REFERENCE IMAGE UPLOAD
    # -------------------------------------------------------------
    st.markdown("### 🖼️ Optional Reference Image")
    st.caption("Have a picture of the missing object? Upload it to improve the search.")

    ref_col1, ref_col2 = st.columns([3, 2])
    with ref_col1:
        uploaded_ref_img = st.file_uploader(
            "Upload Reference Photo (Optional)",
            type=["jpg", "jpeg", "png"],
            key=f"ref_img_uploader_{env}",
            help="Uploading an image allows visual similarity comparison against candidate detections, refining confidence scores.",
        )
    with ref_col2:
        stored_ref_path = st.session_state.get(f"find_ref_img_{env}")
        if uploaded_ref_img is not None:
            # Save reference image
            saved_ref_path = save_uploaded_reference_image(uploaded_ref_img, environment=env)
            st.session_state[f"find_ref_img_{env}"] = saved_ref_path
            stored_ref_path = saved_ref_path

        if stored_ref_path:
            is_valid, err, val_path = validate_and_open_image(stored_ref_path)
            if is_valid:
                st.image(val_path, caption="Active Reference Image", width=140)
                st.caption("ℹ️ *HSV color correlation is used as a secondary visual similarity signal to assist detection ranking, not a verified physical identity proof.*")
                if st.button("❌ Remove Reference Image", key=f"btn_clear_ref_{env}"):
                    st.session_state[f"find_ref_img_{env}"] = None
                    st.rerun()
            else:
                st.session_state[f"find_ref_img_{env}"] = None
                st.info("ℹ️ No reference photo provided. Search will use text-based neural classification.")
        else:
            st.info("ℹ️ No reference photo provided. Search will use text-based neural classification.")

    st.divider()

    # -------------------------------------------------------------
    # SECTION 3: SUBMIT NEW OBJECT SEARCH QUERY
    # -------------------------------------------------------------
    st.markdown("### 🔍 Submit New Object Search")
    suggestions = (
        ["bike keys", "chair", "mobile phone", "remote", "backpack", "wallet", "water bottle", "spectacles"]
        if env == "HOME"
        else ["barcode scanner", "delivery box", "product", "shop keys", "backpack", "laptop", "bottle"]
    )
    st.write(f"**Quick Search Suggestions for {env}:**")
    chip_cols = st.columns(len(suggestions))
    selected_query_chip = None
    for idx, chip in enumerate(suggestions):
        with chip_cols[idx]:
            if st.button(chip, key=f"chip_{env}_{chip}", use_container_width=True):
                selected_query_chip = chip
                st.session_state[f"current_find_query_{env}"] = chip

    q_col1, q_col2 = st.columns([3, 1])
    with q_col1:
        default_q = selected_query_chip or st.session_state.get(f"current_find_query_{env}", suggestions[0])
        search_query = st.text_input("Enter New Object Search Query", value=default_q, placeholder="e.g. Where were my bike keys last seen?", key=f"query_input_{env}")
        st.session_state[f"current_find_query_{env}"] = search_query
    with q_col2:
        st.write("")
        st.write("")
        run_search_btn = st.button("🔍 Find Object", type="primary", use_container_width=True, key=f"btn_run_search_{env}")

    if run_search_btn and selected_video_path:
        # STAGE 2 DIAGNOSTIC LOG: Submitted footage ID and filename
        logger.info(
            f"[FIND INTEGRITY PIPELINE - STAGE 2/5] Submitted Footage ID: '{selected_source_id}', "
            f"Filename: '{selected_video_name}', Camera: '{selected_camera_id}', Query: '{search_query}', Environment: '{env}'"
        )
        with st.spinner(f"Scanning {selected_video_name} (Camera: {selected_camera_id}) with YOLOv8 & ByteTrack for '{search_query}'..."):
            try:
                active_ref = st.session_state.get(f"find_ref_img_{env}")
                res = search_object_in_video(
                    video_path=selected_video_path,
                    source_video_id=selected_source_id,
                    camera_id=selected_camera_id,
                    search_query=search_query,
                    environment=env,
                    reference_image_path=active_ref,
                    footage_id=selected_source_id,
                    expected_filename=selected_video_name,
                    enforce_integrity=True,
                )
                # Ensure the newly created search is selected immediately
                st.session_state[f"active_find_search_id_{env}"] = res["search_id"]
                st.session_state[f"latest_search_res_{env}"] = res
                if f"select_session_{env}" in st.session_state:
                    del st.session_state[f"select_session_{env}"]

                if res["found"]:
                    st.success(f"Search completed! Found {res['total_appearances']} appearance(s) of '{search_query}' on {selected_camera_id}.")
                else:
                    st.warning(f"Search completed — '{search_query}' was not detected in this recording.")
                st.rerun()
            except Exception as e:
                st.error(f"Error executing object search: {e}")

    # -------------------------------------------------------------
    # SECTION 4: INSPECT SEARCH RESULT SESSIONS
    # -------------------------------------------------------------
    st.divider()
    searches = get_find_searches(environment=env, exclude_test=True)
    if not searches:
        st.info("ℹ️ No previous searches in this environment. Select a video and click **Find Object** above.")
        return

    st.subheader(f"📊 {env} Search Result Sessions")

    # Build options mapping
    search_options = {}
    search_id_to_label = {}
    for s in searches:
        label = f"[{s['search_id']}] '{s['target_object_query']}' ({s['total_appearances']} hits - {s['created_at']}) • {s.get('camera_id', default_camera_id)}"
        search_options[label] = s
        search_id_to_label[s["search_id"]] = label

    # Determine default index based on active_find_search_id
    active_id = st.session_state.get(f"active_find_search_id_{env}")
    default_idx = 0
    if active_id and active_id in search_id_to_label:
        target_label = search_id_to_label[active_id]
        labels_list = list(search_options.keys())
        if target_label in labels_list:
            default_idx = labels_list.index(target_label)

    inspect_label = st.selectbox(
        "Select Search Session to Inspect",
        list(search_options.keys()),
        index=default_idx,
        key=f"select_session_{env}",
    )
    current_search = search_options[inspect_label]
    search_id = current_search["search_id"]
    query_text = current_search["target_object_query"]
    session_camera_id = current_search.get("camera_id") or default_camera_id
    session_footage_id = current_search.get("footage_id") or current_search.get("source_video_id") or "UNKNOWN"

    # Retrieve exact footage metadata from database registry to guarantee provenance
    f_rec = get_find_footage_by_id(session_footage_id) if session_footage_id != "UNKNOWN" else None
    session_recording_name = (
        current_search.get("recording_name")
        or (f_rec.get("filename") if f_rec else None)
        or "Unknown Source Video"
    )
    session_duration = float(current_search.get("duration_sec") or (f_rec.get("duration_sec") if f_rec else 0.0))
    frames_analyzed = current_search.get("frames_analyzed", 0)
    frames_total = current_search.get("frames_total", 0)
    analysis_status = current_search.get("analysis_status", "COMPLETED")

    # Keep active search ID in sync with user selection
    st.session_state[f"active_find_search_id_{env}"] = search_id

    # Clearly distinguish between viewing this session vs current input text
    draft_query = st.session_state.get(f"current_find_query_{env}", "")
    if draft_query and draft_query.strip().lower() != query_text.strip().lower():
        st.info(
            f"ℹ️ Currently viewing completed session for **'{query_text}'** on **{session_camera_id}**. "
            f"(Draft query in the input box is *'{draft_query}'*. Click **Find Object** above if you want to execute a search for *'{draft_query}'*)."
        )

    # Render Active Session Header with full forensic provenance
    render_html(
        f"""
        <div style="background: rgba(13, 27, 51, 0.9); border: 1px solid rgba(56, 189, 248, 0.4); border-left: 5px solid #38bdf8; border-radius: 8px; padding: 12px 18px; margin: 12px 0 16px 0; box-shadow: 0 4px 16px rgba(0, 0, 0, 0.3);">
            <div style="display: flex; justify-content: space-between; align-items: center; margin-bottom: 6px;">
                <span style="font-family: 'JetBrains Mono', monospace; font-size: 0.84rem; color: #38bdf8; font-weight: 800; letter-spacing: 0.08em; text-transform: uppercase;">
                    ACTIVE INSPECTED SESSION: {search_id}
                </span>
                <span style="padding: 2px 8px; border-radius: 4px; background: rgba(56, 189, 248, 0.18); color: #7dd3fc; font-family: monospace; font-size: 0.75rem; font-weight: 700;">
                    STATUS: {analysis_status}
                </span>
            </div>
            <div style="display: grid; grid-template-columns: repeat(auto-fit, minmax(210px, 1fr)); gap: 8px 16px; font-size: 0.88rem; color: #f1f5f9; margin-top: 6px;">
                <div><b>SEARCH QUERY:</b> <span style="color: #ffffff; font-weight: 700;">"{query_text}"</span></div>
                <div><b>SOURCE FILENAME:</b> <span style="color: #cbd5e1; font-family: monospace;">{session_recording_name}</span></div>
                <div><b>FOOTAGE ID:</b> <span style="color: #94a3b8; font-family: monospace;">{session_footage_id}</span></div>
                <div><b>CAMERA CHANNEL:</b> <span style="font-family: monospace; color: #34d399; font-weight: 700;">{session_camera_id}</span></div>
                <div><b>ACTUAL DURATION:</b> <span style="color: #fbbf24; font-family: monospace;">{session_duration:.2f}s</span></div>
                <div><b>FRAMES ANALYSED:</b> <span style="color: #38bdf8; font-family: monospace;">{frames_analyzed} / {frames_total}</span></div>
            </div>
        </div>
        """
    )

    appearances = get_find_appearances(search_id)

    # -------------------------------------------------------------
    # RESULT CASE 1: OBJECT NOT DETECTED
    # -------------------------------------------------------------
    if not appearances or current_search.get("total_appearances", 0) == 0:
        analysis_status = current_search.get("analysis_status", "COMPLETED")
        is_complete = (analysis_status == "COMPLETED")

        not_seen_subtext = "Not seen since CCTV recording began." if is_complete else f"Analysis ended prematurely with status: {analysis_status}."

        render_html(
            f"""
            <div style="padding: 1.5rem; background: linear-gradient(135deg, rgba(239, 68, 68, 0.12) 0%, rgba(13, 23, 42, 0.95) 100%); border: 1px solid #ef4444; border-radius: 12px; margin-bottom: 1.5rem; box-shadow: 0 4px 20px rgba(239, 68, 68, 0.15);">
                <div style="display: flex; justify-content: space-between; align-items: center; margin-bottom: 8px;">
                    <span style="font-family: 'JetBrains Mono', monospace; font-size: 0.95rem; font-weight: 800; color: #ef4444; letter-spacing: 0.1em; text-transform: uppercase;">
                        ⚠️ OBJECT NOT DETECTED
                    </span>
                    <span style="padding: 3px 10px; border-radius: 4px; background: rgba(239, 68, 68, 0.25); color: #fca5a5; font-family: monospace; font-size: 0.78rem; font-weight: 700;">
                        0 DETECTIONS
                    </span>
                </div>
                <div style="font-family: 'JetBrains Mono', monospace; font-size: 1.12rem; font-weight: 700; color: #ffffff; margin-bottom: 8px;">
                    No matching detection was found in the analysed CCTV footage. {not_seen_subtext}
                </div>
                <div style="color: #cbd5e1; font-size: 0.86rem; line-height: 1.6;">
                    <div><b>RECORDING AUDITED:</b> <span style="font-family: monospace; color: #38bdf8;">{session_recording_name}</span></div>
                    <div><b>FOOTAGE ID:</b> <span style="font-family: monospace; color: #94a3b8;">{session_footage_id}</span></div>
                    <div><b>CAMERA CHANNEL:</b> <span style="font-family: monospace; color: #34d399;">{session_camera_id}</span></div>
                    <div><b>TIMEFRAME ANALYSED:</b> {float(current_search.get('start_sec', 0.0)):.2f}s to {float(current_search.get('end_sec', 0.0)):.2f}s (Duration: {session_duration:.2f}s)</div>
                    <div><b>FRAMES ANALYSED:</b> {frames_analyzed} / {frames_total} (Skipped: {current_search.get('frames_skipped', 0)})</div>
                    <div><b>ANALYSIS STATUS:</b> <span style="font-family: monospace; font-weight: 700;">{analysis_status}</span></div>
                </div>
                <div style="margin-top: 10px; padding-top: 8px; border-top: 1px solid rgba(239,68,68,0.2); color: #94a3b8; font-size: 0.82rem;">
                    💡 <b>Forensic Guidance</b>: Zero detections indicate that no visual features matching the detector's classification thresholds were identified. This does not confirm physical absence of the object prior to recording or in occluded areas. Check adjacent camera feeds or verify if the object was placed before the recording started.
                </div>
            </div>
            """
        )
        return

    # -------------------------------------------------------------
    # RESULT CASE 2: OBJECT FOUND & TRACKED
    # -------------------------------------------------------------
    # Sort chronologically to guarantee latest detection is true latest
    appearances.sort(key=lambda x: float(x.get("timestamp_sec", 0.0)))
    last_app = appearances[-1]

    render_html(
        f"""
        <div style="padding: 1.4rem; background: linear-gradient(135deg, rgba(16, 185, 129, 0.15) 0%, rgba(13, 23, 42, 0.95) 100%); border: 1px solid #10b981; border-radius: 12px; box-shadow: 0 4px 20px rgba(16, 185, 129, 0.2); margin-bottom: 1.5rem;">
            <div style="display: flex; justify-content: space-between; align-items: center; margin-bottom: 8px;">
                <span style="font-family: 'JetBrains Mono', monospace; font-size: 0.95rem; font-weight: 800; color: #34d399; letter-spacing: 0.1em; text-transform: uppercase;">
                    🎯 OBJECT FOUND — {query_text.upper()}
                </span>
                <span style="padding: 3px 10px; border-radius: 4px; background: rgba(16, 185, 129, 0.25); color: #6ee7b7; font-family: monospace; font-size: 0.78rem; font-weight: 700;">
                    LAST SIGHTING: {float(last_app['timestamp_sec']):.2f}s
                </span>
            </div>
            <div style="font-family: 'JetBrains Mono', monospace; font-size: 1.15rem; font-weight: 700; color: #ffffff;">
                Last seen at {float(last_app['timestamp_sec']):.2f}s on Camera {last_app.get('camera_id', session_camera_id)} (Track: {last_app['tracking_id']})
            </div>
            <div style="margin-top: 8px; color: #cbd5e1; font-size: 0.84rem; line-height: 1.5;">
                <b>RECORDING:</b> {session_recording_name} &nbsp;|&nbsp; <b>FOOTAGE ID:</b> <span style="font-family: monospace; color: #94a3b8;">{session_footage_id}</span> &nbsp;|&nbsp; <b>CAMERA:</b> <span style="font-family: monospace; color: #34d399;">{session_camera_id}</span> &nbsp;|&nbsp; <b>FIRST SEEN:</b> {float(current_search['first_seen_sec'] or 0):.2f}s &nbsp;|&nbsp; <b>TOTAL SIGHTINGS:</b> {len(appearances)}
            </div>
            <div style="margin-top: 8px; color: #94a3b8; font-size: 0.82rem; line-height: 1.5;">
                ⚠️ <b>Forensic Boundary Notice</b>: An object's last visible appearance indicates where it was last detected by this camera. It does <b>not</b> guarantee the object remains at this spot or that it was taken; it simply records the final moment it was within optical view.
            </div>
        </div>
        """
    )

    # Latest Crop Display & Metrics
    t_col1, t_col2 = st.columns([1, 2])
    with t_col1:
        crop_p = last_app.get("crop_path")
        is_val_crop, crop_err, valid_crop_p = validate_and_open_image(crop_p)
        if is_val_crop:
            st.image(valid_crop_p, caption=f"Latest Sighting Crop ({last_app['object_class']} @ {float(last_app['timestamp_sec']):.2f}s)", width=260)
        else:
            render_html(
                """
                <div style="background: rgba(15,23,42,0.6); border: 1px dashed rgba(148,163,184,0.3); border-radius: 6px; padding: 18px; text-align: center; color: #94a3b8; font-size: 0.82rem;">
                    📷 Snapshot unavailable — image could not be verified.
                </div>
                """
            )
    with t_col2:
        m1, m2, m3 = st.columns(3)
        with m1:
            st.metric("Total Sightings", len(appearances))
        with m2:
            st.metric("First Seen", f"{float(current_search['first_seen_sec'] or 0):.2f}s")
        with m3:
            st.metric("Last Seen", f"{float(current_search['last_seen_sec'] or 0):.2f}s")

        st.write("")
        st.write(f"**Target Class:** `{last_app['object_class']}`")
        st.write(f"**Detector Confidence:** `{float(last_app['confidence'])*100:.1f}%`")
        st.write(f"**ByteTrack ID:** `{last_app['tracking_id']}`")
        st.write(f"**Verified Camera ID:** `{last_app.get('camera_id', session_camera_id)}`")

    # Chronological Appearance Timeline
    st.write("")
    st.subheader(f"⏱️ Chronological Sighting Timeline ({len(appearances)} Detections)")
    app_table = []
    for a in appearances:
        is_last = int(a.get("is_last_appearance", 0)) == 1
        app_table.append({
            "Appearance ID": a["appearance_id"],
            "Timestamp": f"{float(a['timestamp_sec']):.2f}s",
            "Frame": a["frame_idx"],
            "Camera": a.get("camera_id", session_camera_id),
            "Class": a["object_class"],
            "Confidence": f"{float(a['confidence'])*100:.1f}%",
            "Tracking ID": a["tracking_id"],
            "Status": "🚨 LAST SEEN" if is_last else "Observed",
        })
    st.dataframe(pd.DataFrame(app_table), use_container_width=True, hide_index=True)

    # Dedicated Isolated FIND Evidence Graph
    st.write("")
    st.subheader("🔍 Isolated FIND Object Graph")
    st.caption("Network diagram representing detection events strictly for the selected object search.")
    G = build_find_evidence_graph(search_id)
    if G.number_of_nodes() > 0:
        graph_stats_col1, graph_stats_col2 = st.columns([1, 3])
        with graph_stats_col1:
            render_html(
                f"""
                <div style="background: rgba(13,23,42,0.8); border: 1px solid rgba(56,189,248,0.2); border-radius: 8px; padding: 12px; font-size: 0.84rem; line-height: 1.6;">
                    <div><b>TARGET:</b> <span style="color: #38bdf8;">{query_text}</span></div>
                    <div><b>CAMERA:</b> {session_camera_id}</div>
                    <div><b>GRAPH NODES:</b> {G.number_of_nodes()}</div>
                    <div><b>GRAPH EDGES:</b> {G.number_of_edges()}</div>
                    <div><b>ISOLATION:</b> <span style="color: #34d399;">Strict</span></div>
                </div>
                """
            )
        with graph_stats_col2:
            node_labels = [f"{n} ({G.nodes[n].get('label', '')})" for n in G.nodes()]
            st.write("**Connected Detection Nodes:**")
            st.code("\n".join(node_labels[:12]), language="text")


def render() -> None:
    inject_theme()
    current_env = st.session_state.get("find_env")
    if not current_env:
        render_environment_selector()
    else:
        render_find_dashboard(current_env)


if __name__ == "__main__":
    render()
