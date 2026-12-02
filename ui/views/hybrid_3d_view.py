"""Hybrid 3D Incident Reconstruction View (CCTV + Text Narrative + Voice Dictation).

Integrates into INVESTIGATE -> Incident Reconstruction while preserving all existing tabs.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any, Dict, List

import pandas as pd
import streamlit as st

from core.config import AUDIO_TYPES, OUTPUT_DIR
from services.reconstruction.blender_scene_compiler import (
    compile_reconstruction_to_glb,
    get_compiled_scene_path,
)
from services.reconstruction.cctv_spatial_extractor import extract_cctv_3d_events
from services.reconstruction.event_schema import EPISTEMIC_HYPOTHETICAL, SOURCE_TEXT, SOURCE_VOICE
from services.reconstruction.hybrid_correlator import (
    merge_and_detect_conflicts,
    save_reconstruction_session,
)
from services.reconstruction.narrative_parser import parse_narrative_to_events
from services.reconstruction.scene_builder import SCENE_TYPES, build_scene_config, resolve_location_coords
from services.reconstruction.voice_input import save_and_transcribe_voice_narrative
from storage import db_manager
from ui import case_scope
from ui.components_3d.detroit_viewer import render_detroit_3d_viewer
from ui.state import active_investigation_id

# Shown as grey placeholder text only; it is never stored or used as input.
EXAMPLE_NARRATIVE = ("At approximately 10:30 PM, a person entered the room through the rear entrance. "
                     "They approached the table, picked up a red backpack and left through the main door.")


def _store_case_choice(inv_map: dict) -> None:
    case_id = inv_map.get(st.session_state.get("h3d_case_pick"))
    if case_id:
        st.session_state["active_investigation_id"] = case_id
    else:
        st.session_state.pop("active_investigation_id", None)


def _review(event_id: str, recon_id: str, action: str, note: str, case_id: str) -> None:
    try:
        db_manager.review_hybrid_event(event_id, recon_id, action, note, investigation_id=case_id)
    except ValueError as exc:
        st.error(str(exc))
        return
    st.rerun()


def _render_evidence_preview(ev: Dict[str, Any], case_id: str) -> None:
    """Display linked original evidence (CCTV frame/clip, camera, timestamp, audio)."""
    src_ref = str(ev.get("source_ref") or "")
    ev_id = str(ev.get("evidence_id") or "")
    cam_id = str(ev.get("camera_id") or "")

    st.markdown(f"**Linked Evidence & Provenance — `{ev['event_id']}`**")
    c1, c2, c3 = st.columns(3)
    c1.metric("Epistemic Category", ev.get("epistemic_status", "HYPOTHETICAL"))
    c2.metric("Source Type", ev.get("source_type", "HYBRID"))
    c3.metric("Review Status", ev.get("review_status", "Pending"))

    st.caption(
        f"**Time:** {ev.get('time_label') or str(ev.get('timestamp_sec', 0)) + 's'} · "
        f"**Camera:** {cam_id or 'N/A'} · **Entity:** {ev.get('entity_label')} · "
        f"**Location:** {ev.get('location')}"
    )
    if ev.get("uncertainty_reason"):
        st.info(f"Uncertainty / Provenance Note: {ev['uncertainty_reason']}")

    if src_ref and Path(src_ref).is_file() and src_ref.lower().endswith((".jpg", ".jpeg", ".png", ".webp")):
        st.image(src_ref, caption=f"Observed Evidence Frame ({cam_id} @ {ev.get('time_label')})", width=360)
    elif src_ref:
        st.code(f"Source Reference: {src_ref}", language=None)

    # Check if any audio transcript overlaps near this timestamp
    if cam_id:
        aud_df = case_scope.observations(case_id, "Audio")
        if not aud_df.empty:
            t0 = float(ev.get("timestamp_sec", 0.0))
            ts_col = "Timestamp (seconds)" if "Timestamp (seconds)" in aud_df.columns else "Timestamp Seconds"
            near = aud_df[
                (aud_df["Camera ID"].astype(str).str.contains(cam_id, na=False))
                | ((aud_df[ts_col] - t0).abs() <= 5.0)
            ]
            if not near.empty:
                st.markdown("**Associated Audio Transcript(s) Near Timestamp**")
                st.dataframe(
                    near[["Camera ID", "Timestamp", "Detected Language", "Original Transcript", "English Translation"]].head(3),
                    hide_index=True,
                    width="stretch",
                )


def render_hybrid_3d_reconstruction() -> None:
    st.markdown(
        "Transform **CCTV footage**, **written incident narratives**, **voice dictation**, or a **hybrid combination** "
        "into a Blender-compiled interactive 3D forensic reconstruction. Every event retains its source reference and epistemic status "
        "(**OBSERVED**, **INFERRED**, or **HYPOTHETICAL**)."
    )

    # Active Investigation Case Selector (strictly isolates case evidence from test/demo files)
    invs = db_manager.get_investigations()
    inv_map = {f"{i['investigation_id']} — {i['title']}": i["investigation_id"] for i in invs}
    inv_labels = list(inv_map.keys())
    active_case_id = active_investigation_id()
    if inv_labels:
        # The session value is the single source of truth. The callback stores a new choice before the
        # page is drawn, so every tab in that run sees the same investigation.
        st.session_state["h3d_case_pick"] = next(
            (lbl for lbl in inv_labels if inv_map[lbl] == active_case_id), None)
        st.selectbox("Active Investigation Case", inv_labels, index=None, placeholder="Select an investigation",
                     key="h3d_case_pick", on_change=_store_case_choice, args=(inv_map,))
    if not active_case_id:
        st.info("No investigation selected. Select one to view or create reconstructions.")
        return

    def k(name: str) -> str:
        """Session key for 3D inputs and results of the selected investigation only."""
        return f"{name}_{active_case_id}"

    # ------------------------------------------------------------------
    # 1. Scene Environment Configuration
    # ------------------------------------------------------------------
    with st.expander("1. Configure 3D Scene Environment & Camera Positions (Approximate Schematic)", expanded=False):
        sc_col1, sc_col2, sc_col3 = st.columns([2, 1, 1])
        scene_type = sc_col1.selectbox("Environment Preset", SCENE_TYPES, index=0, key=k("h3d_scene_type"))
        custom_w = sc_col2.number_input("Width (m)", min_value=5.0, max_value=40.0, value=12.0, step=1.0, key=k("h3d_cw"))
        custom_d = sc_col3.number_input("Depth (m)", min_value=5.0, max_value=40.0, value=10.0, step=1.0, key=k("h3d_cd"))
        scene_config = build_scene_config(scene_type, custom_width=float(custom_w), custom_depth=float(custom_d))

        c_cfg1, c_cfg2 = st.columns(2)
        with c_cfg1:
            st.caption("**Primary CCTV Camera 3D Position (m)**")
            cam0 = scene_config["cameras"][0] if scene_config.get("cameras") else {"id": "CAM-01", "x": -5.0, "y": 2.7, "z": -4.0, "look_x": 0.0, "look_z": 0.0}
            cx = st.number_input("Cam X", value=float(cam0["x"]), step=0.5, key=k("h3d_camx"))
            cz = st.number_input("Cam Z", value=float(cam0["z"]), step=0.5, key=k("h3d_camz"))
            if scene_config.get("cameras"):
                scene_config["cameras"][0]["x"] = float(cx)
                scene_config["cameras"][0]["z"] = float(cz)
        with c_cfg2:
            st.caption("**Place Key Evidence Object in Scene**")
            obj_lbl = st.text_input("Object Label", value="Red Backpack", key=k("h3d_obj_lbl"))
            ox = st.number_input("Obj X", value=0.0, step=0.5, key=k("h3d_objx"))
            oz = st.number_input("Obj Z", value=-0.2, step=0.5, key=k("h3d_objz"))
            if obj_lbl.strip():
                scene_config["objects"] = [{"label": obj_lbl.strip(), "x": float(ox), "y": 0.85, "z": float(oz)}]

        st.caption("⚠️ " + scene_config["geometry_disclaimer"])

    # ------------------------------------------------------------------
    # 2. Three Reconstruction Input Methods + Hybrid Mode
    # ------------------------------------------------------------------
    st.markdown("### 2. Reconstruction Inputs (Use Any Single Method or Combine All Three)")
    in_a, in_b, in_c = st.tabs([
        "Input A: CCTV Footage (OBSERVED / INFERRED)",
        "Input B: Text Narrative (HYPOTHETICAL)",
        "Input C: Voice Dictation (HYPOTHETICAL)",
    ])

    with in_a:
        st.markdown("#### Select Reconstruction Evidence")
        cctv_sources = db_manager.get_sources_for_case(active_case_id, modality="CCTV", exclude_test=True)
        if not cctv_sources:
            st.warning(f"No CCTV evidence registered in case **{active_case_id}** yet.")
            st.page_link("ui/pages/evidence_upload.py", label="Upload CCTV in Evidence Library", icon=":material/upload:")
            selected_cctv_ids: List[str] = []
        else:
            src_map = {
                f"[{s['source_id']}] {s['source_name']} ({s['camera_id']} • {float(s.get('duration_seconds') or 0):.1f}s • {s.get('processing_status', 'Registered')})": s
                for s in cctv_sources
            }
            picked_labels = st.multiselect(
                "Select CCTV Recording(s) for Analysis & 3D Reconstruction",
                list(src_map.keys()),
                default=[],
                key=f"h3d_cctv_pick_{active_case_id}",
                help="Only CCTV files registered in the active investigation case are listed. No test or old demo footage is pre-selected.",
            )
            selected_records = [src_map[lbl] for lbl in picked_labels]
            selected_cctv_ids = [r["source_id"] for r in selected_records]

            if selected_records:
                st.caption(f"**{len(selected_records)} recording(s) selected** in case `{active_case_id}`:")
                for rec in selected_records:
                    with st.container(border=True):
                        m1, m2 = st.columns([4, 1])
                        m1.markdown(
                            f"**[{rec['source_id']}] {rec['source_name']}** · Camera: `{rec['camera_id']}` · "
                            f"Duration: `{float(rec.get('duration_seconds') or 0):.1f}s` · "
                            f"Status: `{rec.get('processing_status') or 'Registered'}`"
                        )
                        if m2.button("✖ Remove", key=f"h3d_rm_{rec['source_id']}", use_container_width=True):
                            cur_picks = [lbl for lbl in picked_labels if src_map[lbl]["source_id"] != rec["source_id"]]
                            st.session_state[f"h3d_cctv_pick_{active_case_id}"] = cur_picks
                            st.rerun()
                        if Path(rec["file_path"]).is_file():
                            with st.expander("▶ Preview Selected CCTV Footage", expanded=False):
                                from ui.components import video_preview

                                video_preview(rec["file_path"])
                        else:
                            st.error(f"Source file missing on disk: {rec['file_path']}")

            reanalyse = st.checkbox("Force re-run detection & tracking on already-processed files", value=False, key=k("h3d_force_reanalyse"))
            if st.button("⚡ Analyse Selected Evidence", type="primary", disabled=not selected_records, key="h3d_btn_cctv"):
                from services.detection import yolo_detector
                from ui.state import sync_session_from_database

                valid_ids: List[str] = []
                for rec in selected_records:
                    if not Path(rec["file_path"]).is_file():
                        st.error(f"Cannot analyse [{rec['source_id']}] {rec['source_name']}: file missing on disk.")
                        continue
                    if rec.get("processing_status") != "Processed" or reanalyse:
                        with st.spinner(f"Running YOLOv8 + ByteTrack on [{rec['source_id']}] {rec['source_name']}..."):
                            try:
                                detections, _, _ = yolo_detector.run_cctv_detection_tracking(
                                    video_path=rec["file_path"],
                                    video_id=rec["source_id"],
                                    source_name=rec["source_name"],
                                    camera_id=rec["camera_id"],
                                    conf_threshold=0.35,
                                    frame_interval_sec=1.0,
                                )
                                for d in detections:
                                    d["Investigation ID"] = active_case_id
                                db_manager.save_observations_batch(detections)
                                db_manager.set_processing_status(rec["source_id"], "Processed")
                                db_manager.log_investigator_action(
                                    "Analysed CCTV for 3D Reconstruction", "CCTV", rec["source_id"],
                                    f"Case: {active_case_id}, Detections: {len(detections)}",
                                )
                            except Exception as exc:
                                st.error(f"Detection/tracking failed for {rec['source_name']}: {exc}")
                                continue
                    valid_ids.append(rec["source_id"])

                if valid_ids:
                    sync_session_from_database()
                    cctv_evs = extract_cctv_3d_events(valid_ids, scene_config)
                    st.session_state[k("h3d_cctv_events")] = cctv_evs
                    if cctv_evs:
                        st.success(f"Analysed {len(valid_ids)} recording(s) and extracted {len(cctv_evs)} OBSERVED/INFERRED event(s).")
                    else:
                        st.warning("Analysis completed, but no tracked objects were detected in the selected recording(s).")

        if st.session_state.get(k("h3d_cctv_events")):
            with st.expander(f"📋 Extracted CCTV Events ({len(st.session_state[k('h3d_cctv_events')])})", expanded=False):
                st.dataframe(
                    pd.DataFrame(st.session_state[k("h3d_cctv_events")])[
                        ["event_id", "time_label", "entity_label", "action", "camera_id", "evidence_id", "confidence", "epistemic_status"]
                    ],
                    hide_index=True,
                    width="stretch",
                )

    with in_b:
        st.caption("Labelled strictly as **HYPOTHETICAL (Investigator-Provided Narrative)**, not independently verified fact.")
        narrative_text = case_scope.case_draft(
            st.text_area, "Describe the incident sequence", active_case_id, "h3d_text_input",
            initial=st.session_state.get("case_narratives", {}).get(active_case_id, ""),
            placeholder="Example: " + EXAMPLE_NARRATIVE, height=110,
        )
        if st.button("Extract Structured Events from Text", key="h3d_btn_text"):
            parsed = parse_narrative_to_events(narrative_text, scene_config, source_type=SOURCE_TEXT)
            st.session_state[k("h3d_text_events")] = parsed["events"]
            st.session_state[k("h3d_text_ambiguities")] = parsed["ambiguities"]
            st.success(f"Extracted {len(parsed['events'])} HYPOTHETICAL event(s) from text narrative.")

        if st.session_state.get(k("h3d_text_ambiguities")):
            for amb in st.session_state[k("h3d_text_ambiguities")]:
                st.warning(f"Ambiguity / Missing Info: {amb}")

        if st.session_state.get(k("h3d_text_events")):
            st.markdown("**Review & Edit Extracted Text Events Before 3D Generation**")
            txt_df = pd.DataFrame(st.session_state[k("h3d_text_events")])
            edited_txt = st.data_editor(
                txt_df[["event_id", "timestamp_sec", "time_label", "entity_label", "action", "location", "target_object"]],
                num_rows="dynamic",
                hide_index=True,
                width="stretch",
                key=k("h3d_text_editor"),
            )
            # Sync edits back and re-resolve 3D coordinates when location changes
            updated_rows = []
            orig_map = {r["event_id"]: r for r in st.session_state[k("h3d_text_events")]}
            prev_x, prev_z = 0.0, 0.0
            for idx, er in edited_txt.iterrows():
                base = dict(orig_map.get(er["event_id"], st.session_state[k("h3d_text_events")][0]))
                base["timestamp_sec"] = float(er.get("timestamp_sec", 0.0) or 0.0)
                base["end_sec"] = base["timestamp_sec"] + 3.5
                base["time_label"] = str(er.get("time_label", ""))
                base["entity_label"] = str(er.get("entity_label", "Person 1"))
                base["action"] = str(er.get("action", "walks"))
                base["location"] = str(er.get("location", "Unspecified area"))
                base["target_object"] = str(er.get("target_object", ""))
                dx, dz = resolve_location_coords(base["location"], scene_config, fallback_idx=idx)
                base["pos_x"] = dx if idx == 0 else prev_x
                base["pos_z"] = dz if idx == 0 else prev_z
                base["dest_x"] = dx
                base["dest_z"] = dz
                prev_x, prev_z = dx, dz
                updated_rows.append(base)
            st.session_state[k("h3d_text_events")] = updated_rows

    with in_c:
        st.caption("Record voice narration with your microphone or upload an audio clip. Original recording and original-language transcript are preserved.")
        mic_audio = st.audio_input("Record Investigator Voice Narration", key=k("h3d_mic_input"))
        up_audio = st.file_uploader("Or Upload Voice Narration Audio", type=AUDIO_TYPES, key=k("h3d_voice_upload"))
        active_audio = mic_audio or up_audio
        if active_audio is not None and st.button("Transcribe Voice Narration (Faster-Whisper CPU)", key="h3d_btn_transcribe"):
            with st.spinner("Saving original audio and transcribing with Faster-Whisper (CPU int8)..."):
                try:
                    raw_bytes = active_audio.getvalue()
                    fname = getattr(active_audio, "name", "voice_dictation.wav")
                    vres = save_and_transcribe_voice_narrative(raw_bytes, filename=fname, case_id=active_case_id)
                    st.session_state[k("h3d_voice_res")] = vres
                    st.session_state[k("h3d_voice_transcript_edit")] = vres.get("english_translation") or vres.get("original_transcript", "")
                    st.success(f"Transcribed ({vres.get('language', 'unknown')}). Original recording preserved.")
                except Exception as exc:
                    st.error(f"Voice transcription failed: {exc}")

        vres = st.session_state.get(k("h3d_voice_res"))
        if vres:
            st.info(f"**Detected Language:** `{vres.get('language', 'unknown')}` · **Original Audio SHA-256:** `{vres.get('sha256', '')[:16]}...`")
            st.text_area("Original-Language Transcript (Preserved)", value=vres.get("original_transcript", ""), height=70, disabled=True, key=k("h3d_voice_orig_ro"))
            corrected_transcript = st.text_area(
                "Review / Correct Transcript for Event Extraction (English)",
                value=st.session_state.get(k("h3d_voice_transcript_edit"), vres.get("english_translation", "")),
                height=80,
                key=k("h3d_voice_corr"),
            )
            st.session_state[k("h3d_voice_transcript_edit")] = corrected_transcript
            if st.button("Confirm Transcript & Extract Voice Events", key="h3d_btn_voice_extract"):
                parsed_v = parse_narrative_to_events(corrected_transcript, scene_config, source_type=SOURCE_VOICE)
                for ev in parsed_v["events"]:
                    ev["evidence_id"] = vres.get("source_id", "")
                    ev["source_ref"] = vres.get("audio_path", "")
                st.session_state[k("h3d_voice_events")] = parsed_v["events"]
                st.success(f"Extracted {len(parsed_v['events'])} HYPOTHETICAL event(s) from voice narration.")

        if st.session_state.get(k("h3d_voice_events")):
            st.markdown("**Review & Edit Extracted Voice Events Before 3D Generation**")
            v_df = pd.DataFrame(st.session_state[k("h3d_voice_events")])
            edited_v = st.data_editor(
                v_df[["event_id", "timestamp_sec", "time_label", "entity_label", "action", "location", "target_object"]],
                num_rows="dynamic",
                hide_index=True,
                width="stretch",
                key=k("h3d_voice_editor"),
            )
            v_updated = []
            v_orig = {r["event_id"]: r for r in st.session_state[k("h3d_voice_events")]}
            vpx, vpz = 0.0, 0.0
            for idx, er in edited_v.iterrows():
                base = dict(v_orig.get(er["event_id"], st.session_state[k("h3d_voice_events")][0]))
                base["timestamp_sec"] = float(er.get("timestamp_sec", 0.0) or 0.0)
                base["end_sec"] = base["timestamp_sec"] + 3.5
                base["time_label"] = str(er.get("time_label", ""))
                base["entity_label"] = str(er.get("entity_label", "Person 1"))
                base["action"] = str(er.get("action", "walks"))
                base["location"] = str(er.get("location", "Unspecified area"))
                base["target_object"] = str(er.get("target_object", ""))
                dx, dz = resolve_location_coords(base["location"], scene_config, fallback_idx=idx)
                base["pos_x"] = dx if idx == 0 else vpx
                base["pos_z"] = dz if idx == 0 else vpz
                base["dest_x"] = dx
                base["dest_z"] = dz
                vpx, vpz = dx, dz
                v_updated.append(base)
            st.session_state[k("h3d_voice_events")] = v_updated

    # ------------------------------------------------------------------
    # 3. Generate Unified / Hybrid 3D Reconstruction
    # ------------------------------------------------------------------
    st.divider()
    g1, g2, g3 = st.columns([2.5, 1.5, 1.2])
    recon_title = g1.text_input("Reconstruction Scenario Title", value="Incident 3D Reconstruction", key=k("h3d_title"))
    include_cctv = g2.checkbox("Include CCTV Events", value=bool(st.session_state.get(k("h3d_cctv_events"))), key=k("h3d_inc_cctv"))
    include_text = g2.checkbox("Include Text Narrative", value=bool(st.session_state.get(k("h3d_text_events"))), key=k("h3d_inc_text"))
    include_voice = g2.checkbox("Include Voice Narrative", value=bool(st.session_state.get(k("h3d_voice_events"))), key=k("h3d_inc_voice"))

    if g3.button("🧊 Generate 3D Incident Reconstruction", type="primary", use_container_width=True, key="h3d_btn_generate"):
        c_evs = st.session_state.get(k("h3d_cctv_events"), []) if include_cctv else []
        t_evs = st.session_state.get(k("h3d_text_events"), []) if include_text else []
        v_evs = st.session_state.get(k("h3d_voice_events"), []) if include_voice else []

        # Auto-parse text narrative if user clicked Generate directly without clicking Extract first
        if not c_evs and not t_evs and not v_evs and narrative_text.strip():
            t_evs = parse_narrative_to_events(narrative_text, scene_config, source_type=SOURCE_TEXT)["events"]
            st.session_state[k("h3d_text_events")] = t_evs

        merged, conflicts = merge_and_detect_conflicts(c_evs, t_evs, v_evs)
        sel_sid = st.session_state.get("h3d_selected_source_id")
        if include_cctv and c_evs and sel_sid:
            from services.gatekeeper import authorize_operation
            gk = authorize_operation(sel_sid, "INCIDENT_RECONSTRUCTION", case_id=active_case_id)
            if not gk.allowed:
                st.error(f"Evidence Gatekeeper blocked 3D reconstruction: {gk.reason}")
                merged = []
        if not merged:
            st.warning("No events available yet. Extract events from CCTV, Text Narrative, or Voice Dictation first.")
        else:
            active_modes = [m for m, flag in [("CCTV", bool(c_evs)), ("TEXT", bool(t_evs)), ("VOICE", bool(v_evs))] if flag]
            mode_str = "HYBRID" if len(active_modes) > 1 else (active_modes[0] if active_modes else "TEXT")
            vres_cur = st.session_state.get(k("h3d_voice_res")) or {}
            rid = save_reconstruction_session(
                investigation_id=active_case_id,
                title=recon_title,
                mode=mode_str,
                scene_type=scene_type,
                scene_config=scene_config,
                events=merged,
                conflicts=conflicts,
                narrative_text=narrative_text,
                voice_transcript_orig=vres_cur.get("original_transcript", ""),
                voice_transcript_en=st.session_state.get(k("h3d_voice_transcript_edit"), ""),
                voice_language=vres_cur.get("language", ""),
            )
            st.session_state[k("h3d_active_recon_id")] = rid
            with st.spinner("Compiling Blender 5.3 scene, environment & skeletal animation tracks..."):
                try:
                    compile_reconstruction_to_glb(rid, scene_type, merged, force=True)
                except Exception as exc:
                    st.error(f"Blender scene compilation error: {exc}")
            st.toast(f"Generated & compiled {mode_str} 3D reconstruction ({rid}).")
            st.rerun()

    # Developer tool only (owner decision 2026-12-01): hidden unless TRACE_AI_DEV_TOOLS=1.
    if os.environ.get("TRACE_AI_DEV_TOOLS") == "1":
        # Optional Cinematic Blender Demonstration Loader (strictly labelled HYPOTHETICAL)
        with st.expander("🎬 Blender 5.3 Cinematic Demonstration & Cycles GPU Render", expanded=False):
            st.caption(
                "**Visual Demonstration Only:** Uses the MPFB2 realistic human character (`human_civilian.glb`) exported from Blender 5.3. "
                "All demonstration events are strictly labelled **HYPOTHETICAL** and are never presented as real investigation evidence."
            )
            d_col1, d_col2 = st.columns([1.2, 2])
            with d_col1:
                if st.button("Load 9-Step Room Demonstration", key="h3d_btn_load_demo", use_container_width=True):
                    demo_scene = build_scene_config("Room", custom_width=8.0, custom_depth=7.0)
                    demo_scene["objects"] = [{"label": "Red Backpack", "x": -0.15, "y": 0.85, "z": 0.32}]
                    demo_steps = [
                        ("EV-DEMO-01", 0.0, 2.5, "enters", "Rear Entrance", "", -2.6, -3.6, -2.2, -1.8),
                        ("EV-DEMO-02", 2.5, 5.0, "walks", "Room Center -> Table (+Z Front)", "", -2.2, -1.8, -0.35, 0.92),
                        ("EV-DEMO-03", 5.0, 6.0, "stops", "Table (+Z Front)", "", -0.35, 0.92, -0.35, 0.92),
                        ("EV-DEMO-04", 6.0, 7.5, "looks_around", "Table (Red Backpack)", "red backpack", -0.35, 0.92, -0.35, 0.92),
                        ("EV-DEMO-05", 7.5, 9.0, "approaches", "Table (+Z Edge)", "red backpack", -0.35, 0.92, -0.22, 0.78),
                        ("EV-DEMO-06", 9.0, 11.5, "picks_up", "Table (+Z Edge)", "red backpack", -0.22, 0.78, -0.22, 0.78),
                        ("EV-DEMO-07", 11.5, 13.0, "turns", "Table (+Z Edge)", "red backpack", -0.22, 0.78, -0.20, 0.82),
                        ("EV-DEMO-08", 13.0, 16.0, "walks", "Main Door", "red backpack", -0.20, 0.82, 2.2, 2.5),
                        ("EV-DEMO-09", 16.0, 18.0, "exits", "Main Door", "red backpack", 2.2, 2.5, 3.2, 3.5),
                    ]
                    demo_evs = [{
                        "event_id": eid,
                        "timestamp_sec": t0,
                        "end_sec": t1,
                        "time_label": f"{t0:.1f}s - {t1:.1f}s",
                        "entity_id": "DEMO-HUMAN-01",
                        "entity_label": "Civilian Subject (Demo)",
                        "entity_type": "person",
                        "action": act,
                        "location": loc,
                        "target_object": obj,
                        "pos_x": px, "pos_y": 0.0, "pos_z": pz,
                        "dest_x": dx, "dest_y": 0.0, "dest_z": dz,
                        "source_type": SOURCE_TEXT,
                        "source_ref": "Blender 5.3 Cinematic 9-Step Demonstration",
                        "evidence_id": "DEMO-ONLY",
                        "camera_id": "CAM-DEMO-01",
                        "confidence": 0.5,
                        "epistemic_status": EPISTEMIC_HYPOTHETICAL,
                        "uncertainty_reason": "DEMONSTRATION SCENARIO — Visual showcase only, not real investigation evidence.",
                        "conflict_group": "",
                        "review_status": "Pending",
                        "reviewer_notes": "",
                    } for eid, t0, t1, act, loc, obj, px, pz, dx, dz in demo_steps]
                    rid = save_reconstruction_session(
                        investigation_id=active_case_id,
                        title="Cinematic Blender 9-Step Demonstration",
                        mode="TEXT",
                        scene_type="Room",
                        scene_config=demo_scene,
                        events=demo_evs,
                        conflicts=[],
                        narrative_text="9-step cinematic room demonstration (Enter, Walk, Stop, Look, Approach, Pick Up Backpack, Turn, Walk to Exit, Exit).",
                    )
                    st.session_state[k("h3d_active_recon_id")] = rid
                    with st.spinner("Compiling Blender 5.3 9-step demonstration GLB..."):
                        try:
                            compile_reconstruction_to_glb(rid, "Room", demo_evs, force=True)
                        except Exception as exc:
                            st.error(f"Blender demo compile error: {exc}")
                    st.toast(f"Loaded 9-step Cinematic Demonstration ({rid}).")
                    st.rerun()
            with d_col2:
                preview_png = OUTPUT_DIR / "blender_demo" / "demo_preview.png"
                if preview_png.is_file():
                    st.image(str(preview_png), caption="Blender 5.3 Cycles OPTIX GPU Render (RTX 3050)", width="stretch")

    # ------------------------------------------------------------------
    # 4. Interactive 3D Viewer, Conflict Panel, Timeline & Review
    # ------------------------------------------------------------------
    recons = case_scope.reconstructions(active_case_id)
    if not recons:
        st.info("No saved 3D reconstructions in this investigation yet. Configure an input above and click **Generate 3D Reconstruction**.")
        return

    recon_map = {f"[{r['recon_id']}] {r['title']} ({r['mode']} · {r['scene_type']})": r for r in recons}
    active_rid = st.session_state.get(k("h3d_active_recon_id"))
    default_idx = 0
    for i, lbl in enumerate(recon_map.keys()):
        if active_rid and active_rid in lbl:
            default_idx = i
            break

    picked_recon_lbl = st.selectbox("Active 3D Reconstruction Session", list(recon_map.keys()), index=default_idx, key=k("h3d_session_pick"))
    cur_recon = recon_map[picked_recon_lbl]
    cur_rid = cur_recon["recon_id"]
    st.session_state[k("h3d_active_recon_id")] = cur_rid

    cur_scene = json.loads(cur_recon.get("scene_config_json") or "{}")
    cur_events = db_manager.get_hybrid_events(cur_rid)
    if case_scope.references_other_case(cur_events, active_case_id):
        st.warning("This saved session cites evidence from another investigation, so it is not shown "
                   "or open for review. The stored record has not been changed.")
        return
    cur_conflicts = json.loads(cur_recon.get("conflicts_json") or "[]")

    if cur_recon["mode"] in ("TEXT", "VOICE"):
        st.warning("⚠️ **Narrative-Based Scenario:** No CCTV footage is linked to this reconstruction; all events are labelled **HYPOTHETICAL**.")

    if cur_conflicts:
        st.error(f"⚠️ **{len(cur_conflicts)} Cross-Source Conflict(s) Detected** (preserved transparently without silent override):")
        for cf in cur_conflicts:
            st.markdown(f"- **{cf['conflict_id']}** (@ {cf['timestamp_sec']}s): {cf['description']}")

    compiled_glb = get_compiled_scene_path(cur_rid)
    if not compiled_glb.is_file() and cur_events:
        with st.spinner("Compiling Blender 5.3 scene GLB for this session..."):
            try:
                compiled_glb = compile_reconstruction_to_glb(cur_rid, cur_recon.get("scene_type", "Room"), cur_events)
            except Exception as exc:
                st.error(f"Blender scene compile failed: {exc}")

    selected_ev_id = st.session_state.get(k("h3d_selected_event_id"))
    render_detroit_3d_viewer(
        cur_scene,
        cur_events,
        selected_event_id=selected_ev_id,
        compiled_glb_path=str(compiled_glb) if compiled_glb.is_file() else None,
        height=620,
    )

    if not cur_events:
        return

    st.markdown("### 4. Synchronized Event Timeline & Evidence Linkage")
    ev_df = pd.DataFrame(cur_events)
    st.dataframe(
        ev_df[[
            "event_id", "time_label", "entity_label", "action", "location",
            "source_type", "epistemic_status", "confidence", "conflict_group", "review_status",
        ]],
        hide_index=True,
        width="stretch",
    )

    ev_choices = {
        f"[{e['event_id']}] {e['time_label']} — {e['entity_label']} {e['action']} ({e['epistemic_status']})": e
        for e in cur_events
    }
    chosen_ev_lbl = st.selectbox("Inspect Event & Focus 3D Scene", list(ev_choices.keys()), key=k("h3d_ev_focus"))
    focused_ev = ev_choices[chosen_ev_lbl]
    if st.session_state.get(k("h3d_selected_event_id")) != focused_ev["event_id"]:
        st.session_state[k("h3d_selected_event_id")] = focused_ev["event_id"]

    _render_evidence_preview(focused_ev, active_case_id)

    # Investigator Review Controls
    st.markdown("**Investigator Event Verification & Audit Trail**")
    r_col1, r_col2 = st.columns([2, 3])
    review_note = r_col1.text_input("Investigator Comment / Reason", value=focused_ev.get("reviewer_notes", ""), key=f"h3d_note_{focused_ev['event_id']}")
    with r_col2:
        b1, b2, b3, b4, b5 = st.columns(5)
        if b1.button("✅ Approve", key=f"h3d_app_{focused_ev['event_id']}", use_container_width=True):
            _review(focused_ev["event_id"], cur_rid, "APPROVE", review_note, active_case_id)
        if b2.button("❌ Reject", key=f"h3d_rej_{focused_ev['event_id']}", use_container_width=True):
            _review(focused_ev["event_id"], cur_rid, "REJECT", review_note, active_case_id)
        if b3.button("🚩 Flag", key=f"h3d_flg_{focused_ev['event_id']}", use_container_width=True):
            _review(focused_ev["event_id"], cur_rid, "FLAG", review_note, active_case_id)
        if b4.button("💬 Comment", key=f"h3d_cmt_{focused_ev['event_id']}", use_container_width=True):
            _review(focused_ev["event_id"], cur_rid, "COMMENT", review_note, active_case_id)
        if b5.button("🔎 Need Evidence", key=f"h3d_req_{focused_ev['event_id']}", use_container_width=True):
            _review(focused_ev["event_id"], cur_rid, "REQUEST_EVIDENCE", review_note, active_case_id)

    revs = db_manager.get_hybrid_event_reviews(cur_rid)
    if revs:
        with st.expander("3D Reconstruction Review Audit Log", expanded=False):
            st.dataframe(pd.DataFrame(revs), hide_index=True, width="stretch")
