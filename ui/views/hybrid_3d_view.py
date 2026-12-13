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
from services.reconstruction.cctv_spatial_extractor import extract_cctv_3d_events, extract_cctv_3d_events_calibrated
from services.reconstruction.event_schema import EPISTEMIC_HYPOTHETICAL, SOURCE_TEXT, SOURCE_VOICE
from services.reconstruction.hybrid_correlator import (
    merge_and_detect_conflicts,
    recalibrated_session,
    save_reconstruction_session,
    session_cctv_source_ids,
)
from services.reconstruction.narrative_parser import parse_narrative_to_events, reresolve_edited_events
from services.reconstruction.scene_builder import NO_LAYOUT, SCENE_TYPES, build_scene_config, suggest_setting
from services.reconstruction.scene_spec import legacy_event_epistemic, legacy_object_class, spec_from_events
from services.reconstruction.spec_validation import SpecValidationError, valid_override, validate_spec
from services.reconstruction.voice_input import save_and_transcribe_voice_narrative
from storage import db_manager
from ui import case_scope
from ui.components_3d.detroit_viewer import render_detroit_3d_viewer
from ui.state import active_investigation_id

# Shown as grey placeholder text only; it is never stored or used as input.
EXAMPLE_NARRATIVE = ("At approximately 10:30 PM, a person entered the room through the rear entrance. "
                     "They approached the table, picked up a red backpack and left through the main door.")


def _detector_label() -> str:
    """Display name of the detector weights in use (YOLO11s, or the YOLOv8n fallback)."""
    from services.detection.yolo_detector import detector_label

    return detector_label()


def _suggested_setting(cctv_events: List[Dict[str, Any]]) -> Dict[str, Any] | None:
    """SUGGESTED setting (INFERRED) from the classes detected in the extracted CCTV events; None without CCTV."""
    if not cctv_events:
        return None
    seen: Dict[str, str] = {}
    for ev in cctv_events:
        seen[str(ev.get("entity_id"))] = legacy_object_class(ev)
    counts: Dict[str, int] = {}
    for cls in seen.values():
        counts[cls] = counts.get(cls, 0) + 1
    return suggest_setting(counts)


def _parse_meta_panel(meta: Dict[str, Any]) -> None:
    """What the parser did NOT turn into scene content, shown so nothing is dropped silently."""
    if not meta:
        return
    inter, vm, neg = meta.get("interactions") or [], meta.get("vehicle_mentions") or [], meta.get("negated_mentions") or []
    outd = meta.get("outdoor_locations") or []
    st.caption(f"Interactions (HYPOTHETICAL, not animated): **{len(inter)}** · vehicle mentions listed only: "
               f"**{len(vm)}** · negated mentions ignored: **{len(neg)}** · outdoor locations flagged: **{len(outd)}**")
    if inter:
        st.dataframe(pd.DataFrame([{"Actor": i["actor"], "Verb": i["verb"], "Target": i["target"],
                                    "Instrument": i.get("instrument", ""), "Animated": i["animated"],
                                    "Class": i["epistemic"], "Clause": i["clause"]} for i in inter]),
                     hide_index=True, width="stretch")
    for v in vm:
        st.caption(f"🚗 Vehicle mention ({v['role']}), not placed or animated: “{v['clause']}”")


def _calibration_rows(cal: Dict[str, Any]) -> List[Dict[str, Any]]:
    return [{"Source": sid, "Camera": d.get("camera_id"), "Calibration": d.get("status"),
             "Method": d.get("method") or "", "RMS (m)": d.get("reprojection_rms_m"),
             "Positions": ("metric estimate (ESTIMATED)" if d.get("status") == "calibrated"
                           else "schematic, not metric (ESTIMATED)"),
             "Note": d.get("frame_note") or d.get("reason") or ""} for sid, d in (cal or {}).items()]


def _events_editor(rows: List[Dict[str, Any]], key: str) -> pd.DataFrame:
    df = pd.DataFrame(rows)
    if "entity_type" not in df.columns:
        df["entity_type"] = "person"
    return st.data_editor(
        df[["event_id", "timestamp_sec", "time_label", "entity_label", "entity_type", "action", "location", "target_object"]],
        num_rows="dynamic", hide_index=True, width="stretch", key=key,
        column_config={"entity_type": st.column_config.SelectboxColumn(
            "entity_type", options=["person", "vehicle", "object"],
            help="Correct the entity class if the parser got it wrong (for example a 'vehicle' that is a person).")},
    )


def _sync_edits(edited: pd.DataFrame, originals: List[Dict[str, Any]], scene_config: Dict[str, Any]) -> List[Dict[str, Any]]:
    orig_map = {r["event_id"]: r for r in originals}
    rows = []
    for _, er in edited.iterrows():
        base = dict(orig_map.get(er["event_id"], originals[0]))
        dur = float(base.get("end_sec", 0.0) or 0.0) - float(base.get("timestamp_sec", 0.0) or 0.0)
        base["timestamp_sec"] = float(er.get("timestamp_sec", 0.0) or 0.0)
        base["end_sec"] = base["timestamp_sec"] + (dur if dur > 0 else 3.5)
        base["time_label"] = str(er.get("time_label", ""))
        base["entity_label"] = str(er.get("entity_label", "Person 1"))
        base["entity_type"] = str(er.get("entity_type") or "person")
        base["action"] = str(er.get("action", "unspecified"))
        base["location"] = str(er.get("location", "Unspecified area"))
        base["target_object"] = str(er.get("target_object", "") or "")
        rows.append(base)
    return reresolve_edited_events(rows, scene_config)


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
    c1.metric("Epistemic Category", legacy_event_epistemic(ev))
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
        "(CCTV frames are **OBSERVED** evidence; projected positions **ESTIMATED**; cross-camera links **INFERRED**; "
        "narratives **HYPOTHETICAL**)."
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
    with st.expander("1. Configure 3D Scene Environment & Camera Positions (Approximate Schematic)", expanded=True):
        sugg = _suggested_setting(st.session_state.get(k("h3d_cctv_events")) or [])
        if sugg:
            st.info("🧭 " + sugg["label"] + f" — suggested presets: {', '.join(sugg['suggested_presets'])}. "
                    "This is a suggestion only; the environment is never chosen for you.")
        sc_col1, sc_col2, sc_col3 = st.columns([2, 1, 1])
        picked_scene = sc_col1.selectbox(
            "Environment Preset (choose explicitly)", SCENE_TYPES, index=None, key=k("h3d_scene_type"),
            placeholder="Select an environment (none = no layout)",
            help="No preset is assumed. Indoor presets (Room, Office, Corridor, Building Entrance, Custom) cannot "
                 "hold vehicles. Without a choice the scene has no layout (schematic floor only).")
        scene_type = picked_scene or NO_LAYOUT
        if not picked_scene:
            st.caption(f"No environment selected: using **{NO_LAYOUT}** (no walls, doors or furniture; setting not asserted).")
        custom_w = sc_col2.number_input("Width (m)", min_value=5.0, max_value=40.0, value=12.0, step=1.0, key=k("h3d_cw"))
        custom_d = sc_col3.number_input("Depth (m)", min_value=5.0, max_value=40.0, value=10.0, step=1.0, key=k("h3d_cd"))
        scene_config = build_scene_config(scene_type, custom_width=float(custom_w), custom_depth=float(custom_d))
        st.caption(f"Setting of this preset: **{scene_config['setting']}** · drawable kinds: "
                   f"{', '.join(scene_config['allowed_kinds'])}")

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
        ovr = st.session_state.get(k("h3d_setting_override"))
        if ovr and ovr.get("scene_type") == scene_type:
            scene_config["setting_override"] = ovr
            st.warning(f"INVESTIGATOR OVERRIDE recorded for '{scene_type}' by {ovr.get('reviewer')} (self-declared): "
                       f"{ovr.get('reason')}")

        st.caption("⚠️ " + scene_config["geometry_disclaimer"])

    # ------------------------------------------------------------------
    # 2. Three Reconstruction Input Methods + Hybrid Mode
    # ------------------------------------------------------------------
    st.markdown("### 2. Reconstruction Inputs (Use Any Single Method or Combine All Three)")
    in_a, in_b, in_c = st.tabs([
        "Input A: CCTV Footage (ESTIMATED positions; pixels OBSERVED)",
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
            use_cal = st.checkbox(
                "Use camera calibration where available", value=True, key=k("h3d_use_calibration"),
                help="Cameras with a ground-plane calibration recorded for this case (Evidence 3D tab) and the same "
                     "image size are projected through it (metric estimate, still ESTIMATED). Other cameras keep the "
                     "schematic projection (not metric). No calibration is ever assumed.")
            if st.button("⚡ Analyse Selected Evidence", type="primary", disabled=not selected_records, key="h3d_btn_cctv"):
                from services.detection import yolo_detector
                from ui.state import sync_session_from_database

                valid_ids: List[str] = []
                for rec in selected_records:
                    if not Path(rec["file_path"]).is_file():
                        st.error(f"Cannot analyse [{rec['source_id']}] {rec['source_name']}: file missing on disk.")
                        continue
                    if rec.get("processing_status") != "Processed" or reanalyse:
                        with st.spinner(f"Running {_detector_label()} + ByteTrack on [{rec['source_id']}] {rec['source_name']}..."):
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
                    if use_cal:
                        cres = extract_cctv_3d_events_calibrated(valid_ids, scene_config)
                        cctv_evs = cres["events"]
                        st.session_state[k("h3d_cctv_calibration")] = cres["calibration"]
                    else:
                        cctv_evs = extract_cctv_3d_events(valid_ids, scene_config)
                        st.session_state[k("h3d_cctv_calibration")] = {
                            sid: {"source_id": sid, "status": "not used", "metric": False,
                                  "reason": "investigator chose the schematic projection"} for sid in valid_ids}
                    st.session_state[k("h3d_cctv_events")] = cctv_evs
                    st.session_state[k("h3d_cctv_source_ids")] = list(valid_ids)
                    if cctv_evs:
                        st.success(f"Analysed {len(valid_ids)} recording(s) and extracted {len(cctv_evs)} event(s): "
                                   "frames are OBSERVED evidence; projected floor positions are ESTIMATED; "
                                   "cross-camera links INFERRED.")
                    else:
                        st.warning("Analysis completed, but no tracked objects were detected in the selected recording(s).")

        if st.session_state.get(k("h3d_cctv_calibration")):
            st.caption("Calibration status per recording (positions are ESTIMATED either way):")
            st.dataframe(pd.DataFrame(_calibration_rows(st.session_state[k("h3d_cctv_calibration")])),
                         hide_index=True, width="stretch")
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
            st.session_state[k("h3d_text_meta")] = {key: parsed.get(key) for key in (
                "interactions", "vehicle_mentions", "negated_mentions", "outdoor_locations", "entities")}
            st.success(f"Extracted {len(parsed['events'])} HYPOTHETICAL event(s) from text narrative.")

        if st.session_state.get(k("h3d_text_ambiguities")):
            for amb in st.session_state[k("h3d_text_ambiguities")]:
                st.warning(f"Ambiguity / Missing Info: {amb}")
        _parse_meta_panel(st.session_state.get(k("h3d_text_meta")) or {})

        if st.session_state.get(k("h3d_text_events")):
            st.markdown("**Review & Edit Extracted Text Events Before 3D Generation**")
            edited_txt = _events_editor(st.session_state[k("h3d_text_events")], k("h3d_text_editor"))
            # Sync edits back; each entity keeps its own previous position, interactions never move anyone
            st.session_state[k("h3d_text_events")] = _sync_edits(edited_txt, st.session_state[k("h3d_text_events")],
                                                                 scene_config)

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
                st.session_state[k("h3d_voice_meta")] = {key: parsed_v.get(key) for key in (
                    "interactions", "vehicle_mentions", "negated_mentions", "outdoor_locations", "entities")}
                st.session_state[k("h3d_voice_ambiguities")] = parsed_v["ambiguities"]
                st.success(f"Extracted {len(parsed_v['events'])} HYPOTHETICAL event(s) from voice narration.")
        for amb in st.session_state.get(k("h3d_voice_ambiguities")) or []:
            st.warning(f"Ambiguity / Missing Info: {amb}")
        _parse_meta_panel(st.session_state.get(k("h3d_voice_meta")) or {})

        if st.session_state.get(k("h3d_voice_events")):
            st.markdown("**Review & Edit Extracted Voice Events Before 3D Generation**")
            edited_v = _events_editor(st.session_state[k("h3d_voice_events")], k("h3d_voice_editor"))
            st.session_state[k("h3d_voice_events")] = _sync_edits(edited_v, st.session_state[k("h3d_voice_events")],
                                                                  scene_config)

    # ------------------------------------------------------------------
    # 3. Generate Unified / Hybrid 3D Reconstruction
    # ------------------------------------------------------------------
    st.divider()
    g1, g2, g3 = st.columns([2.5, 1.5, 1.2])
    recon_title = g1.text_input("Reconstruction Scenario Title", value="Incident 3D Reconstruction", key=k("h3d_title"))
    include_cctv = g2.checkbox("Include CCTV Events", value=bool(st.session_state.get(k("h3d_cctv_events"))), key=k("h3d_inc_cctv"))
    include_text = g2.checkbox("Include Text Narrative", value=bool(st.session_state.get(k("h3d_text_events"))), key=k("h3d_inc_text"))
    include_voice = g2.checkbox("Include Voice Narrative", value=bool(st.session_state.get(k("h3d_voice_events"))), key=k("h3d_inc_voice"))
    time_aligned = st.checkbox(
        "Narrative times are aligned to the CCTV recording clock (investigator-declared)", value=False,
        key=k("h3d_time_aligned"),
        help="Leave unticked unless you have aligned them: narrative clause times and recording times are separate "
             "clocks, so no timing comparison between them is made (TIME_BASIS_UNSYNCHRONISED).")
    blocked = st.session_state.get(k("h3d_blocked_report"))
    if blocked and blocked.get("scene_type") == scene_type:
        st.error("🛑 3D generation refused: " + " ".join(e["message"] for e in blocked["errors"]))
        with st.expander("Record an investigator override (labelled in the scene; does not resolve the conflict)"):
            o_ok = st.checkbox("I confirm the vehicle(s) should be drawn inside this indoor layout", key=k("h3d_ovr_ok"))
            o_reason = st.text_input("Reason (required)", key=k("h3d_ovr_reason"))
            o_by = st.text_input("Reviewer name (self-declared, not authenticated)", key=k("h3d_ovr_by"))
            if st.button("Record override", key=k("h3d_ovr_btn")):
                ovr = {"confirmed": bool(o_ok), "reason": o_reason.strip(), "reviewer": o_by.strip(),
                       "scene_type": scene_type}
                if valid_override(ovr):
                    st.session_state[k("h3d_setting_override")] = ovr
                    db_manager.log_investigator_action("3D setting override recorded", "Reconstruction3D", scene_type,
                                                       f"By {ovr['reviewer']} (self-declared): {ovr['reason']}")
                    st.rerun()
                else:
                    st.error("An override needs the confirmation, a reason and a reviewer name.")

    if g3.button("🧊 Generate 3D Incident Reconstruction", type="primary", use_container_width=True, key="h3d_btn_generate"):
        c_evs = st.session_state.get(k("h3d_cctv_events"), []) if include_cctv else []
        t_evs = st.session_state.get(k("h3d_text_events"), []) if include_text else []
        v_evs = st.session_state.get(k("h3d_voice_events"), []) if include_voice else []

        # Auto-parse text narrative if user clicked Generate directly without clicking Extract first
        if not c_evs and not t_evs and not v_evs and narrative_text.strip():
            t_evs = parse_narrative_to_events(narrative_text, scene_config, source_type=SOURCE_TEXT)["events"]
            st.session_state[k("h3d_text_events")] = t_evs

        scene_config["time_aligned"] = bool(time_aligned)      # stored so a calibrated copy keeps the same clock basis
        cal_status = st.session_state.get(k("h3d_cctv_calibration")) if c_evs else None
        if cal_status is not None:
            scene_config["cctv_calibration"] = cal_status
            scene_config["cctv_source_ids"] = list(st.session_state.get(k("h3d_cctv_source_ids")) or [])
        merged, conflicts = merge_and_detect_conflicts(c_evs, t_evs, v_evs, scene_config=scene_config,
                                                       time_aligned=bool(time_aligned))
        if include_cctv and c_evs:
            # Gatekeeper on every CCTV recording the events came from (the earlier key was never set, so it never ran)
            from services.gatekeeper import authorize_operation

            for sid in st.session_state.get(k("h3d_cctv_source_ids")) or []:
                gk = authorize_operation(sid, "INCIDENT_RECONSTRUCTION", case_id=active_case_id)
                if not gk.allowed:
                    st.error(f"Evidence Gatekeeper blocked 3D reconstruction ({sid}): {gk.reason}")
                    merged = []
                    break
        override = scene_config.get("setting_override")
        pre = validate_spec(spec_from_events(merged, scene_type=scene_type, setting_override=override,
                                             calibration=cal_status), override) if merged else None
        if pre and not pre["ok"]:
            st.session_state[k("h3d_blocked_report")] = {"scene_type": scene_type, "errors": pre["errors"]}
            db_manager.log_investigator_action("3D reconstruction refused", "Reconstruction3D", scene_type,
                                               "; ".join(e["code"] for e in pre["errors"]))
            st.rerun()
        st.session_state.pop(k("h3d_blocked_report"), None)
        if not merged:
            st.warning("No events available yet. Extract events from CCTV, Text Narrative, or Voice Dictation first.")
        else:
            scene_config["narrative_notes"] = {"text": st.session_state.get(k("h3d_text_meta")) if t_evs else None,
                                               "voice": st.session_state.get(k("h3d_voice_meta")) if v_evs else None}
            scene_config["validation_warnings"] = pre["warnings"] if pre else []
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
                    compile_reconstruction_to_glb(rid, scene_type, merged, force=True, setting_override=override,
                                                  calibration=cal_status)
                except SpecValidationError as exc:
                    st.error(str(exc))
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
        by_type: Dict[str, int] = {}
        for cf in cur_conflicts:
            by_type[cf.get("conflict_type", "LEGACY")] = by_type.get(cf.get("conflict_type", "LEGACY"), 0) + 1
        n_warn = sum(1 for cf in cur_conflicts if cf.get("severity") == "warning")
        st.error(f"⚠️ **{len(cur_conflicts) - n_warn} Cross-Source Conflict(s)** and **{n_warn} warning(s)** "
                 f"({', '.join(f'{t}: {n}' for t, n in sorted(by_type.items()))}) — preserved transparently without "
                 "silent override. Proximity warnings are not collisions and are never animated.")
        for cf in cur_conflicts:
            st.markdown(f"- **{cf['conflict_id']}** [{cf.get('conflict_type', 'LEGACY')}] (@ {cf['timestamp_sec']}s): "
                        f"{cf['description']}")

    # Re-check the stored session's meaning before showing any compiled scene (older sessions were compiled
    # without this check; a refused scene is not shown, and the stored files are left untouched).
    cur_scene_type = cur_recon.get("scene_type", "Room")
    cur_override = (cur_scene or {}).get("setting_override")
    # Sessions saved before calibration-aware extraction have no "cctv_calibration": they are rebuilt exactly as
    # before (None); re-extraction with calibration is only done on request, into a NEW session (below).
    cur_cal = (cur_scene or {}).get("cctv_calibration")
    cur_spec = spec_from_events(cur_events, scene_type=cur_scene_type, setting_override=cur_override,
                                calibration=cur_cal) if cur_events else None
    cur_check = validate_spec(cur_spec, cur_override) if cur_spec else {"ok": True, "errors": [], "warnings": []}
    if cur_spec:
        nd = cur_spec["provenance"].get("entities_not_drawn") or []
        st.caption(f"Scene content: {len(cur_spec['entities'])} drawn entit(y/ies) · {len(nd)} not drawn "
                   f"(no valid floor position) · {len(cur_spec.get('interactions') or [])} narrative interaction(s) "
                   "listed, not animated.")
        for u in cur_spec.get("unplaced_entities") or []:
            st.caption(f"👤 {u['label']} — HYPOTHETICAL person named in the narrative, **not placed**: {u['reason']}.")
    has_cctv = any(e.get("source_type") == "CCTV" for e in cur_events)
    if has_cctv and cur_cal is not None:
        with st.expander("CCTV calibration status of this session"):
            st.dataframe(pd.DataFrame(_calibration_rows(cur_cal)), hide_index=True, width="stretch")
    elif has_cctv:
        st.caption("CCTV positions in this session were saved before calibration-aware extraction: schematic "
                   "projection (ESTIMATED, not metric), shown exactly as saved.")
        with st.expander("Re-extract this session's CCTV with camera calibration (creates a NEW session)"):
            st.caption("The saved session, its events, reviews and files stay unchanged. Narrative events are copied "
                       "with new IDs; CCTV events are re-extracted from the stored observations; cameras without a "
                       "usable calibration keep the schematic projection.")
            if st.button("Create calibrated copy", key=k("h3d_recal_btn")):
                sids = session_cctv_source_ids(cur_events, cur_scene)
                from services.gatekeeper import authorize_operation

                blocked_gk = next((sid for sid in sids if not authorize_operation(
                    sid, "INCIDENT_RECONSTRUCTION", case_id=active_case_id).allowed), None)
                if blocked_gk or not sids:
                    st.error(f"Not created: Evidence Gatekeeper blocked {blocked_gk}." if blocked_gk else
                             "Not created: the session's CCTV recordings could not be resolved.")
                else:
                    # sessions saved before the flag was stored were merged with unaligned clocks (False)
                    res = recalibrated_session(cur_events, cur_scene, source_ids=sids,
                                               time_aligned=bool((cur_scene or {}).get("time_aligned", False)))
                    if not res["calibrated_sources"]:
                        st.info("No usable calibration for these recordings in this case, so a re-extraction would only "
                                "repeat the schematic projection. Nothing was created.")
                    else:
                        new_cfg = dict(cur_scene, cctv_calibration=res["calibration"], cctv_source_ids=res["source_ids"],
                                       recalibrated_from=cur_rid)
                        nid = save_reconstruction_session(
                            investigation_id=active_case_id, title=f"{cur_recon['title']} (calibrated copy of {cur_rid})",
                            mode=cur_recon["mode"], scene_type=cur_scene_type, scene_config=new_cfg,
                            events=res["events"], conflicts=res["conflicts"],
                            narrative_text=cur_recon.get("narrative_text") or "")
                        db_manager.log_investigator_action("3D calibrated copy created", "Reconstruction3D", nid,
                                                           f"From {cur_rid}; calibrated: {', '.join(res['calibrated_sources'])}")
                        st.session_state[k("h3d_active_recon_id")] = nid
                        st.rerun()
    compiled_glb = get_compiled_scene_path(cur_rid)
    if not cur_check["ok"]:
        st.error("🛑 This saved session is not shown in 3D: " + " ".join(e["message"] for e in cur_check["errors"]) +
                 " Its stored record and files have not been changed.")
        compiled_glb_path = None
    else:
        if not compiled_glb.is_file() and cur_events:
            with st.spinner("Compiling Blender 5.3 scene GLB for this session..."):
                try:
                    compiled_glb = compile_reconstruction_to_glb(cur_rid, cur_scene_type, cur_events,
                                                                 setting_override=cur_override, calibration=cur_cal)
                except Exception as exc:
                    st.error(f"Blender scene compile failed: {exc}")
        compiled_glb_path = str(compiled_glb) if compiled_glb.is_file() else None

    selected_ev_id = st.session_state.get(k("h3d_selected_event_id"))
    view_events = [dict(e, epistemic_display=legacy_event_epistemic(e)) for e in cur_events]
    if cur_check["ok"]:
        render_detroit_3d_viewer(
            cur_scene,
            view_events,
            selected_event_id=selected_ev_id,
            compiled_glb_path=compiled_glb_path,
            height=620,
        )

    if not cur_events:
        return

    st.markdown("### 4. Synchronized Event Timeline & Evidence Linkage")
    ev_df = pd.DataFrame([dict(e, epistemic_status=legacy_event_epistemic(e)) for e in cur_events])
    st.dataframe(
        ev_df[[
            "event_id", "time_label", "entity_label", "action", "location",
            "source_type", "epistemic_status", "confidence", "conflict_group", "review_status",
        ]],
        hide_index=True,
        width="stretch",
    )

    ev_choices = {
        f"[{e['event_id']}] {e['time_label']} — {e['entity_label']} {e['action']} ({legacy_event_epistemic(e)})": e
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
