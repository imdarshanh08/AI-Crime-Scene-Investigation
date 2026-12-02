"""Evidence intake: upload, hash and register CCTV recordings, photographs and audio."""

from pathlib import Path

import pandas as pd
import streamlit as st

from core.config import AUDIO_TYPES, IMAGE_TYPES, VIDEO_TYPES
from services.media import media_processor
from services.media.intake import register_upload
from storage import db_manager
from ui.case_scope import case_draft
from ui.components import page_header
from ui.state import active_investigation_id, sync_session_from_database, unprocessed_uploads
from ui.views.forensic_check_view import render_integrity_panel


def _run_selected_upload_options(registered_sources: list, investigation_id: str) -> None:
    """Run user-selected Option A / B / C examinations on newly registered evidence without blocking intake."""
    if not registered_sources:
        return
    opt_a = bool(st.session_state.get(f"up_opt_a_{investigation_id}", False))
    opt_b = bool(st.session_state.get(f"up_opt_b_{investigation_id}", False))
    opt_c = bool(st.session_state.get(f"up_opt_c_{investigation_id}", False))
    adv_mode = st.session_state.get(f"up_opt_c_mode_{investigation_id}", "submitted_only")
    if not (opt_a or opt_b or opt_c):
        return

    from services.upload_integrity import (
        run_advanced_source_integrity,
        run_digital_forensics_workflow,
        run_standard_export_integrity_check,
    )

    notices = st.session_state.setdefault(f"up_notices_{investigation_id}", [])
    for src in registered_sources:
        sid = src["source_id"]
        mod = str(src.get("modality") or "").upper()
        if opt_a:
            try:
                res_a = run_digital_forensics_workflow(sid, investigation_id, reexamine=False)
                notices.append(("info", f"Option A (Digital Forensics) for {src['source_name']}: {res_a['overall_status']} ({res_a['record_id']})."))
            except Exception as exc:
                notices.append(("warning", f"Option A (Digital Forensics) warning for {src['source_name']}: {exc}"))
        if opt_b and mod == "CCTV":
            try:
                res_b = run_standard_export_integrity_check(sid, investigation_id)
                notices.append(("info", f"Option B (Standard CCTV Export Check) for {src['source_name']}: {res_b['assessment']} ({res_b['record_id']})."))
            except Exception as exc:
                notices.append(("warning", f"Option B (Standard CCTV Export Check) warning for {src['source_name']}: {exc}"))
        if opt_c and mod == "CCTV":
            try:
                # Never force Mode 2/3 during upload if reference profile or original recording is unavailable; fall back safely to submitted_only.
                use_mode = "submitted_only" if adv_mode in ("verified_reference_profile", "original_recording_comparison") else adv_mode
                res_c = run_advanced_source_integrity(sid, investigation_id, mode=use_mode)
                notices.append(("info", f"Option C (Advanced CCTV Source Integrity [{use_mode}]) for {src['source_name']}: {res_c['assessment']} ({res_c['record_id']})."))
            except Exception as exc:
                notices.append(("warning", f"Option C (Advanced CCTV Source Integrity) warning for {src['source_name']}: {exc}"))


def _intake(files, modality: str, state_key: str, investigation_id: str) -> None:
    pending, seen = unprocessed_uploads(files or [], state_key)
    if not pending:
        return
    registered = 0
    registered_sources = []
    exam_ids = []
    batch = None
    if modality == "CCTV":
        from services.forensics.examination import new_batch_id

        batch = new_batch_id()
    with st.spinner(f"Hashing and registering {len(pending)} file(s)..."):
        for f in pending:
            seen.add(getattr(f, "file_id", f.name))
            result = register_upload(f, modality, batch_id=batch, investigation_id=investigation_id)
            if result.exam_id and result.source and result.source.get("investigation_id") == investigation_id:
                exam_ids.append(result.exam_id)
            if result.status == "registered":
                registered += 1
                if result.source:
                    registered_sources.append(result.source)
            elif result.status == "duplicate":
                st.warning(result.message)
            else:
                st.error(result.message)
    if exam_ids:
        st.session_state[f"upload_exam_ids_{investigation_id}"] = exam_ids
    if registered_sources:
        _run_selected_upload_options(registered_sources, investigation_id)
    if registered:
        sync_session_from_database()
        st.toast(f"Registered {registered} {modality.lower()} file(s) in case {investigation_id}.")
        st.rerun()


def _cctv_registry(investigation_id: str):
    cctv_sources = db_manager.get_sources_for_case(investigation_id, "CCTV", exclude_test=True)
    if not cctv_sources:
        st.caption(f"No CCTV recordings registered in case {investigation_id} yet.")
        return
    for src in cctv_sources:
        with st.container(border=True):
            c_thumb, c_meta, c_ctrl = st.columns([1.4, 3.6, 2])
            with c_thumb:
                meta = media_processor.get_video_metadata(src["file_path"])
                if meta.get("thumbnail_path") and Path(meta["thumbnail_path"]).is_file():
                    st.image(meta["thumbnail_path"], width="stretch", caption=f"First frame of {src['source_name']}")
                elif not Path(src["file_path"]).is_file():
                    st.error("File missing on disk")
            with c_meta:
                st.markdown(f"**{src['camera_id']}** · {src['source_name']}")
                st.caption(
                    f"{src['duration_seconds']:.1f}s · {src['fps']} fps · {src['total_frames']} frames · "
                    f"{src['width']}x{src['height']} · {src['file_size_bytes'] / 1024 ** 2:.1f} MB · "
                    f"{src.get('processing_status') or 'Registered'}"
                )
                st.caption(f"Recording start: {src.get('recorded_start') or 'not set'} · "
                           f"Location: {src.get('location') or 'not set'}")
                st.code(src["sha256_hash"], language=None)
            with c_ctrl:
                new_cam = st.text_input("Camera ID", value=src["camera_id"], key=f"edit_cam_{src['source_id']}").strip()
                if new_cam != src["camera_id"] and st.button("Rename camera", key=f"btn_upd_cam_{src['source_id']}"):
                    taken = {s["camera_id"] for s in cctv_sources if s["source_id"] != src["source_id"]}
                    if not new_cam:
                        st.error("Camera ID cannot be empty.")
                    elif new_cam in taken:
                        st.error(f"{new_cam} is already used by another recording.")
                    else:
                        db_manager.update_source_camera_id(src["source_id"], new_cam)
                        sync_session_from_database()
                        st.toast(f"Camera renamed to {new_cam}")
                        st.rerun()
                confirm_del = st.checkbox("Confirm removal", key=f"chk_del_vid_{src['source_id']}")
                if st.button("Remove from case", key=f"btn_del_vid_{src['source_id']}", disabled=not confirm_del):
                    db_manager.delete_source_record(src["source_id"])
                    sync_session_from_database()
                    st.toast(f"Removed {src['source_name']} (file kept on disk; logged in the audit trail).")
                    st.rerun()


def _simple_registry(modality: str, investigation_id: str):
    sources = db_manager.get_sources_for_case(investigation_id, modality, exclude_test=True)
    if not sources:
        st.caption(f"No {modality.lower()} evidence registered in case {investigation_id} yet.")
        return
    for s in sources:
        sid = s["source_id"]
        ext = Path(s["source_name"]).suffix.upper().lstrip(".") or modality.upper()
        size_mb = round(s["file_size_bytes"] / 1024 ** 2, 2)
        with st.container(border=True):
            c_info, c_act = st.columns([3.5, 1.5])
            with c_info:
                st.markdown(f"**{s['camera_id']}** · `{s['source_name']}` ({ext} · {size_mb} MB)")
                st.caption(f"Uploaded: {s['upload_time']} · Pipeline Status: {s.get('processing_status') or 'Registered'}")
                st.code(f"SHA-256: {s['sha256_hash']}", language=None)
            with c_act:
                if modality == "Photo":
                    reports = db_manager.get_image_forensic_reports(source_id=sid)
                    fx_status = f"Screened ({reports[0]['report_id']})" if reports else "Not Screened"
                    st.caption(f"Forensics: **{fx_status}**")
                    if st.button("🔬 Run Digital Forensics Check", key=f"btn_img_fx_{sid}", use_container_width=True):
                        with st.spinner("Running EXIF, compression & Error Level Analysis..."):
                            try:
                                from services.forensics.image_forensics import run_image_forensic_audit
                                run_image_forensic_audit(s["file_path"], sid, expected_sha256=s["sha256_hash"],
                                                         investigation_id=investigation_id)
                                st.toast(f"Image forensics complete for {s['source_name']}")
                                st.rerun()
                            except Exception as exc:
                                st.error(f"Image forensics failed: {exc}")
                elif modality == "Audio":
                    ac_events = [e for e in db_manager.get_acoustic_events() if e.get("source_id") == sid]
                    fx_status = f"Screened ({len(ac_events)} event(s))" if ac_events else "Not Screened"
                    st.caption(f"Forensics: **{fx_status}**")
                    if st.button("🔬 Run Digital Forensics Check", key=f"btn_aud_fx_{sid}", use_container_width=True):
                        with st.spinner("Running waveform, spectrogram, clipping & acoustic event analysis..."):
                            try:
                                from services.audio.acoustic_forensics import run_acoustic_forensic_audit
                                res = run_acoustic_forensic_audit(s["file_path"], sid, investigation_id=investigation_id)
                                st.session_state[f"aud_fx_res_{sid}"] = res
                                st.toast(f"Acoustic forensics complete for {s['source_name']}")
                                st.rerun()
                            except Exception as exc:
                                st.error(f"Acoustic forensics failed: {exc}")

            if modality == "Photo":
                reports = db_manager.get_image_forensic_reports(source_id=sid)
                if reports:
                    rep = reports[0]
                    with st.expander(f"📄 View Forensic Report — {rep['report_id']}", expanded=False):
                        st.info(rep.get("summary", ""))
                        st.caption("⚠️ Error Level Analysis (ELA) is a screening technique and does NOT alone prove image manipulation.")
                        m1, m2, m3, m4 = st.columns(4)
                        m1.metric("Dimensions", f"{rep.get('width', 0)}×{rep.get('height', 0)}")
                        m2.metric("ELA Mean", f"{rep.get('ela_mean', 0):.2f}")
                        m3.metric("ELA P95", f"{rep.get('ela_p95', 0):.2f}")
                        m4.metric("Noise Spread", f"{rep.get('noise_variance_std', 0):.2f}")
                        v1, v2 = st.columns(2)
                        if rep.get("ela_heatmap_path") and Path(rep["ela_heatmap_path"]).is_file():
                            v1.image(rep["ela_heatmap_path"], caption="ELA Screening Heatmap", width="stretch")
                        if rep.get("noise_map_path") and Path(rep["noise_map_path"]).is_file():
                            v2.image(rep["noise_map_path"], caption="Local Noise Variance Map", width="stretch")
            elif modality == "Audio":
                ac_events = [e for e in db_manager.get_acoustic_events() if e.get("source_id") == sid]
                aud_res = st.session_state.get(f"aud_fx_res_{sid}")
                if ac_events or aud_res:
                    with st.expander(f"📄 View Forensic Report — {s['camera_id']}", expanded=False):
                        if aud_res:
                            m1, m2, m3, m4 = st.columns(4)
                            m1.metric("Duration", f"{aud_res.get('duration_sec', 0)}s")
                            m2.metric("Clipping Ratio", f"{aud_res.get('clipping_ratio', 0):.4%}")
                            m3.metric("Silence Ratio", f"{aud_res.get('silence_ratio', 0):.1%}")
                            m4.metric("Discontinuities", int(aud_res.get("discontinuities", 0)))
                            if aud_res.get("waveform_path") and Path(aud_res["waveform_path"]).is_file():
                                st.image(aud_res["waveform_path"], caption="Time-Domain Waveform", width="stretch")
                            if aud_res.get("spectrogram_path") and Path(aud_res["spectrogram_path"]).is_file():
                                st.image(aud_res["spectrogram_path"], caption="Mel-Spectrogram", width="stretch")
                        if ac_events:
                            st.dataframe(pd.DataFrame(ac_events)[["event_id", "start_sec", "end_sec", "event_label", "confidence", "spectral_summary"]], hide_index=True, width="stretch")


def _store_case_choice(inv_map: dict) -> None:
    case_id = inv_map.get(st.session_state.get("ev_lib_case_pick"))
    if case_id:
        st.session_state["active_investigation_id"] = case_id
    else:
        st.session_state.pop("active_investigation_id", None)


def render():
    page_header(
        "Evidence Library & Upload",
        "Files are stored unmodified, fingerprinted with SHA-256 at intake, validated and bound to the active "
        "investigation case. Identical hashes trigger a duplicate warning; different files with the same filename never overwrite.",
        eyebrow="Intake & Evidence Library",
    )

    # Active Investigation Case Selector + Create Case
    invs = db_manager.get_investigations()
    inv_map = {f"{i['investigation_id']} — {i['title']}": i["investigation_id"] for i in invs}
    inv_labels = list(inv_map.keys())
    active_case_id = active_investigation_id()

    c_case1, c_case2 = st.columns([3, 1.5])
    if inv_labels:
        # The session value is the single source of truth: the selector follows it (nothing is
        # preselected), and a user's choice is stored by the callback before the page is drawn.
        st.session_state["ev_lib_case_pick"] = next(
            (lbl for lbl in inv_labels if inv_map[lbl] == active_case_id), None)
        c_case1.selectbox("Active Investigation Case", inv_labels, index=None, placeholder="Select an investigation",
                          key="ev_lib_case_pick", on_change=_store_case_choice, args=(inv_map,))
    else:
        c_case1.caption("No investigations yet. Open a new case to begin.")

    with c_case2.expander("➕ Open New Case", expanded=False):
        new_title = st.text_input("Case Title", placeholder="e.g. Storefront Break-In", key="ev_new_case_title")
        new_cnum = st.text_input("Case Number", placeholder="e.g. CR-2026-1002", key="ev_new_case_num")
        if st.button("Create Case", key="btn_create_case", use_container_width=True) and new_title.strip():
            import uuid
            from datetime import datetime
            inv_id = f"INV-{datetime.now().strftime('%Y%m%d-%H%M%S')}-{uuid.uuid4().hex[:4].upper()}"
            created = db_manager.create_investigation(
                title=new_title.strip(),
                case_number=new_cnum.strip() or f"CR-{datetime.now().strftime('%Y%m%d')}",
                lead_investigator="Senior Digital Forensics Detective",
                investigation_id=inv_id,
            )
            st.session_state["active_investigation_id"] = created["investigation_id"]
            st.toast(f"Opened new case: {created['investigation_id']}")
            st.rerun()

    if not active_case_id:
        # Without a case nothing is listed, and nothing can be uploaded into a default case.
        st.info("No investigation selected. Select one above, or open a new case, to view or upload evidence.")
        return

    # Unified Evidence Library Table for Active Case
    case_sources = db_manager.get_sources_for_case(active_case_id, exclude_test=True)
    with st.expander(f"📚 Evidence Library — Case {active_case_id} ({len(case_sources)} registered item(s))", expanded=True):
        if case_sources:
            lib_df = pd.DataFrame([{
                "Evidence ID": s["source_id"],
                "Original Filename": s["source_name"],
                "Evidence Type": s["modality"],
                "Camera / Channel": s["camera_id"],
                "Associated Case": s.get("investigation_id", active_case_id),
                "Upload Date": s["upload_time"],
                "Processing Status": s.get("processing_status") or "Registered",
                "Registration Status": "Registered",
            } for s in case_sources])
            st.dataframe(lib_df, hide_index=True, width="stretch")
        else:
            st.info(f"No evidence registered in case **{active_case_id}** yet. Upload files below.")

    t_cctv, t_photo, t_audio, t_narr = st.tabs([
        "CCTV recordings", "Photographs", "Audio recordings", "Written incident narratives"
    ])

    for lvl, msg in st.session_state.pop(f"up_notices_{active_case_id}", []):
        getattr(st, lvl if hasattr(st, lvl) else "info")(msg)

    with st.expander("Examination Options During Upload (Three Independent Capabilities)", expanded=True):
        st.caption(
            "Select optional examinations to run automatically on newly uploaded evidence. Forensics never blocks "
            "object detection, transcription, or review."
        )
        oc1, oc2, oc3 = st.columns(3)
        with oc1:
            st.checkbox(
                "Option A — Digital Forensics Examination",
                key=f"up_opt_a_{active_case_id}",
                help="Controlled Atom-like workflow reusing all six existing TRACE-AI forensic workstations.",
            )
            st.caption("Container/media forensics, acoustic audit, coverage, document EXIF, hypotheses & derivative readiness.")
        with oc2:
            st.checkbox(
                "Option B — Standard CCTV Export Integrity Check",
                key=f"up_opt_b_{active_case_id}",
                help="Separate standard check comparing exported CCTV technical properties against uploaded CCTV evidence.",
            )
            st.caption("Container, codec, resolution, fps, bitrate, GOP, timestamps, metadata & A/V sync comparison.")
        with oc3:
            st.checkbox(
                "Option C — Advanced CCTV Source Integrity",
                key=f"up_opt_c_{active_case_id}",
                help="Deeper structural & temporal forensics (frame insertion/deletion/duplication/reordering, reference profile & original comparison).",
            )
            st.caption("Use the Advanced tab below for Mode 2 (Reference Profile) or Mode 3 (Original Recording) comparisons.")

    with t_cctv:
        files = st.file_uploader("CCTV recordings", type=VIDEO_TYPES, accept_multiple_files=True,
                                 key=f"cctv_file_uploader_widget_{active_case_id}")
        _intake(files, "CCTV", "_seen_cctv_uploads", active_case_id)
        exam_ids = st.session_state.get(f"upload_exam_ids_{active_case_id}")
        if exam_ids:
            render_integrity_panel(exam_ids, key=f"evidence_upload_{active_case_id}",
                                   title="Forensic integrity check of the uploaded videos", case_id=active_case_id)
        st.caption("Set each recording's verified start time and location in Settings so recordings can be compared "
                   "on one clock.")
        _cctv_registry(active_case_id)
    with t_photo:
        files = st.file_uploader("Scene photographs", type=IMAGE_TYPES, accept_multiple_files=True,
                                 key=f"photo_uploader_widget_{active_case_id}")
        _intake(files, "Photo", "_seen_photo_uploads", active_case_id)
        _simple_registry("Photo", active_case_id)
    with t_audio:
        files = st.file_uploader("Audio recordings", type=AUDIO_TYPES, accept_multiple_files=True,
                                 key=f"audio_file_uploader_widget_{active_case_id}")
        _intake(files, "Audio", "_seen_audio_uploads", active_case_id)
        _simple_registry("Audio", active_case_id)
    with t_narr:
        st.caption("Save a written incident narrative into the active case for Hybrid 3D Reconstruction (labelled HYPOTHETICAL).")
        narr_txt = case_draft(st.text_area, "Written Incident Narrative", active_case_id, "ev_narr_txt", height=120)
        if st.button("Save Narrative to Case Session", key="btn_save_ev_narr") and narr_txt.strip():
            st.session_state.setdefault("case_narratives", {})[active_case_id] = narr_txt.strip()
            # Hand the saved text to this investigation's 3D narrative box, and to no other.
            st.session_state.setdefault("case_drafts", {})[f"h3d_text_input_{active_case_id}"] = narr_txt.strip()
            db_manager.log_investigator_action("Saved Written Narrative", "Narrative", active_case_id, narr_txt.strip()[:150])
            st.success("Written narrative saved to active case session. Open Incident Reconstruction to generate events.")

    _render_upload_examinations_workbench(active_case_id, case_sources)


def _render_upload_examinations_workbench(case_id: str, case_sources: list) -> None:
    """Independent re-examination & reporting workbench for Options A, B, and C inside Evidence Upload."""
    import json
    from services.upload_integrity import (
        list_source_examinations,
        run_advanced_source_integrity,
        run_digital_forensics_workflow,
        run_standard_export_integrity_check,
    )

    st.divider()
    st.subheader("Forensic & CCTV Integrity Examinations (Existing Evidence — No Re-Upload Needed)")
    st.caption(
        "Each capability is independent and non-blocking: warnings or inconclusive findings never block object detection, "
        "transcription, or case review. Every re-examination creates a new timestamped record and Chain of Custody entry."
    )
    if not case_sources:
        st.info("Upload or register at least one evidence item above to run or review examinations.")
        return

    tab_a, tab_b, tab_c = st.tabs([
        "Option A — Digital Forensics Examination (6 Workstations)",
        "Option B — Standard CCTV Export Integrity Check",
        "Option C — Advanced CCTV Source Integrity & Native Signatures",
    ])

    all_opts = {f"{s['camera_id']} · {s['source_name']} ({s['modality']}) [{s['source_id'][:8]}]": s for s in case_sources}
    cctv_sources = [s for s in case_sources if str(s.get("modality") or "").upper() == "CCTV"]
    cctv_opts = {f"{s['camera_id']} · {s['source_name']} [{s['source_id'][:8]}]": s for s in cctv_sources}

    with tab_a:
        pick_a = st.selectbox("Select evidence for Digital Forensics workflow", list(all_opts), key=f"wb_a_pick_{case_id}")
        src_a = all_opts[pick_a]
        sid_a = src_a["source_id"]
        c_a1, c_a2, c_a3 = st.columns([2, 1.5, 1.5])
        reexam_a = c_a1.checkbox("Force fresh forensic re-examination", value=True, key=f"wb_a_reexam_{case_id}")
        make_enh = c_a2.checkbox("Create non-destructive enhancement copy", value=False, key=f"wb_a_enh_{case_id}")
        run_a = c_a3.button("Run Option A Workflow", type="primary", use_container_width=True, key=f"wb_a_btn_{case_id}")
        if run_a:
            with st.spinner("Executing Atom-like protocol progression across the six forensic workstations..."):
                try:
                    res_a = run_digital_forensics_workflow(
                        sid_a, case_id, reexamine=reexam_a, create_enhancement_derivative=make_enh,
                    )
                    st.success(f"Option A complete: {res_a['overall_status']} ({res_a['record_id']})")
                    st.rerun()
                except Exception as exc:
                    st.error(f"Digital Forensics workflow failed: {exc}")

        hist_a = list_source_examinations(case_id, sid_a, capability="DIGITAL_FORENSICS_EXAMINATION")
        if hist_a:
            latest_a = hist_a[0]
            st.markdown(f"**Latest Result ({latest_a['record_id']}):** `{latest_a['overall_status']}` · SHA-256 `{latest_a.get('actual_sha256', '')[:16]}...`")
            for w in latest_a.get("warnings") or []:
                st.warning(w)
            st.dataframe(pd.DataFrame([{
                "Protocol": s["protocol_id"],
                "Workstation": s["workstation"],
                "Mandatory": s["mandatory"],
                "Status": s["status"],
                "Duration (s)": s.get("duration_s", 0),
                "Summary": s["summary"],
            } for s in latest_a.get("stages") or []]), hide_index=True, width="stretch")
            st.download_button(
                "Download Option A Report (JSON)",
                json.dumps(latest_a, indent=2, default=str),
                file_name=f"{latest_a['record_id']}.json",
                mime="application/json",
                key=f"wb_a_dl_{latest_a['record_id']}",
            )
            if len(hist_a) > 1:
                with st.expander(f"Examination History ({len(hist_a)} runs)", expanded=False):
                    st.dataframe(pd.DataFrame([{
                        "Record ID": h["record_id"], "Examined At": h["examined_at"],
                        "Outcome": h["overall_status"], "Re-exam": h.get("reexamine", False),
                    } for h in hist_a]), hide_index=True, width="stretch")

    with tab_b:
        if not cctv_opts:
            st.info("No CCTV recordings in this investigation yet.")
        else:
            pick_b = st.selectbox("Select uploaded CCTV recording", list(cctv_opts), key=f"wb_b_pick_{case_id}")
            src_b = cctv_opts[pick_b]
            sid_b = src_b["source_id"]
            ref_choices = {"Self-consistency against registered source metadata": None}
            for lbl, rs in cctv_opts.items():
                if rs["source_id"] != sid_b:
                    ref_choices[f"Compare against case recording: {lbl}"] = rs["source_id"]
            ref_pick_lbl = st.selectbox("Comparison baseline", list(ref_choices), key=f"wb_b_ref_{case_id}")
            ref_prof_file = st.file_uploader(
                "Optional baseline export profile JSON (overrides comparison baseline if provided)",
                type=["json"], key=f"wb_b_json_{case_id}",
            )
            if st.button("Run Option B Standard Export Check", type="primary", key=f"wb_b_btn_{case_id}"):
                ref_prof_dict = None
                if ref_prof_file is not None:
                    try:
                        ref_prof_dict = json.loads(ref_prof_file.getvalue().decode("utf-8"))
                        if not isinstance(ref_prof_dict, dict):
                            raise ValueError("the baseline must be a JSON object")
                    except Exception as exc:
                        st.error(f"Invalid baseline JSON: {exc}")
                        ref_prof_dict = None
                with st.spinner("Extracting export profile and running Standard CCTV Export Integrity comparison..."):
                    res_b = run_standard_export_integrity_check(
                        sid_b,
                        case_id,
                        reference_source_id=ref_choices.get(ref_pick_lbl) if ref_prof_dict is None else None,
                        reference_profile=ref_prof_dict,
                    )
                    st.success(f"Standard CCTV Export Check complete: {res_b['assessment']} ({res_b['record_id']})")
                    st.rerun()

            hist_b = list_source_examinations(case_id, sid_b, capability="STANDARD_CCTV_EXPORT_INTEGRITY")
            if hist_b:
                latest_b = hist_b[0]
                st.markdown(f"**Latest Standard Export Report ({latest_b['record_id']}):** `{latest_b['assessment']}` (`{latest_b.get('comparison_mode')}`)")
                bm1, bm2, bm3 = st.columns(3)
                bm1.metric("Matched Properties", len(latest_b.get("matched_characteristics") or []))
                bm2.metric("Deviations", len(latest_b.get("deviations") or []))
                bm3.metric("Anomaly Indicators", len(latest_b.get("anomaly_indicators") or []))
                if latest_b.get("deviations"):
                    st.dataframe(pd.DataFrame(latest_b["deviations"]), hide_index=True, width="stretch")
                if latest_b.get("missing_reference_characteristics"):
                    st.caption("Missing reference properties (not fabricated): " + ", ".join(latest_b["missing_reference_characteristics"]))
                for lim in latest_b.get("limitations") or []:
                    st.caption(f"• {lim}")
                st.download_button(
                    "Download Standard Export Report (JSON)",
                    json.dumps(latest_b, indent=2, default=str),
                    file_name=f"{latest_b['record_id']}.json",
                    mime="application/json",
                    key=f"wb_b_dl_{latest_b['record_id']}",
                )

    with tab_c:
        if not cctv_opts:
            st.info("No CCTV recordings in this investigation yet.")
        else:
            pick_c = st.selectbox("Select CCTV recording for Advanced Source Integrity", list(cctv_opts), key=f"wb_c_pick_{case_id}")
            src_c = cctv_opts[pick_c]
            sid_c = src_c["source_id"]
            mode_labels = {
                "submitted_only": "Mode 1 — Submitted-footage-only structural & temporal forensics",
                "verified_reference_profile": "Mode 2 — Verified reference-profile comparison",
                "original_recording_comparison": "Mode 3 — Original-recording frame & stream comparison",
            }
            chosen_mode = st.radio(
                "Advanced Examination Mode",
                list(mode_labels.keys()),
                format_func=lambda k: mode_labels[k],
                key=f"wb_c_mode_{case_id}",
            )
            adv_ref_profile = None
            adv_orig_sid = None
            if chosen_mode == "verified_reference_profile":
                up_ref = st.file_uploader("Upload verified reference profile JSON (must include documented source & version)", type=["json"], key=f"wb_c_refjson_{case_id}")
                if up_ref is not None:
                    try:
                        adv_ref_profile = json.loads(up_ref.getvalue().decode("utf-8"))
                        if not isinstance(adv_ref_profile, dict):
                            raise ValueError("the reference profile must be a JSON object")
                    except Exception as exc:
                        adv_ref_profile = None
                        st.error(f"Could not parse reference profile JSON: {exc}")
            elif chosen_mode == "original_recording_comparison":
                orig_candidates = {lbl: s["source_id"] for lbl, s in cctv_opts.items() if s["source_id"] != sid_c}
                if orig_candidates:
                    orig_lbl = st.selectbox("Select verified original recording in this case", list(orig_candidates), key=f"wb_c_origpick_{case_id}")
                    adv_orig_sid = orig_candidates[orig_lbl]
                else:
                    st.caption("No second CCTV recording is registered in this case; Mode 3 will report INCONCLUSIVE until an original recording is available.")

            if st.button("Run Option C Advanced Integrity Analysis", type="primary", key=f"wb_c_btn_{case_id}"):
                with st.spinner("Running deeper frame-level, GOP, temporal & comparison analysis..."):
                    res_c = run_advanced_source_integrity(
                        sid_c,
                        case_id,
                        mode=chosen_mode,
                        reference_profile=adv_ref_profile,
                        original_source_id=adv_orig_sid,
                    )
                    st.success(f"Advanced CCTV Source Integrity ({chosen_mode}): {res_c['assessment']} ({res_c['record_id']})")
                    st.rerun()

            hist_c = list_source_examinations(case_id, sid_c, capability="ADVANCED_CCTV_SOURCE_INTEGRITY")
            if hist_c:
                latest_c = hist_c[0]
                st.markdown(f"**Latest Advanced Integrity Report ({latest_c['record_id']}, mode `{latest_c.get('mode')}`):** `{latest_c['assessment']}`")
                if latest_c.get("findings"):
                    st.dataframe(pd.DataFrame(latest_c["findings"]), hide_index=True, width="stretch")
                else:
                    st.info("No structural/temporal anomaly indicators flagged by current checks (does not guarantee authenticity).")
                for lim in latest_c.get("limitations") or []:
                    st.caption(f"• {lim}")
                st.download_button(
                    "Download Advanced Integrity Report (JSON)",
                    json.dumps(latest_c, indent=2, default=str),
                    file_name=f"{latest_c['record_id']}.json",
                    mime="application/json",
                    key=f"wb_c_dl_{latest_c['record_id']}",
                )



if __name__ == "__main__":
    render()
