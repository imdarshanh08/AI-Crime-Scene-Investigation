"""Evidence intake: upload, hash and register CCTV recordings, photographs and audio."""

from pathlib import Path

import pandas as pd
import streamlit as st

from core.config import AUDIO_TYPES, IMAGE_TYPES, VIDEO_TYPES
from services.media import media_processor
from services.media.intake import register_upload
from storage import db_manager
from ui.components import page_header
from ui.state import sync_session_from_database, unprocessed_uploads
from ui.views.forensic_check_view import render_integrity_panel


def _intake(files, modality: str, state_key: str, investigation_id: str) -> None:
    pending, seen = unprocessed_uploads(files or [], state_key)
    if not pending:
        return
    registered = 0
    exam_ids = []
    batch = None
    if modality == "CCTV":
        from services.forensics.examination import new_batch_id

        batch = new_batch_id()
    with st.spinner(f"Hashing and registering {len(pending)} file(s)..."):
        for f in pending:
            seen.add(getattr(f, "file_id", f.name))
            result = register_upload(f, modality, batch_id=batch, investigation_id=investigation_id)
            if result.exam_id:
                exam_ids.append(result.exam_id)
            if result.status == "registered":
                registered += 1
            elif result.status == "duplicate":
                st.warning(result.message)
            else:
                st.error(result.message)
    if exam_ids:
        st.session_state["upload_exam_ids"] = exam_ids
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
                    st.image(meta["thumbnail_path"], width="stretch")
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
                                run_image_forensic_audit(s["file_path"], sid, expected_sha256=s["sha256_hash"])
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
                                res = run_acoustic_forensic_audit(s["file_path"], sid)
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
    cur_case = st.session_state.get("active_investigation_id", "INV-2026-HQ-0941")
    inv_labels = list(inv_map.keys())
    def_idx = next((idx for idx, lbl in enumerate(inv_labels) if inv_map[lbl] == cur_case), 0)

    c_case1, c_case2 = st.columns([3, 1.5])
    if inv_labels:
        picked_case_lbl = c_case1.selectbox("Active Investigation Case", inv_labels, index=def_idx, key="ev_lib_case_pick")
        active_case_id = inv_map[picked_case_lbl]
        st.session_state["active_investigation_id"] = active_case_id
    else:
        active_case_id = "INV-2026-HQ-0941"

    with c_case2.expander("➕ Open New Case", expanded=False):
        new_title = st.text_input("Case Title", placeholder="e.g. Storefront Break-In", key="ev_new_case_title")
        new_cnum = st.text_input("Case Number", placeholder="e.g. CR-2026-1002", key="ev_new_case_num")
        if st.button("Create Case", key="btn_create_case", use_container_width=True) and new_title.strip():
            import uuid
            from datetime import datetime
            inv_id = f"INV-{datetime.now().strftime('%Y%m%d-%H%M%S')}-{uuid.uuid4().hex[:4].upper()}"
            created = db_manager.create_investigation(
                inv_id,
                new_title.strip(),
                new_cnum.strip() or f"CR-{datetime.now().strftime('%Y%m%d')}",
                "Senior Digital Forensics Detective",
            )
            st.session_state["active_investigation_id"] = created["investigation_id"]
            st.toast(f"Opened new case: {created['investigation_id']}")
            st.rerun()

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
    with t_cctv:
        files = st.file_uploader("CCTV recordings", type=VIDEO_TYPES, accept_multiple_files=True,
                                 key="cctv_file_uploader_widget")
        _intake(files, "CCTV", "_seen_cctv_uploads", active_case_id)
        if st.session_state.get("upload_exam_ids"):
            render_integrity_panel(st.session_state["upload_exam_ids"], key="evidence_upload",
                                   title="Forensic integrity check of the uploaded videos")
        st.caption("Set each recording's verified start time and location in Settings so recordings can be compared "
                   "on one clock.")
        _cctv_registry(active_case_id)
    with t_photo:
        files = st.file_uploader("Scene photographs", type=IMAGE_TYPES, accept_multiple_files=True,
                                 key="photo_uploader_widget")
        _intake(files, "Photo", "_seen_photo_uploads", active_case_id)
        _simple_registry("Photo", active_case_id)
    with t_audio:
        files = st.file_uploader("Audio recordings", type=AUDIO_TYPES, accept_multiple_files=True,
                                 key="audio_file_uploader_widget")
        _intake(files, "Audio", "_seen_audio_uploads", active_case_id)
        _simple_registry("Audio", active_case_id)
    with t_narr:
        st.caption("Save a written incident narrative into the active case for Hybrid 3D Reconstruction (labelled HYPOTHETICAL).")
        narr_txt = st.text_area("Written Incident Narrative", value=st.session_state.get("h3d_narrative_text", ""), height=120, key="ev_narr_txt")
        if st.button("Save Narrative to Case Session", key="btn_save_ev_narr") and narr_txt.strip():
            st.session_state["h3d_narrative_text"] = narr_txt.strip()
            db_manager.log_investigator_action("Saved Written Narrative", "Narrative", active_case_id, narr_txt.strip()[:150])
            st.success("Written narrative saved to active case session. Open Incident Reconstruction to generate events.")


if __name__ == "__main__":
    render()
