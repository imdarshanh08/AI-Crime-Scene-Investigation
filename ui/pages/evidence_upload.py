"""Evidence intake: upload, hash and register CCTV recordings, photographs and audio."""

import hashlib
import json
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


# ---------------------------------------------------------------------------
# Notices (kept in session state so they survive st.rerun())
# ---------------------------------------------------------------------------
def _notify(bucket: str, case_id: str, level: str, msg: str) -> None:
    st.session_state.setdefault(f"{bucket}_{case_id}", []).append((level, msg))


def _show_notices(bucket: str, case_id: str) -> None:
    for lvl, msg in st.session_state.pop(f"{bucket}_{case_id}", []):
        getattr(st, lvl if lvl in ("info", "success", "warning", "error") else "info")(msg)


def _run_selected_upload_options(registered_sources: list, investigation_id: str) -> None:
    """Run the Option A / B / C examinations ticked for upload on newly registered evidence.

    Registration has already happened; a warning or failure here never undoes it. Option C at upload is always
    Mode 1 (submitted footage only): Modes 2 and 3 need inputs that are chosen in the examination section.
    """
    if not registered_sources:
        return
    opt_a = bool(st.session_state.get(f"up_opt_a_{investigation_id}", False))
    opt_b = bool(st.session_state.get(f"up_opt_b_{investigation_id}", False))
    opt_c = bool(st.session_state.get(f"up_opt_c_{investigation_id}", False))
    if not (opt_a or opt_b or opt_c):
        return

    from services.upload_integrity import (
        run_advanced_source_integrity,
        run_digital_forensics_workflow,
        run_standard_export_integrity_check,
    )

    with st.spinner("Running the examinations selected for upload..."):
        for src in registered_sources:
            sid = src["source_id"]
            name = src.get("source_name") or sid
            mod = str(src.get("modality") or "").upper()
            if opt_a:
                try:
                    res_a = run_digital_forensics_workflow(sid, investigation_id, reexamine=False)
                    _notify("up_notices", investigation_id, "info",
                            f"Option A for {name}: protocols {res_a['protocol_status']}; forensic assessment "
                            f"{res_a['forensic_assessment']} ({res_a['record_id']}).")
                except Exception as exc:
                    _notify("up_notices", investigation_id, "warning", f"Option A for {name} did not run: {exc}")
            if opt_b and mod == "CCTV":
                try:
                    res_b = run_standard_export_integrity_check(sid, investigation_id)
                    _notify("up_notices", investigation_id, "info",
                            f"Option B for {name} (no external baseline): {res_b['assessment']} ({res_b['record_id']}).")
                except Exception as exc:
                    _notify("up_notices", investigation_id, "warning", f"Option B for {name} did not run: {exc}")
            if opt_c and mod == "CCTV":
                try:
                    res_c = run_advanced_source_integrity(sid, investigation_id, mode="submitted_only")
                    _notify("up_notices", investigation_id, "info",
                            f"Option C Mode 1 for {name}: {res_c['assessment']} ({res_c['record_id']}).")
                except Exception as exc:
                    _notify("up_notices", investigation_id, "warning", f"Option C for {name} did not run: {exc}")


def _intake(files, modality: str, state_key: str, investigation_id: str) -> None:
    pending, seen = unprocessed_uploads(files or [], state_key)
    if not pending:
        return
    registered = 0
    registered_sources = []
    exam_ids = []
    batch = None
    new_offers = False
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
                if result.linkable and result.sha256:
                    # Shown above the uploader together with the "Link to this investigation" action.
                    offers = st.session_state.setdefault(f"link_offers_{investigation_id}", {})
                    offers[result.sha256] = {"name": f.name, "modality": modality}
                    _notify("up_notices", investigation_id, "warning", result.message)
                    new_offers = True
                else:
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
    if new_offers:
        st.rerun()


def _render_link_offers(investigation_id: str) -> None:
    """Files refused because another investigation already holds them: offer an explicit, recorded link."""
    offers = st.session_state.get(f"link_offers_{investigation_id}") or {}
    if not offers:
        return
    from services.media.intake import link_existing_evidence

    with st.container(border=True):
        st.markdown("**Evidence already held by another investigation**")
        st.caption("These files were not registered again because an identical file (same SHA-256) is already "
                   "evidence in another investigation. Linking re-verifies the stored original's SHA-256, adds it to "
                   "this investigation under its own ID without copying it, and records the link in this case's "
                   "chain of custody. The other investigation's record is not changed and is not shown here.")
        for sha, info in list(offers.items()):
            c1, c2, c3 = st.columns([4, 1.4, 1])
            c1.markdown(f"`{info['name']}` · {info['modality']} · SHA-256 `{sha[:16]}…`")
            if c2.button("Link to this investigation", key=f"btn_link_{investigation_id}_{sha[:16]}", type="primary"):
                res = link_existing_evidence(sha, investigation_id, source_name=info["name"],
                                             reason=f"uploaded copy of {info['name']} matched existing evidence")
                offers.pop(sha, None)
                if res.status == "linked":
                    if res.exam_id:
                        st.session_state.setdefault(f"upload_exam_ids_{investigation_id}", []).append(res.exam_id)
                    _notify("up_notices", investigation_id, "success", res.message)
                    sync_session_from_database()
                else:
                    _notify("up_notices", investigation_id, "warning" if res.status == "duplicate" else "error",
                            res.message)
                st.rerun()
            if c3.button("Dismiss", key=f"btn_link_dismiss_{investigation_id}_{sha[:16]}"):
                offers.pop(sha, None)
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
                    ac_events = db_manager.get_acoustic_events(source_id=sid, investigation_id=investigation_id)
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
                ac_events = db_manager.get_acoustic_events(source_id=sid, investigation_id=investigation_id)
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


def _render_upload_options(case_id: str) -> None:
    """Checkboxes for the examinations that run automatically on newly uploaded evidence (shown above the uploader)."""
    with st.expander("Optional examinations during upload", expanded=False):
        st.caption("Ticked examinations run on files registered from now on. Registration happens first; a warning "
                   "or inconclusive result never blocks detection, transcription or review.")
        c1, c2, c3 = st.columns(3)
        with c1:
            st.checkbox("Option A · Forensic examination", key=f"up_opt_a_{case_id}",
                        help="All evidence types. Validates the SHA-256 against intake, links the 11-test video "
                             "examination queued at intake (or reuses a completed one), and runs the acoustic and "
                             "photo/EXIF workstations where they apply.")
            st.caption("All evidence types")
        with c2:
            st.checkbox("Option B · Export integrity", key=f"up_opt_b_{case_id}",
                        help="Internal stream checks only at upload (no external baseline, so the result is "
                             "INCONCLUSIVE unless an indicator is found). Choose a baseline in the section below.")
            st.caption("CCTV only · no external baseline at upload")
        with c3:
            st.checkbox("Option C · Source integrity (Mode 1)", key=f"up_opt_c_{case_id}",
                        help="Frame, GOP and timestamp analysis of the submitted footage alone. Mode 2 (reference "
                             "profile) and Mode 3 (original recording) are run in the section below.")
            st.caption("CCTV only · Modes 2 and 3 below")


def render():
    page_header(
        "Evidence Library & Upload",
        "Files are stored unmodified, fingerprinted with SHA-256 at intake, validated and bound to the active "
        "investigation case. Identical hashes trigger a duplicate warning; different files with the same filename never overwrite.",
        eyebrow="Intake & Evidence Library",
    )

    # Active investigation: full-width selector on its own row, details below, "Open New Case" on the next row.
    invs = db_manager.get_investigations()
    inv_by_id = {i["investigation_id"]: i for i in invs}
    inv_map = {f"{i['investigation_id']} — {i['title']}": i["investigation_id"] for i in invs}
    inv_labels = list(inv_map.keys())
    active_case_id = active_investigation_id()

    if inv_labels:
        # The session value is the single source of truth: the selector follows it (nothing is
        # preselected), and a user's choice is stored by the callback before the page is drawn.
        st.session_state["ev_lib_case_pick"] = next(
            (lbl for lbl in inv_labels if inv_map[lbl] == active_case_id), None)
        st.selectbox("Active investigation case", inv_labels, index=None, placeholder="Select an investigation",
                     key="ev_lib_case_pick", on_change=_store_case_choice, args=(inv_map,))
        if active_case_id and active_case_id in inv_by_id:
            inv = inv_by_id[active_case_id]
            st.markdown(f"**{inv.get('title') or ''}**")
            st.caption(f"Case ID: {active_case_id} · Case number: {inv.get('case_number') or 'not set'}")
    else:
        st.caption("No investigations yet. Open a new case to begin.")

    with st.expander("➕ Open New Case", expanded=False):
        n1, n2 = st.columns(2)
        new_title = n1.text_input("Case Title", placeholder="e.g. Storefront Break-In", key="ev_new_case_title")
        new_cnum = n2.text_input("Case Number", placeholder="e.g. CR-2026-1002", key="ev_new_case_num")
        if st.button("Create Case", key="btn_create_case") and new_title.strip():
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
    linked_ids = {l["link_source_id"] for l in db_manager.get_case_evidence_links(active_case_id)}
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
                "Registration Status": ("Linked (shared original, SHA-256 verified)" if s["source_id"] in linked_ids
                                        else "Registered"),
            } for s in case_sources])
            st.dataframe(lib_df, hide_index=True, width="stretch")
        else:
            st.info(f"No evidence registered in case **{active_case_id}** yet. Upload files below.")

    st.subheader("Upload evidence")
    _show_notices("up_notices", active_case_id)
    _render_link_offers(active_case_id)
    _render_upload_options(active_case_id)

    t_cctv, t_photo, t_audio, t_narr = st.tabs([
        "CCTV recordings", "Photographs", "Audio recordings", "Written incident narratives"
    ])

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


# ---------------------------------------------------------------------------
# Examination workbench helpers
# ---------------------------------------------------------------------------
def _table(rows: list) -> pd.DataFrame:
    """DataFrame safe for st.dataframe: nested values become JSON text."""
    clean = []
    for r in rows or []:
        clean.append({k: (json.dumps(v, default=str) if isinstance(v, (list, dict)) else v) for k, v in r.items()})
    df = pd.DataFrame(clean)
    for col in df.columns:
        if df[col].map(lambda v: type(v).__name__).nunique() > 1:
            df[col] = df[col].map(lambda v: "" if v is None else str(v))
    return df


def _parse_json_upload(uploaded):
    """(raw_bytes, dict_or_None, error_text) for an uploaded JSON file."""
    if uploaded is None:
        return None, None, ""
    raw = uploaded.getvalue()
    try:
        data = json.loads(raw.decode("utf-8"))
    except Exception as exc:
        return raw, None, f"Not valid UTF-8 JSON: {exc}"
    if not isinstance(data, dict):
        return raw, None, "The file must contain a JSON object."
    return raw, data, ""


def _custody_note(rec: dict) -> None:
    cust = rec.get("custody") or {}
    if cust.get("status") == "FAILED":
        st.error(f"Chain of Custody entry could not be written for this record: {cust.get('error')}. The report "
                 "was saved; re-run the examination or record the custody event manually.")
    if cust.get("audit_log_status") == "FAILED":
        st.warning(f"Audit-log entry could not be written for this record: {cust.get('audit_log_error')}.")
    if cust.get("content_sha256"):
        st.caption(f"Report content SHA-256 (recorded in Chain of Custody): `{cust['content_sha256']}` · "
                   f"Examiner (self-declared, not authenticated): {rec.get('actor') or '-'}")


def _history(records: list, key: str, outcome_field: str = "assessment") -> None:
    if len(records) <= 1:
        return
    with st.expander(f"Examination history ({len(records)} runs, newest first)", expanded=False):
        st.dataframe(pd.DataFrame([{
            "Record ID": h.get("record_id"),
            "Examined at": h.get("examined_at"),
            "Mode / baseline": h.get("mode") or h.get("comparison_mode") or "",
            "Outcome": h.get(outcome_field) or h.get("overall_status") or "",
            "Custody": (h.get("custody") or {}).get("status", "not recorded (older record)"),
        } for h in records]), hide_index=True, width="stretch", key=key)


def _review_panel(case_id: str, rec: dict, key: str) -> None:
    """Investigator review of one record, kept in an append-only hash-chained sidecar (the record is never changed)."""
    from services.upload_integrity import REVIEW_STATUS_LABELS, read_review_chain, record_integrity, record_review

    path = rec.get("report_path") or ""
    integ = record_integrity(rec)
    chain = read_review_chain(path, rec.get("record_id", "")) if path else {"chain_status": "NO_REVIEWS",
                                                                            "entries": [], "errors": [],
                                                                            "current_status": "Pending"}
    with st.expander("Investigator review (self-declared reviewer)", expanded=False):
        r1, r2, r3 = st.columns(3)
        r1.metric("Forensic assessment (unchanged by review)",
                  str(rec.get("assessment") or rec.get("forensic_assessment") or "-"))
        r2.metric("Record integrity", "Hash matches" if not integ["failure"] else integ["status"])
        cur = chain.get("current_status")
        r3.metric("Review status", REVIEW_STATUS_LABELS.get(cur, "INTEGRITY FAILURE") if cur else "INTEGRITY FAILURE")
        st.caption("Epistemic class and conflict state: not assigned in this record; a review never changes them, "
                   "and it never changes the forensic assessment. The assessment is an indicator, not proof.")
        if integ["failure"]:
            st.error(integ["message"])
        if chain["chain_status"] == "BROKEN":
            st.error("Review history INTEGRITY FAILURE: " + "; ".join(chain["errors"][:5]))
        if chain["entries"]:
            st.dataframe(pd.DataFrame([{
                "#": e.get("seq"),
                "Status": REVIEW_STATUS_LABELS.get(e.get("review_status"), e.get("review_status")),
                "Reviewer (self-declared)": e.get("reviewer_name"),
                "Note": e.get("note"),
                "UTC time": e.get("reviewed_at_utc"),
                "Chain": "ok" if e.get("_chain_ok") else "FAILED",
                "Entry SHA-256": str(e.get("entry_sha256") or "")[:16] + "...",
            } for e in chain["entries"]]), hide_index=True, width="stretch", key=f"{key}_hist")
        with st.form(f"{key}_form", clear_on_submit=True):
            status = st.selectbox("Review status", list(REVIEW_STATUS_LABELS),
                                  format_func=lambda k: REVIEW_STATUS_LABELS[k], key=f"{key}_status")
            reviewer = st.text_input("Reviewer name (self-declared, not an authenticated identity)", key=f"{key}_who")
            note = st.text_area("Review note", key=f"{key}_note")
            if st.form_submit_button("Record review"):
                try:
                    res = record_review(case_id, rec.get("source_id", ""), rec.get("record_id", ""), status,
                                        reviewer, note)
                    msg = f"Review {res['seq']} recorded for {rec.get('record_id')}: {status}."
                    if res.get("audit_log_status") == "FAILED":
                        msg += f" Audit-log entry could not be written: {res.get('audit_log_error')}."
                    _notify("wb_notices", case_id, "success", msg)
                    st.rerun()
                except ValueError as exc:
                    st.error(str(exc))


def _download(rec: dict, label: str) -> None:
    st.download_button(label, json.dumps(rec, indent=2, default=str), file_name=f"{rec['record_id']}.json",
                       mime="application/json", key=f"dl_{rec['record_id']}")


def _render_characteristics_and_epistemic(container: dict, *, key_prefix: str) -> None:
    """Render the 11-characteristic 4-state table and 4-part epistemic breakdown when present."""
    rows = container.get("characteristics_table") or []
    summary = container.get("characteristics_summary") or {}
    if rows:
        st.markdown("**11 Canonical CCTV Export Characteristics**")
        if summary:
            c1, c2, c3, c4, c5 = st.columns(5)
            c1.metric("Selected", int(summary.get("selected_count", 0)))
            c2.metric("MATCH", int(summary.get("match_count", 0)))
            c3.metric("DEVIATION", int(summary.get("deviation_count", 0)))
            c4.metric("NOT VERIFIABLE", int(summary.get("not_verifiable_count", 0)))
            c5.metric("INCONCLUSIVE", int(summary.get("inconclusive_count", 0)))
        display_rows = [{
            "Characteristic": r.get("characteristic"),
            "Selected": "Yes" if r.get("selected", True) else "No",
            "Expected": "-" if r.get("expected_value") in (None, "") else str(r.get("expected_value")),
            "Actual": "-" if r.get("actual_value") in (None, "") else str(r.get("actual_value")),
            "Status": r.get("status"),
            "Explanation": r.get("explanation"),
        } for r in rows]
        st.dataframe(pd.DataFrame(display_rows), hide_index=True, width="stretch", key=f"{key_prefix}_char_tbl")

    ep = container.get("epistemic_breakdown") or {}
    if ep:
        with st.expander("Epistemic breakdown (facts vs indicators vs interpretations vs limits)", expanded=False):
            st.markdown("**1. Observed technical facts**")
            for item in ep.get("observed_technical_facts") or []:
                st.caption(f"• {item}")
            st.markdown("**2. Detected anomalies & deviations**")
            anoms = ep.get("detected_anomalies") or []
            if anoms:
                for item in anoms:
                    st.caption(f"• {item}")
            else:
                st.caption("• None flagged by current checks.")
            st.markdown("**3. Possible interpretations (non-exclusive)**")
            for item in ep.get("interpretations") or []:
                st.caption(f"• {item}")
            st.markdown("**4. Conclusions that CANNOT be established**")
            for item in ep.get("cannot_be_established") or []:
                st.caption(f"• {item}")


def _render_upload_examinations_workbench(case_id: str, case_sources: list) -> None:
    """Independent re-examination & reporting workbench for Options A, B, and C inside Evidence Upload."""
    st.divider()
    st.subheader("Forensic & CCTV integrity examinations")
    st.caption(
        "Run or repeat an examination on evidence already registered (no re-upload). Each run creates a new record "
        "and a Chain of Custody entry. Results are indicators for review: an anomaly is not proof of tampering, and "
        "no anomaly is not proof of authenticity. Warnings never block detection, transcription or review."
    )
    if not case_sources:
        st.info("Upload or register at least one evidence item above to run or review examinations.")
        return
    _show_notices("wb_notices", case_id)

    tab_a, tab_b, tab_c = st.tabs(["A · Forensic examination", "B · Export integrity", "C · Source integrity"])

    all_opts = {f"{s['camera_id']} · {s['source_name']} ({s['modality']}) [{s['source_id'][:8]}]": s for s in case_sources}
    cctv_sources = [s for s in case_sources if str(s.get("modality") or "").upper() == "CCTV"]
    cctv_opts = {f"{s['camera_id']} · {s['source_name']} [{s['source_id'][:8]}]": s for s in cctv_sources}

    with tab_a:
        _render_option_a(case_id, all_opts)
    with tab_b:
        _render_option_b(case_id, cctv_opts)
    with tab_c:
        _render_option_c(case_id, cctv_opts)


def _render_option_a(case_id: str, all_opts: dict) -> None:
    from services.upload_integrity import ASSESSMENT_LABELS, list_source_examinations, run_digital_forensics_workflow

    st.markdown("#### Option A — Digital Forensics Examination")
    st.caption(
        "P1 re-hashes the file and compares it with the intake SHA-256 (Gatekeeper). P2 (Workstation 1) links the "
        "11-test video examination: a completed one for the same bytes is reused, a queued or running one is shown, "
        "otherwise one is queued — never a second one beside it. P3 acoustic audit; P5 EXIF/text regions for "
        "photographs only. P4 coverage and P6 hypotheses are case-level context; P7 creates an enhancement copy only "
        "when asked."
    )
    pick_a = st.selectbox("Evidence item (required)", list(all_opts), key=f"wb_a_pick_{case_id}")
    src_a = all_opts[pick_a]
    sid_a = src_a["source_id"]
    c_a1, c_a2 = st.columns(2)
    reexam_a = c_a1.checkbox("Queue a fresh integrity examination", value=False, key=f"wb_a_reexam_{case_id}",
                             help="CCTV only. Queues a new 11-test examination instead of reusing a completed one. "
                                  "Not started if one is already queued or running.")
    make_enh = c_a2.checkbox("Create a non-destructive enhancement copy", value=False, key=f"wb_a_enh_{case_id}",
                             help="Optional. The original is never modified; the copy records its source hash.")
    if st.button("Run Option A", type="primary", key=f"wb_a_btn_{case_id}"):
        with st.spinner("Running the Digital Forensics protocols..."):
            try:
                res_a = run_digital_forensics_workflow(sid_a, case_id, reexamine=reexam_a,
                                                       create_enhancement_derivative=make_enh)
                _notify("wb_notices", case_id, "success",
                        f"Option A recorded {res_a['record_id']}: protocols {res_a['protocol_status']}; forensic "
                        f"assessment {res_a['forensic_assessment']}.")
                st.rerun()
            except ValueError as exc:
                st.error(f"Option A not run: {exc}")
            except Exception as exc:
                st.error(f"Option A failed: {type(exc).__name__}: {exc}")

    hist_a = list_source_examinations(case_id, sid_a, capability="DIGITAL_FORENSICS_EXAMINATION")
    if not hist_a:
        st.caption("No Option A record for this evidence item yet.")
        return
    latest = hist_a[0]
    protocol = latest.get("protocol_status") or latest.get("overall_status")
    assessment = latest.get("forensic_assessment") or "not recorded (older record)"
    st.markdown(f"**Latest record {latest['record_id']}** · {latest.get('examined_at', '')}")
    m1, m2 = st.columns(2)
    m1.metric("Protocol status", str(protocol))
    m2.metric("Forensic assessment", str(assessment))
    st.caption(ASSESSMENT_LABELS.get(assessment, "") + f" · SHA-256 at examination `{(latest.get('actual_sha256') or '')[:16]}...`")
    linked = latest.get("linked_exam_id")
    if linked and assessment == "PENDING":
        from storage import forensic_store

        ex = forensic_store.get_examination(linked) or {}
        if ex.get("status") == "COMPLETED":
            st.info(f"Linked examination {linked} has since completed: assessment {ex.get('assessment')}. "
                    "Details and review are in the Forensic integrity check panel.")
        elif ex:
            st.info(f"Linked examination {linked} is {ex.get('status')}.")
    for w in latest.get("warnings") or []:
        st.warning(w)
    st.dataframe(pd.DataFrame([{
        "Protocol": s["protocol_id"],
        "Workstation": s["workstation"],
        "Mandatory": s["mandatory"],
        "Status": s["status"],
        "Duration (s)": s.get("duration_s", 0),
        "Summary": s["summary"],
    } for s in latest.get("stages") or []]), hide_index=True, width="stretch", key=f"wb_a_tbl_{case_id}")
    for lim in latest.get("limitations") or []:
        st.caption(f"• {lim}")
    _custody_note(latest)
    _review_panel(case_id, latest, key=f"wb_a_rev_{case_id}_{latest['record_id']}")
    _download(latest, "Download Option A report (JSON)")
    _history(hist_a, key=f"wb_a_hist_{case_id}", outcome_field="overall_status")


def _render_option_b(case_id: str, cctv_opts: dict) -> None:
    from services.upload_integrity import (
        CANONICAL_EXPORT_CHARACTERISTICS,
        COMPARISON_THRESHOLDS,
        list_source_examinations,
        run_standard_export_integrity_check,
        validate_export_profile,
    )

    st.markdown("#### Option B — Standard CCTV Export Integrity Check")
    st.caption(
        "Compares container, codec, resolution, frame rate, bitrate, GOP, timestamp convention, A/V start offset, "
        "audio and metadata of the exported recording with ONE baseline, and runs internal stream checks (timestamps, "
        "decode order, compression regime). No built-in CCTV settings are assumed."
    )
    if not cctv_opts:
        st.info("No CCTV recordings in this investigation yet.")
        return
    pick_b = st.selectbox("Recording to examine (required)", list(cctv_opts), key=f"wb_b_pick_{case_id}")
    sid_b = cctv_opts[pick_b]["source_id"]
    baseline_labels = {
        "registered_source": "Another recording registered in this case",
        "investigator_profile": "Export-profile JSON supplied by me (self-declared)",
        "no_external_baseline": "No external baseline (internal stream checks only)",
    }
    baseline = st.radio("Baseline", list(baseline_labels), format_func=lambda k: baseline_labels[k], index=2,
                        key=f"wb_b_baseline_{case_id}")
    with st.expander("Select characteristics to compare (optional — leave empty for all 11)", expanded=False):
        sel_b = st.multiselect(
            "Canonical export characteristics",
            options=list(CANONICAL_EXPORT_CHARACTERISTICS),
            format_func=lambda k: f"{CANONICAL_EXPORT_CHARACTERISTICS[k]['number']}. {CANONICAL_EXPORT_CHARACTERISTICS[k]['label']}",
            default=[],
            key=f"wb_b_chars_{case_id}",
        )
    ready, why = True, ""
    ref_sid = None
    raw = None
    prof = None
    prof_name = ""
    if baseline == "registered_source":
        others = {lbl: s["source_id"] for lbl, s in cctv_opts.items() if s["source_id"] != sid_b}
        if others:
            ref_lbl = st.selectbox("Baseline recording (required)", list(others), key=f"wb_b_ref_{case_id}")
            ref_sid = others[ref_lbl]
            st.caption("The baseline recording must pass the Gatekeeper (its intake SHA-256 is re-verified).")
        else:
            ready, why = False, "A second CCTV recording must be registered in this case to use it as the baseline."
    elif baseline == "investigator_profile":
        up = st.file_uploader("Export-profile JSON (required)", type=["json"], key=f"wb_b_json_{case_id}_{sid_b}",
                              help="Keys as produced by TRACE-AI, e.g. container_format, video_codec, resolution "
                                   "(\"1920x1080\"), nominal_fps, regular_gop_frames, video_bitrate_kbps, has_audio, "
                                   "audio_codec, duration_s, av_start_offset_s; optional profile_id, provenance_claim.")
        raw, prof, err = _parse_json_upload(up)
        if up is None:
            ready, why = False, "Upload the export-profile JSON to run this comparison."
        elif err:
            ready, why = False, f"Profile rejected: {err}"
        else:
            fields, errors = validate_export_profile(prof)
            if errors:
                ready, why = False, "Profile rejected: " + "; ".join(errors)
            elif not fields:
                ready, why = False, "The profile states no comparable property."
            else:
                prof_name = up.name
                st.caption(f"Profile SHA-256 `{hashlib.sha256(raw).hexdigest()}` · {len(fields)} comparable field(s). "
                           "It is self-declared: an exact copy is kept with the report, and its provenance is not "
                           "verified by TRACE-AI.")
    else:
        st.caption("No external baseline: the outcome is INCONCLUSIVE unless an internal stream indicator is found. "
                   "Registered metadata comes from this same file and is not independent corroboration.")
    if why:
        st.warning(why)
    if st.button("Run Option B", type="primary", key=f"wb_b_btn_{case_id}", disabled=not ready):
        with st.spinner("Extracting the export profile and comparing it with the baseline..."):
            try:
                res_b = run_standard_export_integrity_check(
                    sid_b, case_id,
                    reference_source_id=ref_sid if baseline == "registered_source" else None,
                    reference_profile_bytes=raw if baseline == "investigator_profile" else None,
                    reference_profile_name=prof_name,
                    selected_characteristics=sel_b or None,
                )
                _notify("wb_notices", case_id, "success",
                        f"Option B recorded {res_b['record_id']}: {res_b['assessment']}.")
                st.rerun()
            except ValueError as exc:
                st.error(f"Option B not run: {exc}")
            except Exception as exc:
                st.error(f"Option B failed: {type(exc).__name__}: {exc}")

    hist_b = list_source_examinations(case_id, sid_b, capability="STANDARD_CCTV_EXPORT_INTEGRITY")
    if not hist_b:
        st.caption("No Option B record for this recording yet.")
        return
    latest = hist_b[0]
    st.markdown(f"**Latest record {latest['record_id']}** · {latest.get('examined_at', '')} · baseline "
                f"`{latest.get('comparison_mode')}`")
    st.metric("Assessment", latest["assessment"])
    if latest.get("assessment_reason"):
        st.caption(latest["assessment_reason"])
    base = latest.get("baseline") or {}
    if base.get("type") == "INVESTIGATOR_SUPPLIED_EXPORT_PROFILE":
        st.caption(f"Baseline: investigator-supplied profile (SELF-DECLARED, not verified) · SHA-256 "
                   f"`{base.get('sha256')}` · provenance claim: {base.get('provenance_claim') or 'none stated'}")
    elif base.get("type") == "REGISTERED_CASE_RECORDING":
        st.caption(f"Baseline: registered recording {base.get('reference_source_name')} "
                   f"({base.get('reference_source_id')})")
    bm1, bm2, bm3 = st.columns(3)
    bm1.metric("Matched properties", len(latest.get("matched_characteristics") or []))
    bm2.metric("Differences", len(latest.get("deviations") or []))
    bm3.metric("Stream indicators", len(latest.get("anomaly_indicators") or []))
    if latest.get("deviations"):
        st.dataframe(_table(latest["deviations"]), hide_index=True, width="stretch", key=f"wb_b_dev_{case_id}")
    if latest.get("anomaly_indicators"):
        st.dataframe(_table(latest["anomaly_indicators"]), hide_index=True, width="stretch", key=f"wb_b_anom_{case_id}")
    if latest.get("matched_characteristics"):
        with st.expander("Matched properties", expanded=False):
            st.dataframe(_table(latest["matched_characteristics"]), hide_index=True, width="stretch",
                         key=f"wb_b_match_{case_id}")
    if latest.get("missing_reference_characteristics"):
        st.caption("Not stated by the baseline (not compared, not invented): "
                   + ", ".join(latest["missing_reference_characteristics"]))
    _render_characteristics_and_epistemic(latest, key_prefix=f"wb_b_{case_id}_{latest['record_id']}")
    with st.expander("Comparison thresholds", expanded=False):
        st.json(latest.get("comparison_thresholds") or COMPARISON_THRESHOLDS)
    for lim in latest.get("limitations") or []:
        st.caption(f"• {lim}")
    _custody_note(latest)
    _review_panel(case_id, latest, key=f"wb_b_rev_{case_id}_{latest['record_id']}")
    _download(latest, "Download Option B report (JSON)")
    _history(hist_b, key=f"wb_b_hist_{case_id}")


def _apply_preset_to_ui_state(case_id: str, preset_id: str, presets: dict, canon_keys: list) -> None:
    """Populate Mode 2 characteristic checkboxes/inputs when user selects an illustrative preset."""
    chars = (presets.get(preset_id) or {}).get("characteristics") or {}
    for ckey in canon_keys:
        st.session_state[f"wb_c_chk_{case_id}_{ckey}"] = ckey in chars
        val = chars.get(ckey)
        if ckey in ("container_format", "video_codec", "resolution", "audio_codec"):
            st.session_state[f"wb_c_val_{case_id}_{ckey}"] = str(val or "")
        elif ckey == "frame_rate":
            d = val if isinstance(val, dict) else {}
            st.session_state[f"wb_c_fps_{case_id}"] = str(d.get("nominal_fps") or "")
            st.session_state[f"wb_c_fpsmode_{case_id}"] = str(d.get("frame_rate_mode") or "")
        elif ckey == "bitrate":
            d = val if isinstance(val, dict) else {}
            st.session_state[f"wb_c_br_{case_id}"] = str(d.get("video_bitrate_kbps") or "")
        elif ckey == "gop_keyframe_interval":
            d = val if isinstance(val, dict) else {}
            st.session_state[f"wb_c_gop_{case_id}"] = str(d.get("regular_gop_frames") or "")
        elif ckey == "timestamp_convention":
            d = val if isinstance(val, dict) else {}
            st.session_state[f"wb_c_ts_{case_id}"] = str(d.get("mode") or "monotonic_pts_cfr")
        elif ckey == "metadata_expectations":
            d = val if isinstance(val, dict) else {}
            st.session_state[f"wb_c_enc_{case_id}"] = str(d.get("encoder_tag") or "")
        elif ckey == "audio_properties":
            d = val if isinstance(val, dict) else {}
            st.session_state[f"wb_c_hasaud_{case_id}"] = "True" if d.get("has_audio") is True else ("False" if d.get("has_audio") is False else "")
            st.session_state[f"wb_c_sr_{case_id}"] = str(d.get("audio_sample_rate") or "")
            st.session_state[f"wb_c_ch_{case_id}"] = str(d.get("audio_channels") or "")
        elif ckey == "av_sync":
            d = val if isinstance(val, dict) else {}
            st.session_state[f"wb_c_av_{case_id}"] = str(d.get("av_start_offset_s") if d.get("av_start_offset_s") is not None else "0.0")


def _render_option_c(case_id: str, cctv_opts: dict) -> None:
    from services.upload_integrity import (
        CANONICAL_EXPORT_CHARACTERISTICS,
        ILLUSTRATIVE_EXPORT_PRESETS,
        MODE_LABELS,
        list_source_examinations,
        run_advanced_source_integrity,
        validate_reference_profile,
        validate_selected_characteristics,
    )

    st.markdown("#### Option C — Advanced CCTV Source Integrity")
    st.caption(
        "Deeper frame, GOP, timestamp, and export-characteristic analysis. Mode 1 needs only the recording; Mode 2 "
        "compares against self-selected CCTV export characteristics / illustrative preset or uploaded reference JSON; "
        "Mode 3 compares against a second registered recording of this case selected as the original."
    )
    if not cctv_opts:
        st.info("No CCTV recordings in this investigation yet.")
        return
    pick_c = st.selectbox("Recording to examine (required)", list(cctv_opts), key=f"wb_c_pick_{case_id}")
    sid_c = cctv_opts[pick_c]["source_id"]
    mode = st.radio("Mode", list(MODE_LABELS), format_func=lambda k: MODE_LABELS[k], key=f"wb_c_mode_{case_id}")
    ready, why = True, ""
    raw = None
    prof_name = ""
    orig_sid = None
    sel_chars_payload = None
    preset_choice = "none"
    claim_input = ""

    if mode == "reference_profile_comparison":
        m2_source = st.radio(
            "Reference baseline source",
            ["Configure characteristics / Preset", "Upload reference profile JSON"],
            key=f"wb_c_m2_src_{case_id}",
            horizontal=True,
        )
        if m2_source == "Configure characteristics / Preset":
            st.warning("Presets are illustrative starting points — NOT universal CCTV standards.")
            preset_options = ["none"] + list(ILLUSTRATIVE_EXPORT_PRESETS)
            preset_choice = st.selectbox(
                "Illustrative preset (optional starting point)",
                options=preset_options,
                index=0,
                format_func=lambda p: (
                    "— Select preset or configure below (none selected) —"
                    if p == "none" else ILLUSTRATIVE_EXPORT_PRESETS[p]["label"]
                ),
                key=f"wb_c_preset_{case_id}",
            )
            last_key = f"wb_c_preset_last_{case_id}"
            if st.session_state.get(last_key) != preset_choice:
                st.session_state[last_key] = preset_choice
                if preset_choice != "none":
                    _apply_preset_to_ui_state(
                        case_id, preset_choice, ILLUSTRATIVE_EXPORT_PRESETS,
                        list(CANONICAL_EXPORT_CHARACTERISTICS),
                    )

            claim_input = st.text_input(
                "Provenance / baseline note (optional; auto-labelled illustrative self-selected)",
                value="",
                placeholder="Illustrative self-selected profile",
                key=f"wb_c_claim_{case_id}",
            )

            chosen: dict = {}
            with st.expander("CCTV Export Characteristics Selection (tick >= 2 to compare)", expanded=False):
                for ckey, cmeta in CANONICAL_EXPORT_CHARACTERISTICS.items():
                    c_left, c_right = st.columns([1.4, 2.2])
                    ticked = c_left.checkbox(
                        f"{cmeta['number']}. {cmeta['label']}",
                        value=False,
                        key=f"wb_c_chk_{case_id}_{ckey}",
                        help=cmeta["description"],
                    )
                    if not ticked:
                        continue
                    if ckey in ("container_format", "video_codec", "resolution", "audio_codec"):
                        val_txt = c_right.text_input(
                            f"Expected {cmeta['short_label']}",
                            placeholder=cmeta["placeholder"],
                            key=f"wb_c_val_{case_id}_{ckey}",
                            label_visibility="collapsed",
                        ).strip()
                        if val_txt:
                            chosen[ckey] = val_txt
                    elif ckey == "frame_rate":
                        r1, r2 = c_right.columns(2)
                        fps_txt = r1.text_input("Nominal fps", placeholder="25", key=f"wb_c_fps_{case_id}").strip()
                        fps_m = r2.selectbox("Mode", ["", "CFR", "VFR"], key=f"wb_c_fpsmode_{case_id}")
                        fr_obj = {}
                        if fps_txt:
                            try:
                                fr_obj["nominal_fps"] = float(fps_txt)
                            except ValueError:
                                fr_obj["nominal_fps"] = fps_txt
                        if fps_m:
                            fr_obj["frame_rate_mode"] = fps_m
                        if fr_obj:
                            chosen[ckey] = fr_obj
                    elif ckey == "bitrate":
                        br_txt = c_right.text_input("Video bitrate (kbps)", placeholder="2000", key=f"wb_c_br_{case_id}").strip()
                        if br_txt:
                            try:
                                chosen[ckey] = {"video_bitrate_kbps": float(br_txt)}
                            except ValueError:
                                chosen[ckey] = {"video_bitrate_kbps": br_txt}
                    elif ckey == "gop_keyframe_interval":
                        gop_txt = c_right.text_input("Regular GOP (frames)", placeholder="25", key=f"wb_c_gop_{case_id}").strip()
                        if gop_txt:
                            try:
                                chosen[ckey] = {"regular_gop_frames": int(float(gop_txt))}
                            except ValueError:
                                chosen[ckey] = {"regular_gop_frames": gop_txt}
                    elif ckey == "timestamp_convention":
                        ts_m = c_right.selectbox(
                            "Timestamp convention",
                            ["monotonic_pts_cfr", "monotonic_pts", "monotonic_pts_vfr"],
                            key=f"wb_c_ts_{case_id}",
                            label_visibility="collapsed",
                        )
                        chosen[ckey] = {"mode": ts_m}
                    elif ckey == "metadata_expectations":
                        enc_txt = c_right.text_input("Expected encoder tag", placeholder="Lavf", key=f"wb_c_enc_{case_id}").strip()
                        if enc_txt:
                            chosen[ckey] = {"encoder_tag": enc_txt}
                    elif ckey == "audio_properties":
                        a1, a2, a3 = c_right.columns(3)
                        has_a = a1.selectbox("Audio present", ["", "True", "False"], key=f"wb_c_hasaud_{case_id}")
                        sr_txt = a2.text_input("Sample rate", placeholder="16000", key=f"wb_c_sr_{case_id}").strip()
                        ch_txt = a3.text_input("Channels", placeholder="1", key=f"wb_c_ch_{case_id}").strip()
                        ap_obj = {}
                        if has_a == "True":
                            ap_obj["has_audio"] = True
                        elif has_a == "False":
                            ap_obj["has_audio"] = False
                        if sr_txt:
                            try:
                                ap_obj["audio_sample_rate"] = int(sr_txt)
                            except ValueError:
                                ap_obj["audio_sample_rate"] = sr_txt
                        if ch_txt:
                            try:
                                ap_obj["audio_channels"] = int(ch_txt)
                            except ValueError:
                                ap_obj["audio_channels"] = ch_txt
                        if ap_obj:
                            chosen[ckey] = ap_obj
                    elif ckey == "av_sync":
                        av_txt = c_right.text_input("Expected A/V start offset (s)", value="0.0", key=f"wb_c_av_{case_id}").strip()
                        if av_txt:
                            try:
                                chosen[ckey] = {"av_start_offset_s": float(av_txt)}
                            except ValueError:
                                chosen[ckey] = av_txt

            if not chosen:
                ready, why = False, "Select an illustrative preset or tick at least 2 export characteristics to run Mode 2."
            else:
                norm_c, _flat_c, sel_errs = validate_selected_characteristics(chosen)
                if sel_errs:
                    ready, why = False, "Characteristic selection invalid: " + "; ".join(sel_errs)
                elif len(norm_c) < 2:
                    ready, why = False, "Tick at least 2 export characteristics with expected values to run Mode 2."
                else:
                    sel_chars_payload = norm_c
                    st.caption(f"{len(norm_c)} characteristic(s) selected · self-declared/illustrative baseline (not verified).")
        else:
            up = st.file_uploader("Reference profile JSON (required)", type=["json"], key=f"wb_c_refjson_{case_id}_{sid_c}",
                                  help="{\"profile_id\": ..., \"provenance_claim\": \"where this profile comes from\", "
                                       "\"version\": ..., \"reference_fields\": {\"video_codec\": \"h264\", \"resolution\": "
                                       "\"1920x1080\", ...}, \"inferred_fields\": {...}}")
            raw, prof, err = _parse_json_upload(up)
            if up is None:
                ready, why = False, "Upload the reference profile JSON to run Mode 2."
            elif err:
                ready, why = False, f"Profile rejected: {err}"
            else:
                ref_fields, _inf, claim, errors = validate_reference_profile(prof)
                if errors:
                    ready, why = False, "Profile rejected: " + "; ".join(errors)
                elif not claim or len(ref_fields) < 2:
                    ready, why = False, "The profile needs a provenance_claim and at least 2 reference_fields."
                else:
                    prof_name = up.name
                    st.caption(f"Profile SHA-256 `{hashlib.sha256(raw).hexdigest()}` · {len(ref_fields)} reference "
                               "field(s). Self-declared: kept as an exact copy; its provenance is not verified by TRACE-AI.")
    elif mode == "original_recording_comparison":
        others = {lbl: s["source_id"] for lbl, s in cctv_opts.items() if s["source_id"] != sid_c}
        if others:
            o_lbl = st.selectbox("Original recording (required) — registered in this case, selected by you",
                                 list(others), key=f"wb_c_origpick_{case_id}")
            orig_sid = others[o_lbl]
            st.caption("It must pass the Gatekeeper (intake SHA-256 re-verified). TRACE-AI does not establish that "
                       "it is camera-original.")
        else:
            ready, why = False, "Register the original recording in this case first; Mode 3 compares two registered recordings."
    if why:
        st.warning(why)
    if st.button("Run Option C", type="primary", key=f"wb_c_btn_{case_id}", disabled=not ready):
        with st.spinner("Running frame-level, GOP, temporal and comparison analysis..."):
            try:
                res_c = run_advanced_source_integrity(
                    sid_c, case_id, mode=mode,
                    reference_profile_bytes=raw if (mode == "reference_profile_comparison" and raw is not None) else None,
                    reference_profile_name=prof_name,
                    selected_characteristics=sel_chars_payload if mode == "reference_profile_comparison" else None,
                    preset_id=(preset_choice if (mode == "reference_profile_comparison" and preset_choice != "none") else None),
                    provenance_claim=claim_input,
                    original_source_id=orig_sid if mode == "original_recording_comparison" else None,
                )
                _notify("wb_notices", case_id, "success",
                        f"Option C ({MODE_LABELS.get(mode, mode)}) recorded {res_c['record_id']}: {res_c['assessment']}.")
                st.rerun()
            except ValueError as exc:
                st.error(f"Option C not run: {exc}")
            except Exception as exc:
                st.error(f"Option C failed: {type(exc).__name__}: {exc}")

    hist_c = list_source_examinations(case_id, sid_c, capability="ADVANCED_CCTV_SOURCE_INTEGRITY")
    if not hist_c:
        st.caption("No Option C record for this recording yet.")
        return
    latest = hist_c[0]
    rec_mode = latest.get("mode")
    st.markdown(f"**Latest record {latest['record_id']}** · {latest.get('examined_at', '')} · "
                f"{latest.get('mode_label') or MODE_LABELS.get(rec_mode, rec_mode)}")
    st.metric("Assessment", latest["assessment"])
    detail = latest.get("detail") or {}
    if latest.get("findings"):
        st.dataframe(_table(latest["findings"]), hide_index=True, width="stretch", key=f"wb_c_find_{case_id}")
    else:
        st.info("No structural/temporal anomaly indicators flagged by current checks (does not guarantee authenticity).")
    prov = detail.get("reference_provenance") or {}
    if prov:
        st.caption(f"Reference profile: {prov.get('origin', 'SELF_DECLARED')} (not verified) · SHA-256 `{prov.get('sha256', '-')}` · "
                   f"provenance claim: {prov.get('provenance_claim') or 'none stated'}")
        if detail.get("matched_fields") or detail.get("mismatched_fields") or detail.get("unmeasured_fields"):
            with st.expander("Reference fields compared", expanded=False):
                st.dataframe(_table((detail.get("mismatched_fields") or []) + (detail.get("matched_fields") or [])
                                    + (detail.get("unmeasured_fields") or [])),
                             hide_index=True, width="stretch", key=f"wb_c_ref_{case_id}")
    if detail.get("frame_comparison"):
        orig = detail.get("original") or {}
        if orig:
            st.caption(f"Original selected by the investigator: {orig.get('source_name')} ({orig.get('source_id')})")
        st.dataframe(_table([detail["frame_comparison"]]), hide_index=True, width="stretch", key=f"wb_c_fc_{case_id}")
    if detail.get("stream_comparison") or detail.get("timestamp_comparison"):
        with st.expander("Stream & timestamp deltas (Mode 3)", expanded=False):
            if detail.get("stream_comparison"):
                st.dataframe(_table([detail["stream_comparison"]]), hide_index=True, width="stretch",
                             key=f"wb_c_sc_{case_id}_{latest['record_id']}")
            if detail.get("timestamp_comparison"):
                st.dataframe(_table([detail["timestamp_comparison"]]), hide_index=True, width="stretch",
                             key=f"wb_c_tc_{case_id}_{latest['record_id']}")
    _render_characteristics_and_epistemic(detail, key_prefix=f"wb_c_{case_id}_{latest['record_id']}")
    for lim in latest.get("limitations") or []:
        st.caption(f"• {lim}")
    _custody_note(latest)
    _review_panel(case_id, latest, key=f"wb_c_rev_{case_id}_{latest['record_id']}")
    _download(latest, "Download Option C report (JSON)")
    _history(hist_c, key=f"wb_c_hist_{case_id}")


if __name__ == "__main__":
    render()
