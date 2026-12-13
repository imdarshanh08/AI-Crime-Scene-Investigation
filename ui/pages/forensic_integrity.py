"""FORENSIC INTEGRITY CHECK (Digital Forensics 2.0 Hub):
Unified evidence integrity examination across CCTV/Video, Image/Photo, Audio, and Chain of Custody.
"""

import json
from pathlib import Path

import pandas as pd
import streamlit as st

from core.config import AUDIO_TYPES, IMAGE_TYPES, VIDEO_TYPES
from services.audio.acoustic_forensics import run_acoustic_forensic_audit
from services.forensics import examination as FX
from services.forensics.image_forensics import run_image_forensic_audit
from services.media.intake import register_upload
from storage import db_manager
from ui import case_scope
from ui.components import page_header
from ui.state import active_investigation_id, sync_session_from_database, unprocessed_uploads
from ui.views.forensic_check_view import examination_history, render_integrity_panel


def _notice(case_id: str, level: str, text: str) -> None:
    """Keep an upload message until it is shown: the page reruns right after an upload."""
    st.session_state.setdefault(f"fx_notices_{case_id}", []).append((level, text))


def _show_notices(case_id: str) -> None:
    for level, text in st.session_state.pop(f"fx_notices_{case_id}", []):
        getattr(st, level)(text)


def _render_image_forensics_tab(case_id: str) -> None:
    st.markdown("Run **EXIF extraction, SHA-256 integrity verification, JPEG compression inspection, and Error Level Analysis (ELA)** screening on scene photographs.")
    st.caption("⚠️ **Forensic Principle:** ELA and compression anomalies are screening indicators only and do not independently prove manipulation.")

    img_files = st.file_uploader("Upload Image Evidence for Screening", type=IMAGE_TYPES, accept_multiple_files=True,
                                 key=f"fx_img_uploader_{case_id}")
    pending, seen = unprocessed_uploads(img_files or [], "_seen_fx_img_uploads")
    if pending:
        with st.spinner("Registering & screening uploaded photographs..."):
            for f in pending:
                seen.add(getattr(f, "file_id", f.name))
                res = register_upload(f, "Photo", investigation_id=case_id)
                if res.status != "registered":
                    _notice(case_id, "error" if res.status in ("invalid", "error") else "warning", res.message)
                if res.source:
                    run_image_forensic_audit(res.source["file_path"], res.source["source_id"],
                                             expected_sha256=res.source["sha256_hash"], investigation_id=case_id)
        sync_session_from_database()
        st.rerun()

    photos = case_scope.sources(case_id, "Photo")
    if not photos:
        st.info("No photograph evidence registered in this investigation yet.")
        return

    opts = {f"{s['camera_id']} · {s['source_name']}": s for s in photos}
    pick = st.selectbox("Select Registered Photograph", list(opts), key=f"fx_img_pick_{case_id}")
    src = opts[pick]
    if st.button("🔬 Run Image Forensics Check", type="primary", key="fx_img_run_btn"):
        with st.spinner("Computing SHA-256, EXIF, ELA heatmap, and local noise variance..."):
            run_image_forensic_audit(src["file_path"], src["source_id"], expected_sha256=src["sha256_hash"],
                                     investigation_id=case_id)
            st.toast("Image forensic screening complete.")
            st.rerun()

    reports = db_manager.get_image_forensic_reports(source_id=src["source_id"])
    if not reports:
        st.caption("Click **Run Image Forensics Check** to generate a forensic screening report.")
        return
    rep = reports[0]
    st.success(rep.get("summary", ""))
    c1, c2, c3, c4, c5 = st.columns(5)
    c1.metric("Format", rep.get("file_format", "N/A"))
    c2.metric("Dimensions", f"{rep.get('width', 0)}×{rep.get('height', 0)}")
    c3.metric("ELA Mean", f"{rep.get('ela_mean', 0):.2f}")
    c4.metric("ELA P95", f"{rep.get('ela_p95', 0):.2f}")
    c5.metric("Noise Spread", f"{rep.get('noise_variance_std', 0):.2f}")
    st.code(f"SHA-256: {rep['sha256_hash']}", language=None)

    col_a, col_b, col_c = st.columns(3)
    if Path(src["file_path"]).is_file():
        col_a.image(src["file_path"], caption="Original as stored", width="stretch")
    if rep.get("ela_heatmap_path") and Path(rep["ela_heatmap_path"]).is_file():
        col_b.image(rep["ela_heatmap_path"], caption="ELA Screening Heatmap", width="stretch")
    if rep.get("noise_map_path") and Path(rep["noise_map_path"]).is_file():
        col_c.image(rep["noise_map_path"], caption="Local Noise Variance Map", width="stretch")

    indicators = json.loads(rep.get("indicators_json") or "[]")
    if indicators:
        st.markdown("**Screening Indicators**")
        st.dataframe(pd.DataFrame(indicators), hide_index=True, width="stretch")

    with st.expander("EXIF & Compression Metadata", expanded=False):
        st.json({"exif": json.loads(rep.get("exif_json") or "{}"), "compression": json.loads(rep.get("compression_json") or "{}")})


def _render_audio_forensics_tab(case_id: str) -> None:
    st.markdown("Run **audio metadata inspection, clipping/silence/discontinuity analysis, waveform & Mel-spectrogram rendering, and sound-event classification**.")
    aud_files = st.file_uploader("Upload Audio Evidence for Screening", type=AUDIO_TYPES, accept_multiple_files=True,
                                 key=f"fx_aud_uploader_{case_id}")
    pending, seen = unprocessed_uploads(aud_files or [], "_seen_fx_aud_uploads")
    if pending:
        with st.spinner("Registering & analyzing audio evidence..."):
            for f in pending:
                seen.add(getattr(f, "file_id", f.name))
                res = register_upload(f, "Audio", investigation_id=case_id)
                if res.status != "registered":
                    _notice(case_id, "error" if res.status in ("invalid", "error") else "warning", res.message)
                if res.source:
                    st.session_state[f"fx_aud_latest_{res.source['source_id']}"] = run_acoustic_forensic_audit(
                        res.source["file_path"], res.source["source_id"], investigation_id=case_id
                    )
        sync_session_from_database()
        st.rerun()

    sources = case_scope.sources(case_id, "Audio") + case_scope.sources(case_id, "CCTV")
    if not sources:
        st.info("No audio or video evidence registered in this investigation yet.")
        return

    opts = {f"{s['camera_id']} · {s['source_name']} ({s['modality']})": s for s in sources}
    pick = st.selectbox("Select Audio or CCTV Source", list(opts), key=f"fx_aud_pick_{case_id}")
    src = opts[pick]
    if st.button("🔊 Run Acoustic Forensics Check", type="primary", key="fx_aud_run_btn"):
        with st.spinner("Extracting audio stream, rendering waveform & Mel-spectrogram, and detecting sound events..."):
            st.session_state[f"fx_aud_latest_{src['source_id']}"] = run_acoustic_forensic_audit(
                src["file_path"], src["source_id"], investigation_id=case_id)
            st.rerun()

    latest = st.session_state.get(f"fx_aud_latest_{src['source_id']}")
    if latest:
        if not latest.get("has_audio"):
            st.warning(latest.get("message", "No audio stream found."))
        else:
            meta = latest.get("metadata", {})
            c1, c2, c3, c4, c5 = st.columns(5)
            c1.metric("Sample Rate", f"{meta.get('native_sample_rate', 0)} Hz")
            c2.metric("Codec / Ch", f"{meta.get('codec', 'N/A')} / {meta.get('channels', 0)}")
            c3.metric("Clipping", f"{latest.get('clipping_ratio', 0):.3%}")
            c4.metric("Silence", f"{latest.get('silence_ratio', 0):.1%}")
            c5.metric("Discontinuities", int(latest.get("discontinuities", 0)))
            if latest.get("waveform_path") and Path(latest["waveform_path"]).is_file():
                st.image(latest["waveform_path"], caption="Time-Domain Waveform", width="stretch")
            if latest.get("spectrogram_path") and Path(latest["spectrogram_path"]).is_file():
                st.image(latest["spectrogram_path"], caption="Mel-Spectrogram", width="stretch")

    ac_events = [e for e in db_manager.get_acoustic_events(source_id=src["source_id"], investigation_id=case_id)]
    if ac_events:
        st.markdown("**Detected Acoustic Events**")
        st.dataframe(pd.DataFrame(ac_events)[["event_id", "start_sec", "end_sec", "event_label", "confidence", "spectral_summary", "review_status"]], hide_index=True, width="stretch")


def _render_chain_of_custody_tab(case_id: str) -> None:
    st.markdown("**Evidence Chain of Custody & Forensic Audit Ledger**")
    sources = case_scope.sources(case_id, include_test=True)
    if sources:
        st.dataframe(pd.DataFrame([{
            "Evidence ID": s["source_id"],
            "Channel / Label": s["camera_id"],
            "Modality": s["modality"],
            "Original Filename": s["source_name"],
            "Size (MB)": round(s["file_size_bytes"] / 1024 ** 2, 2),
            "Upload Timestamp": s["upload_time"],
            "SHA-256 at intake": s["sha256_hash"],
            "Status": s.get("processing_status") or "Registered",
        } for s in sources]), hide_index=True, width="stretch")

    from services.forensics import custody_seal

    events = custody_seal.custody_events(case_id)
    st.markdown(f"**Custody events ({len(events)})** (gatekeeper states, examinations, quarantine; oldest first)")
    if events:
        st.dataframe(pd.DataFrame(events)[["timestamp", "source_id", "actor", "action", "sha256_before",
                                           "sha256_after", "details"]], hide_index=True, width="stretch")
    seal = custody_seal.verify_case(case_id)
    label = {"INTACT": "✅ Sealed custody record unchanged", "ALTERED": "⛔ Sealed custody record ALTERED",
             "NO_SEAL": "Custody record not sealed yet"}[seal["status"]]
    (st.error if seal["status"] == "ALTERED" else st.info)(
        f"{label}. {seal['events_now']} event(s) now"
        + (f"; {seal['unsealed_events']} added since the last seal." if seal["unsealed_events"] else "."))
    if seal["seals"]:
        st.dataframe(pd.DataFrame([{"Seal": s.get("seal_id"), "Sealed at": s.get("sealed_at"),
                                    "Events covered": s.get("event_count"), "Check": s["status"],
                                    "Detail": s.get("detail") or "", "Chain hash": s.get("chain_hash")}
                                   for s in seal["seals"]]), hide_index=True, width="stretch")
    st.caption(custody_seal.LIMITATION)
    if st.button("Seal the custody record now", key=f"btn_seal_custody_{case_id}"):
        rec = custody_seal.seal_case(case_id, actor=st.session_state.get("reviewer_name") or "Self-declared Investigator")
        st.toast(f"Sealed {rec['event_count']} custody event(s).")
        st.rerun()

    audit_df = case_scope.audit_trail(case_id).head(200)
    st.markdown("**Processing Operations, Tool Versions & Investigator Review Audit Trail**")
    st.caption(case_scope.AUDIT_SCOPE_NOTE + " The 200 most recent are shown.")
    if not audit_df.empty:
        st.dataframe(audit_df, hide_index=True, width="stretch")
    else:
        st.caption("No audit entries recorded yet.")


def render():
    page_header(
        "Digital Forensics 2.0 — Evidence Integrity",
        "Every uploaded video, photograph, and audio item is hashed (SHA-256) before analysis and preserved unmodified. "
        "Run media authenticity, image ELA screening, acoustic forensics, and inspect the complete Chain of Custody.",
        eyebrow="Digital forensics 2.0",
    )
    case_id = active_investigation_id()
    opened = st.session_state.get("fi_open_exam")
    if opened:    # opened from the Evidence Graph: the examination record itself (case ownership checked inside)
        from ui.views.forensic_check_view import render_exam_detail

        with st.container(border=True):
            st.caption(f"Opened from the Evidence Graph: examination `{opened}` (read-only record; the original file "
                       "is unchanged).")
            render_exam_detail(opened, key="from_graph", case_id=case_id)
            if st.button("Close this record", key="fi_close_opened_exam"):
                st.session_state.pop("fi_open_exam", None)
                st.rerun()
    if not case_id:
        # Nothing is listed or accepted without a valid investigation.
        st.info("No active investigation selected. Select or create an investigation in Evidence Upload.")
        st.page_link("ui/pages/evidence_upload.py", label="Select or create investigation", icon=":material/folder_open:")
        return
    st.caption(f"Case Scope Active: `{case_id}`")
    _show_notices(case_id)
    t_new, t_existing, t_img, t_aud, t_history, t_coc = st.tabs([
        "Video: Upload & examine",
        "Video: Registered evidence",
        "Image forensics (EXIF & ELA)",
        "Audio forensics",
        "All video examinations",
        "Chain of custody",
    ])

    with t_new:
        files = st.file_uploader("CCTV videos (one or many)", type=VIDEO_TYPES, accept_multiple_files=True,
                                 key=f"fx_uploader_{case_id}")
        pending, seen = unprocessed_uploads(files or [], "_seen_fx_uploads")
        if pending:
            batch = FX.new_batch_id()
            ids = []
            with st.spinner(f"Registering and hashing {len(pending)} video(s)..."):
                for f in pending:
                    seen.add(getattr(f, "file_id", f.name))
                    res = register_upload(f, "CCTV", batch_id=batch, investigation_id=case_id)
                    if res.status in ("invalid", "error"):
                        st.error(f"{res.message} The file was not examined.")
                    elif res.status == "duplicate" and not res.exam_id:
                        st.warning(res.message)
                    elif res.exam_id:
                        ids.append(res.exam_id)
                        if res.status == "duplicate":
                            st.info(res.message + " Showing its existing examination.")
            st.session_state[f"fx_current_ids_{case_id}"] = ids
            sync_session_from_database()
        ids = st.session_state.get(f"fx_current_ids_{case_id}", [])
        if ids:
            render_integrity_panel(ids, key=f"investigate_upload_{case_id}", case_id=case_id)
        else:
            st.caption("Upload videos to start. Unsupported or corrupt files are reported, never silently skipped.")

    with t_existing:
        sources = case_scope.sources(case_id, "CCTV")
        if not sources:
            st.info("No registered CCTV evidence in this investigation.")
        else:
            opts = {f"{s['camera_id']} · {s['source_name']}": s for s in sources}
            chosen = st.multiselect("Recordings", list(opts), key=f"fx_existing_pick_{case_id}")
            if st.button("Examine selected", type="primary", disabled=not chosen, key="fx_existing_run"):
                batch = FX.new_batch_id()
                ids = [FX.submit_file(opts[c]["file_path"], "INVESTIGATE", opts[c]["source_id"], batch_id=batch,
                                      expected_sha256=opts[c]["sha256_hash"],
                                      recorded_start=opts[c].get("recorded_start") or "")
                       for c in chosen]
                st.session_state[f"fx_existing_ids_{case_id}"] = ids
            if st.session_state.get(f"fx_existing_ids_{case_id}"):
                render_integrity_panel(st.session_state[f"fx_existing_ids_{case_id}"],
                                       key=f"investigate_existing_{case_id}", case_id=case_id)

    with t_img:
        _render_image_forensics_tab(case_id)

    with t_aud:
        _render_audio_forensics_tab(case_id)

    with t_history:
        exams = case_scope.examinations(case_id)
        st.caption("Examinations that are not linked to a registered source of this investigation are not listed.")
        if not exams.empty:
            counts = exams["assessment"].value_counts().to_dict()
            c = st.columns(5)
            c[0].metric("Examinations", len(exams))
            c[1].metric("No anomaly", counts.get("NO_ANOMALY", 0))
            c[2].metric("Potential tampering", counts.get("POTENTIAL_TAMPERING", 0))
            c[3].metric("High concern", counts.get("HIGH_CONCERN", 0))
            c[4].metric("Hash mismatches", int((exams["hash_status"] == "MISMATCH").sum()))
        examination_history(key=f"all_{case_id}", case_id=case_id)

    with t_coc:
        _render_chain_of_custody_tab(case_id)
        st.divider()
        st.markdown("#### 🛡️ Unified Forensic Orchestrator & Evidence Gatekeeper")
        case_sources = case_scope.sources(case_id)
        if case_sources:
            from services.forensics.unified_orchestrator import run_unified_forensic_examination
            from services.gatekeeper import get_lifecycle_state

            src_opts = {f"{s['camera_id']} · {s['source_name']} ({s['modality']})": s for s in case_sources}
            picked = st.selectbox("Select Evidence for Unified Gatekeeper Examination", list(src_opts),
                                  key=f"ufx_pick_{case_id}")
            sel_src = src_opts[picked]
            lc = get_lifecycle_state(sel_src["source_id"])
            st.caption(f"Current Gatekeeper State: `{(lc or {}).get('state', 'REGISTERED')}` · SHA-256: `{sel_src.get('sha256_hash', '')[:16]}...`")
            if st.button("⚖️ Run Unified Forensic & Gatekeeper Check", type="primary", key="ufx_run_btn"):
                with st.spinner("Running modality-appropriate forensic checks & updating Gatekeeper..."):
                    rep = run_unified_forensic_examination(sel_src["source_id"])
                st.session_state["ufx_last_report"] = rep
                st.rerun()
            last_rep = st.session_state.get("ufx_last_report")
            if last_rep and last_rep.get("source_id") == sel_src["source_id"]:
                st.info(f"Overall: **{last_rep['overall_status']}** · Gatekeeper State: `{last_rep['gatekeeper_state']}` — {last_rep['reason']}")
                st.dataframe(pd.DataFrame(last_rep["tests"])[["test_key", "title", "status", "summary"]], hide_index=True, width="stretch")


if __name__ == "__main__":
    render()
