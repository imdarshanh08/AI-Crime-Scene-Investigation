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
from storage import forensic_store as store
from ui.components import page_header
from ui.state import sync_session_from_database, unprocessed_uploads
from ui.views.forensic_check_view import examination_history, render_integrity_panel


def _render_image_forensics_tab() -> None:
    st.markdown("Run **EXIF extraction, SHA-256 integrity verification, JPEG compression inspection, and Error Level Analysis (ELA)** screening on scene photographs.")
    st.caption("⚠️ **Forensic Principle:** ELA and compression anomalies are screening indicators only and do not independently prove manipulation.")

    img_files = st.file_uploader("Upload Image Evidence for Screening", type=IMAGE_TYPES, accept_multiple_files=True, key="fx_img_uploader")
    pending, seen = unprocessed_uploads(img_files or [], "_seen_fx_img_uploads")
    if pending:
        with st.spinner("Registering & screening uploaded photographs..."):
            for f in pending:
                seen.add(getattr(f, "file_id", f.name))
                res = register_upload(f, "Photo")
                if res.source:
                    run_image_forensic_audit(res.source["file_path"], res.source["source_id"], expected_sha256=res.source["sha256_hash"])
        sync_session_from_database()
        st.rerun()

    photos = db_manager.get_all_sources("Photo")
    if not photos:
        st.info("No photograph evidence registered yet.")
        return

    opts = {f"{s['camera_id']} · {s['source_name']}": s for s in photos}
    pick = st.selectbox("Select Registered Photograph", list(opts), key="fx_img_pick")
    src = opts[pick]
    if st.button("🔬 Run Image Forensics Check", type="primary", key="fx_img_run_btn"):
        with st.spinner("Computing SHA-256, EXIF, ELA heatmap, and local noise variance..."):
            run_image_forensic_audit(src["file_path"], src["source_id"], expected_sha256=src["sha256_hash"])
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
        col_a.image(src["file_path"], caption="Original (Immutable)", width="stretch")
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


def _render_audio_forensics_tab() -> None:
    st.markdown("Run **audio metadata inspection, clipping/silence/discontinuity analysis, waveform & Mel-spectrogram rendering, and sound-event classification**.")
    aud_files = st.file_uploader("Upload Audio Evidence for Screening", type=AUDIO_TYPES, accept_multiple_files=True, key="fx_aud_uploader")
    pending, seen = unprocessed_uploads(aud_files or [], "_seen_fx_aud_uploads")
    if pending:
        with st.spinner("Registering & analyzing audio evidence..."):
            for f in pending:
                seen.add(getattr(f, "file_id", f.name))
                res = register_upload(f, "Audio")
                if res.source:
                    st.session_state[f"fx_aud_latest_{res.source['source_id']}"] = run_acoustic_forensic_audit(
                        res.source["file_path"], res.source["source_id"]
                    )
        sync_session_from_database()
        st.rerun()

    sources = db_manager.get_all_sources("Audio") + db_manager.get_all_sources("CCTV")
    if not sources:
        st.info("No audio or video evidence registered yet.")
        return

    opts = {f"{s['camera_id']} · {s['source_name']} ({s['modality']})": s for s in sources}
    pick = st.selectbox("Select Audio or CCTV Source", list(opts), key="fx_aud_pick")
    src = opts[pick]
    if st.button("🔊 Run Acoustic Forensics Check", type="primary", key="fx_aud_run_btn"):
        with st.spinner("Extracting audio stream, rendering waveform & Mel-spectrogram, and detecting sound events..."):
            st.session_state[f"fx_aud_latest_{src['source_id']}"] = run_acoustic_forensic_audit(src["file_path"], src["source_id"])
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

    ac_events = [e for e in db_manager.get_acoustic_events() if e.get("source_id") == src["source_id"]]
    if ac_events:
        st.markdown("**Detected Acoustic Events**")
        st.dataframe(pd.DataFrame(ac_events)[["event_id", "start_sec", "end_sec", "event_label", "confidence", "spectral_summary", "review_status"]], hide_index=True, width="stretch")


def _render_chain_of_custody_tab() -> None:
    st.markdown("**Immutable Evidence Chain of Custody & Forensic Audit Ledger**")
    sources = db_manager.get_all_sources()
    if sources:
        st.dataframe(pd.DataFrame([{
            "Evidence ID": s["source_id"],
            "Channel / Label": s["camera_id"],
            "Modality": s["modality"],
            "Original Filename": s["source_name"],
            "Size (MB)": round(s["file_size_bytes"] / 1024 ** 2, 2),
            "Upload Timestamp": s["upload_time"],
            "SHA-256 (Immutable Intake)": s["sha256_hash"],
            "Status": s.get("processing_status") or "Registered",
        } for s in sources]), hide_index=True, width="stretch")

    audit_df = db_manager.get_audit_log_df() if hasattr(db_manager, "get_audit_log_df") else pd.DataFrame()
    if audit_df.empty:
        with db_manager.get_db_connection() as conn:
            rows = conn.execute("SELECT * FROM investigator_audit_log ORDER BY timestamp DESC LIMIT 200").fetchall()
            audit_df = pd.DataFrame([dict(r) for r in rows])
    st.markdown("**Processing Operations, Tool Versions & Investigator Review Audit Trail**")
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
                                 key="fx_uploader")
        pending, seen = unprocessed_uploads(files or [], "_seen_fx_uploads")
        if pending:
            batch = FX.new_batch_id()
            ids = []
            with st.spinner(f"Registering and hashing {len(pending)} video(s)..."):
                for f in pending:
                    seen.add(getattr(f, "file_id", f.name))
                    res = register_upload(f, "CCTV", batch_id=batch)
                    if res.status in ("invalid", "error"):
                        st.error(f"{f.name}: {res.message} The file was not examined.")
                    elif res.exam_id:
                        ids.append(res.exam_id)
                        if res.status == "duplicate":
                            st.info(res.message + " Showing its existing examination.")
            st.session_state["fx_current_ids"] = ids
            sync_session_from_database()
        ids = st.session_state.get("fx_current_ids", [])
        if ids:
            render_integrity_panel(ids, key="investigate_upload")
        else:
            st.caption("Upload videos to start. Unsupported or corrupt files are reported, never silently skipped.")

    with t_existing:
        sources = [s for s in db_manager.get_all_sources("CCTV")]
        if not sources:
            st.info("No registered CCTV evidence.")
        else:
            opts = {f"{s['camera_id']} · {s['source_name']}": s for s in sources}
            chosen = st.multiselect("Recordings", list(opts), key="fx_existing_pick")
            if st.button("Examine selected", type="primary", disabled=not chosen, key="fx_existing_run"):
                batch = FX.new_batch_id()
                ids = [FX.submit_file(opts[c]["file_path"], "INVESTIGATE", opts[c]["source_id"], batch_id=batch,
                                      expected_sha256=opts[c]["sha256_hash"],
                                      recorded_start=opts[c].get("recorded_start") or "")
                       for c in chosen]
                st.session_state["fx_existing_ids"] = ids
            if st.session_state.get("fx_existing_ids"):
                render_integrity_panel(st.session_state["fx_existing_ids"], key="investigate_existing")

    with t_img:
        _render_image_forensics_tab()

    with t_aud:
        _render_audio_forensics_tab()

    with t_history:
        exams = store.list_examinations()
        if not exams.empty:
            counts = exams["assessment"].value_counts().to_dict()
            c = st.columns(5)
            c[0].metric("Examinations", len(exams))
            c[1].metric("No anomaly", counts.get("NO_ANOMALY", 0))
            c[2].metric("Potential tampering", counts.get("POTENTIAL_TAMPERING", 0))
            c[3].metric("High concern", counts.get("HIGH_CONCERN", 0))
            c[4].metric("Hash mismatches", int((exams["hash_status"] == "MISMATCH").sum()))
        examination_history(key="all")

    with t_coc:
        _render_chain_of_custody_tab()
        st.divider()
        st.markdown("#### 🛡️ Unified Forensic Orchestrator & Evidence Gatekeeper")
        active_case_id = st.session_state.get("active_investigation_id")
        case_sources = (
            db_manager.get_sources_for_case(active_case_id, exclude_test=True)
            if active_case_id
            else db_manager.get_all_sources()
        )
        if case_sources:
            from services.forensics.unified_orchestrator import run_unified_forensic_examination
            from services.gatekeeper import get_lifecycle_state

            src_opts = {f"{s['camera_id']} · {s['source_name']} ({s['modality']})": s for s in case_sources}
            picked = st.selectbox("Select Evidence for Unified Gatekeeper Examination", list(src_opts), key="ufx_pick")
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
