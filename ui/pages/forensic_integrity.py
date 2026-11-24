"""FORENSIC INTEGRITY CHECK: automatic Digital Forensics examination of every uploaded video."""

import streamlit as st

from core.config import VIDEO_TYPES
from services.forensics import examination as FX
from services.media.intake import register_upload
from storage import db_manager
from storage import forensic_store as store
from ui.components import page_header
from ui.state import sync_session_from_database, unprocessed_uploads
from ui.views.forensic_check_view import examination_history, render_integrity_panel


def render():
    page_header(
        "Forensic integrity check",
        "Every uploaded video is hashed (SHA-256) before analysis and examined automatically: metadata, frame "
        "continuity, duplicate frames, timestamps, compression, tampering indicators, audio, audio-video sync and "
        "coverage gaps. Results appear here as soon as each examination finishes.",
        eyebrow="Digital forensics",
    )
    t_new, t_existing, t_history = st.tabs(["Upload and examine", "Examine registered evidence", "All examinations"])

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


if __name__ == "__main__":
    render()
