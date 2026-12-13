"""Settings: evidence-source registry (camera IDs, locations, recording clocks), hardware, sample data and case reset."""

import os
import shutil
from datetime import datetime

import pandas as pd
import streamlit as st
import torch

from core.config import ARCHIVE_DIR, MASTER_DB_PATH, UPLOAD_DIR
from services.events.event_reconstruction import deactivate_case_events
from services.media import media_processor
from storage import db_manager
from ui import case_scope
from ui.components import page_header
from ui.state import active_investigation_id, device_info, sync_session_from_database
from ui.views.association_view import render_transit_settings


def _detector_label() -> str:
    """Display name of the detector weights in use (YOLO11s, or the YOLOv8n fallback)."""
    from services.detection.yolo_detector import detector_label

    return detector_label()


def _sources_registry(case_id: str):
    st.subheader("Evidence sources")
    st.caption(
        "Recording start times put recordings on a shared clock, which is what allows cross-camera and audio-to-video "
        "comparisons. Enter only verified times (from the recorder or an evidence log), not file or message timestamps. "
        "Locations are free-text site labels; cameras sharing a label are treated as the same place."
    )
    sources = case_scope.sources(case_id)
    if not sources:
        st.info(f"No evidence registered for investigation `{case_id}` yet.")
        return
    df = pd.DataFrame([{
        "source_id": s["source_id"], "Camera / channel": s["camera_id"], "File": s["source_name"],
        "Modality": s["modality"], "Location": s.get("location") or "",
        "Recording start (YYYY-MM-DD HH:MM:SS)": s.get("recorded_start") or "",
    } for s in sources])
    edited = st.data_editor(
        df, hide_index=True, width="stretch", key=f"settings_sources_editor_{case_id}",
        disabled=["source_id", "Camera / channel", "File", "Modality"],
        column_config={"source_id": st.column_config.TextColumn("Source ID")},
    )
    if st.button("Save source details", type="primary", key=f"btn_save_sources_{case_id}"):
        changed, errors = 0, []
        original = df.set_index("source_id")
        for _, row in edited.iterrows():
            sid = row["source_id"]
            loc = str(row["Location"] or "").strip()
            start = str(row["Recording start (YYYY-MM-DD HH:MM:SS)"] or "").strip()
            if loc == original.at[sid, "Location"] and start == original.at[sid, "Recording start (YYYY-MM-DD HH:MM:SS)"]:
                continue
            if start:
                try:
                    datetime.fromisoformat(start)
                except ValueError:
                    errors.append(f"{row['File']}: '{start}' is not a valid date-time (use YYYY-MM-DD HH:MM:SS).")
                    continue
            try:
                db_manager.update_source_metadata(sid, location=loc, recorded_start=start, investigation_id=case_id)
            except ValueError as exc:
                errors.append(f"{row['File']}: {exc}")
                continue
            changed += 1
        for e in errors:
            st.error(e)
        if changed:
            st.toast(f"Updated {changed} source(s) in {case_id}. Changes are recorded in the audit trail.")
            st.rerun()
        elif not errors:
            st.toast("No changes to save.")
    _align_by_sound(case_id, sources)


def _align_by_sound(case_id: str, sources) -> None:
    """X-TIME: estimate the clock offset between two of this case's recordings from shared sounds."""
    from services.audio import av_alignment as AV
    from services.media import media_processor

    candidates = [s for s in sources if s["modality"] in ("Audio", "CCTV")]
    if len(candidates) < 2:
        return
    with st.expander("Align a recording by its sound (estimate the clock offset)"):
        st.caption(AV.NOTE)
        labels = {f"{s['camera_id']} · {s['source_name']} ({s['modality']})"
                  + (" · start set" if s.get("recorded_start") else ""): s for s in candidates}
        ref_label = st.selectbox("Reference recording (ideally one with a verified start time)", list(labels),
                                 key=f"av_ref_{case_id}")
        other_label = st.selectbox("Recording to align", [l for l in labels if l != ref_label], key=f"av_other_{case_id}")
        max_off = st.number_input("Largest offset to consider (s)", 10, 3600, 600, key=f"av_max_{case_id}")
        ref, other = labels[ref_label], labels[other_label]
        state_key = f"av_result_{case_id}"
        if st.button("Estimate offset", key=f"btn_av_estimate_{case_id}"):
            paths = [media_processor.extract_audio_from_cctv(s["file_path"]) if s["modality"] == "CCTV" else s["file_path"]
                     for s in (ref, other)]
            if not all(paths):
                st.warning("One of the recordings has no audio track.")
            else:
                with st.spinner("Comparing the two soundtracks..."):
                    res = AV.align_files(paths[0], paths[1], max_offset_s=float(max_off))
                st.session_state[state_key] = {**res, "reference": ref["source_id"], "other": other["source_id"]}
        res = st.session_state.get(state_key)
        if not res or (res.get("reference"), res.get("other")) != (ref["source_id"], other["source_id"]):
            return
        if res.get("offset_s") is None:
            st.warning(f"No alignment: {res.get('detail')}")
            return
        st.write(f"Offset **{res['offset_s']:+.2f} s ± {res['uncertainty_s']:.2f} s**: the recording to align starts "
                 f"{res['offset_s']:+.2f} s into the reference. Peak correlation {res['peak_correlation']}, peak ratio "
                 f"{res['peak_ratio']}: **{res['verdict']}**.")
        if res["verdict"] != "CLEAR":
            st.caption(f"Not proposed: {res['detail']}.")
            return
        proposal = AV.proposed_start(ref.get("recorded_start"), res["offset_s"])
        if not proposal:
            st.caption("The reference has no verified start time, so only the relative offset is known.")
            return
        st.write(f"Proposed start of the recording to align: **{proposal}** (± {res['uncertainty_s']:.2f} s).")
        if st.button("Use the proposed start time", key=f"btn_av_apply_{case_id}"):
            try:
                db_manager.update_source_metadata(res["other"], recorded_start=proposal, investigation_id=case_id)
            except ValueError as exc:
                st.error(str(exc))
                return
            db_manager.log_investigator_action(
                "Recording aligned by sound", "EvidenceSource", res["other"],
                f"start {proposal} from reference {res['reference']}: offset {res['offset_s']:+.2f} s "
                f"± {res['uncertainty_s']:.2f} s, peak correlation {res['peak_correlation']}, ratio {res['peak_ratio']} "
                f"({res['method']}); accepted by the investigator")
            st.session_state.pop(state_key, None)
            st.toast("Start time set; the alignment and its uncertainty are in the audit trail.")
            st.rerun()


def _hardware():
    st.subheader("Processing hardware")
    _, device_str = device_info()
    rows = {
        "Detection device": device_str,
        "Vision model": f"{_detector_label()} (Ultralytics) with ByteTrack",
        "Speech model": "Faster-Whisper on CPU (int8), keeping GPU memory for detection",
        "Graph engine": "NetworkX (Louvain, Dijkstra, centrality) rendered with vis-network",
        "Case database": f"SQLite WAL, schema v{db_manager.get_schema_version()} ({MASTER_DB_PATH.name})",
    }
    if torch.cuda.is_available():
        props = torch.cuda.get_device_properties(0)
        rows["GPU memory"] = f"{props.total_memory / 1024 ** 3:.1f} GB"
    st.dataframe(pd.DataFrame(rows.items(), columns=["Component", "Value"]), hide_index=True, width="stretch")
    if not torch.cuda.is_available():
        st.warning("No CUDA GPU detected. Detection runs on the CPU and will be slower.")

    from services import gpu_coordinator

    st.markdown("**GPU sharing**")
    st.caption(f"Long GPU jobs (CCTV analysis, FIND searches, dense trajectories) share {gpu_coordinator.BATCH_SLOTS} "
               f"GPU slot(s). A job that waits more than {gpu_coordinator.wait_seconds():.0f} s, or starts with less "
               f"than {gpu_coordinator.min_free_mb():.0f} MB of GPU memory free, runs on the CPU and says so. "
               "CCTV analysis that runs out of GPU memory is repeated from the start on the CPU.")
    running = gpu_coordinator.active_jobs()
    if running:
        st.dataframe(pd.DataFrame([{"Job": r["owner"], "Device": r["device"], "Holds GPU slot": r["slot"]}
                                   for r in running]), hide_index=True, width="stretch")
    events = gpu_coordinator.recent_events()
    if events:
        with st.expander(f"Recent GPU waits and CPU fallbacks ({len(events)})"):
            st.dataframe(pd.DataFrame(events[::-1]), hide_index=True, width="stretch")


def _sample_loader(case_id: str):
    if os.environ.get("TRACE_AI_DEV_TOOLS") != "1":   # developer tool: never offered in the normal interface
        return
    samples = sorted(ARCHIVE_DIR.glob("*.mp4")) if ARCHIVE_DIR.exists() else []
    if not samples:
        return
    st.subheader("Archived sample footage")
    st.caption(f"{len(samples)} video(s) in {ARCHIVE_DIR.name}/. Already-registered files are skipped (matched by SHA-256). Target case: `{case_id}`.")
    if st.button("Register archived videos", key=f"btn_load_archived_samples_{case_id}"):
        db_manager.assert_investigation_exists(case_id)
        from services.media.intake import ingest_evidence

        loaded, rejected, in_case, elsewhere = 0, 0, 0, 0
        for sample_file in samples:
            # Shared intake: the archive file is hashed in place, an already-registered file (same SHA-256, any
            # case) is skipped before anything is copied, and the copy in uploads/ never replaces a different
            # same-named file (it gets a <sha12>_ name). Rejected copies go to quarantine; the archive is untouched.
            res = ingest_evidence(
                sample_file, "CCTV", "Settings sample loader", case_id, origin_ref=sample_file.name,
                target_dir=UPLOAD_DIR, quarantine_context=f"Settings sample loader ({case_id})",
                audit_action="Registered sample CCTV video",
                audit_details="Case: {case_id}, File: {name}, Camera: {device_id}",
                lifecycle_reason="Registered from the archived sample footage",
            )
            if res.status == "registered":
                loaded += 1
            elif res.status == "duplicate":
                if res.linkable:
                    elsewhere += 1
                else:
                    in_case += 1
            else:
                rejected += 1
        sync_session_from_database()
        msg = f"{loaded} new video(s) registered in {case_id}." if loaded else "No new video registered."
        if in_case:
            msg += f" {in_case} already in this case."
        if elsewhere:
            msg += (f" {elsewhere} already held by another investigation (not registered again; link them from "
                    "Evidence Upload if this case needs them).")
        if rejected:
            msg += f" {rejected} file(s) could not be registered (see the audit trail and chain of custody)."
        st.toast(msg)
        st.rerun()


def _case_reset(case_id: str):
    st.subheader("Reset derived case data")
    case_sources = case_scope.sources(case_id, include_test=True)
    case_obs = case_scope.observations(case_id)
    case_sids = [str(s["source_id"]) for s in case_sources]
    st.caption(
        f"Case `{case_id}` — {len(case_obs)} derived observation(s) across {len(case_sources)} registered source(s). "
        "Original media files, SHA-256 hashes, review history, audit logs, chain-of-custody records, and forensic examinations are preserved."
    )
    confirm = st.checkbox(
        f"I understand this clears derived observations and retires candidate events for investigation {case_id} only",
        key=f"chk_confirm_reset_{case_id}",
    )
    if st.button(f"Clear derived observations & retire events ({case_id})", key=f"btn_clear_case_obs_{case_id}", disabled=not confirm):
        db_manager.assert_investigation_exists(case_id)
        removed = db_manager.clear_case_observations(case_id)
        retired = deactivate_case_events(case_sids)
        sync_session_from_database()
        st.session_state.preview_images = []
        st.session_state.active_annotated_video = ""
        st.toast(f"Cleared {removed} observation(s) and retired {retired} candidate event(s) in {case_id}.")
        st.rerun()


def _reference_check():
    """DB-RI: read-only check of references between the four databases."""
    import pandas as pd

    from storage.cross_db_integrity import check_all

    st.subheader("Database references (read-only check)")
    st.caption("The event, cross-camera and relationship databases refer to recordings and observations in the main "
               "database by ID. This lists references whose target no longer exists. Nothing is deleted or repaired: "
               "a dangling reference may be the only trace of removed evidence.")
    if st.button("Check references now", key="btn_db_ref_check"):
        st.session_state["db_ref_report"] = check_all()
    report = st.session_state.get("db_ref_report")
    if report:
        st.metric("Dangling references", report["dangling_total"])
        st.dataframe(pd.DataFrame([{"Reference": c["check"], "Database": c["database"], "References": c["references"],
                                    "Dangling": c["dangling"], "Examples": ", ".join(c["examples"]),
                                    "Meaning": c["meaning"]} for c in report["checks"]]),
                     hide_index=True, width="stretch")
        if report["databases_missing"]:
            st.caption("Not found: " + ", ".join(report["databases_missing"]))


def _background_jobs(case_id: str):
    """One read-only view of the background work of this investigation (X-JOBS), plus recent FIND searches."""
    import pandas as pd

    from services.find.finder_engine import list_find_job_history
    from services.gatekeeper.gatekeeper import list_jobs

    st.subheader("Background jobs")
    st.caption("Status only. Cancel a FIND search on the FIND page. Jobs that an application stop interrupted are "
               "shown as FAILED or INTERRUPTED and can be run again.")
    jobs = list_jobs(case_id=case_id, limit=20)
    exams = case_scope.examinations(case_id)
    open_exams = exams[exams["status"].isin(["QUEUED", "RUNNING"])] if not exams.empty else exams
    c1, c2, c3 = st.columns(3)
    c1.metric("Processing jobs (latest 20)", len(jobs))
    c2.metric("Active processing jobs", sum(1 for j in jobs if j.get("status") in ("QUEUED", "RUNNING")))
    c3.metric("Examinations still running", len(open_exams))
    if jobs:
        st.dataframe(pd.DataFrame([{
            "Job": j["job_id"], "Operation": j["operation"], "Evidence": j.get("source_id") or "",
            "Status": j["status"], "Progress": j.get("progress"), "Created": j.get("created_at"),
            "Finished": j.get("finished_at") or "", "Note": j.get("error") or "",
        } for j in jobs]), hide_index=True, width="stretch")
    if not open_exams.empty:
        st.dataframe(open_exams[[c for c in ("exam_id", "status", "stage", "created_at") if c in open_exams.columns]],
                     hide_index=True, width="stretch")
        queued = open_exams[open_exams["status"] == "QUEUED"]
        if not queued.empty:
            from services.forensics import examination as FX

            pick = st.selectbox("Cancel a queued examination (not started yet)",
                                [f"{r.exam_id} · {r.file_name}" for r in queued.itertuples()],
                                key=f"cancel_exam_pick_{case_id}")
            if st.button("Cancel this examination", key=f"btn_cancel_exam_{case_id}"):
                exam_id = pick.split(" · ")[0]
                if case_scope.examination_in_case(exam_id, case_id) and FX.cancel_queued(exam_id):
                    st.toast("Cancelled; recorded in the audit trail and the custody chain.")
                    st.rerun()
                else:
                    st.warning("It had already started or finished, so it was not cancelled.")
    from services.detection import cctv_jobs

    cctv = cctv_jobs.list_jobs(case_id)
    if cctv:
        with st.expander(f"CCTV analysis jobs of this case ({len(cctv)})"):
            st.dataframe(pd.DataFrame([{"Job": j["job_id"], "Status": j["status"],
                                        "Recordings": f"{j.get('done', 0)} of {j.get('total', 0)}",
                                        "Submitted": j.get("submitted_at"), "Finished": j.get("finished_at") or ""}
                                       for j in cctv[:20]]), hide_index=True, width="stretch")
            st.caption("Cancel a running job on the CCTV analysis page.")
    finds = list_find_job_history(limit=10)
    with st.expander(f"FIND searches on this computer ({len(finds)}; not part of any investigation)"):
        if finds:
            st.dataframe(pd.DataFrame([{"Search": h.get("search_id"), "Query": h.get("search_query"),
                                        "Status": h.get("status"), "Submitted": h.get("submitted_at"),
                                        "Note": h.get("error") or ""} for h in finds]),
                         hide_index=True, width="stretch")
        else:
            st.caption("No FIND searches recorded.")


def render():
    page_header("Settings", "Evidence-source details, processing hardware, sample data and case reset.",
                eyebrow="Administration")
    case_id = active_investigation_id()
    if case_id:
        _sources_registry(case_id)
        st.divider()
        render_transit_settings()
        st.divider()
        _background_jobs(case_id)
    else:
        st.info("No active investigation selected. Select an investigation in Evidence Upload to manage case sources, transit windows, samples, or case reset.")
    st.divider()
    _hardware()
    st.divider()
    _reference_check()
    if case_id:
        st.divider()
        _sample_loader(case_id)
        st.divider()
        _case_reset(case_id)


if __name__ == "__main__":
    render()
