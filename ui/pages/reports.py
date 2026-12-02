"""Investigation reports and data export."""

import html
from pathlib import Path

import streamlit as st

from services.reports import report_generator
from storage import db_manager
from ui import case_scope
from ui.components import page_header
from ui.state import active_investigation_id, get_evidence_graph


def render():
    page_header(
        "Investigation reports",
        "PDF dossier with evidence inventory, chronology, graph relationships, supporting and contradicting evidence, "
        "and a clear split between investigator-confirmed and AI-generated findings.",
        eyebrow="Reporting",
    )

    active_case_id = active_investigation_id()
    col_rep_meta, col_rep_actions = st.columns([2, 1.5])

    with col_rep_meta:
        # Each investigation has its own form: what was typed for one never fills in another.
        rep_title = case_scope.case_draft(st.text_input, "Case title", active_case_id, "txt_rep_title",
                                          placeholder="e.g. Theft at North Gate, 6 Nov 2026")
        rep_id = case_scope.case_draft(st.text_input, "Case reference", active_case_id, "txt_rep_id",
                                       placeholder="e.g. CR-2026-0142")
        rep_officer = case_scope.case_draft(st.text_input, "Lead investigator", active_case_id, "txt_rep_officer",
                                            placeholder="Name and unit")
        rep_notes = case_scope.case_draft(st.text_area, "Investigator summary", active_case_id, "txt_rep_notes",
                                          placeholder="Your summary of the case (optional)")

    report_paths = st.session_state.setdefault("report_paths", {})
    if active_case_id:
        st.caption(f"Case Scope Active: `{active_case_id}`")
    else:
        st.warning("No active investigation selected. Select an investigation in Evidence Upload before generating a case-scoped report.")

    with col_rep_actions:
        st.subheader("Generate PDF")
        missing = [n for n, v in (("case title", rep_title), ("case reference", rep_id), ("lead investigator", rep_officer))
                   if not v.strip()]
        if missing:
            st.caption("Required: " + ", ".join(missing) + ".")
        if st.button("Generate PDF report", type="primary", key="btn_gen_pdf_report", disabled=bool(missing) or not active_case_id):
            with st.spinner("Compiling dossier and generating PDF with ReportLab..."):
                sources = case_scope.sources(active_case_id)
                all_obs = case_scope.observations(active_case_id)
                events = case_scope.events(active_case_id)
                logs = case_scope.audit_trail(active_case_id)

                try:
                    pdf_path = report_generator.generate_pdf_report(
                        case_title=rep_title,
                        case_id=active_case_id,
                        investigator_name=rep_officer,
                        sources=sources,
                        observations_df=all_obs,
                        events_df=events,
                        audit_logs_df=logs,
                        notes=rep_notes,
                        evidence_graph=get_evidence_graph(investigation_id=active_case_id),
                        audit_scope_note=case_scope.AUDIT_SCOPE_NOTE,
                        report_ref=rep_id,
                    )
                except Exception as e:
                    st.error(f"Report generation failed: {e}")
                else:
                    report_paths[active_case_id] = pdf_path
                    db_manager.log_investigator_action(
                        action="Generated PDF report",
                        entity_type="Report",
                        entity_id=active_case_id,  # filed under the case, not the free-text reference
                        details=f"{rep_id}: {Path(pdf_path).name}"
                    )
                    st.success("Report generated.")

        case_pdf = report_paths.get(active_case_id, "") if active_case_id else ""
        if case_scope.is_file(case_pdf):
            with open(case_pdf, "rb") as f_pdf:
                st.download_button(
                    "Download PDF report",
                    f_pdf.read(),
                    file_name=Path(case_pdf).name,
                    mime="application/pdf",
                    key=f"btn_dl_final_pdf_{active_case_id}"
                )

        st.divider()
        st.subheader("Data export")
        all_obs = case_scope.observations(active_case_id)
        if not all_obs.empty:
            st.download_button(
                "Export this investigation's observations (CSV)",
                all_obs.to_csv(index=False).encode("utf-8"),
                file_name=f"observations_{active_case_id}.csv",
                mime="text/csv",
                key=f"btn_dl_final_csv_{active_case_id}"
            )
        else:
            st.caption("No observations to export for the selected investigation.")

    st.divider()
    st.subheader("CCTV summaries included in the report")
    st.caption("AI-synthesized activity overview for each camera feed, included directly in Section 3 of the PDF report.")

    summaries = report_generator.build_video_analytical_summaries(
        case_scope.sources(active_case_id), case_scope.observations(active_case_id))

    if summaries:
        for vid in summaries:
            with st.expander(f"📹 {vid['camera_id']}: {vid['source_name']} ({vid['duration_str']} | {vid['total_detections']} Detections)", expanded=False):
                c_info1, c_info2 = st.columns([1.5, 2.5])
                with c_info1:
                    st.markdown(f"""
                    - **Camera**: `{vid['camera_id']}`
                    - **Modality**: `{vid['modality']}`
                    - **Duration**: `{vid['duration_str']}`
                    - **Resolution**: `{vid['resolution_str']} @ {vid['fps_str']}`
                    - **File Size**: `{vid['size_mb_str']}`
                    - **SHA-256**: `{vid['sha256'][:16]}...`
                    """)
                with c_info2:
                    st.markdown(f"""
                    - **Total Sightings**: **{vid['total_detections']}**
                    - **Target Classes**: *{vid['class_summary']}*
                    - **Trajectories**: {vid['tracks_summary']}
                    - **Active Window**: `{vid['active_window']}`
                    - **Verification**: `{vid['status_map']['Approved']} Approved | {vid['status_map']['Pending']} Pending | {vid['status_map']['Rejected']} Rejected`
                    """)
                st.info(html.unescape(vid["narrative"].replace("<b>", "**").replace("</b>", "**").replace("<i>", "*").replace("</i>", "*")))
    else:
        st.info("No CCTV video sources registered in the selected investigation."
                if active_case_id else "Select an investigation to see its CCTV summaries.")


if __name__ == "__main__":
    render()
