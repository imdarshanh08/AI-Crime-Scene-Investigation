"""Investigation dashboard: case status at a glance. Every figure is read from the case data."""

import base64
from datetime import datetime
from pathlib import Path

import pandas as pd
import streamlit as st

from core.config import ANNOTATED_VIDEOS_DIR
from services.evidence_graph import analysis as A
from services.evidence_graph import schema as S
from services.evidence_graph.visualization import render_graph_html
from services.media import media_processor
from services.reports.report_generator import build_video_analytical_summaries
from storage import db_manager
from ui import case_scope
from ui.components import page_header, workflow_strip
from ui.state import active_investigation_id, get_evidence_graph


def _integrity_audit(sources, case_id: str):
    results, verified, tampered, missing = [], 0, 0, 0
    for s in sources:
        fpath = Path(s["file_path"])
        stored = (s["sha256_hash"] or "").lower()
        if not fpath.exists():
            status, live = "Missing on disk", ""
            missing += 1
        else:
            try:
                _, live = media_processor.hash_file_stream(fpath)
                if live.lower() == stored:
                    status = "Verified"
                    verified += 1
                else:
                    status = "Hash mismatch"
                    tampered += 1
            except OSError as e:
                status, live = f"Read error: {e}", ""
                tampered += 1
        results.append({"Camera / ID": s["camera_id"], "File": s["source_name"], "Modality": s["modality"],
                        "Registered SHA-256": stored, "Computed SHA-256": live, "Result": status})
    summary = f"Total {len(sources)} | verified {verified} | mismatched {tampered} | missing {missing}"
    db_manager.log_investigator_action("Cryptographic integrity audit", "EvidenceSource", case_id, summary)
    return {"results": results, "verified": verified, "tampered": tampered, "missing": missing,
            "total": len(sources), "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S")}


def _iframe(html: str, height: int = 580) -> None:
    if hasattr(st, "iframe"):
        st.iframe(html, height=height)
    else:
        import streamlit.components.v1 as components

        components.html(html, height=height, scrolling=False)


def render():
    page_header("Forensic Investigation Console", 
                "Unified Multimodal Intelligence: Synchronized CCTV Surveillance, Deep Graph Linking, and Incident Reconstruction.",
                eyebrow="Central Command")

    active_case_id = active_investigation_id()
    if active_case_id:
        sources = db_manager.get_sources_for_case(active_case_id, exclude_test=True)
        obs = db_manager.get_all_observations_df(investigation_id=active_case_id)
        eg = get_evidence_graph(investigation_id=active_case_id)
        st.caption(f"Case Scope Active: `{active_case_id}`")
    else:
        sources = []
        obs = pd.DataFrame()
        eg = get_evidence_graph()
        st.info("No active investigation selected. Select or create an investigation in Evidence Upload.")
    summary = eg.summary()

    cctv = [s for s in sources if s["modality"] == "CCTV"]
    processed = sum(1 for s in cctv if s.get("processing_status") == "Processed")
    n_obs = 0 if obs.empty else len(obs)
    visual = 0 if obs.empty else int(obs["Modality"].isin(["CCTV", "Photo"]).sum())
    audio_segments = 0 if obs.empty else int((obs["Modality"] == "Audio").sum())
    pending = 0 if obs.empty else int((obs["Review Status"] == "Pending").sum())
    reviewed = n_obs - pending
    events = summary["node_types"].get(S.EVENT, 0)
    evidential = sum(c for rel, c in summary["relations"].items() if rel in S.EVIDENTIAL_RELATIONS)
    reports = case_scope.report_count(active_case_id)

    workflow_strip([
        ("Evidence", len(sources), "Upload files", len(sources) > 0),
        ("Analysed", f"{processed}/{len(cctv)}" if cctv else "0", "Run CCTV analysis", bool(cctv) and processed == len(cctv)),
        ("Events", events, "Reconstruct events", events > 0),
        ("Relationships", evidential, "Build the graph", evidential > 0),
        ("Reviewed", f"{reviewed}/{n_obs}" if n_obs else "0", "Review AI findings", n_obs > 0 and pending == 0),
        ("Reports", reports, "Generate a report", reports > 0),
    ])

    m = st.columns(4) + st.columns(3)          # two rows: seven labels in one row were truncated
    m[0].metric("Evidence Files", len(sources))
    m[1].metric("CCTV Feeds", f"{processed} / {len(cctv)}", help="Processed / registered CCTV recordings.")
    m[2].metric("Objects Detected", visual)
    m[3].metric("Events Extracted", events)
    m[4].metric("Audio Segments", audio_segments)
    m[5].metric("Graph Edges", evidential, help="Evidential graph relationships.")
    m[6].metric("Pending Review", pending)

    # -------------------------------------------------------------
    # 5-CAMERA LIVE SURVEILLANCE MATRIX
    # -------------------------------------------------------------
    from html import escape as _esc
    from core.timebase import Timebase as _Timebase
    _tb_dash = _Timebase.from_sources(cctv)
    if cctv and all(_tb_dash.is_anchored(s["source_id"]) for s in cctv):   # Timebase has no all_anchored()
        _tb_label = "TIMEBASE ANCHORED // VERIFIED START TIMES"
        _tb_color = "#10b981"
    elif cctv:
        _tb_label = "SOURCE-RELATIVE CLOCKS // NO VERIFIED SYNC"
        _tb_color = "#f59e0b"
    else:
        _tb_label = "NO CCTV FEEDS REGISTERED"
        _tb_color = "#94a3b8"

    st.markdown(f"""
    <div style="margin-top: 24px; margin-bottom: 8px; display: flex; justify-content: space-between; align-items: flex-end;">
        <div>
            <div style="font-family: 'JetBrains Mono'; font-size: 11px; color: #38bdf8; font-weight: 700; text-transform: uppercase;">SURVEILLANCE COVERAGE MATRIX</div>
            <div style="font-size: 17px; font-weight: 700; color: #f8fafc;">CCTV Camera Network ({len(cctv)} feed(s))</div>
        </div>
        <div style="font-size: 11px; color: {_tb_color}; font-family: 'JetBrains Mono'; display: flex; align-items: center; gap: 6px;">
            <span style="display:inline-block; width:6px; height:6px; border-radius:50%; background:{_tb_color}; box-shadow:0 0 8px {_tb_color};"></span>
            <span>{_tb_label}</span>
        </div>
    </div>
    """, unsafe_allow_html=True)

    if cctv:
        # Show cameras in a 5-column or 3-2 grid
        c_cols = st.columns(min(len(cctv), 5))
        for idx, s in enumerate(cctv[:5]):
            with c_cols[idx]:
                cam_id = _esc(str(s.get("camera_id") or f"CAM-0{idx+1}"))
                loc = _esc(str(s.get("location") or "Unassigned Area"))
                dur = float(s.get("duration_seconds", 0.0) or 0.0)
                fps = float(s.get("fps", 0.0) or 25.0)
                w = int(s.get("width", 0) or 0)
                h = int(s.get("height", 0) or 0)
                sid = s.get("source_id", "")
                
                # Count observations for this camera
                cam_obs_cnt = 0
                if not obs.empty and "Source ID" in obs.columns:
                    cam_obs_cnt = int((obs["Source ID"] == sid).sum())
                
                st.markdown(f"""
                <div style="background: rgba(15, 23, 42, 0.85); border: 1px solid rgba(56, 189, 248, 0.25); border-radius: 8px; padding: 10px; margin-bottom: 8px;">
                    <div style="display:flex; justify-content:space-between; align-items:center; margin-bottom: 4px;">
                        <span style="font-family:'JetBrains Mono'; font-weight:700; font-size:12px; color:#38bdf8;">📹 {cam_id}</span>
                        <span style="font-size:10px; background:rgba(56,189,248,0.15); color:#7dd3fc; padding:1px 6px; border-radius:4px; font-weight:600;">{cam_obs_cnt} targets</span>
                    </div>
                    <div style="font-size:11px; font-weight:600; color:#e2e8f0; white-space:nowrap; overflow:hidden; text-overflow:ellipsis;">{loc}</div>
                    <div style="font-size:10px; color:#94a3b8; font-family:'JetBrains Mono'; margin-top:2px;">{w}x{h} @ {fps:.0f}fps · {dur:.1f}s</div>
                </div>
                """, unsafe_allow_html=True)
                
                # Show keyframe thumbnail preview if available
                meta = media_processor.get_video_metadata(s["file_path"])
                thumb = meta.get("thumbnail_path")
                if thumb and Path(thumb).is_file():
                    st.image(thumb, width="stretch", caption=f"First frame of {s['source_name']}")
    st.divider()

    # -------------------------------------------------------------
    # LIVE INTERACTIVE EVIDENCE GRAPH PREVIEW
    # -------------------------------------------------------------
    st.markdown("""
    <div style="margin-top: 12px; margin-bottom: 8px; display: flex; justify-content: space-between; align-items: flex-end;">
        <div>
            <div style="font-family: 'JetBrains Mono'; font-size: 11px; color: #38bdf8; font-weight: 700; text-transform: uppercase;">MULTIMODAL INTELLIGENCE GRAPH</div>
            <div style="font-size: 17px; font-weight: 700; color: #f8fafc;">Live Evidence Graph & Association Network</div>
        </div>
        <div style="font-size: 11px; color: #94a3b8;">
            Zoom, drag, and click nodes to inspect forensic provenance
        </div>
    </div>
    """, unsafe_allow_html=True)

    with st.container(border=True):
        graph_nodes = set(eg.graph.nodes)
        # Render top 150 items for dashboard responsiveness
        dashboard_html = render_graph_html(
            eg,
            nodes=list(graph_nodes)[:180],
            layout="Force-directed",
            show_thumbnails=True,
            show_edge_labels=False,
            height_px=540
        )
        _iframe(dashboard_html, height=550)
        
        c_g1, c_g2, c_g3 = st.columns([1, 1, 1])
        c_g1.page_link("ui/pages/evidence_graph.py", label="Open Full Evidence Graph Explorer", icon=":material/hub:")
        c_g2.page_link("ui/pages/workstation.py", label="Open Multi-Camera Workstation", icon=":material/view_quilt:")
        c_g3.page_link("ui/pages/incident_reconstruction.py", label="Open Natural Language Query Assistant", icon=":material/manage_search:")

    st.divider()

    # -------------------------------------------------------------
    # FORENSIC ACTIVITY SYNOPSES & KEY EVIDENCE
    # -------------------------------------------------------------
    left, right = st.columns([1.1, 1.0], gap="large")
    with left:
        st.subheader("CCTV Video Analytical Summaries")
        st.caption("Automated forensic synopsis compiled per camera for human-reviewed investigative reporting.")
        summaries = build_video_analytical_summaries(sources, obs)
        if summaries:
            for vid in summaries:
                with st.expander(f"📹 {vid['camera_id']} ({vid['duration_str']} | {vid['total_detections']} Detections)"):
                    st.markdown(f"**Target Breakdown**: *{vid['class_summary']}* ({vid['tracks_summary']})")
                    st.markdown(f"**Active Timestamp Window**: `{vid['active_window']}`")
                    st.info(vid["narrative"].replace("<b>", "**").replace("</b>", "**").replace("<i>", "*").replace("</i>", "*"))
        else:
            st.info("No CCTV video feeds processed yet.")

    with right:
        st.subheader("Key Evidence & Contradiction Alerts")
        if eg.contradictions:
            st.warning(f"⚠️ **{len(eg.contradictions)} Investigatory Contradiction(s) Flagged**: Location simultaneity or transit window conflicts detected by graph rules.")
        
        st.caption("Ranked by betweenness centrality: items that bridge otherwise separate parts of the investigation.")
        key = A.key_evidence(eg.graph, top_n=6)
        if key:
            st.caption(A.centrality_basis(eg.graph))
            st.dataframe(pd.DataFrame([{"Item": k["label"], "Type": k["type"], "Bridging Score": k["betweenness"],
                                        "Connections": k["degree"], "Review": k["status"]} for k in key]),
                         hide_index=True, width="stretch")
        else:
            st.info("No evidential relationships yet.")

    st.divider()
    st.subheader("Chain of Custody & SHA-256 Verification")
    st.caption("SHA-256 recorded at intake. Recomputing it from the stored file shows whether the file has changed "
               "since intake; it does not prove that the recording is genuine.")
    if sources:
        st.dataframe(pd.DataFrame([{
            "Camera / ID": s["camera_id"], "File": s["source_name"], "Modality": s["modality"],
            "Status": s.get("processing_status") or "Registered", "Uploaded": s["upload_time"],
            "Recording Start": s.get("recorded_start") or "Not set", "SHA-256 Hash": s["sha256_hash"],
        } for s in sources]), hide_index=True, width="stretch")
        if st.button("🔐 Run Cryptographic Evidence Integrity Audit", key="btn_run_integrity_audit", type="primary"):
            with st.spinner("Streaming cryptographic SHA-256 verification across stored media files..."):
                st.session_state[f"last_integrity_audit_{active_case_id}"] = _integrity_audit(sources, active_case_id)
        audit = st.session_state.get(f"last_integrity_audit_{active_case_id}")
        if audit:
            if audit["tampered"] == 0 and audit["missing"] == 0:
                st.success(f"✅ All {audit['total']} digital evidence files match registered hashes exactly (Verified: {audit['timestamp']}).")
            else:
                st.error(f"❌ Alert: {audit['tampered']} mismatched and {audit['missing']} missing file(s) (Checked: {audit['timestamp']}).")
            st.dataframe(pd.DataFrame(audit["results"]), hide_index=True, width="stretch")
    else:
        st.info("No evidence registered yet.")
        st.page_link("ui/pages/evidence_upload.py", label="Upload evidence", icon=":material/upload:")


if __name__ == "__main__":
    render()
