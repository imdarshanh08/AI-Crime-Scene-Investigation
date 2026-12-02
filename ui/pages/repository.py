"""Evidence repository: every observation with its provenance, plus keyword search."""

from pathlib import Path

import pandas as pd
import streamlit as st

from services.evidence_graph import schema as S
from storage import db_manager
from ui import case_scope
from ui.components import page_header
from ui.state import REVIEW_STATUSES, active_investigation_id, fmt_pct, get_evidence_graph
from ui.views.search_view import render_evidence_search


def _browse(obs: pd.DataFrame) -> None:
    f1, f2, f3, f4 = st.columns(4)
    mods = f1.multiselect("Modality", sorted(obs["Modality"].unique()), key="rep_filter_mod", placeholder="All")
    cams = f2.multiselect("Camera / channel", sorted(obs["Camera ID"].dropna().unique()), key="rep_filter_cam", placeholder="All")
    objs = f3.multiselect("Object", sorted(obs["Object"].dropna().unique()), key="rep_filter_obj", placeholder="All")
    stats = f4.multiselect("Review status", REVIEW_STATUSES, key="rep_filter_stat", placeholder="All")
    view = obs
    for col, chosen in (("Modality", mods), ("Camera ID", cams), ("Object", objs), ("Review Status", stats)):
        if chosen:
            view = view[view[col].isin(chosen)]
    st.caption(f"{len(view)} of {len(obs)} observations")
    cols = ["Observation ID", "Modality", "Camera ID", "Source", "Timestamp", "Object", "Track ID", "Confidence",
            "Observation", "Review Status", "Created At"]
    st.dataframe(view[[c for c in cols if c in view.columns]], width="stretch", hide_index=True, height=420,
                 column_config={"Confidence": st.column_config.NumberColumn(format="%.2f")})
    st.download_button("Export filtered observations (CSV)", view.to_csv(index=False).encode("utf-8"),
                       "evidence_repository.csv", "text/csv", key="btn_dl_repo_csv")


def _record(obs: pd.DataFrame) -> None:
    """Full evidence record: AI output, investigator decision, provenance and graph links, kept separate."""
    ids = obs["Observation ID"].tolist()
    oid = st.selectbox("Observation", ids, key="rep_record_pick",
                       format_func=lambda i: f"{i} · {obs.loc[obs['Observation ID'] == i, 'Object'].iloc[0]} · "
                                             f"{obs.loc[obs['Observation ID'] == i, 'Camera ID'].iloc[0]}")
    row = obs[obs["Observation ID"] == oid].iloc[0]
    src = db_manager.get_source_by_id(row["Source ID"]) or {}
    left, right = st.columns([1, 2])
    with left:
        path = row.get("Evidence Path") or ""
        if path and Path(path).is_file() and Path(path).suffix.lower() in (".jpg", ".jpeg", ".png", ".webp"):
            st.image(path, width="stretch", caption=f"Evidence image {Path(path).name}")
    with right:
        st.markdown("**AI finding** (as produced by the model; never edited)")
        st.dataframe(pd.DataFrame([
            ("Evidence ID", oid), ("Type", row["Modality"]), ("Object / content", row["Object"]),
            ("Timestamp", f"{row['Timestamp']} ({row['Timestamp (seconds)']} s)" if pd.notna(row["Timestamp (seconds)"]) else row["Timestamp"]),
            ("Confidence", fmt_pct(row["Confidence"])), ("Track", row.get("Track ID") or "-"),
            ("Bounding box", row.get("Bounding Box") or "-"), ("Description", row["Observation"]),
        ], columns=["Field", "Value"]), hide_index=True, width="stretch")
        st.markdown("**Investigator decision**")
        st.dataframe(pd.DataFrame([
            ("Status", row["Review Status"]), ("Notes", row.get("Review Notes") or "-"),
            ("Reviewed at", row.get("Reviewed At") or "-"),
        ], columns=["Field", "Value"]), hide_index=True, width="stretch")
        st.markdown("**Provenance**")
        st.dataframe(pd.DataFrame([
            ("Original file", src.get("source_name", "-")), ("Source ID", row["Source ID"]),
            ("Camera / device", row["Camera ID"]), ("File SHA-256", src.get("sha256_hash", "-")),
            ("Uploaded", src.get("upload_time", "-")), ("Recording start", src.get("recorded_start") or "Not set"),
            ("Processing status", src.get("processing_status") or "-"), ("Derived image", path or "-"),
            ("Recorded in case", row.get("Created At") or "-"),
        ], columns=["Field", "Value"]), hide_index=True, width="stretch")

    active_case_id = active_investigation_id()
    eg = get_evidence_graph(source_id=row.get("Source ID"), investigation_id=active_case_id)
    node = f"obs:{oid}"
    if node in eg.graph:
        G = eg.graph
        links = [(v, d) for _, v, d in G.out_edges(node, data=True)] + [(u, d) for u, _, d in G.in_edges(node, data=True)]
        st.markdown("**Linked events and related evidence**")
        rows = [{"Relationship": d["relation"], "Item": G.nodes[o].get("label", o), "Type": G.nodes[o]["type"],
                 "Confidence": fmt_pct(d.get("confidence")), "Origin": d["origin"], "Reasoning": d["reasoning"]}
                for o, d in links if d["relation"] != "DETECTED_IN"]
        if rows:
            st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")
        else:
            st.caption("No relationships beyond its source file.")
        trk = G.nodes[node].get("track_id")
        trk_node = f"trk:{row['Source ID']}:{trk}"
        if trk_node in G and G.nodes[trk_node]["type"] in S.ENTITY_TYPES:
            st.caption(f"Part of anonymous track {S.short_track(trk)} with "
                       f"{G.nodes[trk_node].get('observation_count')} sightings.")
    if st.button("Open in the Evidence Graph", key=f"rep_to_graph_{oid}"):
        open_in_graph(f"obs:{oid}")


def open_in_graph(node_id: str) -> None:
    """X-FLOW: show this item focused in the case's Evidence Graph (whole-case scope)."""
    st.session_state["g_focus_override"] = node_id
    for key in ("g_focus", "g_scope"):
        st.session_state.pop(key, None)
    st.switch_page("ui/pages/evidence_graph.py")



def _evidence_library(case_id: str) -> None:
    """Central library: every file of the case once, with the route it came by and its reference back."""
    from services import evidence_library as LIB

    rows = LIB.case_library(case_id)
    counts = LIB.route_counts(rows)
    st.markdown("#### Evidence library")
    st.caption("Every registered file of this investigation, whichever workspace it came from. The route and its "
               "reference come from the chain of custody (a FIND search or a PROTECT alert); the SHA-256 is the "
               "fingerprint at intake. Read-only.")
    m = st.columns(3)
    for col, (route, n) in zip(m, counts.items()):
        col.metric(route, n)
    routes = st.multiselect("Show routes", list(counts), default=list(counts), key=f"rep_lib_routes_{case_id}")
    shown = [r for r in rows if r["route"] in routes]
    if shown:
        st.dataframe(pd.DataFrame([{
            "File": r["name"], "Modality": r["modality"], "Camera": r["camera_id"], "Route": r["route"],
            "Reference": r["reference"] or "-", "Routed / registered": r["routed_at"], "Lifecycle": r["lifecycle"],
            "Processing": r["processing"], "Forensic examination": r["forensic"],
            "Observations": r["observations"], "Pending review": r["pending_review"],
            "Custody events": r["custody_events"], "On disk": "yes" if r["file_present"] else "MISSING",
            "SHA-256": r["sha256"][:16] + "...", "Source ID": r["source_id"],
        } for r in shown]), hide_index=True, width="stretch")
    st.divider()


def _original_files(case_id: str) -> None:
    """One original file and everything derived from it (X-EVID), read-only."""
    files = case_scope.sources(case_id)
    if not files:
        st.info("No files are registered for this investigation yet.")
        return
    _evidence_library(case_id)
    labels = {f"{s['camera_id']} · {s['source_name']} ({s['modality']})": s["source_id"] for s in files}
    pick = st.selectbox("Original file", list(labels), key=f"rep_ident_pick_{case_id}")
    ident = case_scope.evidence_identity(case_id, labels[pick])
    src = ident["source"]
    st.caption("Everything TRACE-AI holds that derives from this file. The original is identified by its SHA-256 "
               "at intake, and every record below points back to it. Read-only.")
    st.code(f"SHA-256 at intake: {src.get('sha256_hash')}", language=None)
    if st.button("Open in the Evidence Graph", key=f"rep_file_to_graph_{src['source_id']}"):
        open_in_graph(f"src:{src['source_id']}")
    if st.session_state.pop("rep_jump_note", None):
        st.caption("Opened from the Evidence Graph.")
    m = st.columns(5)
    m[0].metric("File on disk", "present" if ident["file_present"] else "missing")
    m[1].metric("Observations", len(ident["observations"]))
    m[2].metric("Examinations", len(ident["examinations"]))
    m[3].metric("Custody events", len(ident["custody"]))
    m[4].metric("Audit entries", len(ident["audit"]))
    if not ident["observations"].empty:
        st.markdown("**AI observations by modality and review status**")
        st.dataframe(ident["observations"].groupby(["Modality", "Review Status"]).size().reset_index(name="Count"),
                     hide_index=True, width="stretch")
    if not ident["examinations"].empty:
        cols = [c for c in ("exam_id", "status", "assessment", "hash_status", "created_at")
                if c in ident["examinations"].columns]
        st.markdown("**Forensic examinations**")
        st.dataframe(ident["examinations"][cols], hide_index=True, width="stretch")
    if ident["custody"]:
        st.markdown("**Chain of custody**")
        st.dataframe(pd.DataFrame(ident["custody"])[["timestamp", "actor", "action", "sha256_before", "sha256_after",
                                                     "details"]], hide_index=True, width="stretch")
    if ident["jobs"]:
        st.markdown("**Processing jobs**")
        st.dataframe(pd.DataFrame(ident["jobs"])[["job_id", "operation", "status", "created_at", "finished_at"]],
                     hide_index=True, width="stretch")
    if ident["derived_files"]:
        st.markdown("**Derived files**")
        st.dataframe(pd.DataFrame([{"Derived file": label, "Path": str(path)} for label, path in ident["derived_files"]]),
                     hide_index=True, width="stretch")
    if not ident["audit"].empty:
        with st.expander(f"Audit entries ({len(ident['audit'])})"):
            st.caption(case_scope.AUDIT_SCOPE_NOTE)
            st.dataframe(ident["audit"][["log_id", "timestamp", "action", "details"]], hide_index=True, width="stretch")


def render():
    page_header("Evidence repository",
                "Every AI observation with its source file, hash, timing, investigator decision and graph links.",
                eyebrow="Evidence")
    active_case_id = active_investigation_id()
    if not active_case_id:
        st.info("No active investigation selected. Select an investigation in Evidence Upload to browse its repository.")
        st.page_link("ui/pages/evidence_upload.py", label="Select investigation", icon=":material/upload:")
        return
    st.caption(f"📁 Case Scope Active: `{active_case_id}`")
    obs = db_manager.get_all_observations_df(investigation_id=active_case_id)
    t_files, t_browse, t_record, t_search = st.tabs(["Original files", "Browse", "Evidence record", "Keyword search"])
    with t_files:
        _original_files(active_case_id)
    if obs.empty:
        with t_browse:
            st.info("No observations yet for the active case. Run CCTV, image or audio analysis.")
            st.page_link("ui/pages/cctv_analysis.py", label="CCTV analysis", icon=":material/videocam:")
        return
    with t_browse:
        _browse(obs)
    with t_record:
        _record(obs)
    with t_search:
        render_evidence_search(obs)


if __name__ == "__main__":
    render()
