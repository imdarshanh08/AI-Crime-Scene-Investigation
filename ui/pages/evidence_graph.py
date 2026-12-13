"""Evidence graph explorer: filter, search, expand, trace paths and inspect relationships."""

import io
from datetime import datetime
from pathlib import Path

import networkx as nx
import pandas as pd
import streamlit as st

import json

from services.evidence_graph import analysis as A
from services.evidence_graph import schema as S
from services.evidence_graph import workspaces as WS
from services.evidence_graph.visualization import LAYOUTS, STATUS_STYLE_NOTE, render_graph_html
from ui.components_graph.cytoscape_viewer import render_cytoscape_graph_html
from storage import db_manager
from ui.components import page_header
from ui.state import (REVIEW_STATUSES, active_investigation_id, clean_text, fmt_pct, get_evidence_graph,
                      sync_session_from_database)

DEFAULT_TYPES = [t for t in S.NODE_TYPES if t != S.OBSERVATION]
MAX_RENDERED_NODES = 400
TIME_MODES = ["None", "Seconds from recording start", "Wall clock (anchored only)"]
COLOUR_MODES = ["Evidence type", "Community"]


def _dflt(key: str, value, unset=None):
    """A widget's default only while its key is unset, so a restored saved view applies without warnings."""
    return unset if key in st.session_state else value


def _keep_valid(key: str, options) -> None:
    """Drop remembered selections that the current graph no longer offers (another case or a restored view)."""
    current = st.session_state.get(key)
    if isinstance(current, list):
        kept = [v for v in current if v in options]
        if kept != current:
            st.session_state[key] = kept


def _clamp_window(key: str, lo, hi) -> None:
    current = st.session_state.get(key)
    if isinstance(current, (list, tuple)) and len(current) == 2:
        a, b = (min(max(v, lo), hi) for v in current)
        if (a, b) != tuple(current):
            st.session_state[key] = (min(a, b), max(a, b))


def _saved_views(case_id: str, G, summary, scope_options, chosen_source_id, focus) -> None:
    """Save the current view of this case's graph under a name, or restore a saved one (GRF-WS)."""
    available = {
        "g_types": [t for t in S.NODE_TYPES if summary["node_types"].get(t)],
        "g_rels": sorted(summary["relations"]),
        "g_cams": sorted(d["camera_id"] for _, d in G.nodes(data=True) if d["type"] == S.CAMERA),
        "g_review_status": REVIEW_STATUSES + ["System"],
        "g_layout": list(LAYOUTS), "g_time_mode": TIME_MODES, "g_colour": COLOUR_MODES,
        "g_depth": range(0, 5),
    }
    name_key, note_key = f"g_ws_name_{case_id}", f"g_ws_note_{case_id}"

    def _save():
        try:
            rec = WS.save_workspace(case_id, st.session_state.get(name_key, ""), WS.capture_view(st.session_state),
                                    note=st.session_state.get(note_key, ""), scope_source_id=chosen_source_id,
                                    focus_node=focus)
            st.session_state["g_ws_notice"] = (f"Saved \"{rec['name']}\" (version {rec['version']}).", [])
        except ValueError as exc:
            st.session_state["g_ws_notice"] = (None, [str(exc)])

    def _restore(rec):
        values, notes = WS.restore_view(rec, available)
        label = next((lbl for lbl, sid in scope_options.items() if sid == rec.get("scope_source_id")), None)
        if label is None:
            notes.append("The saved recording scope is no longer in this investigation: showing the whole case.")
            label = next(iter(scope_options))
        st.session_state["g_scope"] = label
        for key, value in values.items():
            st.session_state[key] = value
        st.session_state.pop("g_focus", None)
        st.session_state.pop("g_depth_override", None)
        if rec.get("focus_node"):
            st.session_state["g_focus_override"] = rec["focus_node"]
        else:
            st.session_state.pop("g_focus_override", None)
        st.session_state["g_ws_notice"] = (f"Restored \"{rec['name']}\" (version {rec['version']}). Only the view "
                                           "changed; evidence and relationships are as stored now.", notes)

    saved = WS.list_workspaces(case_id)
    with st.expander(f"💾 Saved views ({len(saved)})", expanded=bool(st.session_state.get("g_ws_notice"))):
        notice = st.session_state.pop("g_ws_notice", None)
        if notice:
            if notice[0]:
                st.success(notice[0])
            for line in notice[1]:
                st.warning(line)
        st.caption("A saved view records the scope, filters, time window, layout and focus item of this graph, "
                   "with your note. It never stores or changes evidence. Saving an existing name adds a version.")
        c1, c2 = st.columns([2, 3])
        c1.text_input("View name", key=name_key, max_chars=WS.NAME_MAX)
        c2.text_input("Note (optional)", key=note_key, max_chars=WS.NOTE_MAX)
        st.button("Save current view", key=f"g_ws_save_{case_id}", on_click=_save)
        if saved:
            by_label = {f"{w['name']} (version {w['version']} of {w['versions']}, {w['saved_at']})": w for w in saved}
            pick = st.selectbox("Saved views of this investigation", list(by_label), key=f"g_ws_pick_{case_id}")
            rec = by_label[pick]
            if rec.get("note"):
                st.caption(f"Note: {rec['note']}")
            r1, r2 = st.columns(2)
            r1.button("Restore this view", key=f"g_ws_load_{case_id}", on_click=_restore, args=(rec,))
            r2.download_button("Download view (JSON)", json.dumps(rec, indent=1, ensure_ascii=False).encode("utf-8"),
                               f"{rec['workspace_id']}.json", "application/json", key=f"g_ws_dl_{case_id}")


def _node_option(G, n: str) -> str:
    d = G.nodes[n]
    return f"{d.get('label', n)}  ·  {d['type']}  ·  {n.split(':', 1)[-1][:24]}"


def _iframe(html: str, height: int) -> None:
    if hasattr(st, "iframe"):
        st.iframe(html, height=height)
    else:
        import streamlit.components.v1 as components

        components.html(html, height=height, scrolling=False)


def _details_panel(eg, n: str) -> None:
    G = eg.graph
    d = G.nodes[n]
    st.markdown(f"#### {d.get('label', n)}")
    c1, c2 = st.columns([1, 2])
    with c1:
        path = d.get("evidence_path")
        if path and Path(path).is_file() and Path(path).suffix.lower() in (".jpg", ".jpeg", ".png", ".webp"):
            st.image(path, width="stretch", caption=f"Evidence image: {d.get('label') or n}")
        st.caption(f"Node ID: `{n}`")
    with c2:
        when = d.get("abs_start") or (f"{d['t_start']:.2f}s from start of recording" if d.get("t_start") is not None else "No timestamp")
        facts = {
            "Type": d["type"], "When": when, "Camera": d.get("camera_id") or "-",
            "Source file": G.nodes.get(f"src:{d.get('source_id', '')}", {}).get("label", d.get("source_id") or "-"),
            "Confidence": fmt_pct(d.get("confidence")), "Review status": d.get("status") or "-",
        }
        if d.get("object_class"):
            facts["Class"] = d["object_class"]
        if d.get("dominant_colour"):
            facts["Approx. colour"] = f"{d['dominant_colour']} (estimated from crop pixels)"
        if d.get("sha256"):
            facts["SHA-256"] = d["sha256"]
        if d.get("location"):
            facts["Location"] = d["location"]
        st.dataframe(pd.DataFrame(facts.items(), columns=["Field", "Value"]), hide_index=True, width="stretch")
        text = d.get("text") or d.get("description")
        if text:
            st.caption(text)

    # X-FLOW: from the graph back to the evidence record in the repository.
    if d["type"] in (S.OBSERVATION, S.TRANSCRIPT) and d.get("observation_id"):
        if st.button("Open the evidence record", key=f"g_to_rep_{n}"):
            st.session_state["rep_record_pick"] = d["observation_id"]
            st.session_state["rep_jump_note"] = True
            st.switch_page("ui/pages/repository.py")
        st.caption("Opens the Evidence repository with this record selected (tab \"Evidence record\").")
    elif d["type"] in S.SOURCE_TYPES and d.get("source_id"):
        src = db_manager.get_source_by_id(d["source_id"]) or {}
        case_id = active_investigation_id()
        if src and case_id and st.button("Open the original file record", key=f"g_to_file_{n}"):
            st.session_state[f"rep_ident_pick_{case_id}"] = (
                f"{src['camera_id']} · {src['source_name']} ({src['modality']})")
            st.session_state["rep_jump_note"] = True
            st.switch_page("ui/pages/repository.py")
    elif d["type"] in S.RECORD_TYPES:
        _record_navigation(n, d)
    elif d["type"] in (S.SPEAKER, S.MENTION):
        _comms_navigation(G, n, d)
    elif d["type"] == S.RECONSTRUCTION:
        st.caption(f"Derived 3D visualisation {d.get('stable_id')} (version {d.get('latest_version')}); not evidence.")
        case_id = active_investigation_id()
        if case_id and d.get("content_id") and st.button("Open this reconstruction", key=f"g_to_r3d_{n}"):
            # The 3D page selects the scene named here; drop its remembered choice so this one is shown.
            st.session_state[f"r3d_current_{case_id}"] = d["content_id"]
            st.session_state.pop(f"r3d_pick_{case_id}", None)
            st.switch_page("ui/pages/incident_reconstruction.py")

    related = A.connected_evidence(G, n, depth=1)
    st.markdown("**Directly related evidence**")
    if related:
        rows = []
        for r in related:
            rels = sorted({e["relation"] for e in (G.get_edge_data(n, r["node"]) or {}).values()} |
                          {e["relation"] for e in (G.get_edge_data(r["node"], n) or {}).values()})
            rows.append({"Item": r["label"], "Type": r["type"], "Relationship": ", ".join(rels),
                         "When": r["abs_start"] or (f"{r['t_start']:.1f}s" if r["t_start"] is not None else "-"),
                         "Review": r["status"] or "-"})
        st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")
    else:
        st.caption("No related evidence.")

    if d["type"] in (S.OBSERVATION, S.TRANSCRIPT) and d.get("observation_id"):
        with st.form(key=f"graph_review_{n}"):
            cur = d.get("status") or "Pending"
            status = st.selectbox("Review decision", REVIEW_STATUSES,
                                  index=REVIEW_STATUSES.index(cur) if cur in REVIEW_STATUSES else 0)
            note = st.text_input("Investigator note", value=clean_text(d.get("review_notes")))
            if st.form_submit_button("Save decision"):
                db_manager.update_observation_review(d["observation_id"], status, note)
                sync_session_from_database()
                st.toast(f"Saved: {status}")
                st.rerun()


def _record_navigation(n: str, d: dict) -> None:
    """Graph record nodes (examination, PROTECT alert, FIND search): provenance and a link to the source record."""
    case_id = active_investigation_id()
    st.caption("A record ABOUT the evidence (derived, not evidence of the incident). " + str(d.get("note") or ""))
    if d["type"] == S.EXAMINATION and d.get("exam_id"):
        st.caption(f"Forensic examination `{d['exam_id']}` · assessment {d.get('assessment') or '-'} · "
                   f"hash {d.get('hash_status') or '-'} · status {d.get('exam_status') or d.get('status') or '-'}")
        if case_id and st.button("Open the examination record", key=f"g_to_fx_{n}"):
            st.session_state["fi_open_exam"] = d["exam_id"]
            st.switch_page("ui/pages/forensic_integrity.py")
    elif d["type"] == S.ALERT and d.get("alert_id"):
        st.caption(f"PROTECT alert `{d['alert_id']}`: a rule-based candidate, not a confirmed incident. Its time is "
                   "the monitoring pass clock, not a verified event time.")
        if case_id and st.button("Open the alert record in PROTECT", key=f"g_to_alert_{n}"):
            st.session_state["protect_open_alert"] = d["alert_id"]
            st.switch_page("ui/pages/protect_workspace.py")
    elif d["type"] == S.FIND_SEARCH and d.get("search_id"):
        env = (d.get("environment") or "HOME").upper()
        st.caption(f"FIND search `{d['search_id']}` (query '{d.get('query') or '-'}', {env}); its sightings are the "
                   "imported FIND-* observations of this case.")
        if case_id and st.button("Open the FIND search", key=f"g_to_find_{n}"):
            st.session_state["find_env"] = env
            st.session_state[f"active_find_search_id_{env}"] = d["search_id"]
            st.session_state.pop(f"select_session_{env}", None)
            st.switch_page("ui/pages/find_workspace.py")


def _audio_option_label(src: dict) -> str:
    """The Audio page's "Recording" option for a source (kept identical to ui/pages/audio_analysis.py)."""
    if src.get("modality") == "CCTV":
        return f"{src['camera_id']} · {src['source_name']} (audio track of video)"
    return f"{src['camera_id']} · {src['source_name']}"


def _open_audio(source_id: str, start) -> None:
    """Open the Audio page with this recording selected; its call-analysis player starts at ``start`` seconds."""
    case_id = active_investigation_id()
    src = db_manager.get_source_by_id(source_id) or {}
    if not case_id or not src or src.get("modality") not in ("CCTV", "Audio"):
        return
    st.session_state[f"select_audio_source_{case_id}"] = _audio_option_label(src)
    if start is not None:
        st.session_state[f"audio_call_{source_id}_start"] = float(start)
    st.switch_page("ui/pages/audio_analysis.py")


def _fmt_s(sec) -> str:
    return "-" if sec is None else f"{int(float(sec) // 60):02d}:{float(sec) % 60:05.2f}"


def _comms_navigation(G, n: str, d: dict) -> None:
    """Anonymous speaker and heard-term nodes: the transcript segments behind them, with audio timestamps."""
    st.caption(str(d.get("note") or ""))
    targets = []        # (option label, source_id, start seconds)
    if d["type"] == S.SPEAKER:
        st.caption(f"Recording {d.get('recording') or d.get('source_id')} · {d.get('mode') or '-'} mode · "
                   f"{d.get('version') or '-'} · {d.get('turns') or 0} turn(s), {d.get('total_s') or 0} s · speaker file "
                   f"`{d.get('speaker_file') or '-'}`. Segment links are unvalidated model output (Pending; no review "
                   "record exists for speaker turns).")
        rows = []
        for u, _, e in sorted(G.in_edges(n, data=True), key=lambda x: G.nodes[x[0]].get("t_start") or 0.0):
            if e["relation"] != "SPOKEN_BY":
                continue
            du = G.nodes[u]
            rows.append({"Time": _fmt_s(du.get("t_start")), "Text": str(du.get("text") or "")[:160],
                         "Overlap (s)": e.get("overlap_s"), "Link": f"{e['origin']}, {e['status']}",
                         "Segment": du.get("observation_id", "")})
            targets.append((f"{_fmt_s(du.get('t_start'))} · {du.get('observation_id', '')}", du.get("source_id"),
                            du.get("t_start")))
        st.markdown("**Transcript segments in this speaker's turns**")
        if rows:
            st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")
        else:
            st.caption("No transcript segment overlaps this label's turns.")
        voices = [(v if u == n else u, e) for u, v, e in list(G.out_edges(n, data=True)) + list(G.in_edges(n, data=True))
                  if e["relation"] == "POSSIBLY_SAME_VOICE"]
        if voices:
            st.markdown("**Similar voice in another recording (measurement, not identity)**")
            st.dataframe(pd.DataFrame([{
                "Other speaker (anonymous)": G.nodes[o].get("speaker_label", o),
                "Recording": G.nodes[o].get("recording", ""), "Cosine similarity (uncalibrated)": e.get("similarity"),
                "Review flag at": e.get("threshold"), "Origin": e.get("origin"), "Status": e.get("status")}
                for o, e in voices]), hide_index=True, width="stretch")
            st.caption(A.COMMS_NOTES["similarity"])
        if d.get("first_turn_s") is not None:
            targets.insert(0, (f"first turn {_fmt_s(d['first_turn_s'])}", d.get("source_id"), d["first_turn_s"]))
    else:
        st.caption(f"Kind: {d.get('kind') or '-'} · heard in {d.get('occurrences', 0)} segment(s) of "
                   f"{len(d.get('recordings') or [])} recording(s).")
        rows = []
        for u, _, e in G.in_edges(n, data=True):
            if e["relation"] != "MENTIONS":
                continue
            du = G.nodes[u]
            spk = [G.nodes[v].get("speaker_label", v) for _, v, ee in G.out_edges(u, data=True)
                   if ee["relation"] == "SPOKEN_BY"]
            rec = G.nodes.get(f"src:{du.get('source_id', '')}", {}).get("label", du.get("source_id", ""))
            rows.append({"Recording": rec, "Time": _fmt_s(du.get("t_start")),
                         "Speaker (anonymous, per recording)": ", ".join(spk) or "-",
                         "Text": str(du.get("text") or "")[:160], "Segment": du.get("observation_id", "")})
            targets.append((f"{rec} · {_fmt_s(du.get('t_start'))} · {du.get('observation_id', '')}",
                            du.get("source_id"), du.get("t_start")))
        st.markdown("**Where it was heard**")
        if rows:
            st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")
        st.caption(A.COMMS_NOTES["entities"])
    if targets and active_investigation_id():
        c1, c2 = st.columns([3, 1])
        pick = c1.selectbox("Listen at", [t[0] for t in targets], key=f"g_comms_pick_{n}")
        target = next(t for t in targets if t[0] == pick)
        c2.write("")
        if c2.button("Open on the Audio page", key=f"g_to_audio_{n}"):
            _open_audio(target[1], target[2])
        st.caption(f"Opens the Audio page with the recording selected; the investigative call analysis player starts "
                   f"at {_fmt_s(target[2])} when a report exists (otherwise seek to that time).")


def _render_comms_tab(G) -> None:
    net = A.communication_network(G)
    st.caption(net["notes"]["speakers"])
    if not net["recordings"]:
        st.caption("No transcript segments or speaker turns in this graph. Transcribe recordings or run the "
                   "investigative call analysis on the Audio page.")
        return
    st.markdown("**Anonymous speakers per recording**")
    rows = []
    for r in net["recordings"]:
        if not r["speakers"]:
            rows.append({"Recording": r["recording"], "Speaker (anonymous)": "no speaker turns yet", "Mode": "-",
                         "Turns": None, "Seconds": None, "Segments linked": None,
                         "Transcript segments": r["transcript_segments"], "Terms heard in its segments": ""})
        for s in r["speakers"]:
            rows.append({"Recording": r["recording"], "Speaker (anonymous)": s["label"], "Mode": s["mode"],
                         "Turns": s["turns"], "Seconds": s["total_s"], "Segments linked": s["segments_linked"],
                         "Transcript segments": r["transcript_segments"],
                         "Terms heard in its segments": ", ".join(s["terms_heard"][:12])})
    st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")
    st.markdown("**Similar voices across recordings** (measurement, not identity)")
    st.caption(net["notes"]["similarity"])
    if net["similarity_links"]:
        st.dataframe(pd.DataFrame([{
            "Recording A": x["recording_a"], "Speaker A": x["speaker_a"], "Recording B": x["recording_b"],
            "Speaker B": x["speaker_b"], "Cosine similarity (uncalibrated)": x["cosine_similarity"],
            "Review flag at": x["threshold"], "Origin": x["origin"], "Status": x["status"]}
            for x in net["similarity_links"]]), hide_index=True, width="stretch")
    else:
        st.caption("No pair of speakers of different recordings reached the review flag (or fewer than two "
                   "recordings have speaker turns). No similarity is not evidence of different voices.")
    st.markdown("**Terms heard in more than one recording**")
    st.caption(net["notes"]["entities"])
    if net["shared_terms"]:
        st.dataframe(pd.DataFrame([{
            "Term": x["term"], "Kind": x["kind"], "Recordings": ", ".join(x["recordings"]),
            "Heard at": "; ".join(f"{o['recording']} {_fmt_s(o['t_start'])}"
                                  + (f" [{', '.join(o['speakers'])}]" if o["speakers"] else "")
                                  for o in x["occurrences"][:8])
            + (f" and {len(x['occurrences']) - 8} more" if len(x["occurrences"]) > 8 else "")}
            for x in net["shared_terms"]]), hide_index=True, width="stretch")
    else:
        st.caption("No term was heard in two or more recordings of this graph.")
    st.caption("Focus on a speaker or term in 'Search and focus' to see its segments and open the Audio page at "
               "that time.")


def render():
    page_header(
        "Evidence graph",
        "Typed, time-aware graph of cameras, files, tracked entities, observations, speech and events. "
        "Every relationship records its rule, confidence, clock basis and source records.",
        eyebrow="Analysis",
    )
    
    # Scope Isolation: Active Case + Single Video Isolation (never implicit global access)
    active_case_id = active_investigation_id()
    all_sources = (
        db_manager.get_sources_for_case(active_case_id, exclude_test=True)
        if active_case_id
        else []
    )
    if active_case_id:
        scope_options = {"🌐 Active Case (Cross-Camera Correlation Network)": None}
    else:
        scope_options = {"🔒 Unscoped (Select an active investigation first)": None}
    for s in all_sources:
        scope_options[f"📹 Single Video: {s.get('source_name')} ({s.get('camera_id')} - {s['source_id'][:8]})"] = s["source_id"]

    if st.session_state.get("g_scope") not in scope_options:
        st.session_state.pop("g_scope", None)
    sc_col1, sc_col2 = st.columns([3, 1])
    with sc_col1:
        chosen_scope_label = st.selectbox(
            "Evidence Graph Scope Isolation",
            list(scope_options.keys()),
            key="g_scope",
            help="Enforces single-video and case isolation. Select an investigation in Evidence Upload, or choose a specific video feed to view its independent graph.",
        )
    chosen_source_id = scope_options[chosen_scope_label]
    with sc_col2:
        st.write("")
        if chosen_source_id:
            st.caption(f"🔒 Isolated to `{chosen_source_id[:8]}`")
        elif active_case_id:
            st.caption(f"🌐 Case `{active_case_id}` Network Active")
        else:
            st.caption("🔒 Unscoped (no case selected)")

    eg = get_evidence_graph(
        source_id=chosen_source_id,
        investigation_id=active_case_id,
    )
    G = eg.graph
    override_node = st.session_state.get("g_focus_override")
    if override_node and override_node != "__CONTRADICTIONS__" and override_node not in G:
        st.session_state.pop("g_focus_override", None)   # e.g. a restored view's item is no longer in this graph
    if not active_case_id and not chosen_source_id:
        st.info("No active investigation selected (graph is unscoped). Select or create an investigation in Evidence Upload to view its isolated Evidence Graph.")
        st.page_link("ui/pages/evidence_upload.py", label="Select investigation / Upload evidence", icon=":material/upload:")
        return
    if G.number_of_nodes() == 0:
        st.info("No evidence yet for the active investigation. Upload and analyse evidence first.")
        st.page_link("ui/pages/evidence_upload.py", label="Upload evidence", icon=":material/upload:")
        return

    summary = eg.summary()
    m = st.columns(5)
    m[0].metric("Nodes", summary["nodes"])
    m[1].metric("Relationships", summary["edges"])
    m[2].metric("Anchored sources", summary["anchored_sources"],
                help="Recordings with a verified start time. Only these can be compared across cameras.")
    m[3].metric("Investigator links", summary["origins"].get(S.ORIGIN_INVESTIGATOR, 0))
    m[4].metric("Contradictions", summary["contradictions"])

    if eg.broken_references:
        with st.expander(f"⚠️ Broken graph references detected ({len(eg.broken_references)})", expanded=False):
            st.caption("These stored relationships could not be attached because one or both endpoints were missing from the scoped graph.")
            st.dataframe(pd.DataFrame([
                {
                    "Relation": b["relation"],
                    "From": b["from_node"],
                    "To": b["to_node"],
                    "Missing": b["missing"],
                    "Origin": b["origin"],
                    "Status": b["status"],
                    "Provenance": ", ".join(str(p) for p in b.get("provenance", []) if p),
                }
                for b in eg.broken_references
            ]), hide_index=True, width="stretch")

    # ------------------------------------------------------------------ filters
    with st.container(border=True):
        f1, f2, f3 = st.columns([2, 2, 1.4])
        present_types = [t for t in S.NODE_TYPES if summary["node_types"].get(t)]
        present_rel = sorted(summary["relations"])
        cams = sorted(d["camera_id"] for _, d in G.nodes(data=True) if d["type"] == S.CAMERA)
        for key, options in (("g_types", present_types), ("g_rels", present_rel), ("g_cams", cams),
                             ("g_review_status", REVIEW_STATUSES + ["System"])):
            _keep_valid(key, options)
        with f1:
            types = st.multiselect("Evidence types", present_types,
                                   default=_dflt("g_types", [t for t in present_types if t in DEFAULT_TYPES]),
                                   key="g_types")
        with f2:
            rels = st.multiselect("Relationship types", present_rel, default=_dflt("g_rels", present_rel), key="g_rels",
                                  help="; ".join(f"{r}: {S.RELATIONS.get(r, '')}" for r in present_rel)[:900])
        with f3:
            min_conf = st.slider("Minimum confidence", 0.0, 1.0, _dflt("g_minconf", 0.0), 0.05, key="g_minconf")

        g1, g2, g3, g4 = st.columns([1.6, 1.4, 1.8, 1.2])
        with g1:
            cam_filter = st.multiselect("Cameras", cams, default=_dflt("g_cams", []), key="g_cams",
                                        placeholder="All cameras")
        with g2:
            review_filter = st.multiselect(
                "Review status",
                REVIEW_STATUSES + ["System"],
                default=_dflt("g_review_status", []),
                key="g_review_status",
                placeholder="All statuses",
            )
        with g3:
            time_mode = st.radio("Time filter", TIME_MODES, horizontal=True, key="g_time_mode")
        with g4:
            layout = st.selectbox("Layout", LAYOUTS, key="g_layout")

        window_nodes = None
        if time_mode == "Seconds from recording start":
            tmax = max([d.get("t_end") or d.get("t_start") or 0 for _, d in G.nodes(data=True)] + [1.0])
            _clamp_window("g_rel_window", 0.0, float(tmax))
            lo, hi = st.slider("Window (s)", 0.0, float(tmax), _dflt("g_rel_window", (0.0, float(tmax))),
                               key="g_rel_window")
            window_nodes = A.nodes_in_window(G, start=lo, end=hi)
        elif time_mode == "Wall clock (anchored only)":
            stamps = sorted(d["abs_start"] for _, d in G.nodes(data=True) if d.get("abs_start"))
            if not stamps:
                st.caption("No recording has a verified start time. Set one in Settings > Evidence sources.")
            else:
                t0, t1 = datetime.fromisoformat(stamps[0]), datetime.fromisoformat(stamps[-1])
                if t0 == t1:
                    window_nodes = A.nodes_in_window(G, abs_start=t0, abs_end=t1)
                else:
                    _clamp_window("g_abs_window", t0, t1)
                    lo, hi = st.slider("Window", t0, t1, _dflt("g_abs_window", (t0, t1)), format="YYYY-MM-DD HH:mm:ss",
                                       key="g_abs_window")
                    window_nodes = A.nodes_in_window(G, abs_start=lo, abs_end=hi)

    # ----------------------------------------------------------- quick action bar
    pb1, pb2 = st.columns(2)
    if pb1.button(f"⚠️ Contradiction Radar ({len(eg.contradictions)})", use_container_width=True, key="btn_pre_contra"):
        st.session_state["g_focus_override"] = "__CONTRADICTIONS__"
        st.rerun()
    if pb2.button("🌐 Reset Full Case Network", use_container_width=True, key="btn_pre_reset"):
        st.session_state.pop("g_focus_override", None)
        st.session_state.pop("g_depth_override", None)
        st.rerun()

    # ----------------------------------------------------------- search & focus
    with st.container(border=True):
        s1, s2, s3 = st.columns([3, 1, 1.4])
        candidates = [n for n, d in G.nodes(data=True) if d["type"] != S.OBSERVATION or d.get("modality") != "CCTV"
                      or d.get("track_id") in ("", "Untracked")]
        labels = {_node_option(G, n): n for n in sorted(candidates, key=lambda n: G.nodes[n].get("label", n))}
        node_to_label = {v: k for k, v in labels.items()}

        override = st.session_state.get("g_focus_override")
        override_depth = st.session_state.get("g_depth_override", 1)

        default_focus_idx = 0
        if override and override in node_to_label:
            matched_lbl = node_to_label[override]
            lbl_list = ["(whole case)"] + list(labels)
            if matched_lbl in lbl_list:
                default_focus_idx = lbl_list.index(matched_lbl)

        with s1:
            focus_label = st.selectbox("Search and focus on an item", ["(whole case)"] + list(labels),
                                       index=default_focus_idx,
                                       key="g_focus", help="Type to search by label, class, camera or ID.")
        focus = labels.get(focus_label)
        if override and override != "__CONTRADICTIONS__" and not focus:
            focus = override

        with s2:
            depth = st.number_input("Expand depth", 0, 4, _dflt("g_depth", int(override_depth) if override else 1),
                                    key="g_depth", disabled=focus is None,
                                     help="0 = only the item; each step adds directly connected evidence.")
        with s3:
            colour_by = st.radio("Colour by", COLOUR_MODES, horizontal=True, key="g_colour")
        o1, o2, o3 = st.columns(3)
        thumbs = o1.toggle("Detection thumbnails", value=_dflt("g_thumbs", True, unset=False), key="g_thumbs")
        edge_labels = o2.toggle("Relationship labels", value=False, key="g_edge_labels")
        path_mode = o3.toggle("Find evidence path", value=False, key="g_path")
        path_hops = []
        if path_mode:
            p1, p2 = st.columns(2)
            a = p1.selectbox("From", list(labels), key="g_path_a")
            b = p2.selectbox("To", list(labels), index=min(1, len(labels) - 1), key="g_path_b")
            evidential_only = st.checkbox("Ignore registry links (file/camera)", value=True, key="g_path_ev",
                                          help="Find connections through evidence, not just 'same file'.")
            path_hops = A.evidence_path(G, labels[a], labels[b], include_structural=not evidential_only)
            if not path_hops:
                st.caption("No connecting chain of evidence between these items.")
            else:
                st.caption(f"Shortest chain: {len(path_hops)} recorded relationship(s). {A.WEIGHTING_NOTE} Each link keeps "
                           "its origin and review status; a chain is a route through the records, not a conclusion.")

    if active_case_id:
        _saved_views(active_case_id, G, summary, scope_options, chosen_source_id, focus)

    # ------------------------------------------------------------ node selection
    if focus:
        nodes = A.neighbourhood(G, focus, depth=int(depth))
    elif override == "__CONTRADICTIONS__":
        contra_nodes = {n for c in eg.contradictions for n in c["nodes"] if n in G}
        nodes = contra_nodes if contra_nodes else set(G.nodes)
        types = present_types
    else:
        nodes = set(G.nodes)
    nodes = {n for n in nodes if G.nodes[n]["type"] in types or n == focus}
    if cam_filter:
        nodes = {n for n in nodes if G.nodes[n].get("camera_id") in cam_filter
                 or G.nodes[n]["type"] in (S.LOCATION,) or n == focus}
    if review_filter:
        nodes = {n for n in nodes if (G.nodes[n].get("status") or "System") in review_filter
                 or G.nodes[n]["type"] in S.STRUCTURAL_TYPES or n == focus}
    if window_nodes is not None:
        nodes = {n for n in nodes if n in window_nodes or G.nodes[n]["type"] in S.STRUCTURAL_TYPES or n == focus}
    highlight_nodes, highlight_edges = set(), set()
    if path_hops:
        for h in path_hops:
            highlight_nodes |= {h["from"], h["to"]}
            highlight_edges.add((h["from"], h["to"]))
        nodes |= highlight_nodes
    elif focus:
        highlight_nodes = {focus} | A.neighbourhood(G, focus, depth=1)
    truncated = len(nodes) > MAX_RENDERED_NODES
    if truncated:
        contra_nodes = {n for c in eg.contradictions for n in c["nodes"] if n in nodes}
        keep = A.chronological(G, nodes)[:MAX_RENDERED_NODES]
        nodes = set(keep) | highlight_nodes | contra_nodes

    communities = A.evidence_communities(G) if colour_by == "Community" else None
    renderer_choice = st.radio(
        "Graph Engine",
        ["Cytoscape.js (Interactive)", "PyVis (Legacy)"],
        horizontal=True,
        key="g_engine_choice",
    )
    if renderer_choice.startswith("Cytoscape"):
        html = render_cytoscape_graph_html(
            eg,
            nodes,
            layout=layout,
            highlight_nodes=highlight_nodes,
            highlight_edges=highlight_edges,
            communities=communities,
            show_thumbnails=thumbs,
            show_edge_labels=edge_labels,
            relations=set(rels),
            min_confidence=min_conf,
        )
    else:
        html = render_graph_html(
            eg,
            nodes,
            layout=layout,
            highlight_nodes=highlight_nodes,
            highlight_edges=highlight_edges,
            communities=communities,
            show_thumbnails=thumbs,
            show_edge_labels=edge_labels,
            relations=set(rels),
            min_confidence=min_conf,
        )
    if truncated:
        st.caption(f"Showing the first {MAX_RENDERED_NODES} items in time order. Narrow the filters or focus on an item.")
    _iframe(html, 740)
    st.caption(STATUS_STYLE_NOTE)
    st.caption("Shape and colour show the evidence type; the border shows the review status. Dashed lines are "
               "candidate or temporal relationships. Click any node or line for details.")

    if path_hops:
        st.markdown("**Evidence path**")
        st.dataframe(pd.DataFrame([{
            "Step": i + 1, "From": G.nodes[h["from"]].get("label"), "Relationship": h["relation"],
            "To": G.nodes[h["to"]].get("label"), "Confidence": fmt_pct(h.get("confidence")), "Origin": h["origin"],
            "Review": h.get("status", ""), "Reasoning": h["reasoning"]} for i, h in enumerate(path_hops)]),
            hide_index=True, width="stretch")

    # ---------------------------------------------------------------- tabs
    t_item, t_rel, t_con, t_comms, t_comm, t_key, t_time, t_export = st.tabs(
        ["Selected item", "Relationships", f"Contradictions ({len(eg.contradictions)})", "Communication network",
         "Communities", "Key evidence", "Over time", "Export"])

    with t_comms:
        _render_comms_tab(G)

    with t_time:
        st.caption(A.TEMPORAL_NOTE)
        bin_s = st.select_slider("Time bin", options=[10, 30, 60, 300, 900], value=60, key="g_time_bin",
                                 format_func=lambda s: f"{s} s" if s < 60 else f"{s // 60} min")
        activity = A.activity_over_time(G, bin_s=bin_s)
        if not activity:
            st.caption("No timed evidence in this graph.")
        else:
            names = {d.get("source_id"): d.get("label") for _, d in G.nodes(data=True)
                     if d.get("type") in S.SOURCE_TYPES and d.get("source_id")}
            frame = pd.DataFrame([{"Recording": names.get(r["source_id"], r["source_id"]), "From (s)": r["bin_start_s"],
                                   "To (s)": r["bin_end_s"], "Timed items": r["items"],
                                   "By type": ", ".join(f"{k} {v}" for k, v in sorted(r["by_type"].items()))}
                                  for r in activity])
            st.dataframe(frame, hide_index=True, width="stretch")
            st.line_chart(frame.pivot_table(index="From (s)", columns="Recording", values="Timed items",
                                            aggfunc="sum", fill_value=0))
        spans = A.entity_time_spans(G)
        if spans:
            st.markdown("**Tracked entities: first and last sighting** (ESTIMATED from detections; track numbers are "
                        "anonymous and per camera)")
            st.dataframe(pd.DataFrame([{"Entity": r["label"], "Type": r["type"], "Camera": r["camera_id"],
                                        "First seen (s)": r["first_s"], "Last seen (s)": r["last_s"],
                                        "Span (s)": r["span_s"], "Observations": r["observations"],
                                        "Wall clock start": r["abs_start"] or "not anchored"} for r in spans]),
                         hide_index=True, width="stretch")

    with t_item:
        if focus:
            _details_panel(eg, focus)
        else:
            st.caption("Choose an item in 'Search and focus' to see its source, timing, confidence and related evidence.")

    with t_rel:
        edges = eg.edges_table()
        if edges.empty:
            st.caption("No relationships.")
        else:
            visible = edges[
                edges["from_id"].isin(nodes)
                & edges["to_id"].isin(nodes)
                & edges["Relation"].isin(rels)
                & (edges["Confidence"].isna() | (edges["Confidence"] >= min_conf))
            ]
            r1, r2 = st.columns([2, 2])
            rel_pick = r1.multiselect("Relationship", sorted(visible["Relation"].unique()), key="g_tab_rel",
                                      placeholder="All")
            origin_pick = r2.multiselect("Origin", sorted(visible["Origin"].unique()), key="g_tab_origin",
                                         placeholder="All")
            if rel_pick:
                visible = visible[visible["Relation"].isin(rel_pick)]
            if origin_pick:
                visible = visible[visible["Origin"].isin(origin_pick)]
            st.dataframe(visible.drop(columns=["from_id", "to_id"]), hide_index=True, width="stretch",
                         column_config={"Confidence": st.column_config.ProgressColumn(min_value=0.0, max_value=1.0,
                                                                                      format="%.2f")})
            st.caption(f"{len(visible)} of {len(edges)} relationships shown.")

    with t_con:
        if not eg.contradictions:
            st.success("No contradictions detected by the current rules (location simultaneity, class mismatch, "
                       "conflicting link decisions, impossible transit order, event vs observation reviews).")
        else:
            st.dataframe(pd.DataFrame([{
                "Kind": c["kind"], "Severity": c["severity"],
                "Between": " / ".join(G.nodes[n].get("label", n) for n in c["nodes"]),
                "Explanation": c["reasoning"], "Records": ", ".join(p for p in c["provenance"] if p)}
                for c in eg.contradictions]), hide_index=True, width="stretch")

    with t_comm:
        st.caption("Louvain community detection over evidential relationships (registry links excluded). "
                   "A community is a cluster of evidence that is more connected internally than externally.")
        if st.checkbox("Compute community clusters", value=False, key="g_run_comm"):
            comms = A.evidence_communities(G)
            if not comms:
                st.caption("Not enough evidential relationships to form clusters.")
            for i, c in enumerate(comms[:12], 1):
                types_in = pd.Series([G.nodes[n]["type"] for n in c]).value_counts().to_dict()
                cams_in = sorted({G.nodes[n].get("camera_id") for n in c if G.nodes[n].get("camera_id")})
                with st.expander(f"Cluster {i}: {len(c)} items, cameras {', '.join(cams_in) or '-'}"):
                    st.write(", ".join(f"{v} {k}" for k, v in types_in.items()))
                    st.dataframe(pd.DataFrame([{"Item": G.nodes[n].get("label", n), "Type": G.nodes[n]["type"],
                                                "Review": G.nodes[n].get("status", "")}
                                               for n in A.chronological(G, c)]), hide_index=True, width="stretch")

    with t_key:
        st.caption(" ".join(f"{k.capitalize()}: {v}" for k, v in A.METRIC_MEANING.items())
                   + " Cameras, files, heard terms and anonymous speakers are excluded.")
        st.caption(A.METRIC_LIMITS)
        if st.checkbox("Compute centrality ranking", value=False, key="g_run_key"):
            key = A.key_evidence(G, top_n=15)
            st.caption(A.centrality_basis(G))
            if key:
                st.dataframe(pd.DataFrame(key).drop(columns=["node"]), hide_index=True, width="stretch")
        if st.checkbox("Suggest links to check (review only)", value=False, key="g_run_links"):
            st.caption("Pairs of items that share linked neighbours but have no relationship themselves, scored with "
                       "the Adamic-Adar index. These are places to look, not relationships: check the original "
                       "evidence and record a link only if it holds.")
            props = A.link_proposals(G, top_n=15)
            if props:
                st.dataframe(pd.DataFrame([{"Item A": p["a_label"], "Item B": p["b_label"], "Score": p["score"],
                                            "Shared neighbours": ", ".join(p["shared"]), "Status": p["status"]}
                                           for p in props]), hide_index=True, width="stretch")
            else:
                st.caption("No unlinked pairs share neighbours.")
        if st.checkbox("List evidence with no relationships", value=False, key="g_run_isolated"):
            iso = A.isolated_evidence(G)
            st.caption(f"{len(iso)} item(s) are linked to nothing but their camera or file: possible noise, or links "
                       "not yet analysed or recorded.")
            if iso:
                st.dataframe(pd.DataFrame(iso).drop(columns=["node"]), hide_index=True, width="stretch")

    with t_export:
        st.download_button("Interactive graph (HTML)", html.encode("utf-8"), "evidence_graph.html", "text/html",
                           key="g_dl_html")
        H = nx.MultiDiGraph()
        for n, d in G.nodes(data=True):
            H.add_node(n, **{k: ("" if v is None else str(v)) for k, v in d.items() if k not in ("status_summary",)})
        for u, v, k, d in G.edges(keys=True, data=True):
            H.add_edge(u, v, key=k, **{kk: ("" if vv is None else str(vv)) for kk, vv in d.items()})
        buf = io.BytesIO()
        try:
            nx.write_graphml(H, buf)
            st.download_button("Graph for Gephi / Cytoscape (GraphML)", buf.getvalue(), "evidence_graph.graphml",
                               "application/xml", key="g_dl_graphml")
        except Exception as e:  # GraphML is strict about attribute types
            st.caption(f"GraphML export unavailable: {e}")
        st.download_button("Relationships (CSV)", eg.edges_table().to_csv(index=False).encode("utf-8"),
                           "evidence_relationships.csv", "text/csv", key="g_dl_edges")


if __name__ == "__main__":
    render()
