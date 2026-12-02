"""Incident reconstruction: ask questions of the evidence and build referenced timelines."""

import pandas as pd
import streamlit as st

from services.evidence_graph import schema as S
from services.reconstruction.query_engine import answer_question, entity_sequence
from storage import db_manager
from ui import case_scope
from ui.components import page_header
from ui.state import active_investigation_id, get_evidence_graph
from ui.views.association_view import render_association_review
from ui.views.cross_camera_view import render_cross_camera_linking
from ui.views.cross_modal_view import render_cross_modal_correlation
from ui.views.hybrid_3d_view import render_hybrid_3d_reconstruction
from ui.views.reconstruction_3d_view import render_evidence_reconstruction
from ui.views.sighting_comparison_view import render_sighting_comparison

EXAMPLES = [
    "Show me everything related to the red backpack",
    "What happened between 00:10 and 00:40?",
    "What happened between 2:30 PM and 2:45 PM?",
    "Which cameras recorded a person?",
    "Show all related audio and video observations",
    "Are there any conflicting observations?",
]

STATUS_ORDER = ["Investigator-verified", "AI finding (unverified)", "Flagged for review", "Rejected by investigator"]


def _timeline_table(rows):
    df = pd.DataFrame(rows).drop(columns=["node", "_sort"], errors="ignore")
    st.dataframe(df, hide_index=True, width="stretch",
                 column_config={"What": st.column_config.TextColumn(width="large"),
                                "References": st.column_config.TextColumn(width="medium")})


def _ask_tab(eg, case_id: str):
    st.markdown("Ask in plain language. The answer cites stored evidence only; nothing is inferred beyond it.")
    with st.form(f"ask_form_{case_id}"):
        q = case_scope.case_draft(st.text_input, "Question", case_id, "ir_question", in_form=True,
                                  placeholder="e.g. Show me everything related to the red backpack")
        submitted = st.form_submit_button("Reconstruct", type="primary")
    st.caption("Examples: " + " · ".join(f"_{e}_" for e in EXAMPLES))
    if submitted and q.strip():
        st.session_state[f"ir_last_question_{case_id}"] = q.strip()
        db_manager.log_investigator_action("Incident query", "Query", case_id, q.strip()[:200])
    question = st.session_state.get(f"ir_last_question_{case_id}")
    if not question:
        return

    res = answer_question(question, eg)
    with st.container(border=True):
        st.markdown("**How the question was interpreted**")
        for line in res.plan.describe():
            st.markdown(f"- {line}")
        for note in res.plan.notes:
            st.caption(note)

    if not res.timeline:
        st.info("No stored evidence matches this question.")
    else:
        counts = pd.Series([r["Evidence status"] for r in res.timeline]).value_counts()
        m = st.columns(4)
        for col, label in zip(m, STATUS_ORDER):
            col.metric(label, int(counts.get(label, 0)))
        st.markdown(f"**Chronological reconstruction** ({len(res.matched)} direct matches, "
                    f"{len(res.related)} connected through the graph)")
        st.caption("Wall-clock times appear only for recordings with a verified start time; other times are seconds "
                   "from the start of that recording and are not comparable across recordings.")
        _timeline_table(res.timeline)
        st.download_button("Download timeline (CSV)",
                           pd.DataFrame(res.timeline).drop(columns=["node", "_sort"]).to_csv(index=False).encode("utf-8"),
                           "incident_timeline.csv", "text/csv", key="ir_dl")

    if res.cameras:
        st.markdown("**Cameras involved**")
        st.dataframe(pd.DataFrame(res.cameras), hide_index=True, width="stretch")

    st.markdown("**Supporting relationships**")
    if res.supporting_edges:
        st.dataframe(pd.DataFrame(res.supporting_edges), hide_index=True, width="stretch")
    else:
        st.caption("No supporting or temporal relationships between the retrieved items.")

    st.markdown("**Contradictions**")
    if res.contradictions:
        G = eg.graph
        st.dataframe(pd.DataFrame([{
            "Kind": c["kind"], "Severity": c["severity"],
            "Between": " / ".join(G.nodes[n].get("label", n) for n in c["nodes"]),
            "Explanation": c["reasoning"]} for c in res.contradictions]), hide_index=True, width="stretch")
    else:
        st.caption("No contradictions involve the retrieved evidence.")


def _sequence_tab(eg, case_id: str):
    G = eg.graph
    choices = {f"{d.get('label', n)}  ·  {d['type']}  ·  {d.get('camera_id', '')}": n
               for n, d in G.nodes(data=True) if d["type"] in S.ENTITY_TYPES + (S.EVENT,)}
    if not choices:
        st.info("No tracked entities or events yet. Run CCTV analysis and reconstruct events first.")
        return
    pick = st.selectbox("Entity or event", sorted(choices), key=f"ir_seq_pick_{case_id}")
    node = choices[pick]
    rows = entity_sequence(eg, node)
    st.caption("Everything directly evidenced about this item, in time order.")
    _timeline_table(rows)

    if node.startswith("trk:"):
        from services.correlation import track_association as TA
        from ui.views.association_view import _crop

        _, src, trk = node.split(":", 2)
        st.markdown("**Similar-looking tracks on other cameras** (visual search with the OSNet embedding)")
        # Search every track, then keep this investigation's, so other cases cannot crowd out or appear.
        sims = case_scope.rows_within(TA.similar_tracks(src, trk, top_k=1_000_000), ["source_id"],
                                      case_scope.source_ids(case_id)).head(8)
        if sims.empty:
            st.caption("No embedding for this track yet. Run 'Find associations' on the Cross-camera links tab.")
            return
        obs = case_scope.observations(case_id, "CCTV")
        cols = st.columns(min(4, len(sims)))
        for col, r in zip(cols, sims.head(4).to_dict("records")):
            with col:
                img = _crop(r["source_id"], r["track_id"], obs)
                if img is not None:
                    st.image(img, width="stretch", caption=f"Crop of {S.short_track(r['track_id'])}")
                st.caption(f"{r['camera_id']} · {S.short_track(r['track_id'])} · similarity {r['similarity']:.2f} "
                           f"({r['band']})")
        st.caption("Similarity is evidence to review, not identification: >= 0.70 measured 92% precision on "
                   "Market-1501 people; other object classes are not validated.")


def render():
    page_header(
        "Incident reconstruction",
        "Question the evidence, review sequences of events, and manage cross-camera and cross-modal proposals.",
        eyebrow="Analysis",
    )
    active_case_id = active_investigation_id()
    if not active_case_id:
        st.info("No active investigation selected. Choose one below or in Evidence Upload.")
        render_hybrid_3d_reconstruction()  # draws only the case selector until a case is chosen
        return
    st.caption(f"Case Scope Active: `{active_case_id}`")
    eg = get_evidence_graph(investigation_id=active_case_id)
    t_ev3d, t_3d, t_ask, t_seq, t_cam, t_modal, t_cmp = st.tabs([
        "Evidence 3D reconstruction",
        "Narrative & hybrid 3D",
        "Ask the evidence",
        "Entity sequence",
        "Cross-camera links",
        "Cross-modal links",
        "Compare sightings",
    ])
    with t_ev3d:
        render_evidence_reconstruction(active_case_id)
    with t_3d:
        render_hybrid_3d_reconstruction()
    with t_ask:
        _ask_tab(eg, active_case_id)
    with t_seq:
        _sequence_tab(eg, active_case_id)
    with t_cam:
        render_association_review(active_case_id)
        with st.expander("Event-level proposals (earlier method: category + time window only)"):
            render_cross_camera_linking(active_case_id)
    with t_modal:
        render_cross_modal_correlation(case_scope.observations(active_case_id), active_case_id)
    with t_cmp:
        render_sighting_comparison(active_case_id)


if __name__ == "__main__":
    render()
