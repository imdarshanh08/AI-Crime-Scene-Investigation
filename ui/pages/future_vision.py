"""Future Vision — TRACE-AI SENTINEL roadmap. Static roadmap content only: no data is read or written, nothing here is
live system output, and inclusion of a capability is not a claim that it is implemented."""
from __future__ import annotations

from typing import Dict, List

import streamlit as st

from ui.future_vision import content_csev as CS
from ui.future_vision import content_shared as SH
from ui.future_vision import render as R
from ui.future_vision.content_advanced import ADVANCED
from ui.future_vision.content_anti_crime import ANTI_CRIME
from ui.future_vision.content_safety import SAFETY, SAFETY_GROUPS
from ui.theme import render_html

ALL_ITEMS: List[Dict] = ANTI_CRIME + SAFETY + ADVANCED
BY_ID: Dict[str, Dict] = {i["id"]: i for i in ALL_ITEMS + CS.COMPONENTS}
SECTIONS = ["Overview", "Anti-Crime", "Safety", "Advanced Intelligence", "Shared Foundations",
            "Technology & Research", "Roadmap"]


@st.dialog("Innovation details", width="large")
def _detail_dialog(item_id: str) -> None:
    render_html(R.detail_html(BY_ID[item_id]))


def _card_grid(items: List[Dict], key: str, query: str, prefix: str = "fv_open") -> None:
    shown = [i for i in items if R.matches(i, query)]
    if not shown:
        st.caption("No innovation here matches the search.")
        return
    for start in range(0, len(shown), 3):
        cols = st.columns(3)
        for col, item in zip(cols, shown[start:start + 3]):
            with col, st.container(border=True):
                render_html(R.card_html(item))
                if st.button(f"Open: {item['name']}", key=f"{prefix}_{key}_{item['id']}", width="stretch",
                             help="Opens the full explanation and workflow diagram"):
                    _detail_dialog(item["id"])


def _csev(query: str) -> None:
    """Flagship ANTI-CRIME innovation CSEV — future proposal / research content only."""
    comps = [c for c in CS.COMPONENTS if R.matches(c, query)]
    if query.strip() and not comps and not R.matches(CS.FLAGSHIP, query):
        st.caption("CSEV — CCTV Sovereign Evidence Vault: no match for this search.")
        return
    render_html(R.flagship_html(CS.NAME, CS.HIERARCHY, [CS.FLAGSHIP["status"]] + CS.FLAGSHIP["also"], CS.PRINCIPLE,
                                CS.PROBLEM, CS.SCOPE_NOTE))
    st.subheader("CSEV architecture — how the seven components work together")
    render_html('<div class="fv-wrap fv-detail">' + R.workflow_html(CS.ARCHITECTURE, "Workflow: CSEV architecture") + "</div>")
    st.caption(CS.PARALLEL_NOTE)
    st.subheader("One-hour evidence segmentation — illustrative timeline")
    st.caption("Layer A sends small chunks every few seconds; Layer B seals a signed one-hour package only after the hour's "
               "chunks are verified. Illustrative example — not live data.")
    render_html(R.timeline_html("Camera 17", CS.TIMELINE, CS.TIMELINE_LEGEND))
    with st.expander("Per-camera preservation status vocabulary", expanded=False):
        render_html(R.table_html(["Status", "Meaning"], CS.UPLOAD_STATUSES, "CSEV upload statuses"))
    st.subheader("Encryption is not deletion protection")
    render_html(R.table_html(["Mechanism", "What it protects"], CS.ENCRYPTION_VS_DELETION, "Encryption versus deletion protection"))
    st.subheader("Seven core components")
    _card_grid(CS.COMPONENTS, "csev", query, prefix="fv_csev_open")
    if st.toggle("Show all seven CSEV components inline", key="fv_csev_inline"):
        for c in comps:
            with st.container(border=True):
                render_html(R.detail_html(c))
    st.subheader("Owner authority & delegated recovery")
    render_html(R.ladder_html(CS.AUTHORITY))
    render_html('<div class="fv-wrap fv-detail">' + R.ul(CS.AUTHORITY_RULES) + "</div>")
    st.subheader("Crime-scenario workflows")
    for name, summary, steps in CS.SCENARIOS:
        with st.expander(name, expanded=False):
            render_html(R.scenario_html(name, summary, steps))
    st.subheader("Technology research (candidates, not decisions)")
    render_html(R.table_html(["Candidate", "Role in CSEV", "What to verify"], CS.TECHNOLOGIES, "CSEV technology candidates"))
    st.caption("Compare on: " + " · ".join(CS.CRITERIA) + ". No vendor guarantee is assumed: verify current documentation, "
               "pricing and contracts before any decision.")
    st.subheader("Storage, bandwidth and cost planning (illustrative)")
    render_html('<div class="fv-wrap fv-detail"><h4>Assumptions</h4>' + R.ul(CS.ASSUMPTION_NOTES) + "</div>")
    render_html(R.table_html(
        ["Cameras", "GB/day per camera", "Upload GB/day", "Upload TB/month", "Stored TB (30 d × 2 copies)",
         "Sustained upload Mbps", "Provisioned Mbps (+25 %)"],
        [(r["cameras"], f"{r['gb_day_per_camera']:.1f}", f"{r['upload_gb_day']:,.0f}", f"{r['upload_tb_month']:.2f}",
          f"{r['stored_tb']:.2f}", f"{r['sustained_mbps']:.1f}", f"{r['provisioned_mbps']:.1f}") for r in CS.PLAN_ROWS],
        "CSEV storage and bandwidth plan"))
    with st.expander("Try your own assumptions (planning calculator)", expanded=False):
        a, b, c = st.columns(3)
        cams = a.number_input("Cameras", 1, 5000, 10, key="fv_csev_calc_cams")
        mbps = b.number_input("Video bitrate (Mbps)", 0.2, 20.0, 2.0, 0.1, key="fv_csev_calc_mbps")
        days = c.number_input("Retention (days)", 1, 3650, 30, key="fv_csev_calc_days")
        d, e2, f = st.columns(3)
        hours = d.number_input("Recording hours per day", 1, 24, 24, key="fv_csev_calc_hours")
        copies = e2.number_input("Stored copies", 1, 4, 2, key="fv_csev_calc_copies")
        price = f.number_input("Your storage price per GB-month (0 = not set)", 0.0, 100.0, 0.0, 0.001, format="%.3f",
                               key="fv_csev_calc_price")
        plan = CS.storage_plan(int(cams), float(mbps), hours_per_day=float(hours), retention_days=float(days),
                               replicas=int(copies))
        m1, m2, m3 = st.columns(3)
        m1.metric("Upload per day", f"{plan['upload_gb_day']:,.0f} GB")
        m2.metric("Stored at steady state", f"{plan['stored_tb']:,.2f} TB")
        m3.metric("Provisioned upload", f"{plan['provisioned_mbps']:,.1f} Mbps")
        if price > 0:
            st.caption(f"Storage only: {plan['stored_tb'] * 1000 * price:,.2f} per month at your price "
                       "(excludes API operation charges, retrieval/egress, KMS, gateways and support).")
        else:
            st.caption("Enter your provider's current price to estimate storage cost; no price is assumed here.")
    st.subheader("Integration with the existing TRACE-AI platform")
    render_html(R.table_html(["Connects to", "Role", "Status"], CS.INTEGRATIONS, "CSEV integrations"))
    st.subheader("Security, privacy and legal safeguards")
    render_html(R.table_html(["Area", "Safeguard"], CS.SAFEGUARDS, "CSEV safeguards"))
    render_html('<div class="fv-wrap fv-detail"><h4>Expected benefit</h4><p>' + R.e(CS.FLAGSHIP["benefit"]) + "</p>"
                "<h4>Limitations</h4>" + R.ul(CS.FLAGSHIP["safeguards"]) + "<h4>Validation metrics</h4>"
                + R.ul(CS.FLAGSHIP["metrics"]) + "</div>")
    render_html(R.table_html(["What", "Status"], CS.FOUR_CLAIMS, "CSEV status discipline"))
    render_html(f'<div class="fv-wrap fv-central"><b>Vision.</b> “{R.e(CS.VISION)}”</div>')
    st.divider()


def _inline_details(items: List[Dict], key: str, query: str) -> None:
    if st.toggle("Show complete details inline (for reading or printing every innovation in this part)",
                 key=f"fv_inline_{key}"):
        for item in [i for i in items if R.matches(i, query)]:
            with st.container(border=True):
                render_html(R.detail_html(item))


def _overview() -> None:
    counts = {"anti_crime": len(ANTI_CRIME), "safety": len(SAFETY), "advanced": len(ADVANCED)}
    st.markdown(SH.INTRO)
    for q in SH.GUIDING_STATEMENTS:
        render_html(f'<blockquote class="fv-wrap fv-quote">“{R.e(q)}”</blockquote>')
    render_html(f'<div class="fv-wrap fv-central"><b>Central message.</b> {R.e(SH.CENTRAL_MESSAGE)}</div>')
    st.subheader("Architecture")
    render_html(R.hierarchy_html(SH.FOUNDATION_DIVISIONS, counts, SH.SHARED_INTELLIGENCE))
    st.subheader("Where to go next")
    c1, c2, c3 = st.columns(3)
    c1.metric("Anti-Crime innovations", counts["anti_crime"], help="Open the Anti-Crime tab above")
    c2.metric("Safety innovations", counts["safety"], help="Open the Safety tab above")
    c3.metric("Advanced investigative innovations", counts["advanced"], help="Open the Advanced Intelligence tab above")
    st.caption("Use the tabs above: Anti-Crime · Safety · Advanced Intelligence · Shared Foundations · Technology & "
               "Research · Roadmap. Each innovation card opens its explanation and numbered workflow diagram.")
    st.subheader("How to read this section")
    a, b = st.columns(2)
    with a:
        render_html(R.status_table_html())
    with b:
        render_html(R.evidence_table_html())
    render_html('<div class="fv-wrap fv-callout">Every status and evidence label above is part of the roadmap discipline: '
                'proposed SENTINEL capabilities are not implemented; model candidates are not selected until benchmarked; '
                'no automatic emergency dispatch exists; remote mobile CCTV viewing already exists and is not presented as '
                'new; correlation never establishes identity, intent or guilt.</div>')


def _safety(query: str) -> None:
    st.caption("SAFETY covers human, animal, public, workplace, infrastructure and humanitarian assistance. Modules share "
               "maps, events, alerts and response foundations but keep their own policies.")
    for group in SAFETY_GROUPS:
        items = [i for i in SAFETY if i["group"] == group]
        st.subheader(group)
        _card_grid(items, f"safety_{SAFETY_GROUPS.index(group)}", query)
        if group == SAFETY_GROUPS[2]:
            st.markdown("**Three community-assistance concepts — kept separate.** They can share infrastructure but have "
                        "different purposes and user workflows.")
            render_html(R.table_html(["Concept", "Purpose", "Core flow"], SH.COMMUNITY_ASSIST_COMPARISON,
                                     "Community assistance concepts"))
    _inline_details(SAFETY, "safety", query)


def _foundations() -> None:
    st.caption("Shared foundations power several modules; they are not extra missions. All are proposed unless noted.")
    for start in range(0, len(SH.FOUNDATIONS), 2):
        cols = st.columns(2)
        for col, f in zip(cols, SH.FOUNDATIONS[start:start + 2]):
            with col, st.expander(f"{f['name']}", expanded=False):
                render_html(R.foundation_html(f))
    st.subheader("Three graph layers (kept logically distinct)")
    render_html(R.table_html(["Graph layer", "Nodes", "Edges", "What it answers"], SH.GRAPH_LAYERS, "Graph layers"))
    st.subheader(SH.INTEGRATED_TIMELINE["name"])
    st.markdown(SH.INTEGRATED_TIMELINE["purpose"])
    render_html('<div class="fv-wrap fv-detail">' + R.workflow_html(SH.INTEGRATED_TIMELINE["workflow"],
                                                                     "Workflow: integrated incident timeline") + "</div>")
    st.subheader("Privacy, safety, fairness and sensitive constraints")
    st.caption("Binding design constraints, not optional footnotes.")
    render_html(R.table_html(["Domain", "Required constraint"], SH.SAFEGUARDS, "Safeguards"))


def _research() -> None:
    st.subheader("Visual intelligence versus conventional sensor intelligence — research comparison")
    render_html(f'{R.badge("Research candidate")}')
    st.markdown("An open research question: visual AI is **not** presumed superior to physical sensors. Each approach "
                "is compared per use case on the dimensions below.")
    render_html(R.comparison_html(SH.SENSOR_DIMENSIONS))
    render_html(f'<div class="fv-wrap fv-central"><b>Conclusion.</b> {R.e(SH.SENSOR_CONCLUSION)}</div>')
    st.markdown("**Research workflow**")
    render_html('<div class="fv-wrap fv-detail">' + R.workflow_html(SH.SENSOR_RESEARCH_WORKFLOW,
                                                                     "Workflow: visual versus sensor research") + "</div>")
    st.subheader("Visual intelligence capability ladder")
    render_html(R.table_html(["Capability", "Question answered", "Example"], SH.CAPABILITY_LADDER, "Capability ladder"))
    st.subheader("Model candidates (none selected until benchmarked)")
    render_html(R.table_html(["Area", "Current baseline", "Candidates to evaluate", "Status"], SH.MODEL_CANDIDATES,
                             "Model candidates"))
    st.subheader("Dataset candidates")
    render_html(R.table_html(["Evaluation area", "Dataset / resource candidates"], SH.DATASETS, "Dataset candidates"))
    st.subheader("Metrics by area")
    render_html(R.table_html(["Area", "Metrics"], SH.METRICS, "Metrics"))
    a, b = st.columns(2)
    with a:
        st.markdown("**Benchmark rules**")
        render_html('<div class="fv-wrap fv-detail">' + R.ul(SH.BENCHMARK_RULES) + "</div>")
    with b:
        st.markdown("**Hardware-aware deployment**")
        render_html('<div class="fv-wrap fv-detail">' + R.ul(SH.HARDWARE_STRATEGY) + "</div>")


def _roadmap() -> None:
    st.caption("Planning stages, not delivery commitments: no module has a completion date without an approved plan.")
    for title, items, gate in SH.ROADMAP_STAGES:
        render_html(R.stage_html(title, items, gate))
    st.subheader("Relative priority (planning guide, not a measured ranking)")
    render_html(R.table_html(["Priority", "Workstream"], SH.PRIORITIES, "Priorities"))


def render() -> None:
    render_html(R.CSS)
    render_html(R.hero_html(SH.TAGLINE, "Roadmap and product vision. Proposed capabilities are clearly labelled and are "
                                        "not claims of implementation."))
    query = st.text_input("Search the Future Vision", key="fv_search",
                          placeholder="Search innovations, e.g. FOODBRIDGE, RTSP, drowning, CLIP…")
    if query.strip():
        hits = [i for i in ALL_ITEMS if R.matches(i, query)]
        csev_hits = [c for c in CS.COMPONENTS if R.matches(c, query)]
        st.caption(f"{len(hits)} matching innovation(s): " + (", ".join(f"{i['id']} {i['name']}" for i in hits) or "none")
                   + (f"; plus {len(csev_hits)} CSEV component(s) in the Anti-Crime flagship" if csev_hits else "")
                   + ". Card grids below are filtered.")
    tabs = st.tabs(SECTIONS)
    with tabs[0]:
        _overview()
    with tabs[1]:
        st.caption("ANTI-CRIME uses authorized camera networks and objective event evidence to protect people, property "
                   "and premises. It never labels people criminal from appearance, clothing, masks, presence or "
                   "ordinary movement.")
        _csev(query)
        st.subheader("Anti-Crime innovations")
        _card_grid(ANTI_CRIME, "anti", query)
        _inline_details(ANTI_CRIME, "anti", query)
    with tabs[2]:
        _safety(query)
    with tabs[3]:
        st.caption("These modules evolve the existing FIND, INVESTIGATE and PROTECT platform; they are not separate "
                   "replacements. Each card states what exists today.")
        _card_grid(ADVANCED, "adv", query)
        _inline_details(ADVANCED, "adv", query)
    with tabs[4]:
        _foundations()
    with tabs[5]:
        _research()
    with tabs[6]:
        _roadmap()


if __name__ == "__main__":
    render()
