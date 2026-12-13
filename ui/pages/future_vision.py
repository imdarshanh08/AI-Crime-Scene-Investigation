"""Future Vision — TRACE-AI 5 Strategic Pillars, Intelligent CCTV Flagships, AGRI-FIND & SENTINEL roadmap.

Static roadmap content only: no database/evidence data is read or written, nothing here is live system
output, and inclusion of a capability is a PROPOSED FUTURE DEVELOPMENT specification, never an
implementation claim.
"""
from __future__ import annotations

from typing import Dict, List

import streamlit as st

from ui.future_vision import content_csev as CS
from ui.future_vision import content_pillars as CP
from ui.future_vision import content_shared as SH
from ui.future_vision import render as R
from ui.future_vision.content_advanced import ADVANCED
from ui.future_vision.content_anti_crime import ANTI_CRIME
from ui.future_vision.content_safety import SAFETY, SAFETY_GROUPS
from ui.theme import render_html

NEW_PROPOSED: List[Dict] = [CP.EMBEDDED_FLAGSHIP] + CP.PILLAR_ITEMS
ALL_ITEMS: List[Dict] = ANTI_CRIME + SAFETY + ADVANCED + NEW_PROPOSED
BY_ID: Dict[str, Dict] = {i["id"]: i for i in ALL_ITEMS + CS.COMPONENTS}

SECTIONS = [
    "Overview",
    "Pillar 01 · Intelligent Hardware",
    "Pillar 02 · Distributed Intelligence",
    "Pillar 03 · Evidence Sovereignty",
    "Pillar 04 · Resilient & Responsible",
    "Pillar 05 · Impact, AGRI-FIND & SENTINEL",
    "Foundations & Research",
    "Roadmap",
]

# Disjoint partition of existing ANTI_CRIME (5) + ADVANCED (15) items across Pillars 02–05;
# SAFETY (18) sits under Pillar 05 (SENTINEL SAFETY). Zero duplication.
_P2_EXISTING_IDS = ("A1", "C2", "A4", "A5")
_P3_EXISTING_IDS = ("C5", "C6", "C15")
_P4_EXISTING_IDS = ("C4", "C14")
_P5_AC_EXISTING_IDS = ("A2", "A3")
_P5_ADV_EXISTING_IDS = ("C1", "C3", "C7", "C8", "C9", "C10", "C11", "C12", "C13")


def _by_ids(ids) -> List[Dict]:
    return [BY_ID[x] for x in ids]


@st.dialog("Innovation details", width="large")
def _detail_dialog(item_id: str) -> None:
    item = BY_ID[item_id]
    if item_id in CP.VISUAL_BY_ID:
        fname, cap = CP.VISUAL_BY_ID[item_id]
        render_html('<div class="fv-wrap">' + R.media_figure_html(fname, cap, alt=item["name"], flagship=(item_id == "IEC")) + "</div>")
    render_html(R.detail_html(item))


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
                             help="Opens the full explanation, safeguards and workflow diagram"):
                    _detail_dialog(item["id"])


def _inline_details(items: List[Dict], key: str, query: str) -> None:
    if st.toggle("Show complete details inline (for reading or printing every innovation in this section)",
                 key=f"fv_inline_{key}"):
        for item in [i for i in items if R.matches(i, query)]:
            with st.container(border=True):
                render_html(R.detail_html(item))


def _pillar_item_showcase(item: Dict, *, image_first: bool = False, extra_callout: str = "") -> None:
    fname, cap = CP.VISUAL_BY_ID[item["id"]]
    callout = extra_callout or item.get("foundation_note", "")
    render_html(R.showcase_split_html(
        item["name"],
        item["hierarchy"],
        [item["status"]] + item.get("also", []),
        item["purpose"],
        item["intelligence"],
        fname,
        cap,
        callout=callout,
        image_first=image_first,
    ))


def _csev(query: str) -> None:
    """Flagship innovation CSEV (Pillar 03 — Evidence Sovereignty) — future proposal only, never duplicated."""
    comps = [c for c in CS.COMPONENTS if R.matches(c, query)]
    if query.strip() and not comps and not R.matches(CS.FLAGSHIP, query):
        st.caption("CSEV — CCTV Sovereign Evidence Vault: no match for this search.")
        return
    render_html(R.flagship_html(
        CS.NAME,
        CS.HIERARCHY,
        [CS.FLAGSHIP["status"]] + CS.FLAGSHIP["also"],
        CS.PRINCIPLE,
        CS.PROBLEM,
        CS.SCOPE_NOTE,
        eyebrow="Flagship Innovation #2 · PILLAR 03 · EVIDENCE SOVEREIGNTY",
        image_file="csev_sovereign_vault.jpg",
        image_caption="CSEV architecture render: retention-locked vault core, chronological 1-hour crystal segment chain, and dual-control custodian key tokens (Proposed Future Development).",
    ))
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


def _overview() -> None:
    counts = {"anti_crime": len(ANTI_CRIME), "safety": len(SAFETY), "advanced": len(ADVANCED)}
    st.markdown(SH.INTRO)
    for q in SH.GUIDING_STATEMENTS:
        render_html(f'<blockquote class="fv-wrap fv-quote">“{R.e(q)}”</blockquote>')
    render_html(f'<div class="fv-wrap fv-central"><b>Central message.</b> {R.e(SH.CENTRAL_MESSAGE)}</div>')
    st.subheader("Technology evolution trajectory")
    render_html(R.evolution_bar_html(CP.VISION_EVOLUTION))
    st.subheader("Five Strategic Pillars (Proposed Future Architecture)")
    render_html(R.pillars_overview_html(CP.PILLAR_META))
    st.subheader("Platform Hierarchy")
    render_html(R.hierarchy_html(SH.FOUNDATION_DIVISIONS, counts, SH.SHARED_INTELLIGENCE))
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Flagship initiatives", "2", help="AI-Embedded Intelligent CCTV (Pillar 01) + CSEV (Pillar 03)")
    c2.metric("Proposed Intelligent CCTV + AGRI-FIND", len(CP.PILLAR_ITEMS))
    c3.metric("SENTINEL Anti-Crime + Safety", counts["anti_crime"] + counts["safety"])
    c4.metric("Advanced Investigative", counts["advanced"])
    st.subheader("How to read this section")
    a, b = st.columns(2)
    with a:
        render_html(R.status_table_html())
    with b:
        render_html(R.evidence_table_html())
    render_html('<div class="fv-wrap fv-callout">Every status and evidence label above is part of the roadmap discipline: '
                'items marked PROPOSED FUTURE DEVELOPMENT are not implemented operationally; model candidates require held-out '
                'benchmarking; no automatic emergency dispatch exists; remote mobile CCTV viewing already exists; correlation '
                'never establishes identity, intent or guilt.</div>')


def _pillar1_hardware(query: str) -> None:
    render_html(R.pillar_banner_html(
        "PILLAR 01",
        "Intelligent Hardware",
        "From post-hoc workstation software toward purpose-built AI-Embedded Intelligent CCTV cameras with optical/SoC self-awareness and live blind-spot awareness.",
    ))
    iec = CP.EMBEDDED_FLAGSHIP
    if not query.strip() or R.matches(iec, query):
        render_html(R.flagship_html(
            CP.EMBEDDED_NAME,
            CP.EMBEDDED_HIERARCHY,
            [iec["status"]] + iec.get("also", []),
            CP.EMBEDDED_VISION,
            CP.EMBEDDED_EVOLUTION,
            CP.EMBEDDED_EDGE_BOUNDARY,
            eyebrow="Flagship Innovation #1 · PILLAR 01 · INTELLIGENT HARDWARE",
            image_file="ai_embedded_cctv_cutaway.jpg",
            image_caption=CP.VISUAL_BY_ID["IEC"][1],
        ))
        a, b = st.columns(2)
        with a:
            st.subheader("Proposed embedded hardware stack")
            render_html(R.table_html(["Component", "Proposed Role"], CP.EMBEDDED_HARDWARE_LAYERS, "Embedded CCTV hardware layers"))
        with b:
            st.subheader("On-device proposed capabilities")
            render_html('<div class="fv-wrap fv-detail">' + R.ul(CP.EMBEDDED_CAPABILITIES) + "<h4>Edge-to-Edge/Central boundary</h4><p>"
                        + R.e(CP.EMBEDDED_EDGE_BOUNDARY) + "</p></div>")
    for eid, img_first in (("E1", False), ("E2", True)):
        item = BY_ID[eid]
        if not query.strip() or R.matches(item, query):
            _pillar_item_showcase(item, image_first=img_first)
    p1_items = [iec, BY_ID["E1"], BY_ID["E2"]]
    st.subheader("Pillar 01 interactive specifications")
    _card_grid(p1_items, "p1", query)
    _inline_details(p1_items, "p1", query)


def _pillar2_distributed(query: str) -> None:
    render_html(R.pillar_banner_html(
        "PILLAR 02",
        "Distributed Intelligence",
        "Authorised camera-to-camera intelligence handoffs, anonymous cross-camera event correlation, coordinated disruption recovery, and Neighbourhood Intelligence Network (NIN).",
    ))
    e3 = BY_ID["E3"]
    if not query.strip() or R.matches(e3, query):
        _pillar_item_showcase(
            e3,
            extra_callout="Strict D8 / C7 Privacy Rule: Cross-camera handoffs exchange anonymous track descriptors and synchronised event timestamps — never facial recognition or automated person identity.",
        )
    e4 = BY_ID["E4"]
    if not query.strip() or R.matches(e4, query):
        st.subheader("Scenario · Intelligent Camera Recovery & Neighbouring-Camera Coordination")
        st.caption("PROPOSED COORDINATED RESPONSE — NOT A GUARANTEED AUTONOMOUS SECURITY MECHANISM.")
        render_html('<div class="fv-wrap fv-detail">'
                    + R.workflow_html(CP.CAMERA_RECOVERY_SCENARIO, "Workflow: Intelligent camera recovery and neighbouring coordination")
                    + "</div>")
    p2_items = [e3, e4] + _by_ids(_P2_EXISTING_IDS)
    st.subheader("Pillar 02 distributed & cross-camera specifications")
    _card_grid(p2_items, "p2", query)
    _inline_details(p2_items, "p2", query)


def _pillar3_sovereignty(query: str) -> None:
    render_html(R.pillar_banner_html(
        "PILLAR 03",
        "Evidence Sovereignty",
        "Ensuring local deletion or device tampering cannot erase investigative truth — anchored by the existing CSEV flagship, autonomous edge triggers, and Digital Forensics 2.0.",
    ))
    e5 = BY_ID["E5"]
    if not query.strip() or R.matches(e5, query):
        _pillar_item_showcase(
            e5,
            extra_callout="Strict Preservation Honesty: Never claim footage is preserved unless the receiving CSEV vault returns a signed cryptographic acknowledgement.",
        )
    _csev(query)
    p3_items = [e5] + _by_ids(_P3_EXISTING_IDS)
    st.subheader("Pillar 03 preservation & forensic specifications")
    _card_grid(p3_items, "p3", query)
    _inline_details(p3_items, "p3", query)


def _pillar4_resilient(query: str) -> None:
    render_html(R.pillar_banner_html(
        "PILLAR 04",
        "Resilient and Responsible Surveillance",
        "Uninterrupted edge survival during connectivity dropouts paired with privacy-by-design masking, auditable access gates, configurable retention, and platform reliability.",
    ))
    e6, e7 = BY_ID["E6"], BY_ID["E7"]
    if not query.strip() or R.matches(e6, query):
        _pillar_item_showcase(e6, image_first=False)
    if not query.strip() or R.matches(e7, query):
        _pillar_item_showcase(e7, image_first=True)
    p4_items = [e6, e7] + _by_ids(_P4_EXISTING_IDS)
    st.subheader("Pillar 04 offline-resilience & privacy specifications")
    _card_grid(p4_items, "p4", query)
    _inline_details(p4_items, "p4", query)


def _pillar5_impact(query: str) -> None:
    render_html(R.pillar_banner_html(
        "PILLAR 05",
        "Advanced Intelligence and Human Impact",
        "Integrating AGRI-FIND alongside TRACE-AI SENTINEL's two missions (ANTI-CRIME & SAFETY), FOODBRIDGE humanitarian workflows, community assistance, and shared investigative AI.",
    ))
    e8 = BY_ID["E8"]
    if not query.strip() or R.matches(e8, query):
        _pillar_item_showcase(e8, image_first=False, extra_callout=CP.AGRI_RECOVERY_NOTE)

    # SENTINEL Dual Missions showcase (ANTI-CRIME & SAFETY remain strictly two missions)
    _sentinel_tokens = {"sentinel", "anti", "crime", "anti-crime", "safety", "mission", "missions"}
    if not query.strip() or any(tok in _sentinel_tokens for tok in query.lower().split()):
        render_html(R.showcase_split_html(
            "TRACE-AI SENTINEL · Two Missions (ANTI-CRIME & SAFETY)",
            "PILLAR 05 → SENTINEL Dual-Mission Architecture",
            ["Future proposal"],
            "SENTINEL retains strictly two missions — ANTI-CRIME (protecting people, assets, and authorised premises via objective event intelligence) and SAFETY (rapidly routing warnings and assistance to prevent harm). Neither Advanced Intelligence nor AGRI-FIND alters SENTINEL's two-mission structure.",
            [
                "ANTI-CRIME Mission (A1–A5 + Flagship CSEV in Pillars 02–03): Neighbourhood Intelligence Network, Personal Asset Protection, Warehouse & Enterprise Protection, Shared Security Network, Crime-Pattern Correlation.",
                "SAFETY Mission (B1–B18 across 5 domains): Home & Dependents, Community Emergency & Crowd/SOS, Humanitarian & FOODBRIDGE, Transport & Workplace, Wildlife & Environmental Hazards.",
            ],
            "sentinel_missions.jpg",
            "SENTINEL dual missions: authorised perimeter & asset deterrence (left) coordinated alongside safe pedestrian zones & rapid emergency route guidance (right).",
            image_first=True,
        ))

    st.subheader("AGRI-FIND & SENTINEL Anti-Crime asset protection")
    p5_ac = [e8] + _by_ids(_P5_AC_EXISTING_IDS)
    _card_grid(p5_ac, "p5_ac", query)

    st.subheader("SENTINEL Safety & Humanitarian Impact (B1–B18)")
    st.caption("SAFETY covers human, animal, public, workplace, infrastructure and humanitarian assistance across 5 domains. Cross-cutting NIN/A1, A4, A5 appear in Pillar 02 and CSEV in Pillar 03.")
    for group in SAFETY_GROUPS:
        items = [i for i in SAFETY if i["group"] == group]
        matched_items = [i for i in items if R.matches(i, query)]
        if query.strip() and not matched_items:
            continue
        st.subheader(group)
        if group == SAFETY_GROUPS[2] and (not query.strip() or any(i["id"] == "B13" for i in matched_items)):
            render_html(R.showcase_split_html(
                "FOODBRIDGE & Community Assistance Architecture",
                "PILLAR 05 → SENTINEL · SAFETY → Humanitarian Community Assistance",
                ["Future proposal"],
                "FOODBRIDGE connects volunteer-observed food needs with registered donors, restaurants, and NGOs via approximate map markers. Kept strictly separate from Mobile Community Assist and Neighbour-to-Neighbour Help Network.",
                [
                    "Strictly volunteer-submitted: CCTV provides approximate visual/geographical context only and never decides need.",
                    "Prohibited: automated homelessness/hunger profiling, facial recognition, cross-camera tracking, or exact location exposure.",
                ],
                "foodbridge_humanitarian.jpg",
                "FOODBRIDGE & Community Assistance: respectful neighbourhood pantry hub linked via non-surveillance approximate delivery arcs (Proposed Future Development).",
            ))
            st.markdown("**Three community-assistance concepts — kept separate.** They can share infrastructure but have "
                        "different purposes and user workflows.")
            render_html(R.table_html(["Concept", "Purpose", "Core flow"], SH.COMMUNITY_ASSIST_COMPARISON,
                                     "Community assistance concepts"))
        _card_grid(items, f"safety_{SAFETY_GROUPS.index(group)}", query)
    _inline_details(SAFETY, "safety", query)

    st.subheader("Shared Advanced Investigative Intelligence (FIND, Audio, Graph, Spatial, 3D, Assistant)")
    p5_adv = _by_ids(_P5_ADV_EXISTING_IDS)
    _card_grid(p5_adv, "p5_adv", query)
    _inline_details(p5_adv, "p5_adv", query)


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
    render_html(R.hero_html(SH.TAGLINE, "Five-Pillar Architecture Roadmap · Proposed capabilities are labelled PROPOSED FUTURE DEVELOPMENT and are not claims of implementation."))
    query = st.text_input("Search the Future Vision", key="fv_search",
                          placeholder="Search pillars & innovations, e.g. AI-Embedded, AGRI-FIND, CSEV, FOODBRIDGE, Offline, Blind-Spot…")
    if query.strip():
        hits = [i for i in ALL_ITEMS if R.matches(i, query)]
        csev_hits = [c for c in CS.COMPONENTS if R.matches(c, query)]
        st.caption(f"{len(hits)} matching innovation(s): " + (", ".join(f"{i['id']} {i['name']}" for i in hits) or "none")
                   + (f"; plus {len(csev_hits)} CSEV component(s) in Pillar 03" if csev_hits else "")
                   + ". Card grids below are filtered.")
    tabs = st.tabs(SECTIONS)
    with tabs[0]:
        _overview()
    with tabs[1]:
        _pillar1_hardware(query)
    with tabs[2]:
        _pillar2_distributed(query)
    with tabs[3]:
        _pillar3_sovereignty(query)
    with tabs[4]:
        _pillar4_resilient(query)
    with tabs[5]:
        _pillar5_impact(query)
    with tabs[6]:
        _foundations()
        st.divider()
        _research()
    with tabs[7]:
        _roadmap()


if __name__ == "__main__":
    render()
