"""TRACE-AI 2.0: Investigative Hypothesis Lab Workstation.

Multi-hypothesis formulation, automated evidentiary stance evaluation,
side-by-side consistency comparison, and Human-in-the-Loop corroboration.
"""

from __future__ import annotations

import html
from datetime import datetime

import pandas as pd
import streamlit as st

from services.forensics.hypothesis_lab import (
    add_and_evaluate_hypothesis,
    compute_hypothesis_metrics,
)
from storage.db_manager import (
    delete_hypothesis,
    get_hypotheses,
    get_hypothesis_evidence,
    link_hypothesis_evidence,
)
from ui.state import active_investigation_id
from ui.theme import forensic_card, inject_theme, render_hero_header, status_badge, render_html


def render() -> None:
    inject_theme()
    render_hero_header(
        "INVESTIGATIVE HYPOTHESIS LAB",
        "COMPETING EXPLANATION MODELING • MULTIMODAL STANCE EVALUATION • CONSISTENCY MATRIX",
        badge_text="HYPOTHESIS LAB V2.0",
    )

    st.markdown(
        """
        > [!IMPORTANT]
        > **Strict Forensics Disclaimer**: The Hypothesis Lab evaluates evidentiary consistency and contradiction against
        > investigator-formulated scenarios. The platform **never automatically declares guilt, establishes legal intent,
        > or replaces jury deliberation**.
        """
    )

    case_id = active_investigation_id()
    if not case_id:
        st.info("No active investigation selected. Select or create an investigation in Evidence Upload.")
        return
    st.caption(f"Case Scope Active: `{case_id}`. Hypotheses are evaluated only against this investigation's evidence.")

    # Formulate Hypothesis Accordion
    with st.expander("➕ Formulate New Investigative Hypothesis", expanded=False):
        with st.form(f"new_hyp_form_{case_id}"):
            c1, c2 = st.columns([1, 3])
            with c1:
                hyp_id = st.text_input("Hypothesis ID", value=f"HYP-{datetime.now().strftime('%Y%m%d-%H%M%S')}")
            with c2:
                title = st.text_input("Hypothesis Title", placeholder="e.g. A person entered via the east fire door carrying a dark bag")

            desc = st.text_area(
                "Detailed Scenario Description / Premise",
                placeholder="Describe sequence of events, entry points, expected items, and timestamps for AI stance matching...",
            )
            submit = st.form_submit_button("⚡ Evaluate & Register Hypothesis", type="primary")

            if submit and title and desc:
                with st.spinner("Retrieving multimodal evidence, evaluating stance, and computing consistency..."):
                    try:
                        res = add_and_evaluate_hypothesis(hyp_id, title, desc, investigation_id=case_id)
                    except ValueError as exc:
                        st.error(str(exc))
                    else:
                        st.success(f"Hypothesis {hyp_id} registered with {res['metrics']['total_evidence_links']} linked evidence items!")
                        st.rerun()

    hypotheses = get_hypotheses(investigation_id=case_id)
    if not hypotheses:
        st.info("ℹ️ No hypotheses currently registered. Formulate a hypothesis above to begin comparative evaluation.")
        return

    st.subheader("Side-by-Side Hypothesis Contrast Matrix")

    # Render comparison cards across columns
    cols = st.columns(min(3, len(hypotheses)))
    for idx, hyp in enumerate(hypotheses):
        col = cols[idx % len(cols)]
        h_id = hyp["hypothesis_id"]
        evidence = get_hypothesis_evidence(h_id)
        metrics = compute_hypothesis_metrics(evidence)
        score = metrics["consistency_score"]

        badge_type = "success" if score >= 70 else ("warning" if score >= 45 else "danger")
        badge_txt = f"{score}% CONSISTENCY"

        with col:
            render_html(
                forensic_card(
                    html.escape(f"{hyp['hypothesis_id']}: {hyp['title']}"),
                    f"""
                    <div style="font-size: 0.85rem; line-height: 1.5;">
                        <p style="color: #cbd5e1; margin-bottom: 8px;">{html.escape(str(hyp.get('description') or ''))}</p>
                        <div style="font-family: monospace; display: flex; flex-direction: column; gap: 4px; border-top: 1px solid rgba(148,163,184,0.15); padding-top: 6px;">
                            <span style="color: #34d399;"><b>SUPPORTING:</b> {metrics['supporting_count']} items</span>
                            <span style="color: #f87171;"><b>CONTRADICTING:</b> {metrics['contradicting_count']} items</span>
                            <span style="color: #fbbf24;"><b>MISSING EXPECTED:</b> {metrics['missing_expected_count']} items</span>
                        </div>
                    </div>
                    """,
                    badge_text=badge_txt,
                    badge_type=badge_type,
                )
            )

    st.write("")
    st.subheader("Deep Evidentiary Stance Explorer")

    chosen_hyp_id = st.selectbox(
        "Select Hypothesis for Evidentiary Audit",
        [f"{h['hypothesis_id']} - {h['title']}" for h in hypotheses],
    )
    selected_id = chosen_hyp_id.split(" - ")[0]
    ev_items = get_hypothesis_evidence(selected_id)

    if not ev_items:
        st.info(f"No evidence records linked to {selected_id}.")
    else:
        st.caption(f"Showing {len(ev_items)} linked evidence items with stance evaluation for `{selected_id}`:")
        ev_table = []
        for e in ev_items:
            ev_table.append({
                "Link ID": e["link_id"],
                "Evidence ID": e["evidence_id"],
                "Modality / Type": e["evidence_type"],
                "Evidentiary Stance": e["stance"],
                "Relevance": f"{float(e['relevance_score']) * 100:.0f}%",
                "Explanation": e["explanation"],
                "Human Verified": "✅ YES" if int(e.get("verified", 0)) == 1 else "NO",
            })
        st.dataframe(pd.DataFrame(ev_table), use_container_width=True, hide_index=True)

    # Management controls
    st.write("")
    with st.expander("⚠️ Hypothesis Management Actions"):
        del_col1, del_col2 = st.columns([3, 1])
        with del_col1:
            st.write(f"Remove `{selected_id}` and all associated evidence links from case records.")
        with del_col2:
            if st.button("🗑️ Delete Hypothesis", type="secondary", use_container_width=True):
                delete_hypothesis(selected_id)
                st.warning(f"Deleted hypothesis {selected_id}.")
                st.rerun()


if __name__ == "__main__":
    render()

