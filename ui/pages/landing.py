"""TRACE-AI: AI-Powered Visual Intelligence Platform — Main Landing Page.

Serves as the unified entry portal featuring:
- Hero branding and platform tagline
- Three active visual intelligence workspaces: INVESTIGATE, FIND, PROTECT
- Future Intelligence preview shelf (Pharmacy, Medical Store, Retail Intelligence)
"""

from __future__ import annotations

import streamlit as st

from ui.theme import forensic_card, inject_theme, render_hero_header, render_html, status_badge


def render() -> None:
    inject_theme()

    # Platform Hero Header
    render_html(
        """
        <div style="text-align: center; padding: 2.2rem 1.5rem 1.8rem 1.5rem; background: radial-gradient(circle at 50% 0%, rgba(56, 189, 248, 0.15) 0%, rgba(13, 27, 51, 0.9) 55%, rgba(6, 12, 24, 0.98) 100%); border: 1px solid rgba(56, 189, 248, 0.28); border-radius: 16px; margin-bottom: 2rem; box-shadow: 0 10px 40px rgba(0, 0, 0, 0.6);">
            <div style="display: inline-block; padding: 4px 14px; border-radius: 20px; background: rgba(56, 189, 248, 0.12); border: 1px solid #38bdf8; color: #38bdf8; font-family: 'JetBrains Mono', monospace; font-size: 0.78rem; font-weight: 700; letter-spacing: 0.15em; text-transform: uppercase; margin-bottom: 12px;">
                ⚡ ENTERPRISE MULTIMODAL INTELLIGENCE
            </div>
            <h1 style="font-family: 'JetBrains Mono', monospace; font-size: 2.8rem; font-weight: 800; color: #ffffff; letter-spacing: 0.08em; margin: 0; text-shadow: 0 0 25px rgba(56, 189, 248, 0.45);">
                TRACE-AI
            </h1>
            <div style="font-family: 'JetBrains Mono', monospace; font-size: 1.05rem; font-weight: 600; color: #38bdf8; letter-spacing: 0.12em; text-transform: uppercase; margin-top: 6px;">
                AI-POWERED VISUAL INTELLIGENCE PLATFORM
            </div>
            <p style="max-width: 820px; margin: 16px auto 0 auto; color: #94a3b8; font-size: 0.92rem; line-height: 1.6; font-family: 'Inter', sans-serif;">
                <i>"FROM FINDING WHAT WENT MISSING TO INVESTIGATING WHAT HAPPENED AND IDENTIFYING POTENTIAL THREATS IN REAL TIME."</i>
            </p>
        </div>
        """
    )

    st.markdown("### 1 · SELECT THE INVESTIGATION CASE")
    from ui.components import case_panel

    hub_case = case_panel("hub_case_pick")
    if hub_case:
        st.success(f"Active case: {hub_case}. INVESTIGATE shows only this case's evidence; FIND results and "
                   "PROTECT alerts are sent to it when you choose to import them.")
    else:
        st.info("No case selected. INVESTIGATE needs a case; FIND (home or shop footage) and PROTECT (monitored "
                "cameras) work without one, and ask for a case only when you send results to an investigation.")
    st.page_link("ui/pages/evidence_upload.py", label="Upload evidence to the active case",
                 icon=":material/folder_open:")

    st.markdown("### 2 · SELECT VISUAL INTELLIGENCE WORKSPACE")
    st.caption("Choose an operational domain below. Each workspace maintains an independent processing session, database isolation, and specialized analytical workflows.")

    wcol1, wcol2, wcol3 = st.columns(3)

    # 1. INVESTIGATE CARD
    with wcol1:
        render_html(
            forensic_card(
                "INVESTIGATE",
                """
                <div style="min-height: 195px; display: flex; flex-direction: column; justify-content: space-between;">
                    <div>
                        <div style="color: #38bdf8; font-weight: 700; font-size: 0.88rem; margin-bottom: 6px;">
                            Professional Crime Scene Investigation & Digital Forensics
                        </div>
                        <p style="color: #cbd5e1; font-size: 0.82rem; line-height: 1.5; margin: 0;">
                            Upload recorded CCTV footage, extract relevant evidence, analyse recordings, build interactive single-video isolated evidence graphs, and reconstruct incidents with human-in-the-loop review.
                        </p>
                    </div>
                    <div style="margin-top: 14px; font-size: 0.75rem; color: #94a3b8; font-family: 'JetBrains Mono', monospace;">
                        • Multi-Object ReID • Authenticity Radar<br/>
                        • Acoustic Intel • Hypothesis Lab • PDF Reports
                    </div>
                </div>
                """,
                badge_text="AVAILABLE",
                badge_type="success",
            )
        )
        if st.button("🚀 Launch INVESTIGATE Workspace", type="primary", key="btn_launch_investigate", use_container_width=True):
            st.session_state["active_workspace"] = "INVESTIGATE"
            st.switch_page("ui/pages/dashboard.py")

    # 2. FIND CARD
    with wcol2:
        render_html(
            forensic_card(
                "FIND",
                """
                <div style="min-height: 195px; display: flex; flex-direction: column; justify-content: space-between;">
                    <div>
                        <div style="color: #38bdf8; font-weight: 700; font-size: 0.88rem; margin-bottom: 6px;">
                            Smart Home & Shop Object Finder
                        </div>
                        <p style="color: #cbd5e1; font-size: 0.82rem; line-height: 1.5; margin: 0;">
                            Locate misplaced or missing household items, tools, boxes, or retail products across recorded CCTV feeds with chronological last-visible appearance tracking.
                        </p>
                    </div>
                    <div style="margin-top: 14px; font-size: 0.75rem; color: #94a3b8; font-family: 'JetBrains Mono', monospace;">
                        • HOME environment (SHOP coming soon)<br/>
                        • Last Visible Appearance • Object Graph
                    </div>
                </div>
                """,
                badge_text="AVAILABLE",
                badge_type="success",
            )
        )
        if st.button("🔍 Launch FIND Workspace", type="primary", key="btn_launch_find", use_container_width=True):
            st.session_state["active_workspace"] = "FIND"
            st.session_state["find_env"] = None  # Force environment selector (HOME vs SHOP)
            st.switch_page("ui/pages/find_workspace.py")

    # 3. PROTECT CARD
    with wcol3:
        render_html(
            forensic_card(
                "PROTECT",
                """
                <div style="min-height: 195px; display: flex; flex-direction: column; justify-content: space-between;">
                    <div>
                        <div style="color: #38bdf8; font-weight: 700; font-size: 0.88rem; margin-bottom: 6px;">
                            Real-Time CCTV Intelligence & Alert System
                        </div>
                        <p style="color: #cbd5e1; font-size: 0.82rem; line-height: 1.5; margin: 0;">
                            Connect live RTSP streams or simulation feeds, monitor visual zone intrusions, detect acoustic shock events (gunshot candidate, glass break), and manage prioritized alerts.
                        </p>
                    </div>
                    <div style="margin-top: 14px; font-size: 0.75rem; color: #94a3b8; font-family: 'JetBrains Mono', monospace;">
                        • RTSP Stream Ingestion • Zone Rules<br/>
                        • Multimodal Correlation • Alert Centre
                    </div>
                </div>
                """,
                badge_text="AVAILABLE",
                badge_type="success",
            )
        )
        if st.button("🛡️ Launch PROTECT Workspace", type="primary", key="btn_launch_protect", use_container_width=True):
            st.session_state["active_workspace"] = "PROTECT"
            st.switch_page("ui/pages/protect_workspace.py")

    st.write("")
    st.write("")

    # Future Intelligence Preview Shelf
    st.markdown("### 🔮 FUTURE INTELLIGENCE PREVIEW")
    st.caption("Next-generation domain-specific AI applications currently under active research & architecture. (Preview only — non-functional).")

    fcol1, fcol2, fcol3 = st.columns(3)

    with fcol1:
        render_html(
            forensic_card(
                "PHARMACY INTELLIGENCE",
                """
                <div style="min-height: 120px; font-size: 0.82rem; color: #94a3b8; line-height: 1.5;">
                    Specialized visual intelligence for pharmaceutical inventory audit, prescription handoff verification, restricted medication cabinet access logs, and temperature display monitoring.
                    <div style="margin-top: 12px; font-family: monospace; color: #94a3b8; font-size: 0.75rem;">
                        MODULE: TRACE-PHARMA // RESEARCH PREVIEW
                    </div>
                </div>
                """,
                badge_text="COMING SOON",
                badge_type="warning",
            )
        )

    with fcol2:
        render_html(
            forensic_card(
                "MEDICAL STORE INTELLIGENCE",
                """
                <div style="min-height: 120px; font-size: 0.82rem; color: #94a3b8; line-height: 1.5;">
                    Clinical & retail healthcare logistics tracking: automated medical supply shelf restocking indicators, cold-chain compliance visual audit, and emergency kit tamper alerts.
                    <div style="margin-top: 12px; font-family: monospace; color: #94a3b8; font-size: 0.75rem;">
                        MODULE: TRACE-MED // RESEARCH PREVIEW
                    </div>
                </div>
                """,
                badge_text="COMING SOON",
                badge_type="warning",
            )
        )

    with fcol3:
        render_html(
            forensic_card(
                "RETAIL INTELLIGENCE",
                """
                <div style="min-height: 120px; font-size: 0.82rem; color: #94a3b8; line-height: 1.5;">
                    Advanced enterprise business intelligence: customer foot-traffic heatmaps, aisle dwell-time analytics, queue length monitoring, and high-value merchandise shrink prevention.
                    <div style="margin-top: 12px; font-family: monospace; color: #94a3b8; font-size: 0.75rem;">
                        MODULE: TRACE-RETAIL // RESEARCH PREVIEW
                    </div>
                </div>
                """,
                badge_text="COMING SOON",
                badge_type="warning",
            )
        )


if __name__ == "__main__":
    render()
