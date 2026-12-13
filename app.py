"""AI Crime Scene & CCTV Investigation Assistant: application entry point.

Run with:  streamlit run app.py

Layout
    core/       configuration, logging, shared timebase
    storage/    SQLite case database and migrations
    services/   media intake, detection, audio, events, correlation,
                evidence graph, incident reconstruction, search, reports
    ui/         theme, shared components, page modules and views
"""

import html
import sys
from pathlib import Path

import streamlit as st

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from storage import db_manager  # noqa: E402
from ui.state import active_investigation_id, device_info, init_session, reset_case_scoped_state  # noqa: E402
from ui.theme import apply_theme, render_html  # noqa: E402

st.set_page_config(
    page_title="Crime Scene & CCTV Investigation",
    page_icon=":material/policy:",
    layout="wide",
    initial_sidebar_state="auto",   # expanded on desktop, collapsed on phones (it covered the page)
)
apply_theme()
db_manager.init_database()
init_session()


def page(path: str, title: str, icon: str, default: bool = False):
    return st.Page(path, title=title, icon=icon, default=default)


navigation = st.navigation({
    "Platform": [
        page("ui/pages/landing.py", "Platform Hub (Home)", ":material/home:", default=True),
    ],
    "Workspaces": [
        page("ui/pages/find_workspace.py", "FIND — Object Finder", ":material/search:"),
        page("ui/pages/protect_workspace.py", "PROTECT — Live Security", ":material/shield:"),
    ],
    # INVESTIGATE: case, the Digital Forensics 2.0 foundation (six workstations), then the three intelligence
    # divisions. Page files and URLs are unchanged; only the sidebar grouping says where each page belongs.
    "Investigate · Case & Evidence": [
        page("ui/pages/dashboard.py", "Investigation dashboard", ":material/space_dashboard:"),
        page("ui/pages/evidence_upload.py", "Evidence upload", ":material/upload_file:"),
        page("ui/pages/repository.py", "Evidence repository", ":material/inventory_2:"),
    ],
    "Investigate · Forensics 2.0": [
        page("ui/pages/forensic_integrity.py", "Forensic integrity check", ":material/verified_user:"),
        page("ui/pages/forensics_demo_lab.py", "Digital Forensics Demonstration Lab", ":material/biotech:"),
        page("ui/pages/acoustic_forensics.py", "Advanced acoustic forensics", ":material/hearing:"),
        page("ui/pages/coverage_analysis.py", "Camera blind-spots & gaps", ":material/visibility_off:"),
        page("ui/pages/hypothesis_lab.py", "Investigative hypothesis lab", ":material/science:"),
        page("ui/pages/enhancement_studio.py", "Forensic enhancement studio", ":material/auto_fix_high:"),
        page("ui/pages/document_forensics.py", "Document & artifact forensics", ":material/document_scanner:"),
    ],
    "Investigate · Visual Intel": [
        page("ui/pages/cctv_analysis.py", "CCTV analysis", ":material/videocam:"),
        page("ui/pages/image_evidence.py", "Image evidence", ":material/image:"),
    ],
    "Investigate · Audio Intel": [
        page("ui/pages/audio_analysis.py", "Audio analysis", ":material/graphic_eq:"),
    ],
    "Investigate · Network & Graph": [
        page("ui/pages/evidence_graph.py", "Evidence graph", ":material/hub:"),
    ],
    # Fusion layer across the three divisions, not a fourth division.
    "Investigate · Correlation": [
        page("ui/pages/event_timeline.py", "Event timeline (all modalities)", ":material/timeline:"),
        page("ui/pages/workstation.py", "Multi-camera & graph workstation", ":material/view_quilt:"),
    ],
    "Investigate · 3D Reconstruction": [
        page("ui/pages/incident_reconstruction.py", "Incident reconstruction (3D)", ":material/manage_search:"),
    ],
    "Investigate · Review & Reports": [
        page("ui/pages/review.py", "Investigator review", ":material/fact_check:"),
        page("ui/pages/reports.py", "Investigation reports", ":material/description:"),
    ],
    # Roadmap and product vision only (static content; proposed capabilities are labelled, nothing here is operational).
    "Future Vision": [
        page("ui/pages/future_vision.py", "Future Vision — TRACE-AI SENTINEL", ":material/explore:"),
    ],
    "Quality & Admin": [
        page("ui/pages/evaluation.py", "Evaluation benchmarks & viva", ":material/analytics:"),
        page("ui/pages/settings.py", "Settings", ":material/settings:"),
    ],
}, expanded=True)   # every page visible; the default folded 13 pages behind 'View more'

with st.sidebar:
    if st.button("🏠 TRACE-AI Platform Hub", use_container_width=True, type="secondary"):
        st.session_state["active_workspace"] = "LANDING"
        st.switch_page("ui/pages/landing.py")

    render_html("""
    <div style="padding: 10px 0; border-bottom: 1px solid rgba(56, 189, 248, 0.2); margin-bottom: 12px;">
        <div style="font-family: 'JetBrains Mono', monospace; font-size: 10px; color: #38bdf8; font-weight: 700; letter-spacing: 0.1em;">DIGITAL FORENSICS DIVISION</div>
        <div style="font-size: 15px; font-weight: 800; color: #f8fafc; letter-spacing: -0.01em;">TRACE-AI CONSOLE</div>
        <div style="font-size: 11px; color: #94a3b8;">Visual Intelligence Platform</div>
    </div>
    """)

    case_card_slot = st.empty()

    st.divider()
    st.caption("⚖️ **Standard Forensic Disclaimer**: AI detections and graph links are investigative leads. Final evidential determinations require human investigator confirmation.")

# Top HUD Banner across all pages
hud_slot = st.empty()
_, device_desc = device_info()


def draw_case_context() -> None:
    """Draw the sidebar case card and the header for the investigation selected right now."""
    case_id = active_investigation_id()
    reset_case_scoped_state(case_id)
    if case_id:
        sources = db_manager.get_sources_for_case(case_id, exclude_test=True)
        counts = {m: sum(1 for s in sources if s["modality"] == m) for m in ("CCTV", "Photo", "Audio")}
        case_ref_label = html.escape(case_id)
        counts_html = f"📹 <b>{counts['CCTV']}</b> CCTV &nbsp;·&nbsp; 📷 <b>{counts['Photo']}</b> Photo &nbsp;·&nbsp; 🎙️ <b>{counts['Audio']}</b> Audio"
    else:
        case_ref_label = "NO ACTIVE CASE"
        # A rejected ID is not echoed back as if it named a case.
        counts_html = ("Selected investigation not found" if st.session_state.get("active_investigation_id")
                       else "No investigation selected")

    with case_card_slot.container():
        render_html(f"""
    <div style="background: rgba(15, 23, 42, 0.85); border: 1px solid rgba(56, 189, 248, 0.2); border-radius: 8px; padding: 10px 12px; margin-bottom: 12px;">
        <div style="font-size: 10px; color: #38bdf8; font-weight: 700; text-transform: uppercase; font-family: 'JetBrains Mono'; margin-bottom: 4px;">ACTIVE CASE DOSSIER</div>
        <div style="font-size: 12px; font-weight: 600; color: #e2e8f0;">CASE REF: {case_ref_label}</div>
        <div style="font-size: 11px; color: #94a3b8; margin-top: 4px;">
            {counts_html}
        </div>
        <div style="margin-top: 8px; padding-top: 6px; border-top: 1px solid rgba(255,255,255,0.06); font-size: 10px; color: #10b981; display: flex; align-items: center; gap: 6px;">
            <span style="display:inline-block; width:6px; height:6px; border-radius:50%; background:#10b981; box-shadow:0 0 6px #10b981;"></span>
            <span>{device_desc}</span>
        </div>
    </div>
    """)

    with hud_slot.container():
        render_html(f"""
<div class="forensic-hud-bar">
    <div class="forensic-hud-badge">
        <span class="pulse-dot"></span>
        <span>TRACE-AI FORENSIC COMMAND CONSOLE</span>
    </div>
    <div>CASE REF: <span style="color:#e2e8f0; font-weight:600;">{case_ref_label}</span></div>
    <div>STORAGE: <span style="color:#94a3b8; font-weight:600;">LOCAL SQLITE // NOT ENCRYPTED</span></div>
</div>
""")


draw_case_context()
navigation.run()
# A page can change the selection while it renders (a selector without a callback), and an upload
# changes the counts. Redraw so the sidebar and header match the current investigation in this run.
draw_case_context()
