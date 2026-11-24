"""AI Crime Scene & CCTV Investigation Assistant: application entry point.

Run with:  streamlit run app.py

Layout
    core/       configuration, logging, shared timebase
    storage/    SQLite case database and migrations
    services/   media intake, detection, audio, events, correlation,
                evidence graph, incident reconstruction, search, reports
    ui/         theme, shared components, page modules and views
"""

import sys
from pathlib import Path

import streamlit as st

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from storage import db_manager  # noqa: E402
from ui.state import device_info, init_session  # noqa: E402
from ui.theme import apply_theme, render_html  # noqa: E402

st.set_page_config(
    page_title="Crime Scene & CCTV Investigation",
    page_icon=":material/policy:",
    layout="wide",
    initial_sidebar_state="expanded",
)
apply_theme()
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
    "INVESTIGATE — Case": [
        page("ui/pages/dashboard.py", "Investigation dashboard", ":material/space_dashboard:"),
        page("ui/pages/workstation.py", "Live CCTV & graph workstation", ":material/view_quilt:"),
        page("ui/pages/evidence_upload.py", "Evidence upload", ":material/upload_file:"),
    ],
    "INVESTIGATE — Forensics 2.0": [
        page("ui/pages/media_authenticity.py", "Media authenticity & tampering", ":material/verified_user:"),
        page("ui/pages/acoustic_forensics.py", "Advanced acoustic forensics", ":material/hearing:"),
        page("ui/pages/coverage_analysis.py", "Camera blind-spots & gaps", ":material/visibility_off:"),
        page("ui/pages/hypothesis_lab.py", "Investigative hypothesis lab", ":material/science:"),
        page("ui/pages/enhancement_studio.py", "Forensic enhancement studio", ":material/auto_fix_high:"),
        page("ui/pages/document_forensics.py", "Document & artifact forensics", ":material/document_scanner:"),
    ],
    "INVESTIGATE — Analysis": [
        page("ui/pages/cctv_analysis.py", "CCTV analysis", ":material/videocam:"),
        page("ui/pages/audio_analysis.py", "Audio analysis", ":material/graphic_eq:"),
        page("ui/pages/image_evidence.py", "Image evidence", ":material/image:"),
    ],
    "INVESTIGATE — Intelligence": [
        page("ui/pages/repository.py", "Evidence repository", ":material/inventory_2:"),
        page("ui/pages/evidence_graph.py", "Evidence graph", ":material/hub:"),
        page("ui/pages/event_timeline.py", "Event timeline", ":material/timeline:"),
        page("ui/pages/incident_reconstruction.py", "Incident reconstruction", ":material/manage_search:"),
    ],
    "INVESTIGATE — Review & Report": [
        page("ui/pages/review.py", "Investigator review", ":material/fact_check:"),
        page("ui/pages/reports.py", "Investigation reports", ":material/description:"),
    ],
    "Quality & Admin": [
        page("ui/pages/evaluation.py", "Evaluation benchmarks & viva", ":material/analytics:"),
        page("ui/pages/settings.py", "Settings", ":material/settings:"),
    ],
})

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

    sources = db_manager.get_all_sources()
    counts = {m: sum(1 for s in sources if s["modality"] == m) for m in ("CCTV", "Photo", "Audio")}
    _, device_desc = device_info()

    render_html(f"""
    <div style="background: rgba(15, 23, 42, 0.85); border: 1px solid rgba(56, 189, 248, 0.2); border-radius: 8px; padding: 10px 12px; margin-bottom: 12px;">
        <div style="font-size: 10px; color: #38bdf8; font-weight: 700; text-transform: uppercase; font-family: 'JetBrains Mono'; margin-bottom: 4px;">ACTIVE CASE DOSSIER</div>
        <div style="font-size: 12px; font-weight: 600; color: #e2e8f0;">CASE REF: INV-2026-HQ-0941</div>
        <div style="font-size: 11px; color: #94a3b8; margin-top: 4px;">
            📹 <b>{counts['CCTV']}</b> CCTV &nbsp;·&nbsp; 📷 <b>{counts['Photo']}</b> Photo &nbsp;·&nbsp; 🎙️ <b>{counts['Audio']}</b> Audio
        </div>
        <div style="margin-top: 8px; padding-top: 6px; border-top: 1px solid rgba(255,255,255,0.06); font-size: 10px; color: #10b981; display: flex; align-items: center; gap: 6px;">
            <span style="display:inline-block; width:6px; height:6px; border-radius:50%; background:#10b981; box-shadow:0 0 6px #10b981;"></span>
            <span>{device_desc}</span>
        </div>
    </div>
    """)

    st.divider()
    st.caption("⚖️ **Standard Forensic Disclaimer**: AI detections and graph links are investigative leads. Final evidential determinations require human investigator confirmation.")

# Top HUD Banner across all pages
render_html("""
<div class="forensic-hud-bar">
    <div class="forensic-hud-badge">
        <span class="pulse-dot"></span>
        <span>TRACE-AI FORENSIC COMMAND CONSOLE</span>
    </div>
    <div>CASE REF: <span style="color:#e2e8f0; font-weight:600;">INV-2026-HQ-0941</span></div>
    <div>SYSTEM: <span style="color:#10b981; font-weight:600;">ENCRYPTED // WAL ACTIVE</span></div>
</div>
""")

navigation.run()
