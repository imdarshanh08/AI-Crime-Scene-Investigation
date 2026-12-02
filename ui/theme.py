"""Visual theme: High-tech Law Enforcement Forensic Command Center.
Designed for forensic clarity, high aesthetic appeal for evaluators & jury panels,
and zero visual noise. Features deep tactical obsidian/slate surfaces, subtle cyan-blue
cyber grid highlights, glassmorphism cards, and unambiguous status indicators.
"""

import streamlit as st

CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700;800&family=JetBrains+Mono:wght@400;500;600&display=swap');

:root {
  --bg-base: #050914;
  --bg-gradient: radial-gradient(circle at 50% 0%, #0d1b33 0%, #060c18 55%, #03060d 100%);
  --surface-glass: rgba(13, 23, 42, 0.75);
  --surface-hover: rgba(26, 42, 74, 0.85);
  --surface-solid: #0d172a;
  --border-cyan: rgba(56, 189, 248, 0.22);
  --border-subtle: rgba(148, 163, 184, 0.12);
  --accent-cyan: #38bdf8;
  --accent-blue: #3b82f6;
  --accent-glow: 0 0 16px rgba(56, 189, 248, 0.25);
  --text-primary: #f1f5f9;
  --text-secondary: #94a3b8;
  --text-muted: #94a3b8;   /* 6.98:1 on panels; #64748b was 3.76:1 (WCAG AA needs 4.5:1) */
  --status-ok: #10b981;
  --status-warn: #f59e0b;
  --status-bad: #ef4444;
}

/* Web Interface Guidelines (2026-11-30 review): dark colour scheme for native controls and scrollbars, a visible
   keyboard focus ring on every interactive element, tabular figures for numbers. */
:root { color-scheme: dark; }
a:focus-visible, button:focus-visible, [role="button"]:focus-visible, [role="tab"]:focus-visible,
input:focus-visible, textarea:focus-visible, select:focus-visible, [tabindex]:focus-visible,
[data-testid="stSidebarNav"] a:focus-visible {
  outline: 2px solid #38bdf8 !important;
  outline-offset: 2px !important;
}
[data-testid="stMetricValue"], [data-testid="stDataFrame"], .stDataFrame, table { font-variant-numeric: tabular-nums; }

/* Background & Body */
html, body, .stApp, [data-testid="stAppViewContainer"] {
  background: var(--bg-base) !important;
  background-image: 
    radial-gradient(rgba(56, 189, 248, 0.06) 1px, transparent 1px),
    var(--bg-gradient) !important;
  background-size: 28px 28px, 100% 100% !important;
  background-attachment: fixed !important;
  color: var(--text-primary);
  font-family: 'Inter', -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, sans-serif;
}

[data-testid="stHeader"] {
  background: rgba(5, 9, 20, 0.85) !important;
  backdrop-filter: blur(12px) !important;
  border-bottom: 1px solid var(--border-subtle) !important;
}

/* Main Container */
.main .block-container, [data-testid="stMainBlockContainer"] {
  /* Clear Streamlit's fixed header: at 1.2rem the HUD bar sat under it and only its bottom border showed. */
  padding-top: 4rem;
  padding-bottom: 3rem;
  max-width: 1440px;
}

/* Forensic Command Top Bar */
.forensic-hud-bar {
  display: flex;
  justify-content: space-between;
  align-items: center;
  background: linear-gradient(90deg, rgba(13, 27, 51, 0.9) 0%, rgba(15, 23, 42, 0.95) 100%);
  border: 1px solid var(--border-cyan);
  border-radius: 8px;
  padding: 8px 16px;
  margin-bottom: 18px;
  box-shadow: 0 4px 20px rgba(0, 0, 0, 0.4), inset 0 1px 0 rgba(255, 255, 255, 0.05);
  font-family: 'JetBrains Mono', monospace;
  font-size: 0.76rem;
  color: var(--text-secondary);
}
.forensic-hud-badge {
  display: inline-flex;
  align-items: center;
  gap: 6px;
  font-weight: 600;
  color: var(--accent-cyan);
}
.pulse-dot {
  width: 7px;
  height: 7px;
  border-radius: 50%;
  background: var(--status-ok);
  box-shadow: 0 0 8px var(--status-ok);
  animation: pulse-glow 2s ease-in-out 2;
}
@media (prefers-reduced-motion: reduce) {
  *, *::before, *::after { animation: none !important; transition: none !important; scroll-behavior: auto !important; }
}
@keyframes pulse-glow {
  0%, 100% { opacity: 1; transform: scale(1); }
  50% { opacity: 0.4; transform: scale(0.85); }
}

/* Headings */
h1, h2, h3, h4 {
  font-family: 'Inter', sans-serif;
  letter-spacing: -0.02em;
  font-weight: 700;
  color: var(--text-primary);
}
h1 {
  font-size: 1.65rem !important;
  background: linear-gradient(135deg, #ffffff 40%, var(--accent-cyan) 100%);
  -webkit-background-clip: text;
  -webkit-text-fill-color: transparent;
}
h2 { font-size: 1.25rem !important; color: #e2e8f0; }
h3 { font-size: 1.05rem !important; color: #cbd5e1; }

/* Sidebar */
[data-testid="stSidebar"] {
  background: #060b16 !important;
  border-right: 1px solid var(--border-cyan) !important;
  box-shadow: 4px 0 24px rgba(0, 0, 0, 0.5) !important;
}
[data-testid="stSidebarNav"] {
  border-top: 1px solid var(--border-subtle);
  padding-top: 12px;
}
[data-testid="stSidebarNav"] a {
  border-radius: 6px;
  margin: 2px 8px;
  transition: background-color 0.2s ease, border-color 0.2s ease, color 0.2s ease, box-shadow 0.2s ease;
}
[data-testid="stSidebarNav"] a:hover {
  background: rgba(56, 189, 248, 0.1) !important;
  border-left: 3px solid var(--accent-cyan) !important;
}
[data-testid="stSidebarNav"] [aria-current="page"] {
  background: linear-gradient(90deg, rgba(56, 189, 248, 0.18) 0%, rgba(15, 23, 42, 0.3) 100%) !important;
  border-left: 3px solid var(--accent-cyan) !important;
}

/* Metrics Cards (Glassmorphism) */
[data-testid="stMetric"] {
  background: var(--surface-glass) !important;
  backdrop-filter: blur(14px) !important;
  border: 1px solid var(--border-cyan) !important;
  border-radius: 10px !important;
  padding: 14px 16px !important;
  box-shadow: 0 4px 18px rgba(0, 0, 0, 0.35) !important;
  transition: transform 0.2s ease, border-color 0.2s ease;
}
[data-testid="stMetric"]:hover {
  border-color: rgba(56, 189, 248, 0.45) !important;
  box-shadow: 0 6px 24px rgba(56, 189, 248, 0.15) !important;
  transform: translateY(-1px);
}
[data-testid="stMetricLabel"] {
  color: var(--text-secondary) !important;
  font-size: 0.76rem !important;
  font-weight: 600 !important;
  text-transform: uppercase;
  letter-spacing: 0.06em;
}
[data-testid="stMetricValue"] {
  font-size: 1.6rem !important;
  font-weight: 700 !important;
  color: #ffffff !important;
  font-family: 'JetBrains Mono', monospace;
}

/* Tabs */
.stTabs [data-baseweb="tab-list"] {
  gap: 4px;
  border-bottom: 1px solid var(--border-cyan);
  background: transparent;
  padding-bottom: 2px;
}
.stTabs [data-baseweb="tab"] {
  padding: 10px 18px;
  color: var(--text-secondary);
  font-size: 0.88rem;
  font-weight: 600;
  border-radius: 6px 6px 0 0;
  transition: background-color 0.2s ease, border-color 0.2s ease, color 0.2s ease, box-shadow 0.2s ease;
}
.stTabs [data-baseweb="tab"]:hover {
  color: var(--accent-cyan);
  background: rgba(56, 189, 248, 0.08);
}
.stTabs [aria-selected="true"] {
  color: #ffffff !important;
  background: rgba(56, 189, 248, 0.15) !important;
  border-bottom: 2px solid var(--accent-cyan) !important;
}

/* Buttons */
.stButton > button, .stDownloadButton > button {
  border-radius: 8px !important;
  font-weight: 600 !important;
  letter-spacing: 0.02em !important;
  transition: background-color 0.2s ease, border-color 0.2s ease, color 0.2s ease, box-shadow 0.2s ease !important;
  border: 1px solid var(--border-cyan) !important;
}
.stButton > button[kind="primary"], .stDownloadButton > button[kind="primary"] {
  background: linear-gradient(135deg, #0284c7 0%, #0369a1 100%) !important;
  color: #ffffff !important;
  border: 1px solid #38bdf8 !important;
  box-shadow: 0 4px 14px rgba(2, 132, 199, 0.4) !important;
}
.stButton > button[kind="primary"]:hover, .stDownloadButton > button[kind="primary"]:hover {
  background: linear-gradient(135deg, #0369a1 0%, #075985 100%) !important;
  box-shadow: 0 6px 20px rgba(56, 189, 248, 0.5) !important;
  transform: translateY(-1px);
}
.stButton > button[kind="secondary"]:hover {
  background: rgba(56, 189, 248, 0.12) !important;
  border-color: var(--accent-cyan) !important;
}

/* Dataframe & Tables */
[data-testid="stDataFrame"] {
  border: 1px solid var(--border-cyan) !important;
  border-radius: 8px !important;
  overflow: hidden;
  background: var(--surface-glass) !important;
}

/* Containers with Border */
[data-testid="stVerticalBlockBorderWrapper"] {
  border: 1px solid var(--border-cyan) !important;
  border-radius: 10px !important;
  background: var(--surface-glass) !important;
  backdrop-filter: blur(12px) !important;
  box-shadow: 0 4px 20px rgba(0, 0, 0, 0.3) !important;
}

/* Expanders */
[data-testid="stExpander"] details {
  border: 1px solid var(--border-cyan) !important;
  border-radius: 8px !important;
  background: var(--surface-glass) !important;
}

/* Code & Monospace */
code, pre {
  font-family: 'JetBrains Mono', Consolas, monospace !important;
  font-size: 0.82em;
  background: rgba(15, 23, 42, 0.8) !important;
  border: 1px solid var(--border-subtle);
  border-radius: 4px;
}

/* Page Header component styling */
.page-head {
  margin: 0 0 20px;
  padding-bottom: 14px;
  border-bottom: 1px solid var(--border-cyan);
}
.page-head .eyebrow {
  font-size: 0.74rem;
  text-transform: uppercase;
  letter-spacing: 0.1em;
  color: var(--accent-cyan);
  font-weight: 700;
  font-family: 'JetBrains Mono', monospace;
}
.page-head h1 {
  margin: 4px 0 6px !important;
  padding: 0 !important;
}
.page-head p {
  color: var(--text-secondary);
  margin: 0;
  font-size: 0.92rem;
  line-height: 1.5;
  max-width: 900px;
}

/* Status Pills */
.pill {
  display: inline-block;
  padding: 2px 10px;
  border-radius: 999px;
  font-size: 0.75rem;
  font-weight: 700;
  border: 1px solid;
  letter-spacing: 0.04em;
}
.pill-Approved { color: #86efac; border-color: #10b981; background: rgba(16, 185, 129, 0.15); box-shadow: 0 0 10px rgba(16, 185, 129, 0.2); }
.pill-Pending  { color: #cbd5e1; border-color: #64748b; background: rgba(100, 116, 139, 0.15); }
.pill-Flagged  { color: #fde047; border-color: #f59e0b; background: rgba(245, 158, 11, 0.15); }
.pill-Rejected { color: #fca5a5; border-color: #ef4444; background: rgba(239, 68, 68, 0.15); }

/* Workflow Strip */
.flow {
  display: grid;
  grid-template-columns: repeat(6, minmax(0, 1fr));
  gap: 10px;
  margin: 6px 0 20px;
}
.flow .step {
  background: var(--surface-glass);
  backdrop-filter: blur(10px);
  border: 1px solid var(--border-subtle);
  border-radius: 8px;
  padding: 12px 14px;
  transition: background-color 0.2s ease, border-color 0.2s ease, color 0.2s ease, box-shadow 0.2s ease;
}
.flow .step:hover {
  border-color: var(--border-cyan);
  transform: translateY(-1px);
}
.flow .step .k {
  font-size: 0.72rem;
  color: var(--accent-cyan);
  font-weight: 700;
  text-transform: uppercase;
  letter-spacing: 0.06em;
  font-family: 'JetBrains Mono', monospace;
}
.flow .step .v {
  font-size: 1.25rem;
  font-weight: 700;
  margin-top: 4px;
  color: #ffffff;
  font-family: 'JetBrains Mono', monospace;
}
.flow .step .h {
  font-size: 0.74rem;
  color: var(--text-secondary);
  margin-top: 4px;
}
.flow .step.done {
  border-left: 3px solid var(--status-ok);
  background: linear-gradient(135deg, rgba(16, 185, 129, 0.08) 0%, rgba(13, 23, 42, 0.75) 100%);
}

/* Custom Scrollbar */
::-webkit-scrollbar { width: 7px; height: 7px; }
::-webkit-scrollbar-track { background: #060b16; }
::-webkit-scrollbar-thumb { background: #1e293b; border-radius: 4px; }
::-webkit-scrollbar-thumb:hover { background: #38bdf8; }

</style>
"""


def apply_theme() -> None:
    st.markdown(CSS, unsafe_allow_html=True)


def inject_theme() -> None:
    apply_theme()


def html_block(html_text: str) -> str:
    """Normalize HTML for Streamlit markdown rendering by removing leading indentation.

    In CommonMark/Streamlit, any line with 4+ leading spaces is interpreted as an indented
    code block (<pre><code>). Removing leading indentation ensures the HTML is parsed
    cleanly as native HTML without displaying raw tags or code text.
    """
    if not html_text:
        return ""
    return "\n".join(line.lstrip() for line in html_text.strip().splitlines())


def render_html(html_str: str) -> None:
    """Safely render HTML in Streamlit without risking Markdown 4-space code block interpretation."""
    cleaned = html_block(html_str)
    if hasattr(st, "html"):
        st.html(cleaned)
    else:
        st.markdown(cleaned, unsafe_allow_html=True)


def status_badge(text: str, variant: str = "neutral") -> str:
    from html import escape as _esc
    color_map = {
        "success": ("#065f46", "#10b981", "#34d399"),
        "warning": ("#78350f", "#f59e0b", "#fbbf24"),
        "danger": ("#7f1d1d", "#ef4444", "#f87171"),
        "cyan": ("#0c4a6e", "#38bdf8", "#7dd3fc"),
        "neutral": ("#1e293b", "#64748b", "#94a3b8"),
    }
    bg, border, fg = color_map.get(variant, color_map["neutral"])
    return f"""<span style="display:inline-block; padding: 3px 10px; border-radius: 6px; background: {bg}; border: 1px solid {border}; color: {fg}; font-size: 0.75rem; font-weight: 700; font-family: 'JetBrains Mono', monospace; text-transform: uppercase; letter-spacing: 0.05em;">{_esc(str(text))}</span>"""


def forensic_card(title: str, content_html: str, badge_text: str | None = None, badge_type: str = "neutral") -> str:
    badge_markup = f"<div>{status_badge(badge_text, badge_type)}</div>" if badge_text else ""
    clean_content = html_block(content_html)
    card_html = f"""<div style="background: rgba(13, 23, 42, 0.78); backdrop-filter: blur(12px); border: 1px solid rgba(56, 189, 248, 0.2); border-radius: 10px; padding: 1.1rem 1.3rem; margin: 0.8rem 0; box-shadow: 0 4px 20px rgba(0, 0, 0, 0.35);">
<div style="display: flex; justify-content: space-between; align-items: center; margin-bottom: 0.75rem; border-bottom: 1px solid rgba(148, 163, 184, 0.12); padding-bottom: 0.5rem;">
<div style="font-family: 'JetBrains Mono', monospace; font-size: 0.85rem; font-weight: 700; color: #38bdf8; text-transform: uppercase; letter-spacing: 0.08em; display: flex; align-items: center; gap: 8px;">
<span style="display: inline-block; width: 6px; height: 6px; border-radius: 50%; background: #38bdf8; box-shadow: 0 0 8px #38bdf8;"></span>
{title}
</div>
{badge_markup}
</div>
<div style="color: #cbd5e1; font-size: 0.88rem;">
{clean_content}
</div>
</div>"""
    return html_block(card_html)


def render_hero_header(title: str, subtitle: str, badge_text: str | None = None) -> None:
    badge_html = f'<span style="padding: 3px 10px; border-radius: 6px; background: rgba(56,189,248,0.15); border: 1px solid #38bdf8; color: #38bdf8; font-family: monospace; font-size: 0.75rem; font-weight: 700;">{badge_text}</span>' if badge_text else ''
    header_html = f"""<div style="margin-bottom: 1.2rem; padding: 1rem 1.4rem; background: linear-gradient(135deg, rgba(13, 27, 51, 0.85) 0%, rgba(6, 12, 24, 0.95) 100%); border: 1px solid rgba(56, 189, 248, 0.3); border-radius: 12px; box-shadow: 0 8px 30px rgba(0, 0, 0, 0.4);">
<div style="display: flex; justify-content: space-between; align-items: center; flex-wrap: wrap; gap: 8px;">
<div style="font-family: 'JetBrains Mono', monospace; font-size: 1.4rem; font-weight: 800; color: #ffffff; letter-spacing: 0.05em;">
⚡ {title}
</div>
{badge_html}
</div>
<div style="font-size: 0.82rem; color: #94a3b8; font-family: 'JetBrains Mono', monospace; margin-top: 4px; text-transform: uppercase; letter-spacing: 0.06em;">
{subtitle}
</div>
</div>"""
    render_html(header_html)
