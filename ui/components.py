"""Reusable UI building blocks shared by all pages."""

from __future__ import annotations

import html
from typing import Iterable, Optional, Tuple

from pathlib import Path

import streamlit as st


def page_header(title: str, description: str = "", eyebrow: str = "") -> None:
    st.markdown(
        '<div class="page-head">'
        + (f'<div class="eyebrow">{html.escape(eyebrow)}</div>' if eyebrow else "")
        + f"<h1>{html.escape(title)}</h1>"
        + (f"<p>{html.escape(description)}</p>" if description else "")
        + "</div>",
        unsafe_allow_html=True,
    )


def status_pill(status: str) -> str:
    """HTML pill for a review status (use inside st.markdown with unsafe_allow_html)."""
    s = status if status in ("Approved", "Pending", "Flagged", "Rejected") else "Pending"
    return f'<span class="pill pill-{s}">{html.escape(status or "Pending")}</span>'


def workflow_strip(steps: Iterable[Tuple[str, str, str, bool]]) -> None:
    """steps: (label, value, hint, done)."""
    cells = []
    for label, value, hint, done in steps:
        cells.append(
            f'<div class="step{" done" if done else ""}"><div class="k">{html.escape(label)}</div>'
            f'<div class="v">{html.escape(str(value))}</div>'
            f'<div class="h">{"Done" if done else html.escape(hint)}</div></div>'
        )
    st.markdown(f'<div class="flow">{"".join(cells)}</div>', unsafe_allow_html=True)


def empty_state(message: str, page: Optional[str] = None, label: str = "Go there") -> None:
    """Explain why a page is empty and link to the page that fills it."""
    st.info(message)
    if page:
        st.page_link(page, label=label, icon=":material/arrow_forward:")


def ai_disclaimer(text: str = "AI findings are candidates until an investigator approves them.") -> None:
    st.caption(text)


def _store_hub_case(key: str, inv_map: dict) -> None:
    case_id = inv_map.get(st.session_state.get(key))
    if case_id:
        st.session_state["active_investigation_id"] = case_id
    else:
        st.session_state.pop("active_investigation_id", None)


def case_selector(key: str = "hub_case_pick") -> str:
    """Select the active investigation (step 1 of CASE SELECTION -> FIND / INVESTIGATE / PROTECT).

    The session value is the single source of truth (as on the Evidence upload page): the selector follows it and a
    choice is stored by the callback before the page is drawn. Returns the validated case ID or "".
    """
    from storage import db_manager
    from ui.state import active_investigation_id

    invs = db_manager.get_investigations()
    inv_map = {f"{i['investigation_id']} — {i['title']}": i["investigation_id"] for i in invs}
    labels = list(inv_map)
    current = active_investigation_id()
    if not labels:
        st.caption("No investigations yet. Open a new case on the Evidence upload page.")
        return ""
    st.session_state[key] = next((lbl for lbl in labels if inv_map[lbl] == current), None)
    st.selectbox("Active investigation case", labels, index=None, placeholder="Select an investigation", key=key,
                 on_change=_store_hub_case, args=(key, inv_map))
    return active_investigation_id()


def _case_summary(case_id: str) -> dict:
    """Counts shown on the case card (read-only, this case only)."""
    from collections import Counter

    from services import evidence_library as LIB
    from storage import db_manager
    from ui import case_scope

    sources = case_scope.sources(case_id)
    exams = case_scope.examinations(case_id)
    with db_manager.get_db_connection() as conn:
        custody = conn.execute("SELECT COUNT(*) FROM chain_of_custody_events WHERE case_id = ?", (case_id,)).fetchone()[0]
    return {
        "by_modality": dict(Counter(s.get("modality", "?") for s in sources)),
        "routes": LIB.route_counts(LIB.case_library(case_id)),
        "observations": len(case_scope.observations(case_id)),
        "exams_open": int(exams["status"].isin(["QUEUED", "RUNNING"]).sum()) if not exams.empty else 0,
        "exams_done": int((exams["status"] == "COMPLETED").sum()) if not exams.empty else 0,
        "custody": int(custody),
    }


def case_panel(key: str = "hub_case_pick") -> str:
    """Platform Hub step 1: open an existing case, create a new one, and see the active case's information."""
    from storage import db_manager

    c_sel, c_new = st.columns([3, 2])
    with c_sel:
        case_id = case_selector(key)
    with c_new.expander("Create a new case", expanded=not case_id):
        with st.form(f"{key}_new_case", clear_on_submit=True):
            title = st.text_input("Case title", placeholder="e.g. Storefront break-in")
            number = st.text_input("Case number (optional)", placeholder="e.g. CR-2026-1002")
            lead = st.text_input("Lead investigator (self-declared, not authenticated)")
            desc = st.text_area("Description (optional)", height=68)
            if st.form_submit_button("Create and open the case", type="primary"):
                if not title.strip():
                    st.error("A case title is required.")
                else:
                    created = db_manager.create_investigation(
                        title.strip(), case_number=number.strip(),
                        lead_investigator=(lead.strip() or "Self-declared investigator") + " (self-declared)",
                        description=desc.strip())
                    db_manager.log_investigator_action("Investigation created", "Investigation",
                                                       created["investigation_id"], f"{title.strip()} (Platform Hub)")
                    st.session_state["active_investigation_id"] = created["investigation_id"]
                    st.rerun()
    if not case_id:
        return ""
    inv = db_manager.get_investigation(case_id) or {}
    s = _case_summary(case_id)
    st.markdown(f"**{inv.get('title', case_id)}** · `{case_id}` · case number {inv.get('case_number', '-')} · "
                f"status **{inv.get('status', '-')}** · lead {inv.get('lead_investigator', '-')} · "
                f"opened {inv.get('created_at', '-')}")
    m = st.columns(5)
    m[0].metric("Evidence files", sum(s["by_modality"].values()))
    m[1].metric("Observations", s["observations"])
    m[2].metric("Examinations done", s["exams_done"])
    m[3].metric("Examinations open", s["exams_open"])
    m[4].metric("Custody records", s["custody"])
    st.caption("Evidence by type: " + (", ".join(f"{k} {v}" for k, v in s["by_modality"].items()) or "none") +
               " · by route: " + ", ".join(f"{k} {v}" for k, v in s["routes"].items() if v) + ".")
    return case_id


BROWSER_CODECS = {"h264", "vp8", "vp9", "av1"}


def video_preview(path, start_time: int = 0) -> None:
    """Play a video in the browser without touching the original.

    Browsers cannot decode many CCTV codecs (for example MPEG-4 Part 2), which showed as a silent
    "Video source error". Such files are played from an H.264 preview copy made once under
    outputs/web_previews/ (named by the original's SHA-256 prefix); the original is never changed and the
    caption says that the preview is a copy.
    """
    import hashlib

    from core.config import OUTPUT_DIR

    p = Path(str(path))
    if not p.is_file():
        st.info("The video file is not available on this computer.")
        return
    try:
        import av

        with av.open(str(p)) as c:
            codec = c.streams.video[0].codec_context.name if c.streams.video else ""
    except Exception:
        codec = ""
    if codec in BROWSER_CODECS:
        st.video(str(p), start_time=start_time)
        return
    try:
        from services.media.media_processor import convert_to_web_h264

        h = hashlib.sha256()
        with open(p, "rb") as f:
            while chunk := f.read(1 << 20):
                h.update(chunk)
        out = Path(OUTPUT_DIR) / "web_previews" / f"{h.hexdigest()[:12]}_{p.stem}_web.mp4"
        out.parent.mkdir(parents=True, exist_ok=True)
        web = convert_to_web_h264(str(p), str(out))
        st.video(web, start_time=start_time)
        st.caption(f"Browser preview: an H.264 copy of the original ({codec or 'unknown codec'}), which is unchanged.")
    except Exception as exc:
        st.info(f"This video ({codec or 'unknown codec'}) cannot be previewed in the browser ({exc}). "
                "The original is unchanged; open it with a desktop player.")
