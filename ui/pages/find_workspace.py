"""TRACE-AI: FIND Workspace — Smart Home & Shop Object Finder.

Task-oriented layout (Stage H): Step 1 choose environment and footage, Step 2 describe the object (the query
interpretation is shown live, before any search runs) and optionally add a reference photo, Step 3 search and
progress, Step 4 review sightings (timestamped, with camera, source file, detector confidence and crops), plus
search history and a short explainer of what FIND does and does not do. Recorded footage only.

Provides independent object tracking across HOME and SHOP environments:
- Environment Selection (HOME vs SHOP)
- Independent CCTV footage upload & management per environment
- Optional Reference Image upload for visual similarity matching
- Natural language query to object detection & ByteTrack tracking
- Chronological Appearance Timeline & Last Visible Appearance Callout
- Structured not-found state ("No matching detection found. Not seen since CCTV recording began.")
- Complete query & session association integrity
- Isolated FIND Evidence Graph
- Search History & Session Persistence
"""

from __future__ import annotations

import html as _html
import json
import logging
from pathlib import Path
from typing import Optional

import pandas as pd
import streamlit as st

logger = logging.getLogger(__name__)

from services.find.finder_engine import (
    DuplicateFindJobError,
    build_find_evidence_graph,
    cancel_find_search,
    describe_query,
    get_active_find_job,
    get_find_appearances,
    get_find_footage,
    get_find_job_status,
    get_find_nlp_metadata,
    get_find_searches,
    get_find_sessions,
    list_find_job_history,
    save_uploaded_find_video,
    save_uploaded_reference_image,
    search_object_in_video,
    submit_find_search,
)
from services.protect.protect_engine import validate_and_open_image
from storage.db_manager import delete_find_footage, get_all_sources, get_find_footage_by_id
from ui.theme import forensic_card, inject_theme, render_hero_header, render_html, status_badge


def _detector_label() -> str:
    """Display name of the detector weights in use (YOLO11s, or the YOLOv8n fallback)."""
    from services.detection.yolo_detector import detector_label

    return detector_label()


def render_environment_selector() -> None:
    """Render the initial environment choice between HOME and SHOP."""
    render_html(
        """
        <div style="text-align: center; margin-bottom: 2rem;">
            <div style="font-family: 'JetBrains Mono', monospace; font-size: 0.82rem; color: #38bdf8; font-weight: 700; letter-spacing: 0.1em; text-transform: uppercase;">
                WORKSPACE 02 // OBJECT LOCALIZATION
            </div>
            <h2 style="font-family: 'JetBrains Mono', monospace; font-size: 2.2rem; font-weight: 800; color: #ffffff; margin-top: 4px;">
                FIND — SMART OBJECT FINDER
            </h2>
            <p style="color: #94a3b8; font-size: 0.95rem; max-width: 650px; margin: 0 auto;">
                Select your monitored physical environment to activate tuned detection categories, camera models, and search logs.
            </p>
        </div>
        """
    )

    c1, c2 = st.columns(2)

    with c1:
        render_html(
            forensic_card(
                "HOME ENVIRONMENT",
                """
                <div style="min-height: 140px; display: flex; flex-direction: column; justify-content: space-between;">
                    <div>
                        <div style="color: #38bdf8; font-weight: 700; font-size: 0.92rem; margin-bottom: 6px;">
                            🏠 Smart Home Object Finder
                        </div>
                        <p style="color: #cbd5e1; font-size: 0.85rem; line-height: 1.5; margin: 0;">
                            Locate misplaced household items: bike keys, mobile phones, TV remotes, spectacles, wallets, and bags using recorded domestic CCTV recordings.
                        </p>
                    </div>
                    <div style="margin-top: 10px; color: #34d399; font-family: monospace; font-size: 0.8rem; font-weight: 700;">
                        STATUS: ACTIVE & AVAILABLE
                    </div>
                </div>
                """,
                badge_text="HOME AVAILABLE",
                badge_type="success",
            )
        )
        if st.button("Enter HOME Environment", type="primary", width="stretch", key="btn_enter_home"):
            st.session_state["find_env"] = "HOME"
            st.rerun()

    with c2:
        render_html(
            forensic_card(
                "SHOP ENVIRONMENT",
                """
                <div style="min-height: 140px; display: flex; flex-direction: column; justify-content: space-between;">
                    <div>
                        <div style="color: #94a3b8; font-weight: 700; font-size: 0.92rem; margin-bottom: 6px;">
                            🛍️ Shop & Store Object Finder
                        </div>
                        <p style="color: #94a3b8; font-size: 0.85rem; line-height: 1.5; margin: 0;">
                            Retail mode is deferred until a formal requirement brief is provided. Use HOME mode for domestic lost-object discovery.
                        </p>
                    </div>
                    <div style="margin-top: 10px; color: #f59e0b; font-family: monospace; font-size: 0.8rem; font-weight: 700;">
                        STATUS: INACTIVE / COMING SOON
                    </div>
                </div>
                """,
                badge_text="COMING SOON",
                badge_type="warning",
            )
        )
        st.button("SHOP Mode (Coming Soon)", disabled=True, width="stretch", key="btn_enter_shop")


def _render_footage_forensic_status(footage_id: str, video_path: str, env: str) -> None:
    """Forensic status of the selected footage. Searching is never blocked; concerns are stated clearly."""
    from services.forensics import examination as FX
    from services.forensics.findings import ASSESSMENT_LABELS
    from storage import forensic_store

    exams = forensic_store.list_examinations(context="FIND", context_ref=footage_id)
    if exams.empty:
        st.caption("Forensic integrity: not yet examined (footage uploaded before automatic examination).")
        if st.button("Examine this footage now", key=f"fx_find_now_{footage_id}"):
            st.session_state[f"find_exam_ids_{env}"] = [FX.submit_file(video_path, "FIND", footage_id)]
            st.rerun()
        return
    ex = exams.iloc[0]
    if ex["status"] in ("QUEUED", "RUNNING"):
        st.caption(f"Forensic integrity: examination in progress ({ex['stage']}).")
        return
    if ex["status"] == "CANCELLED":   # nothing was examined: never shown as an assessment
        st.caption("Forensic integrity: the examination was cancelled before it started; nothing was examined.")
        if st.button("Examine this footage now", key=f"fx_find_now_{footage_id}"):
            st.session_state[f"find_exam_ids_{env}"] = [FX.submit_file(video_path, "FIND", footage_id)]
            st.rerun()
        return
    label = ASSESSMENT_LABELS.get(ex["assessment"], ex["assessment"])
    if ex["hash_status"] == "MISMATCH":
        st.error("FILE INTEGRITY MISMATCH — SEARCH BLOCKED: this file differs from its previously hashed version. "
                 "FIND searches are disabled for mismatched evidence.")
    if ex["assessment"] in ("POTENTIAL_TAMPERING", "HIGH_CONCERN"):
        st.warning(f"Forensic integrity: **{label}** ({int(ex['findings_count'] or 0)} indicator(s)). You can still "
                   "search, but results from the flagged time ranges may be unreliable. Open the forensic report "
                   "before relying on them.")
    elif ex["assessment"] == "INCONCLUSIVE":
        st.info(f"Forensic integrity: **{label}**. The file could not be fully examined.")
    else:
        st.success(f"Forensic integrity: **{label}** (does not prove authenticity).")
    if st.button("Open forensic report", key=f"fx_find_open_{footage_id}"):
        st.session_state[f"find_exam_ids_{env}"] = [ex["exam_id"]]
        st.rerun()


def _render_send_to_investigation(search_id: str) -> None:
    """FIND -> INVESTIGATE: register this footage and its sightings in a chosen investigation."""
    from services.find.find_import import import_find_search
    from storage.db_manager import get_investigations
    from ui.state import active_investigation_id

    st.subheader("📥 Module 7 · Send to an investigation")
    st.caption("Registers this footage (SHA-256 checked, file referenced in place, not copied) and these sightings as "
               "Pending observations in the investigation you choose, with a chain-of-custody event and a forensic "
               "examination. A file already held by another investigation is refused.")
    cases = get_investigations()
    if not cases:
        st.caption("No investigations exist yet. Open one in Evidence Upload first.")
        return
    labels = {f"{c['investigation_id']} · {c.get('title') or ''}": c["investigation_id"] for c in cases}
    active = active_investigation_id()
    default = next((i for i, v in enumerate(labels.values()) if v == active), None)
    pick = st.selectbox("Investigation", list(labels), index=default, placeholder="Choose an investigation",
                        key=f"find_import_case_{search_id}")
    if st.button("Import into the investigation", key=f"btn_find_import_{search_id}", disabled=pick is None):
        try:
            res = import_find_search(search_id, labels[pick])
        except (ValueError, FileNotFoundError) as exc:
            st.error(str(exc))
        else:
            st.success(f"{'Registered' if res['created'] else 'Already registered; reused'} evidence {res['source_id']} "
                       f"in {labels[pick]} with {res['observations']} sighting(s) as Pending observations. "
                       + ("SHA-256 matches FIND's intake hash." if res["hash_checked_against_find"]
                          else "No FIND intake hash existed; the SHA-256 was computed now."))


def _render_job_history(env: str) -> None:
    """Recent searches, including ones a server restart stopped (status INTERRUPTED)."""
    history = list_find_job_history(env)
    interrupted = [h for h in history if h.get("status") == "INTERRUPTED"]
    label = f"Search history ({len(interrupted)} interrupted)" if interrupted else "Search history"
    with st.expander(label, expanded=bool(interrupted)):
        if not history:
            st.caption("No searches recorded yet.")
            return
        if interrupted:
            st.warning("INTERRUPTED means the server stopped before the search finished. Its results may be "
                       "missing or incomplete: run the search again.")
        st.dataframe([{
            "Search": h.get("search_id"), "Query": h.get("search_query"), "Footage": h.get("footage_id"),
            "Status": h.get("status"), "Submitted": h.get("submitted_at"), "Finished": h.get("finished_at") or "",
            "Note": h.get("error") or "",
        } for h in history], hide_index=True, width="stretch")


FIND_EXPLAINER = (
    f"**Object detection.** {_detector_label()} looks at sampled frames (every 5th by default) and reports boxes for the 80 "
    "COCO object classes with a detector confidence. Each sighting is ESTIMATED. Objects outside those classes "
    "(keys, wallets, spectacles, firearms) cannot be searched; FIND says so instead of searching a substitute.\n\n"
    "**Tracking (anonymous track continuity).** A tracker (ByteTrack) gives boxes in one video anonymous IDs such "
    "as TRK-3 so consecutive sightings can be grouped. IDs can switch under occlusion, and an object that leaves "
    "and returns usually gets a new ID. Possible continuations are candidates, not identity.\n\n"
    "**Identity-level retrieval: not performed.** FIND does not decide that a detected backpack is *your* "
    "backpack, and it never identifies people (no face recognition). A reference photo only adds a colour "
    "similarity score for ranking.\n\n"
    "**Limits.** Recorded footage only. \"Not detected\" means not detected in the analysed frames, not absent. "
    "Accuracy has been measured only on the synthetic find_v1 benchmark (BENCHMARKED on synthetic data, not "
    "real-world validated)."
)


def _render_find_explainer() -> None:
    with st.expander("What FIND does, and what it does not do", expanded=False):
        st.markdown(FIND_EXPLAINER)


def _render_nlp_parse_card(parsed: dict) -> None:
    """Display structured NL parse details (target, attributes, spatial clues, uncertainty)."""
    if not parsed or not parsed.get("normalized_query"):
        return
    target_obj = _html.escape(str(parsed.get("target_object") or "—"))
    cat = _html.escape(str(parsed.get("object_category") or "—"))
    colors = _html.escape(", ".join(parsed.get("colors") or []) or "—")
    size_shape_mat = ", ".join(
        list(parsed.get("sizes") or [])
        + list(parsed.get("shapes") or [])
        + list(parsed.get("materials_textures") or [])
    )
    ssm_txt = _html.escape(size_shape_mat or "—")
    feats = _html.escape(", ".join(parsed.get("distinguishing_features") or []) or "—")
    rels = parsed.get("spatial_relations") or []
    if rels:
        spatial_parts = []
        for r in rels:
            anc_cls = ", ".join(r.get("anchor_classes") or [])
            anc_str = f"{r.get('relation', '')} {r.get('anchor_raw', '')}"
            if anc_cls:
                anc_str += f" (anchor: {anc_cls})"
            spatial_parts.append(anc_str)
        spatial_txt = _html.escape("; ".join(spatial_parts))
    elif parsed.get("location_clues"):
        spatial_txt = _html.escape("; ".join(parsed.get("location_clues") or []))
    else:
        spatial_txt = "—"
    negs = _html.escape(", ".join(parsed.get("negations") or []) or "None")
    mode = _html.escape(str(parsed.get("search_mode") or "exact"))
    conf = float(parsed.get("confidence") or 0.0)
    unc_txt = _html.escape(" ".join(parsed.get("uncertainty_notes") or []))

    render_html(
        f"""
        <div style="background: rgba(15, 23, 42, 0.78); border: 1px solid rgba(56, 189, 248, 0.28); border-radius: 8px; padding: 10px 14px; margin: 6px 0 10px 0; font-size: 0.83rem; color: #e2e8f0;">
            <div style="display:flex; justify-content:space-between; align-items:center; margin-bottom:6px;">
                <span style="font-family: 'JetBrains Mono', monospace; font-weight:700; color:#38bdf8; font-size:0.78rem; text-transform:uppercase;">
                    Natural-Language Query Interpretation
                </span>
                <span style="font-family: monospace; color:#94a3b8; font-size:0.76rem;">
                    mode={mode} · parse_conf={conf*100:.0f}%
                </span>
            </div>
            <div style="display:grid; grid-template-columns: repeat(auto-fit, minmax(190px, 1fr)); gap: 6px 12px;">
                <div><b>Target:</b> {target_obj} <span style="color:#94a3b8;">({cat})</span></div>
                <div><b>Colors:</b> {colors}</div>
                <div><b>Size/Shape/Material:</b> {ssm_txt}</div>
                <div><b>Features:</b> {feats}</div>
                <div><b>Spatial Anchor & Clues:</b> {spatial_txt}</div>
                <div><b>Negations:</b> {negs}</div>
            </div>
            {f'<div style="margin-top:6px; color:#94a3b8; font-size:0.78rem;"><b>Uncertainty:</b> {unc_txt}</div>' if unc_txt else ''}
        </div>
        """
    )


def _render_query_preview(env: str, query: str, allow_proxy: bool, allow_open_vocab: bool = False) -> dict:
    """Show how the typed query will be read, BEFORE the search runs (same function the search uses)."""
    q = str(query or "").strip()
    if not q:
        st.caption("Type an object to see how FIND will read it.")
        return {"classes": [], "kind": "EMPTY", "searchable": False, "parsed_query": {}}
    d = describe_query(q, allow_proxy=allow_proxy, allow_open_vocab=allow_open_vocab)
    lines = []
    if d["kind"] == "EXACT":
        lines.append(f"Searches the COCO class{'es' if len(d['classes']) > 1 else ''} "
                     + ", ".join(f"`{c}`" for c in d["classes"]) + " (EXACT match).")
    elif d["kind"] == "PROXY":
        lines.append("PROXY mode: searches " + ", ".join(f"`{c}`" for c in d["classes"])
                     + f" as stand-ins. A hit is that class, NOT '{_html.escape(q)}'; leads only.")
    elif d.get("open_vocab_mode"):
        anc = ", ".join(f"`{c}`" for c in (d.get("anchor_classes") or []))
        prop = ", ".join(f"`{c}`" for c in (d.get("attribute_proposal_classes") or []))
        lines.append(
            f"NLP Attribute & Spatial Candidate mode: searches visual attribute/contour proposals"
            + (f" anchored near {anc}" if anc else "")
            + (f" and related indoor classes ({prop})" if prop else "")
            + ". Candidates are ESTIMATED `VISUAL_CANDIDATE` leads only, never exact class proof."
        )
    else:
        lines.append(f"Not searchable: the {_detector_label()} COCO detector has no class for '{_html.escape(q)}'. Running the "
                     "search records an UNSUPPORTED_CLASS result; no substitute class is searched.")
    for n in d["normalised"]:
        lines.append(f"Normalised: '{n['typed']}' is read as `{n['searched_as']}` (spelling, spacing or same-object "
                     "name).")
    if d["modifiers"]:
        lines.append("Describes the object, not searched on its own: "
                     + ", ".join(f"'{m}'" for m in d["modifiers"]) + ".")
    if d["proxy_classes_available"] and not allow_proxy:
        lines.append("Opt-in proxy classes exist (" + ", ".join(d["proxy_classes_available"])
                     + "); tick the proxy box only if a loose lead is useful.")
    body = "Query interpretation (before searching): " + " ".join(lines) + f" Detector: {d['detector']}."
    if d["kind"] in ("EXACT", "VISUAL_CANDIDATE"):
        st.info(body)
    else:
        st.warning(body)
    _render_nlp_parse_card(d.get("parsed_query") or {})
    if d["suggestion"]:
        st.button(f"Did you mean '{d['suggestion']}'? Use it", key=f"find_preview_suggest_{env}",
                  on_click=_use_query_suggestion, args=(env, d["suggestion"]),
                  help="A close spelling match among supported objects. Nothing is searched until you press Find.")
    return d


def _render_sighting_gallery(search_id: str, appearances: list, recording: str, camera: str,
                             max_items: int = 12) -> None:
    """Crops of keyframe sightings with time, camera, source, class and detector confidence."""
    with_crops = [a for a in appearances if a.get("crop_path")]
    st.markdown(f"**Sighting crops ({len(with_crops)} keyframes of {len(appearances)} sightings)**")
    if not with_crops:
        st.caption("No crops were saved for this search.")
        return
    if len(with_crops) > max_items:                       # spread over the whole search, first and last included
        step = (len(with_crops) - 1) / (max_items - 1)
        with_crops = [with_crops[round(i * step)] for i in range(max_items)]
    st.caption("Each crop is cut from the detector's box in the original frame: a derived image, the video file is "
               "unchanged. The caption is the annotation (ESTIMATED class and detector confidence).")
    cols = st.columns(4)
    for i, a in enumerate(with_crops):
        ok, _err, path = validate_and_open_image(a.get("crop_path"))
        conf = float(a.get("detector_confidence", a.get("confidence")) or 0.0)
        cap = (f"{float(a['timestamp_sec']):.2f} s · frame {a['frame_idx']} · {a.get('camera_id') or camera} · "
               f"{recording} · {a['object_class']} {conf * 100:.0f}% · "
               f"{a.get('track_segment_id') or a.get('tracking_id')} · {a.get('review_status', 'Pending')}")
        with cols[i % 4]:
            if ok:
                st.image(path, caption=cap, width=160)
            else:
                st.caption(f"Crop unavailable (could not be verified). {cap}")


def _render_evidence_review_note(appearances: list) -> None:
    counts: dict = {}
    for a in appearances:
        counts[a.get("review_status", "Pending")] = counts.get(a.get("review_status", "Pending"), 0) + 1
    summary = ", ".join(f"{k}: {v}" for k, v in sorted(counts.items()))
    st.caption(f"Evidence review ({summary}). FIND sightings stay Pending here. To review them formally, send them "
               "to an investigation (Module 7 below): they become Pending observations that you approve or reject "
               "under your self-declared reviewer name. Approval never changes their ESTIMATED status.")


def render_find_dashboard(env: str) -> None:
    """Render the active FIND dashboard for HOME or SHOP."""
    default_camera_id = "CAM-HOME-01" if env == "HOME" else "CAM-SHOP-01"

    # Top control bar
    top_col1, top_col2, top_col3 = st.columns([3, 1, 1])
    with top_col1:
        render_hero_header(
            f"FIND WORKSPACE — {env} ENVIRONMENT",
            f"SMART {env} OBJECT SEARCH • INDEPENDENT FOOTAGE • LAST VISIBLE APPEARANCE",
            badge_text=f"{env} ACTIVE",
        )
    with top_col2:
        st.write("")
        if st.button("🔄 Switch Env", width="stretch", key=f"btn_switch_{env}"):
            st.session_state["find_env"] = None
            st.rerun()
    with top_col3:
        st.write("")
        if st.button("🏠 Platform Hub", width="stretch", key=f"btn_hub_{env}"):
            st.session_state["active_workspace"] = "LANDING"
            st.switch_page("ui/pages/landing.py")

    _render_find_explainer()

    # -------------------------------------------------------------
    # STEP 1: ENVIRONMENT & FOOTAGE (Module 1: CCTV examination)
    # -------------------------------------------------------------
    st.write("")
    st.caption("Workflow: Step 1 · Choose footage → Step 2 · Describe the object → Step 3 · Search → "
               "Step 4 · Review sightings. Modules inside the steps: 1 · CCTV examination & footage forensics, "
               "2 · Reference image, 3 · Object query, 4 · Sightings & evidence review, 5 · Tracking "
               "(continuations), 6 · Object graph, 7 · Send to an investigation. Recorded footage only; live "
               "cameras belong in PROTECT.")
    st.subheader(f"Step 1 · Choose environment and footage — {env}")
    st.caption(f"Environment: **{env}** (use Switch Env to change). Module 1 · CCTV examination: upload a "
               "recording or pick one below; its forensic status is shown before you search.")

    # Upload sub-accordion
    with st.expander(f"📤 Upload New CCTV Footage for {env}", expanded=False):
        uploaded_video = st.file_uploader(
            f"Select CCTV Video File ({env})",
            type=["mp4", "avi", "mov", "mkv"],
            key=f"video_uploader_{env}",
            help=f"Upload recorded footage specifically for the {env} environment. Maximum recommended size: 500MB.",
        )
        cam_id_input = st.text_input(
            "Camera Channel Identifier",
            value=default_camera_id,
            key=f"cam_id_input_{env}",
        )
        if uploaded_video is not None:
            st.caption(f"Selected: **{uploaded_video.name}** ({uploaded_video.size / (1024*1024):.2f} MB)")
            if st.button("💾 Save Footage to Environment", type="primary", key=f"save_vid_{env}"):
                with st.spinner("Saving and indexing video file..."):
                    try:
                        record = save_uploaded_find_video(uploaded_video, environment=env, camera_id=cam_id_input)
                        st.session_state[f"active_footage_id_{env}"] = record["footage_id"]
                        if record.get("exam_id"):
                            st.session_state[f"find_exam_ids_{env}"] = [record["exam_id"]]
                        if f"select_footage_{env}" in st.session_state:
                            del st.session_state[f"select_footage_{env}"]
                        st.success(f"Video '{uploaded_video.name}' saved and registered with camera '{record.get('camera_id')}'!")
                        st.rerun()
                    except Exception as e:
                        st.error(f"Failed to save footage: {e}")

    if st.session_state.get(f"find_exam_ids_{env}"):
        from ui.views.forensic_check_view import render_integrity_panel

        render_integrity_panel(st.session_state[f"find_exam_ids_{env}"], key=f"find_{env}",
                               title="Forensic integrity check of the uploaded footage")

    # Available Footage in this environment
    env_footage = get_find_footage(env)
    # Fallback when this environment has no FIND footage: only the ACTIVE case's CCTV recordings (case selection
    # step 1). It used to offer every registered source of every investigation (case isolation defect).
    from storage import db_manager as _dbm
    from ui.state import active_investigation_id

    _case = active_investigation_id()
    general_sources = (_dbm.get_sources_for_case(_case, modality="CCTV", exclude_test=True)
                       if _case else [])

    selected_video_path: Optional[str] = None
    selected_source_id: str = f"SRC-{env}"
    selected_camera_id: str = default_camera_id
    selected_video_name: str = "Unknown Recording"

    if env_footage:
        f_options = {
            f"📹 [{f['footage_id']}] {f['filename']} ({f.get('camera_id', default_camera_id)} • {f['file_size_mb']:.1f} MB • {float(f.get('duration_sec', 0)):.1f}s)": f
            for f in env_footage
        }
        active_fid = st.session_state.get(f"active_footage_id_{env}")
        default_footage_idx = 0
        labels_list = list(f_options.keys())
        if active_fid:
            for idx, (lbl, f_rec) in enumerate(f_options.items()):
                if f_rec.get("footage_id") == active_fid:
                    default_footage_idx = idx
                    break

        chosen_f_label = st.selectbox(
            f"Select Monitored {env} CCTV Recording",
            labels_list,
            index=default_footage_idx,
            key=f"select_footage_{env}",
        )
        chosen_footage = f_options[chosen_f_label]
        selected_footage_id = chosen_footage["footage_id"]
        selected_video_name = chosen_footage["filename"]
        selected_video_path = chosen_footage["file_path"]
        selected_source_id = chosen_footage["footage_id"]
        selected_camera_id = chosen_footage.get("camera_id") or default_camera_id
        selected_duration = float(chosen_footage.get("duration_sec", 0.0))

        # Always keep active_footage_id in sync with user's current choice
        st.session_state[f"active_footage_id_{env}"] = selected_footage_id

        # STAGE 1 DIAGNOSTIC LOG: Selected dropdown footage ID and filename
        logger.info(
            f"[FIND INTEGRITY PIPELINE - STAGE 1/5] Selected Dropdown Footage ID: '{selected_footage_id}', "
            f"Filename: '{selected_video_name}', Duration: {selected_duration:.2f}s, Path: '{selected_video_path}'"
        )

        col_del1, col_del2 = st.columns([4, 1])
        with col_del1:
            _render_footage_forensic_status(selected_footage_id, selected_video_path, env)
        with col_del2:
            if st.button("🗑️ Remove Footage", key=f"del_footage_{chosen_footage['footage_id']}"):
                delete_find_footage(chosen_footage["footage_id"])
                if f"select_footage_{env}" in st.session_state:
                    del st.session_state[f"select_footage_{env}"]
                if f"active_footage_id_{env}" in st.session_state:
                    del st.session_state[f"active_footage_id_{env}"]
                st.info("Footage removed.")
                st.rerun()
    elif general_sources:
        st.info(f"ℹ️ No dedicated {env} recordings uploaded yet. Showing the CCTV recordings of the active case "
                f"{_case}. You can upload dedicated footage above.")
        src_map = {
            f"📹 [{s['source_id'][:8]}] {s.get('source_name')} ({s.get('camera_id')})": s
            for s in general_sources
        }
        chosen_src_label = st.selectbox(f"Select Monitored CCTV Recording", list(src_map.keys()), key=f"select_gen_source_{env}")
        s = src_map[chosen_src_label]
        selected_footage_id = s["source_id"]
        selected_video_name = s.get("source_name", "Surveillance Feed")
        selected_video_path = s["file_path"]
        selected_source_id = s["source_id"]
        selected_camera_id = s.get("camera_id") or default_camera_id
        selected_duration = float(s.get("duration_seconds") or s.get("duration_sec", 0.0))
        st.session_state[f"active_footage_id_{env}"] = selected_footage_id

        logger.info(
            f"[FIND INTEGRITY PIPELINE - STAGE 1/5 (GENERAL)] Selected Dropdown Footage ID: '{selected_footage_id}', "
            f"Filename: '{selected_video_name}', Duration: {selected_duration:.2f}s"
        )
    else:
        st.warning("⚠️ No CCTV recordings available. Upload a video file above, or select a case on the Platform Hub "
                   "to search its recordings.")
        return

    st.divider()

    # -------------------------------------------------------------
    # STEP 2: DESCRIBE THE OBJECT (Module 3 query, Module 2 optional reference image)
    # -------------------------------------------------------------
    st.subheader("Step 2 · Describe the object")
    st.caption("Module 3 · Object query: type what you are looking for. FIND shows how it will read the query "
               "before anything is searched.")
    suggestions = (
        ["person", "backpack", "cell phone", "remote", "bottle", "laptop", "handbag", "chair"]
        if env == "HOME"
        else ["bottle", "cup", "laptop", "backpack", "cell phone", "remote", "book"]
    )
    st.write(f"**Quick suggestions for {env}:**")
    chip_cols = st.columns(len(suggestions))
    query_key = f"query_input_{env}"
    for idx, chip in enumerate(suggestions):
        with chip_cols[idx]:
            if st.button(chip, key=f"chip_{env}_{chip}", width="stretch"):
                # Set before the text box is created in this run, so the chip really replaces the typed query.
                st.session_state[query_key] = chip
                st.session_state[f"current_find_query_{env}"] = chip
    if query_key not in st.session_state:
        st.session_state[query_key] = st.session_state.get(f"current_find_query_{env}", suggestions[0])
    search_query = st.text_input("Object to find", placeholder="e.g. blue water bottle placed on the dining table, small black wallet with a zip",
                                 key=query_key,
                                 help="Natural-language descriptions, colors, sizes, and spatial anchors are supported. Spelling variants are corrected and shown below.")
    st.session_state[f"current_find_query_{env}"] = search_query
    allow_proxy = st.checkbox(
        "Allow approximate proxy COCO classes if exact class is unsupported (investigative lead only, never verified)",
        value=False,
        key=f"allow_proxy_{env}",
    )
    allow_open_vocab = st.checkbox(
        "Enable NLP Attribute, Spatial & Open-Vocabulary Candidate Search (for descriptive non-COCO items; ESTIMATED leads only)",
        value=True,
        key=f"open_vocab_{env}",
        help="Uses YOLO spatial anchors and visual color/size/shape region proposals when a descriptive query targets an item outside COCO-80. Bare/typo/weapon queries remain refused.",
    )
    preview = _render_query_preview(env, search_query, allow_proxy, allow_open_vocab=allow_open_vocab)

    from services.find.motion_gate import NOTE as MOTION_NOTE

    motion_gating = st.checkbox("Faster on long, static recordings: skip unchanged frames", value=False,
                                key=f"motion_gating_{env}", help=MOTION_NOTE)

    st.markdown("**Module 2 · Reference photo (optional)**")
    st.caption("A photo of the missing object adds a colour-similarity score to each sighting. It helps ranking "
               "only; it does not identify your object.")
    ref_col1, ref_col2 = st.columns([3, 2])
    with ref_col1:
        uploaded_ref_img = st.file_uploader(
            "Upload Reference Photo (Optional)",
            type=["jpg", "jpeg", "png"],
            key=f"ref_img_uploader_{env}",
            help="Adds an HSV colour-histogram similarity to candidate detections. Not an identity match.",
        )
        # Reference photos already stored by FIND (earlier uploads, or the presentation setup) can be reused
        # without uploading again. The file is used as stored; nothing is copied or changed.
        from core import config as _cfg
        _ref_dir = Path(_cfg.FIND_REF_IMAGES_DIR)
        _stored_refs = sorted(p for p in _ref_dir.glob("*") if p.suffix.lower() in (".jpg", ".jpeg", ".png")) \
            if _ref_dir.is_dir() else []
        if _stored_refs:
            _none = "- none -"

            def _use_stored_ref(_env=env, _none=_none, _dir=_ref_dir):
                choice = st.session_state.get(f"stored_ref_pick_{_env}")
                st.session_state[f"find_ref_img_{_env}"] = None if choice in (None, _none) else str(_dir / choice)

            st.selectbox("Or use a stored reference photo", [_none] + [p.name for p in _stored_refs],
                         key=f"stored_ref_pick_{env}", on_change=_use_stored_ref,
                         help="Reference photos FIND has already stored. Choosing one makes it the active reference.")
    with ref_col2:
        stored_ref_path = st.session_state.get(f"find_ref_img_{env}")
        ref_key = f"find_ref_file_id_{env}"
        if uploaded_ref_img is not None and st.session_state.get(ref_key) != getattr(uploaded_ref_img, "file_id", None):
            # Save the reference image once per upload (it used to be saved again on every rerun).
            saved_ref_path = save_uploaded_reference_image(uploaded_ref_img, environment=env)
            st.session_state[f"find_ref_img_{env}"] = saved_ref_path
            st.session_state[ref_key] = getattr(uploaded_ref_img, "file_id", None)
            stored_ref_path = saved_ref_path

        if stored_ref_path:
            is_valid, err, val_path = validate_and_open_image(stored_ref_path)
            if is_valid:
                st.image(val_path, caption="Active Reference Image", width=140)
                st.caption("ℹ️ *HSV color correlation is used as a secondary visual similarity signal to assist detection ranking, not a verified physical identity proof.*")
                if st.button("❌ Remove Reference Image", key=f"btn_clear_ref_{env}"):
                    st.session_state[f"find_ref_img_{env}"] = None
                    st.rerun()
            else:
                st.session_state[f"find_ref_img_{env}"] = None
                st.caption("No reference photo: the search uses the object class only.")
        else:
            st.caption("No reference photo: the search uses the object class only.")

    st.divider()

    # -------------------------------------------------------------
    # STEP 3: SEARCH & PROGRESS
    # -------------------------------------------------------------
    st.subheader("Step 3 · Search and progress")
    q_col1, q_col2 = st.columns([3, 1])
    with q_col1:
        if preview["classes"]:
            target_txt = ", ".join(f"`{c}`" for c in preview["classes"])
        elif preview.get("open_vocab_mode"):
            parsed_p = preview.get("parsed_query") or {}
            anc_txt = ", ".join(f"`{c}`" for c in (preview.get("anchor_classes") or []))
            target_txt = (
                f"NLP attribute/spatial candidates for `{_html.escape(str(parsed_p.get('target_object') or search_query))}`"
                + (f" (anchored near {anc_txt})" if anc_txt else "")
            )
        else:
            target_txt = "nothing (unsupported: the search is recorded as UNSUPPORTED_CLASS, no detection runs)"
        st.markdown(f"Ready to search **{_html.escape(str(selected_video_name))}** on camera "
                    f"`{selected_camera_id}` for {target_txt}. Every 5th frame is analysed; the search runs in "
                    "the background and can be cancelled.")
    with q_col2:
        from services.find.finder_engine import check_find_forensic_integrity

        fg_status = check_find_forensic_integrity(selected_source_id, selected_video_path or "")
        tracked_job_id = st.session_state.get(f"active_find_job_id_{env}")
        tracked_job = get_find_job_status(tracked_job_id) if tracked_job_id else None
        if tracked_job_id and tracked_job is None:
            st.session_state.pop(f"active_find_job_id_{env}", None)
            tracked_job_id = None
        active_bg_job = tracked_job if (tracked_job and tracked_job.get("status") in ("QUEUED", "RUNNING", "CANCELLING")) else get_active_find_job(env)
        run_search_btn = st.button(
            "🔍 Find Object",
            type="primary",
            width="stretch",
            key=f"btn_run_search_{env}",
            disabled=bool(fg_status.get("blocked")) or bool(active_bg_job),
        )
    if fg_status.get("blocked"):
        st.error(f"Search blocked by integrity gate: {fg_status.get('reason')}")

    # Live background progress & cooperative cancellation (non-blocking st.fragment)
    def _render_job_monitor(job_id: str) -> None:
        j = get_find_job_status(job_id)
        if not j:
            st.session_state.pop(f"active_find_job_id_{env}", None)
            return
        j_status = j.get("status")
        if j_status in ("QUEUED", "RUNNING", "CANCELLING"):
            f_an = j.get("frames_analyzed", 0)
            f_tot = j.get("frames_total")
            pct = j.get("progress_pct")
            det_n = j.get("detections_so_far", 0)
            elapsed = j.get("elapsed_sec", 0.0)
            tot_label = str(f_tot) if f_tot is not None else "Unknown"
            st.info(
                f"Background search `{j['search_id']}` (**{j['search_query']}**) — "
                f"Status: **{j_status}** | Stage: `{j.get('stage')}` | "
                f"Frames: `{f_an} / {tot_label}` | Detections: `{det_n}` | Elapsed: `{elapsed:.1f}s`"
            )
            if pct is not None:
                st.progress(min(1.0, max(0.0, float(pct) / 100.0)), text=f"{pct:.1f}% ({j.get('stage')})")
            else:
                st.caption("⏳ Total frame count unknown — indeterminate progress.")
            if st.button("🛑 Cancel Search", key=f"btn_cancel_find_{env}", disabled=not j.get("cancellable")):
                cancel_find_search(j["search_id"])
                st.rerun()
        elif j_status in ("COMPLETED", "CANCELLED", "UNSUPPORTED_CLASS"):
            res = j.get("result") or {}
            if j.get("cancel_requested_late"):
                res = {**res, "status_message": "Cancel arrived after the search had already finished, so its "
                                                "saved results were kept. " + str(res.get("status_message") or "")}
            st.session_state[f"active_find_search_id_{env}"] = j["search_id"]
            st.session_state[f"latest_search_res_{env}"] = res
            st.session_state.pop(f"active_find_job_id_{env}", None)
            st.session_state.pop(f"select_session_{env}", None)
            if j_status == "CANCELLED":
                st.warning(res.get("status_message", f"Search {j['search_id']} was cancelled."))
            elif j_status == "UNSUPPORTED_CLASS":
                st.warning(res.get("status_message", "Unsupported object class."))
            elif res.get("found"):
                st.info(res.get("status_message", "Background search completed."))
            else:
                st.warning(res.get("status_message", "Background search completed with 0 detections."))
            st.rerun()
        elif j_status == "FAILED":
            st.error(f"Background search `{j['search_id']}` failed: {j.get('error_message')}")
            st.session_state.pop(f"active_find_job_id_{env}", None)

    if tracked_job:
        if tracked_job.get("status") in ("QUEUED", "RUNNING", "CANCELLING") and hasattr(st, "fragment"):
            @st.fragment(run_every=1.0)
            def _poll_find_job() -> None:
                _render_job_monitor(tracked_job["search_id"])

            _poll_find_job()
        else:
            _render_job_monitor(tracked_job["search_id"])

    if run_search_btn and selected_video_path and not active_bg_job:
        # STAGE 2 DIAGNOSTIC LOG: Submitted footage ID and filename
        logger.info(
            f"[FIND INTEGRITY PIPELINE - STAGE 2/5] Submitted Footage ID: '{selected_source_id}', "
            f"Filename: '{selected_video_name}', Camera: '{selected_camera_id}', Query: '{search_query}', Environment: '{env}'"
        )
        try:
            active_ref = st.session_state.get(f"find_ref_img_{env}")
            submitted_id = submit_find_search(
                video_path=selected_video_path,
                source_video_id=selected_source_id,
                camera_id=selected_camera_id,
                search_query=search_query,
                environment=env,
                reference_image_path=active_ref,
                footage_id=selected_source_id,
                expected_filename=selected_video_name,
                enforce_integrity=True,
                allow_proxy=allow_proxy,
                allow_open_vocab=allow_open_vocab,
                motion_gating=motion_gating,
            )
            st.session_state[f"active_find_job_id_{env}"] = submitted_id
            st.rerun()
        except DuplicateFindJobError as dup_exc:
            st.warning(str(dup_exc))
        except Exception as e:
            st.error(f"Error submitting object search: {e}")

    # -------------------------------------------------------------
    # SECTION 4: INSPECT SEARCH RESULT SESSIONS
    # -------------------------------------------------------------
    st.divider()
    st.subheader("Step 4 · Review sightings")
    _render_job_history(env)
    searches = get_find_searches(environment=env, exclude_test=True)
    if not searches:
        st.info("ℹ️ No previous searches in this environment. Select a video and click **Find Object** above.")
        return

    st.markdown(f"**📊 Module 4 · Sightings & evidence review — {env} search sessions**")

    # Build options mapping
    search_options = {}
    search_id_to_label = {}
    for s in searches:
        label = f"[{s['search_id']}] '{s['target_object_query']}' ({s['total_appearances']} hits - {s['created_at']}) • {s.get('camera_id', default_camera_id)}"
        search_options[label] = s
        search_id_to_label[s["search_id"]] = label

    # Determine default index based on active_find_search_id
    active_id = st.session_state.get(f"active_find_search_id_{env}")
    default_idx = 0
    if active_id and active_id in search_id_to_label:
        target_label = search_id_to_label[active_id]
        labels_list = list(search_options.keys())
        if target_label in labels_list:
            default_idx = labels_list.index(target_label)

    inspect_label = st.selectbox(
        "Select Search Session to Inspect",
        list(search_options.keys()),
        index=default_idx,
        key=f"select_session_{env}",
    )
    current_search = search_options[inspect_label]
    search_id = current_search["search_id"]
    query_text = current_search["target_object_query"]
    from services.find.finder_engine import classify_query_mapping

    _classes, _kind, _note = classify_query_mapping(str(query_text or ""))
    if _kind != "EXACT" or "Query normalised" in _note:     # say how the query was read, not just the result
        st.caption(f"How the query was read: {_note}")
    session_camera_id = current_search.get("camera_id") or default_camera_id
    session_footage_id = current_search.get("footage_id") or current_search.get("source_video_id") or "UNKNOWN"

    # Retrieve exact footage metadata from database registry to guarantee provenance
    f_rec = get_find_footage_by_id(session_footage_id) if session_footage_id != "UNKNOWN" else None
    session_recording_name = (
        current_search.get("recording_name")
        or (f_rec.get("filename") if f_rec else None)
        or "Unknown Source Video"
    )
    session_duration = float(current_search.get("duration_sec") or (f_rec.get("duration_sec") if f_rec else 0.0))
    frames_analyzed = current_search.get("frames_analyzed", 0)
    frames_total = current_search.get("frames_total", 0)
    analysis_status = current_search.get("analysis_status", "COMPLETED")

    # Keep active search ID in sync with user selection
    st.session_state[f"active_find_search_id_{env}"] = search_id

    # Clearly distinguish between viewing this session vs current input text
    draft_query = st.session_state.get(f"current_find_query_{env}", "")
    if draft_query and draft_query.strip().lower() != query_text.strip().lower():
        st.info(
            f"ℹ️ Currently viewing completed session for **'{query_text}'** on **{session_camera_id}**. "
            f"(Draft query in the input box is *'{draft_query}'*. Click **Find Object** above if you want to execute a search for *'{draft_query}'*)."
        )

    # Render Active Session Header with full forensic provenance
    render_html(
        f"""
        <div style="background: rgba(13, 27, 51, 0.9); border: 1px solid rgba(56, 189, 248, 0.4); border-left: 5px solid #38bdf8; border-radius: 8px; padding: 12px 18px; margin: 12px 0 16px 0; box-shadow: 0 4px 16px rgba(0, 0, 0, 0.3);">
            <div style="display: flex; justify-content: space-between; align-items: center; margin-bottom: 6px;">
                <span style="font-family: 'JetBrains Mono', monospace; font-size: 0.84rem; color: #38bdf8; font-weight: 800; letter-spacing: 0.08em; text-transform: uppercase;">
                    ACTIVE INSPECTED SESSION: {_html.escape(str(search_id))}
                </span>
                <span style="padding: 2px 8px; border-radius: 4px; background: rgba(56, 189, 248, 0.18); color: #7dd3fc; font-family: monospace; font-size: 0.75rem; font-weight: 700;">
                    STATUS: {_html.escape(str(analysis_status))}
                </span>
            </div>
            <div style="display: grid; grid-template-columns: repeat(auto-fit, minmax(210px, 1fr)); gap: 8px 16px; font-size: 0.88rem; color: #f1f5f9; margin-top: 6px;">
                <div><b>SEARCH QUERY:</b> <span style="color: #ffffff; font-weight: 700;">"{_html.escape(str(query_text))}"</span></div>
                <div><b>SOURCE FILENAME:</b> <span style="color: #cbd5e1; font-family: monospace;">{_html.escape(str(session_recording_name))}</span></div>
                <div><b>FOOTAGE ID:</b> <span style="color: #94a3b8; font-family: monospace;">{_html.escape(str(session_footage_id))}</span></div>
                <div><b>CAMERA CHANNEL:</b> <span style="font-family: monospace; color: #34d399; font-weight: 700;">{_html.escape(str(session_camera_id))}</span></div>
                <div><b>ACTUAL DURATION:</b> <span style="color: #fbbf24; font-family: monospace;">{session_duration:.2f}s</span></div>
                <div><b>FRAMES ANALYSED:</b> <span style="color: #38bdf8; font-family: monospace;">{frames_analyzed} / {frames_total}</span></div>
            </div>
        </div>
        """
    )

    appearances = get_find_appearances(search_id)
    nlp_meta = get_find_nlp_metadata(search_id)
    if nlp_meta.get("parsed_query"):
        with st.expander("NLP Query Parse & Rerank Metadata", expanded=False):
            _render_nlp_parse_card(nlp_meta["parsed_query"])
            rr = nlp_meta.get("rerank_summary") or {}
            am = nlp_meta.get("attribute_matches_summary") or {}
            st.caption(
                f"Mode: `{rr.get('search_mode', 'exact')}` · Reranked: `{rr.get('reranked', False)}` · "
                f"Cache hit: `{rr.get('cache_hit', False)}` · OSNet post-scan: `{rr.get('osnet_used', False)}` · "
                f"Attribute matches: `{am.get('with_attribute_match', 0)}` · Spatial matches: `{am.get('with_spatial_match', 0)}`"
            )

    # -------------------------------------------------------------
    # RESULT CASE 0: UNSUPPORTED OBJECT CLASS (KI-21 HONEST GUARD)
    # -------------------------------------------------------------
    if not appearances and current_search.get("analysis_status") == "UNSUPPORTED_CLASS":
        render_html(
            f"""
            <div style="padding: 1.4rem; background: linear-gradient(135deg, rgba(245, 158, 11, 0.12) 0%, rgba(13, 23, 42, 0.95) 100%); border: 1px solid #f59e0b; border-radius: 12px; margin-bottom: 1.5rem;">
                <div style="display: flex; justify-content: space-between; align-items: center; margin-bottom: 8px;">
                    <span style="font-family: 'JetBrains Mono', monospace; font-size: 0.95rem; font-weight: 800; color: #f59e0b; letter-spacing: 0.1em; text-transform: uppercase;">
                        ⚠️ UNSUPPORTED OBJECT CLASS
                    </span>
                    <span style="padding: 3px 10px; border-radius: 4px; background: rgba(245, 158, 11, 0.2); color: #fde68a; font-family: monospace; font-size: 0.78rem; font-weight: 700;">
                        NO SUBSTITUTE RUN
                    </span>
                </div>
                <div style="font-family: 'JetBrains Mono', monospace; font-size: 1.05rem; font-weight: 700; color: #ffffff; margin-bottom: 8px;">
                    The current {_detector_label()} COCO detector cannot directly detect "{_html.escape(str(query_text))}".
                </div>
                <div style="color: #cbd5e1; font-size: 0.86rem; line-height: 1.6;">
                    No unrelated substitute object detection was executed, and no false appearance records were created.
                    Supported COCO classes include: <code>person</code>, <code>backpack</code>, <code>handbag</code>, <code>suitcase</code>, <code>cell phone</code>, <code>remote</code>, <code>bottle</code>, <code>laptop</code>, <code>book</code>, <code>chair</code>, <code>cup</code>, <code>scissors</code>, <code>umbrella</code>.
                </div>
            </div>
            """
        )
        from services.find.finder_engine import suggest_query_class

        suggestion = suggest_query_class(str(query_text or ""))
        if suggestion:
            st.button(f"Search for '{suggestion}' instead", key=f"find_suggest_{search_id}",
                      on_click=_use_query_suggestion, args=(env, suggestion),
                      help="A close spelling match among supported objects. Nothing is searched until you choose it.")
        return

    # -------------------------------------------------------------
    # RESULT CASE 1: OBJECT NOT DETECTED
    # -------------------------------------------------------------
    if not appearances or current_search.get("total_appearances", 0) == 0:
        analysis_status = current_search.get("analysis_status", "COMPLETED")
        is_complete = (analysis_status == "COMPLETED")

        not_seen_subtext = "Not seen since CCTV recording began." if is_complete else f"Analysis ended prematurely with status: {analysis_status}."

        render_html(
            f"""
            <div style="padding: 1.5rem; background: linear-gradient(135deg, rgba(239, 68, 68, 0.12) 0%, rgba(13, 23, 42, 0.95) 100%); border: 1px solid #ef4444; border-radius: 12px; margin-bottom: 1.5rem; box-shadow: 0 4px 20px rgba(239, 68, 68, 0.15);">
                <div style="display: flex; justify-content: space-between; align-items: center; margin-bottom: 8px;">
                    <span style="font-family: 'JetBrains Mono', monospace; font-size: 0.95rem; font-weight: 800; color: #ef4444; letter-spacing: 0.1em; text-transform: uppercase;">
                        ⚠️ OBJECT NOT DETECTED
                    </span>
                    <span style="padding: 3px 10px; border-radius: 4px; background: rgba(239, 68, 68, 0.25); color: #fca5a5; font-family: monospace; font-size: 0.78rem; font-weight: 700;">
                        0 DETECTIONS
                    </span>
                </div>
                <div style="font-family: 'JetBrains Mono', monospace; font-size: 1.12rem; font-weight: 700; color: #ffffff; margin-bottom: 8px;">
                    No matching detection was found in the analysed CCTV footage. {not_seen_subtext}
                </div>
                <div style="color: #cbd5e1; font-size: 0.86rem; line-height: 1.6;">
                    <div><b>RECORDING AUDITED:</b> <span style="font-family: monospace; color: #38bdf8;">{_html.escape(str(session_recording_name))}</span></div>
                    <div><b>FOOTAGE ID:</b> <span style="font-family: monospace; color: #94a3b8;">{_html.escape(str(session_footage_id))}</span></div>
                    <div><b>CAMERA CHANNEL:</b> <span style="font-family: monospace; color: #34d399;">{_html.escape(str(session_camera_id))}</span></div>
                    <div><b>TIMEFRAME ANALYSED:</b> {float(current_search.get('start_sec', 0.0)):.2f}s to {float(current_search.get('end_sec', 0.0)):.2f}s (Duration: {session_duration:.2f}s)</div>
                    <div><b>FRAMES ANALYSED:</b> {frames_analyzed} / {frames_total} (Skipped: {current_search.get('frames_skipped', 0)})</div>
                    <div><b>ANALYSIS STATUS:</b> <span style="font-family: monospace; font-weight: 700;">{_html.escape(str(analysis_status))}</span></div>
                </div>
                <div style="margin-top: 10px; padding-top: 8px; border-top: 1px solid rgba(239,68,68,0.2); color: #94a3b8; font-size: 0.82rem;">
                    💡 <b>Forensic Guidance</b>: Zero detections indicate that no visual features matching the detector's classification thresholds were identified. This does not confirm physical absence of the object prior to recording or in occluded areas. Check adjacent camera feeds or verify if the object was placed before the recording started.
                </div>
            </div>
            """
        )
        return

    # -------------------------------------------------------------
    # RESULT CASE 2: CANDIDATE SIGHTINGS (HONEST CLASSIFICATION)
    # -------------------------------------------------------------
    appearances.sort(key=lambda x: float(x.get("timestamp_sec", 0.0)))
    last_app = appearances[-1]
    cand_types = {a.get("candidate_type", "UNCERTAIN") for a in appearances}
    has_exact = "EXACT_CLASS" in cand_types
    has_visual = "VISUAL_CANDIDATE" in cand_types
    safe_query_upper = _html.escape(str(query_text).upper())
    if has_exact:
        banner_color = "#10b981"
        banner_title = f"CANDIDATE SIGHTINGS (EXACT CLASS) — {safe_query_upper}"
    elif has_visual:
        banner_color = "#38bdf8"
        banner_title = f"VISUAL / ATTRIBUTE CANDIDATES (ESTIMATED LEADS — NOT EXACT CLASS) — {safe_query_upper}"
    else:
        banner_color = "#f59e0b"
        banner_title = f"⚠️ PROXY / UNCERTAIN CANDIDATES — {safe_query_upper} (NOT VERIFIED AS EXACT OBJECT)"

    render_html(
        f"""
        <div style="padding: 1.4rem; background: linear-gradient(135deg, rgba(15, 23, 42, 0.92) 0%, rgba(13, 23, 42, 0.98) 100%); border: 1px solid {banner_color}; border-radius: 12px; margin-bottom: 1.5rem;">
            <div style="display: flex; justify-content: space-between; align-items: center; margin-bottom: 8px;">
                <span style="font-family: 'JetBrains Mono', monospace; font-size: 0.95rem; font-weight: 800; color: {banner_color}; letter-spacing: 0.08em; text-transform: uppercase;">
                    {banner_title}
                </span>
                <span style="padding: 3px 10px; border-radius: 4px; background: rgba(56, 189, 248, 0.2); color: #7dd3fc; font-family: monospace; font-size: 0.78rem; font-weight: 700;">
                    LAST CANDIDATE: {float(last_app['timestamp_sec']):.2f}s
                </span>
            </div>
            <div style="font-family: 'JetBrains Mono', monospace; font-size: 1.08rem; font-weight: 700; color: #ffffff;">
                Last candidate ({_html.escape(str(last_app['object_class']))} · {_html.escape(str(last_app.get('candidate_type', 'UNCERTAIN')))}) at {float(last_app['timestamp_sec']):.2f}s on {_html.escape(str(last_app.get('camera_id', session_camera_id)))} (Segment: {_html.escape(str(last_app.get('track_segment_id', last_app['tracking_id'])))})
            </div>
            <div style="margin-top: 8px; color: #cbd5e1; font-size: 0.84rem; line-height: 1.5;">
                <b>RECORDING:</b> {_html.escape(str(session_recording_name))} &nbsp;|&nbsp; <b>FOOTAGE ID:</b> <span style="font-family: monospace; color: #94a3b8;">{_html.escape(str(session_footage_id))}</span> &nbsp;|&nbsp; <b>CAMERA:</b> <span style="font-family: monospace; color: #34d399;">{_html.escape(str(session_camera_id))}</span> &nbsp;|&nbsp; <b>FIRST SEEN:</b> {float(current_search['first_seen_sec'] or 0):.2f}s &nbsp;|&nbsp; <b>TOTAL CANDIDATES:</b> {len(appearances)}
            </div>
            <div style="margin-top: 8px; color: #94a3b8; font-size: 0.82rem; line-height: 1.5;">
                ⚠️ <b>Forensic Boundary Notice</b>: Candidate sightings require human verification. Visual similarity (HSV histogram correlation) and proxy COCO classes do <b>not</b> prove physical identity or that the queried object remains at this location.
            </div>
        </div>
        """
    )

    # Latest Crop Display & Metrics
    t_col1, t_col2 = st.columns([1, 2])
    with t_col1:
        crop_p = last_app.get("crop_path")
        is_val_crop, crop_err, valid_crop_p = validate_and_open_image(crop_p)
        if is_val_crop:
            st.image(valid_crop_p, caption=f"Latest Sighting Crop ({last_app['object_class']} @ {float(last_app['timestamp_sec']):.2f}s)", width=260)
        else:
            render_html(
                """
                <div style="background: rgba(15,23,42,0.6); border: 1px dashed rgba(148,163,184,0.3); border-radius: 6px; padding: 18px; text-align: center; color: #94a3b8; font-size: 0.82rem;">
                    📷 Snapshot unavailable — image could not be verified.
                </div>
                """
            )
    with t_col2:
        m1, m2, m3 = st.columns(3)
        with m1:
            st.metric("Total Sightings", len(appearances))
        with m2:
            st.metric("First Seen", f"{float(current_search['first_seen_sec'] or 0):.2f}s")
        with m3:
            st.metric("Last Seen", f"{float(current_search['last_seen_sec'] or 0):.2f}s")

        st.write("")
        det_conf = last_app.get("detector_confidence", last_app["confidence"])
        sim_val = last_app.get("similarity_score")
        st.write(f"**Detected Class:** `{last_app['object_class']}` (`{last_app.get('candidate_type', 'UNCERTAIN')}`)")
        st.write(f"**Detector Confidence:** `{float(det_conf)*100:.1f}%`")
        st.write(f"**Reference Similarity (HSV):** `{f'{float(sim_val)*100:.1f}%' if sim_val is not None else 'N/A'}`")
        st.write(f"**Track / Segment:** `{last_app.get('track_segment_id', last_app['tracking_id'])}`")
        st.write(f"**Review Status:** `{last_app.get('review_status', 'Pending')}`")
        st.write(f"**Verified Camera ID:** `{last_app.get('camera_id', session_camera_id)}`")

    # Chronological Appearance Timeline & Ranked Candidate View
    st.write("")
    ranked_apps = sorted(
        appearances,
        key=lambda x: (
            -(x.get("relevance_score") if x.get("relevance_score") is not None else float(x.get("detector_confidence", x.get("confidence", 0.0)))),
            -float(x.get("detector_confidence", x.get("confidence", 0.0))),
            float(x.get("timestamp_sec", 0.0)),
        ),
    )
    if any(a.get("relevance_score") is not None for a in appearances):
        st.subheader(f"🏆 Top Ranked Candidates ({min(6, len(ranked_apps))} of {len(ranked_apps)})")
        top_cols = st.columns(min(3, len(ranked_apps)))
        for idx_r, ra in enumerate(ranked_apps[:3]):
            rel_pct = float(ra.get("relevance_score") or 0.0) * 100.0
            sim_r = ra.get("similarity_score")
            sim_txt = f"{float(sim_r)*100:.1f}%" if sim_r is not None else "N/A"
            attrs_txt = ", ".join(ra.get("matching_attributes") or []) or "None"
            spat_txt = ra.get("spatial_evidence") or "—"
            desc_txt = ra.get("detected_description") or ra.get("object_class", "")
            lims_txt = "; ".join(ra.get("match_limitations") or []) or "—"
            with top_cols[idx_r]:
                ok_c, _err_c, path_c = validate_and_open_image(ra.get("crop_path"))
                if ok_c:
                    st.image(path_c, caption=f"Rank #{idx_r+1} · {float(ra['timestamp_sec']):.2f}s · Rel {rel_pct:.0f}%", width=180)
                st.markdown(
                    f"**#{idx_r+1} · {_html.escape(str(desc_txt))}**  \n"
                    f"Relevance: `{rel_pct:.1f}%` · Similarity: `{sim_txt}`  \n"
                    f"Matching Attributes: `{_html.escape(attrs_txt)}`  \n"
                    f"Spatial Evidence: `{_html.escape(str(spat_txt))}`  \n"
                    f"Uncertainty / Limits: {_html.escape(lims_txt)}"
                )

    st.subheader(f"⏱️ Chronological Candidate Timeline ({len(appearances)} Detections)")
    app_table = []
    for a in appearances:
        is_last = int(a.get("is_last_appearance", 0)) == 1
        d_conf = a.get("detector_confidence", a["confidence"])
        s_val = a.get("similarity_score")
        rel_val = a.get("relevance_score")
        lims = "; ".join(a.get("match_limitations") or [])
        app_table.append({
            "Appearance ID": a["appearance_id"],
            "Timestamp": f"{float(a['timestamp_sec']):.2f}s",
            "Frame": a["frame_idx"],
            "Camera": a.get("camera_id", session_camera_id),
            "Source": session_recording_name,
            "Detected Class": a["object_class"],
            "Detected Description": a.get("detected_description") or a["object_class"],
            "Candidate Type": a.get("candidate_type", "UNCERTAIN"),
            "Detector Conf.": f"{float(d_conf)*100:.1f}%",
            "Relevance": f"{float(rel_val)*100:.1f}%" if rel_val is not None else "N/A",
            "Ref. Similarity": f"{float(s_val)*100:.1f}%" if s_val is not None else "N/A",
            "Matching Attributes": ", ".join(a.get("matching_attributes") or []) or "-",
            "Spatial Evidence": a.get("spatial_evidence") or "-",
            "Track Segment": a.get("track_segment_id", a["tracking_id"]),
            "Review": f"{a.get('review_status', 'Pending')}" + (" (Last)" if is_last else ""),
            "Limitations": lims or "-",
        })
    st.dataframe(pd.DataFrame(app_table), width="stretch", hide_index=True)
    st.caption("Timestamps are frame index / nominal frame rate, in seconds from the start of the recording (not "
               "wall-clock time). Every sighting is ESTIMATED: the detector's box and class, not a confirmed object.")
    _render_sighting_gallery(search_id, appearances, session_recording_name, session_camera_id)
    _render_evidence_review_note(appearances)

    # FND-OCC: fragments that may be one object seen with a gap
    from services.find.track_continuity import NOTE as CONTINUITY_NOTE, link_track_fragments

    continuity = link_track_fragments(appearances)
    st.subheader(f"🔗 Module 5 · Tracking — Possible track continuations ({len(continuity['chains'])})")
    st.caption(CONTINUITY_NOTE + f" Linked when the next fragment of the same class starts within "
               f"{continuity['settings']['max_gap_s']:.0f} s and near where the previous one ended.")
    if continuity["chains"]:
        st.dataframe(pd.DataFrame([{
            "Chain": c["chain_id"], "Class": c["object_class"], "Fragments": " → ".join(c["segments"]),
            "From": f"{c['first_t']:.2f}s", "To": f"{c['last_t']:.2f}s", "Sightings": c["sightings"],
            "Gaps (s)": ", ".join(f"{l['gap_s']:.2f}" for l in c["links"]),
        } for c in continuity["chains"]]), width="stretch", hide_index=True)
    else:
        st.caption("No fragments look like one object seen with a gap.")

    _render_send_to_investigation(search_id)

    # Dedicated Isolated FIND Evidence Graph
    st.write("")
    st.subheader("🔍 Module 6 · Isolated FIND Object Graph")
    st.caption("Network diagram representing detection events strictly for the selected object search.")
    G = build_find_evidence_graph(search_id)
    if G.number_of_nodes() > 0:
        graph_stats_col1, graph_stats_col2 = st.columns([1, 3])
        with graph_stats_col1:
            render_html(
                f"""
                <div style="background: rgba(13,23,42,0.8); border: 1px solid rgba(56,189,248,0.2); border-radius: 8px; padding: 12px; font-size: 0.84rem; line-height: 1.6;">
                    <div><b>TARGET:</b> <span style="color: #38bdf8;">{_html.escape(str(query_text))}</span></div>
                    <div><b>CAMERA:</b> {_html.escape(str(session_camera_id))}</div>
                    <div><b>GRAPH NODES:</b> {G.number_of_nodes()}</div>
                    <div><b>GRAPH EDGES:</b> {G.number_of_edges()}</div>
                    <div><b>ISOLATION:</b> <span style="color: #34d399;">Strict</span></div>
                </div>
                """
            )
        with graph_stats_col2:
            node_labels = [f"{n} ({G.nodes[n].get('label', '')})" for n in G.nodes()]
            st.write("**Connected Detection Nodes:**")
            st.code("\n".join(node_labels[:12]), language="text")



def _use_query_suggestion(env: str, suggestion: str) -> None:
    """Button callback: put the suggested object into the query box (runs before the next script run)."""
    st.session_state[f"query_input_{env}"] = suggestion
    st.session_state[f"current_find_query_{env}"] = suggestion


def render() -> None:
    inject_theme()
    current_env = st.session_state.get("find_env")
    if current_env == "SHOP":
        st.warning("SHOP mode is Inactive / Coming Soon. Returning to environment selector.")
        st.session_state["find_env"] = None
        current_env = None
    if not current_env:
        render_environment_selector()
    else:
        render_find_dashboard(current_env)


if __name__ == "__main__":
    render()
