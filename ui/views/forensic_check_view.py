"""FORENSIC INTEGRITY CHECK: shared UI for FIND, INVESTIGATE and PROTECT.

Shows each uploaded video's automated forensic result as soon as it finishes,
with live per-video progress while examinations run in the background worker.
"""

from __future__ import annotations

import html
from pathlib import Path
from typing import List, Optional

import altair as alt
import pandas as pd
import streamlit as st

from services.forensics import examination as FX
from services.forensics.findings import ASSESSMENT_LABELS, ASSESSMENT_MEANING, TEST_TITLES, fmt_time
from storage import db_manager
from storage import forensic_store as store
from ui import case_scope

OUTCOME_STYLE = {
    "NO_ANOMALY": ("#14532d", "#86efac", "check_circle"),
    "POTENTIAL_TAMPERING": ("#78350f", "#fcd34d", "warning"),
    "HIGH_CONCERN": ("#7f1d1d", "#fca5a5", "error"),
    "INCONCLUSIVE": ("#1e293b", "#cbd5e1", "help"),
}
STRENGTH_COLOUR = {"strong": "#ef4444", "moderate": "#f59e0b", "weak": "#64748b", "info": "#334155"}
ACTION = {"NO_ANOMALY": "View report", "POTENTIAL_TAMPERING": "Investigate", "HIGH_CONCERN": "Investigate",
          "INCONCLUSIVE": "Review"}


def _label(row) -> str:
    if row["status"] in ("QUEUED", "RUNNING"):
        return f"Examining: {row['stage'] or 'queued'} ({int((row['progress'] or 0) * 100)}%)"
    if row["status"] == "FAILED":
        return "Inconclusive (examination failed)"
    if row["status"] == "CANCELLED":
        return "Cancelled before it started"
    lab = ASSESSMENT_LABELS.get(row["assessment"], row["assessment"])
    return ("FILE INTEGRITY MISMATCH · " + lab) if row.get("hash_status") == "MISMATCH" else lab


def results_table(exams: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for _, r in exams.iterrows():
        done = r["status"] in FX.FINISHED_STATES
        rows.append({"Video": r["file_name"], "Forensic result": _label(r),
                     "Anomalies": int(r["findings_count"] or 0) if done and r["assessment"] != "INCONCLUSIVE" else None,
                     "Action": ACTION.get(r["assessment"], "Wait") if done else "Wait",
                     "Context": r["context"] + (" (sim)" if r["is_simulation"] else ""), "Exam ID": r["exam_id"]})
    return pd.DataFrame(rows)


def _poll_table(exam_ids: List[str], key: str) -> Optional[str]:
    exams = pd.DataFrame([store.get_examination(e) for e in exam_ids if store.get_examination(e)])
    if exams.empty:
        return None
    running = exams["status"].isin(["QUEUED", "RUNNING"]).any()
    for _, r in exams.iterrows():
        if r["status"] in ("QUEUED", "RUNNING"):
            st.progress(float(r["progress"] or 0), text=f"{r['file_name']}: {r['stage'] or 'queued'}")
    df = results_table(exams)
    event = st.dataframe(df, hide_index=True, width="stretch", on_select="rerun", selection_mode="single-row",
                         key=f"fx_table_{key}",
                         column_config={"Anomalies": st.column_config.NumberColumn(format="%d")})
    if running:
        st.caption("Examinations run in the background; this table refreshes automatically.")
    sel = event.selection.rows if event and event.selection else []
    return df.iloc[sel[0]]["Exam ID"] if sel else None


def _allowed(exam_id: str, case_id: Optional[str]) -> bool:
    """``case_id`` None means the caller is not case-scoped (FIND and PROTECT)."""
    return case_id is None or case_scope.examination_in_case(exam_id, case_id)


def render_integrity_panel(exam_ids: List[str], key: str, title: str = "Forensic integrity check",
                           case_id: Optional[str] = None) -> None:
    """Live results table for a set of examinations, with the selected one expanded below.

    With ``case_id``, only that investigation's examinations are shown or can be acted on.
    """
    exam_ids = [e for e in exam_ids if _allowed(e, case_id)]
    if not exam_ids:
        return
    st.markdown(f"##### {html.escape(title)}")

    @st.fragment(run_every=2)
    def _live():
        picked = _poll_table(exam_ids, key)
        st.session_state[f"fx_pick_{key}"] = picked
        exams = [store.get_examination(e) for e in exam_ids]
        if all(e and e["status"] in FX.FINISHED_STATES for e in exams):
            st.session_state[f"fx_done_{key}"] = True
            st.rerun()  # one full rerun: stops polling and shows the results immediately

    if st.session_state.get(f"fx_done_{key}"):
        st.session_state[f"fx_pick_{key}"] = _poll_table(exam_ids, key + "_static")
    else:
        _live()
    picked = st.session_state.get(f"fx_pick_{key}") or (exam_ids[0] if len(exam_ids) == 1 else None)
    batch = (store.get_examination(exam_ids[0]) or {}).get("batch_id")
    if len(exam_ids) > 1 and batch and st.session_state.get(f"fx_done_{key}"):
        # A combined report prints every exam in the batch, so every one must belong to this case.
        whole_batch = case_id is None or all(
            _allowed(e, case_id) for e in store.list_examinations(batch_id=batch)["exam_id"])
        if whole_batch and st.button("Create combined batch report (PDF)", key=f"fx_batch_{key}"):
            from services.forensics.report import batch_pdf

            path = batch_pdf(batch)
            st.download_button("Download combined report", Path(path).read_bytes(), Path(path).name,
                               "application/pdf", key=f"fx_batch_dl_{key}")
    if picked:
        ex = store.get_examination(picked)
        if ex and ex["status"] in ("COMPLETED", "FAILED"):
            render_exam_detail(picked, key, case_id=case_id)
        elif ex:
            st.info(f"{ex['file_name']} is still being examined ({ex['stage']}).")
    elif len(exam_ids) > 1:
        st.caption("Select a row to open that video's forensic report.")


def outcome_banner(ex: dict) -> None:
    outcome = ex.get("assessment") or "INCONCLUSIVE"
    bg, fg, icon = OUTCOME_STYLE.get(outcome, OUTCOME_STYLE["INCONCLUSIVE"])
    if ex.get("hash_status") == "MISMATCH":
        st.markdown(
            '<div style="background:#450a0a;border:2px solid #ef4444;border-radius:8px;padding:12px 16px;margin-bottom:8px">'
            '<div style="color:#fecaca;font-weight:700;font-size:1.05rem">FILE INTEGRITY MISMATCH - FILE DIFFERS FROM '
            'PREVIOUSLY HASHED VERSION</div><div style="color:#fca5a5;font-size:.85rem">The SHA-256 no longer matches the '
            'hash recorded at intake. This is a chain-of-custody result, separate from the tampering assessment below.'
            '</div></div>', unsafe_allow_html=True)
    st.markdown(
        f'<div style="background:{bg};border-radius:8px;padding:14px 18px;margin:4px 0 10px">'
        f'<div style="color:{fg};font-weight:800;font-size:1.25rem;letter-spacing:.02em">'
        f'{html.escape(ASSESSMENT_LABELS.get(outcome, outcome).upper())}</div>'
        f'<div style="color:#e2e8f0;font-size:.9rem;margin-top:2px">{html.escape(ASSESSMENT_MEANING.get(outcome, ""))}</div>'
        f'<div style="color:{fg};font-size:.85rem;margin-top:6px">{html.escape(ex.get("assessment_reason") or ex.get("error") or "")}</div>'
        '</div>', unsafe_allow_html=True)


def _timeline(findings: pd.DataFrame, duration: float, key: str) -> Optional[float]:
    if findings.empty:
        return None
    f = findings.copy()
    f["t0"] = f["t_start"].fillna(0.0)
    f["t1"] = f["t_end"].fillna(f["t0"])
    f["t1"] = f[["t0", "t1"]].max(axis=1) + max(duration / 300, 0.08)
    f["Test"] = f["test_key"].map(lambda k: TEST_TITLES.get(k, k).split(" (")[0])
    f["When"] = f.apply(lambda r: f"{fmt_time(r.t_start)} to {fmt_time(r.t_end)}", axis=1)
    sel = alt.selection_point(name="pick", fields=["t0"], on="click")
    bars = alt.Chart(f).mark_bar(cornerRadius=3, height=14).encode(
        x=alt.X("t0:Q", title="Seconds into video", scale=alt.Scale(domain=[0, max(duration, f["t1"].max())])),
        x2="t1:Q",
        y=alt.Y("Test:N", title=None, sort=list(dict.fromkeys(f["Test"]))),
        color=alt.Color("strength:N", title="Strength",
                        scale=alt.Scale(domain=list(STRENGTH_COLOUR), range=list(STRENGTH_COLOUR.values())),
                        legend=alt.Legend(orient="top")),
        opacity=alt.condition(sel, alt.value(1.0), alt.value(0.75)),
        tooltip=["kind:N", "strength:N", "When:N", alt.Tooltip("explanation:N")],
    ).add_params(sel).properties(height=max(90, 34 * f["Test"].nunique()))
    out = st.altair_chart(bars.configure_view(strokeWidth=0).configure(background="transparent")
                          .configure_axis(labelColor="#94a3b8", titleColor="#94a3b8", gridColor="#1f2c42"),
                          width="stretch", on_select="rerun", key=f"fx_tl_{key}")
    try:
        pts = out.selection.get("pick") or []
        return float(pts[0]["t0"]) if pts else None
    except Exception:
        return None


def _frame_examiner(ex: dict, findings: pd.DataFrame, duration: float, key: str) -> None:
    """Extract a frame at any time (or at a finding) and enhance a copy of it."""
    from services.forensics import frame_examiner as FE

    if not Path(ex["file_path"]).is_file():
        return
    st.markdown("**Frame examiner**")
    sus = findings[(findings["strength"] != "info") & findings["t_start"].notna()] if not findings.empty else findings
    c1, c2 = st.columns([2, 1])
    jump = {"(choose a time)": None}
    jump.update({f"{fmt_time(r.t_start)} · {r.kind}": float(r.t_start) for r in sus.itertuples()})
    pick = c2.selectbox("Jump to finding", list(jump), key=f"fe_jump_{key}")
    default_t = jump[pick] if jump[pick] is not None else 0.0
    t = c1.slider("Time (s)", 0.0, max(float(duration), 0.1), float(min(default_t, duration)), 0.04,
                  key=f"fe_t_{key}_{pick}")
    a1, a2, a3, a4 = st.columns(4)
    adj = FE.Adjustments(
        brightness=a1.slider("Brightness", -100, 100, 0, 5, key=f"fe_b_{key}"),
        contrast=a2.slider("Contrast", 0.5, 3.0, 1.0, 0.1, key=f"fe_c_{key}"),
        denoise=a3.slider("Denoise", 0, 15, 0, 1, key=f"fe_d_{key}"),
        sharpen=a4.slider("Sharpen", 0.0, 3.0, 0.0, 0.1, key=f"fe_s_{key}"),
        clahe=a1.toggle("Local contrast (dark scenes)", key=f"fe_cl_{key}"),
        zoom=a2.slider("Enlarge", 1.0, 6.0, 1.0, 0.5, key=f"fe_z_{key}"),
        zoom_x=a3.slider("Region X", 0.0, 1.0, 0.5, 0.01, key=f"fe_zx_{key}"),
        zoom_y=a4.slider("Region Y", 0.0, 1.0, 0.5, 0.01, key=f"fe_zy_{key}"),
    )
    frame = FE.get_frame(ex["file_path"], t)
    if frame is None:
        st.caption("No frame could be decoded at that time.")
        return
    original_roi, _ = FE.roi(frame, adj)
    enhanced = FE.enhance(frame, adj)
    st.image(FE.side_by_side(original_roi.copy(), enhanced.copy())[:, :, ::-1], width="stretch",
             caption=f"{fmt_time(t)}: original (left, nearest-neighbour scaled) vs enhanced copy (right). "
                     "Enhancement can make details easier to see but cannot recover information the camera did not record.")
    if st.button("Save enhanced copy (PNG with hashes)", key=f"fe_save_{key}", disabled=adj.is_identity()):
        rec = FE.save_enhanced(ex["file_path"], ex["exam_id"], t, adj, enhanced, ex["sha256_at_intake"])
        st.success(f"Saved {Path(rec['enhanced_path']).name} (SHA-256 {rec['enhanced_sha256'][:16]}...). "
                   "The evidence video was not modified.")


def render_exam_detail(exam_id: str, key: str = "", case_id: Optional[str] = None) -> None:
    ex = store.get_examination(exam_id)
    if not ex or not _allowed(exam_id, case_id):
        st.warning("Examination not found.")
        return
    key = f"{key}_{exam_id}"
    st.markdown(f"**{html.escape(ex['file_name'])}** · {ex['context']}{' (simulation)' if ex['is_simulation'] else ''} "
                f"· exam `{exam_id}`")
    outcome_banner(ex)
    tests = store.get_tests(exam_id)
    findings = store.get_findings(exam_id)
    meta = next((t["metrics"] for t in tests if t["test_key"] == "T02_metadata"), {})
    duration = float(meta.get("duration_s") or 0) or float((findings["t_end"].max() if not findings.empty else 0) or 1)

    c = st.columns(4)
    c[0].metric("Duration", f"{duration:.1f} s")
    c[1].metric("Resolution", meta.get("resolution") or "-")
    c[2].metric("Suspicious findings", int(ex.get("findings_count") or 0))
    c[3].metric("Hash check", ex.get("hash_status") or "-")

    t_tl, t_tests, t_find, t_media, t_rev = st.tabs(["Forensic timeline", "Tests", "Findings", "Frames & audio", "Review & report"])
    with t_tl:
        sus = findings[findings["strength"] != "info"] if not findings.empty else findings
        st.caption("Each bar is a finding at its time in the video (red = strong, amber = moderate). Click a bar to jump "
                   "the player to that moment. Untouched time = no indicator found.")
        jump = _timeline(sus, duration, key)
        if sus.empty:
            st.success("No suspicious intervals on the timeline.")
        path = ex["file_path"]
        if Path(path).is_file():
            start = int(jump) if jump is not None else 0
            if jump is not None:
                st.caption(f"Jumped to {fmt_time(jump)}.")
            from ui.components import video_preview

            video_preview(path, start_time=start)
    with t_tests:
        st.dataframe(pd.DataFrame([{"Test": TEST_TITLES.get(t["test_key"], t["title"]), "Status": t["status"],
                                    "Result": t["summary"], "Time (s)": t["duration_s"]} for t in tests]),
                     hide_index=True, width="stretch", column_config={"Result": st.column_config.TextColumn(width="large")})
        st.caption("COMPLETED = ran; SKIPPED = not applicable (e.g. no audio); INCONCLUSIVE = ran but data insufficient; "
                   "FAILED = could not run (reason shown). No test is silently skipped.")
        with st.expander("Measured values per test"):
            for t in tests:
                st.markdown(f"**{TEST_TITLES.get(t['test_key'], t['title'])}**")
                st.json(t["metrics"], expanded=False)
    with t_find:
        if findings.empty:
            st.info("No findings.")
        else:
            show_info = st.toggle("Include context notes (info)", value=False, key=f"fx_info_{key}")
            view = findings if show_info else findings[findings["strength"] != "info"]
            st.dataframe(view.assign(**{"From": view["t_start"].map(fmt_time), "To": view["t_end"].map(fmt_time),
                                        "Test": view["test_key"].map(lambda k: TEST_TITLES.get(k, k))})
                         [["From", "To", "Test", "kind", "strength", "metric_name", "metric_value", "threshold", "explanation"]],
                         hide_index=True, width="stretch",
                         column_config={"explanation": st.column_config.TextColumn("Explanation", width="large")})
    with t_media:
        imgs = [r for r in findings.itertuples() if r.image_path and Path(r.image_path).is_file()] if not findings.empty else []
        if imgs:
            st.caption("Before / at / after each strongest finding. Extracted copies; the original file is unchanged.")
            for r in imgs:
                st.image(r.image_path, caption=f"{r.kind} at {fmt_time(r.t_start)} ({r.strength})", width="stretch")
        else:
            st.caption("No review frames (no suspicious findings).")
        _frame_examiner(ex, findings, duration, key)
        spec = next((t["metrics"].get("spectrogram") for t in tests if t["test_key"] == "T08_audio"), "")
        if spec and Path(spec).is_file():
            st.image(spec, caption="Audio spectrogram (first 2 minutes)", width="stretch")
        try:
            st.page_link("ui/pages/enhancement_studio.py", label="Open the forensic enhancement studio",
                         icon=":material/auto_fix_high:")
        except Exception:  # page not registered in this context (e.g. embedded view)
            st.caption("Use the Forensic enhancement studio page to enhance extracted frames.")
    with t_rev:
        c1, c2 = st.columns([1, 1])
        with c1:
            if st.button("Re-verify SHA-256 now", key=f"fx_rehash_{key}") and _allowed(exam_id, case_id):
                status = FX.verify_hash(exam_id)
                (st.success if status == "MATCH" else st.error)(f"Hash check: {status}")
            if st.button("Create PDF report", key=f"fx_pdf_{key}") and _allowed(exam_id, case_id):
                from services.forensics.report import exam_pdf

                p = exam_pdf(exam_id)
                st.download_button("Download PDF", Path(p).read_bytes(), Path(p).name, "application/pdf",
                                   key=f"fx_pdf_dl_{key}")
        with c2, st.form(f"fx_review_{key}"):
            cur = ex.get("review_status") or "Pending"
            status = st.selectbox("Investigator review", db_manager.REVIEW_STATUSES,
                                  index=db_manager.REVIEW_STATUSES.index(cur) if cur in db_manager.REVIEW_STATUSES else 0)
            notes = st.text_area("Comments", value=ex.get("reviewer_notes") or "")
            if st.form_submit_button("Save review") and _allowed(exam_id, case_id):
                store.set_review(exam_id, status, notes)
                st.toast("Review saved to the audit trail.")
                st.rerun()


def examination_history(context: Optional[str] = None, key: str = "hist", case_id: Optional[str] = None) -> None:
    if case_id is None:
        exams = store.list_examinations(context=context)
    else:
        exams = case_scope.examinations(case_id)
        if context and not exams.empty:
            exams = exams[exams["context"] == context]
    if exams.empty:
        st.caption("No examinations yet.")
        return
    picked = st.dataframe(results_table(exams), hide_index=True, width="stretch", on_select="rerun",
                          selection_mode="single-row", key=f"fx_hist_{key}")
    rows = picked.selection.rows if picked and picked.selection else []
    if rows:
        render_exam_detail(exams.iloc[rows[0]]["exam_id"], key, case_id=case_id)


def render_file_status(file_path: str, context: str, context_ref: str, key: str, is_simulation: bool = False) -> None:
    """One-line forensic status for a selected recording; offers an examination if none exists."""
    ex = store.latest_for_path(file_path)
    if ex is None:
        c1, c2 = st.columns([3, 1])
        c1.caption("Forensic integrity: not yet examined.")
        if c2.button("Examine now", key=f"fx_status_run_{key}"):
            FX.submit_file(file_path, context, context_ref, is_simulation=is_simulation)
            st.rerun()
        return
    if ex["status"] in ("QUEUED", "RUNNING"):
        st.caption(f"Forensic integrity: examination in progress ({ex['stage']}, {int((ex['progress'] or 0) * 100)}%).")
        return
    if ex["status"] == "CANCELLED":   # nothing was examined: never shown as an assessment
        c1, c2 = st.columns([3, 1])
        c1.caption(f"Forensic integrity: examination `{ex['exam_id']}` was cancelled before it started; "
                   "nothing was examined.")
        if c2.button("Examine now", key=f"fx_status_run_{key}"):
            FX.submit_file(file_path, context, context_ref, is_simulation=is_simulation)
            st.rerun()
        return
    label = ASSESSMENT_LABELS.get(ex["assessment"], ex["assessment"])
    if ex.get("hash_status") == "MISMATCH":
        st.error("FILE INTEGRITY MISMATCH - this file differs from its previously hashed version.")
    msg = f"Forensic integrity: **{label}** · {int(ex['findings_count'] or 0)} indicator(s) · exam `{ex['exam_id']}`"
    if ex["assessment"] in ("POTENTIAL_TAMPERING", "HIGH_CONCERN"):
        st.warning(msg + ". Detections in the flagged time ranges may be unreliable.")
    elif ex["assessment"] == "INCONCLUSIVE":
        st.info(msg)
    else:
        st.success(msg + " (does not prove authenticity).")
    # A toggle, not an expander: the report view contains expanders of its own and Streamlit forbids nesting them.
    if st.toggle("Show forensic report", key=f"fx_status_show_{key}"):
        render_exam_detail(ex["exam_id"], key=f"status_{key}")
