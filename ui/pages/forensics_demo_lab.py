"""Digital Forensics Demonstration Lab: Jury Presentation & Controlled Comparison Workbench.

Integrates the permanent Desktop demonstration collection
(TRACE_AI_FORENSICS_JURY_DEMO) with TRACE-AI's real forensic engines,
persistent SQLite storage, and ReportLab PDF exporters.
"""

from __future__ import annotations

import html
from pathlib import Path
from typing import Any, Dict, List, Optional

import pandas as pd
import streamlit as st

from services.forensics import demo_lab
from services.forensics.findings import ASSESSMENT_LABELS
from ui.components import page_header, video_preview
from ui.state import sync_session_from_database

_BADGE_COLORS = {
    "NO_ANOMALY": ("#14532d", "#86efac"),
    "POTENTIAL_TAMPERING": ("#78350f", "#fcd34d"),
    "HIGH_CONCERN": ("#7f1d1d", "#fca5a5"),
    "INCONCLUSIVE": ("#1e293b", "#cbd5e1"),
}

_EVAL_STYLE = {
    "DETECTED": "✅ Detected by engine",
    "DETECTED (No false alarm)": "✅ Negative control held (no false alarm)",
    "INCONCLUSIVE": "⚠️ Inconclusive",
    "MISSED / NOT TRIGGERED": "ℹ️ Not triggered / Missed (limitation)",
    "UNEXPECTED_ALERT": "⚠️ Unexpected alert",
}


def _render_outcome_card(role_label: str, res: Dict[str, Any]) -> None:
    assessment = str(res.get("assessment") or "INCONCLUSIVE")
    bg, fg = _BADGE_COLORS.get(assessment, ("#1e293b", "#cbd5e1"))
    label = str(res.get("assessment_label") or ASSESSMENT_LABELS.get(assessment, assessment))
    reason = str(res.get("reason") or "")
    sha = str(res.get("sha256") or "")
    exam_id = str(res.get("exam_id") or "-")
    st.markdown(
        f'<div style="background:{bg};border-radius:8px;padding:12px 16px;margin-bottom:8px">'
        f'<div style="font-size:0.78rem;color:#cbd5e1;font-weight:700;text-transform:uppercase;letter-spacing:.05em">{html.escape(role_label)}</div>'
        f'<div style="font-size:1.12rem;color:{fg};font-weight:800;margin-top:2px">{html.escape(assessment)} — {html.escape(label)}</div>'
        f'<div style="font-size:0.84rem;color:#e2e8f0;margin-top:4px">{html.escape(reason)}</div>'
        f'<div style="font-size:0.76rem;color:#94a3b8;margin-top:6px;font-family:monospace">SHA-256: {html.escape(sha[:24])}... · Record: {html.escape(exam_id)} · Findings: {int(res.get("findings_count") or 0)}</div>'
        f"</div>",
        unsafe_allow_html=True,
    )


def _render_media_preview_pair(spec: demo_lab.DemoCaseSpec, orig_file: Optional[str], alt_file: Optional[str]) -> None:
    col_o, col_a = st.columns(2)
    with col_o:
        st.markdown("**Original Evidence (Reference)**")
        if orig_file and Path(orig_file).is_file():
            st.caption(Path(orig_file).name)
            if spec.intake_modality == "CCTV":
                video_preview(orig_file)
            elif spec.intake_modality == "Audio":
                st.audio(orig_file)
            elif spec.intake_modality == "Photo":
                st.image(orig_file, width="stretch", caption=f"Original evidence photo: {Path(orig_file).name}")
        else:
            st.warning("No original media file found in `Original_Evidence/`.")
    with col_a:
        st.markdown("**Altered Evidence (Controlled Derivative)**")
        if alt_file and Path(alt_file).is_file():
            st.caption(Path(alt_file).name)
            if spec.intake_modality == "CCTV":
                video_preview(alt_file)
            elif spec.intake_modality == "Audio":
                st.audio(alt_file)
            elif spec.intake_modality == "Photo":
                st.image(alt_file, width="stretch", caption=f"Controlled altered derivative photo: {Path(alt_file).name}")
        else:
            st.warning("No altered media file found in `Altered_Evidence/`.")


def _render_video_details(comp: Dict[str, Any]) -> None:
    orig, alt = comp.get("original") or {}, comp.get("altered") or {}
    test_cmp = (comp.get("delta") or {}).get("video_test_comparison") or []
    if test_cmp:
        st.markdown("**11-Test Core Comparison (Original vs. Altered)**")
        df = pd.DataFrame([
            {
                "Test": r["title"],
                "Orig Status": r["original_status"],
                "Orig Summary": r["original_summary"],
                "Alt Status": r["altered_status"],
                "Alt Summary": r["altered_summary"],
            }
            for r in test_cmp
        ])
        st.dataframe(df, hide_index=True, width="stretch")

    col_f1, col_f2 = st.columns(2)
    with col_f1:
        st.markdown("**Original Non-Info Findings**")
        ofind = [f for f in (orig.get("findings") or []) if str(f.get("strength", "")).lower() != "info"]
        if ofind:
            st.dataframe(pd.DataFrame(ofind)[["test_key", "kind", "strength", "t_start", "t_end", "explanation"]], hide_index=True, width="stretch")
        else:
            st.caption("No moderate/strong findings in original.")
    with col_f2:
        st.markdown("**Altered Non-Info Findings**")
        afind = [f for f in (alt.get("findings") or []) if str(f.get("strength", "")).lower() != "info"]
        if afind:
            st.dataframe(pd.DataFrame(afind)[["test_key", "kind", "strength", "t_start", "t_end", "explanation"]], hide_index=True, width="stretch")
        else:
            st.caption("No moderate/strong findings in altered file.")

    imgs = [r for r in (alt.get("review_images") or []) if r.get("path") and Path(str(r["path"])).is_file()]
    if imgs:
        st.markdown("**Altered Keyframe Review Strip (Before / At / After)**")
        for r in imgs[:4]:
            st.image(str(r["path"]), caption=f"{r.get('kind')} at {r.get('t_start')}s ({r.get('strength')})", width="stretch")

    mm_orig, mm_alt = orig.get("multimodal_audio"), alt.get("multimodal_audio")
    if mm_orig or mm_alt:
        st.divider()
        st.markdown("**Companion Deep Audio Stream Inspection (Multimodal)**")
        _render_audio_details({"original": mm_orig or {}, "altered": mm_alt or {}, "delta": comp.get("delta") or {}})


def _render_audio_details(comp: Dict[str, Any]) -> None:
    orig, alt = comp.get("original") or {}, comp.get("altered") or {}
    chk_cmp = (comp.get("delta") or {}).get("audio_check_comparison") or []
    if chk_cmp:
        st.markdown("**Audio Integrity Check Comparison (`audio_examination.py`)**")
        st.dataframe(
            pd.DataFrame([
                {
                    "Check Family": r["family"],
                    "Orig Status": r["original_status"],
                    "Orig Summary": r["original_summary"],
                    "Alt Status": r["altered_status"],
                    "Alt Summary": r["altered_summary"],
                }
                for r in chk_cmp
            ]),
            hide_index=True,
            width="stretch",
        )

    alt_ivs = alt.get("suspicious_intervals") or []
    orig_ivs = orig.get("suspicious_intervals") or []
    if alt_ivs or orig_ivs:
        st.markdown("**Localised Corroborated / Suspicious Intervals (Blind Examination)**")
        iv_rows = (
            [{"Evidence": "Original", **iv} for iv in orig_ivs]
            + [{"Evidence": "Altered", **iv} for iv in alt_ivs]
        )
        st.dataframe(pd.DataFrame(iv_rows), hide_index=True, width="stretch")

    ref_diff = (comp.get("delta") or {}).get("audio_reference_diff") or {}
    if ref_diff.get("available"):
        st.markdown("**Original vs. Altered Acoustic Differential (Reference Comparison)**")
        d1, d2, d3 = st.columns(3)
        d1.metric("Mean Mel Residual", f"{ref_diff.get('mean_mel_diff_db', 0):.2f} dB")
        d2.metric("Max Mel Residual", f"{ref_diff.get('max_mel_diff_db', 0):.2f} dB")
        d3.metric("Mean Waveform RMS Diff", f"{ref_diff.get('mean_waveform_diff_rms', 0):.5f}")
        if ref_diff.get("altered_intervals"):
            st.dataframe(pd.DataFrame(ref_diff["altered_intervals"]), hide_index=True, width="stretch")
        if ref_diff.get("diff_spectrogram_path") and Path(str(ref_diff["diff_spectrogram_path"])).is_file():
            st.image(str(ref_diff["diff_spectrogram_path"]), caption=ref_diff.get("note") or "Differential Waveform & Mel-Spectrogram", width="stretch")

    c1, c2 = st.columns(2)
    with c1:
        st.markdown("**Original Localized Findings**")
        of = orig.get("findings") or []
        if of:
            st.dataframe(pd.DataFrame(of)[["family", "kind", "strength", "t_start", "t_end", "explanation"]], hide_index=True, width="stretch")
        else:
            st.caption("No localized audio findings in original.")
        if orig.get("waveform_path") and Path(str(orig["waveform_path"])).is_file():
            st.image(str(orig["waveform_path"]), caption="Original Waveform", width="stretch")
        if orig.get("spectrogram_path") and Path(str(orig["spectrogram_path"])).is_file():
            st.image(str(orig["spectrogram_path"]), caption="Original Mel-Spectrogram", width="stretch")

    with c2:
        st.markdown("**Altered Localized Findings**")
        af = alt.get("findings") or []
        if af:
            st.dataframe(pd.DataFrame(af)[["family", "kind", "strength", "t_start", "t_end", "explanation"]], hide_index=True, width="stretch")
        else:
            st.caption("No localized audio findings in altered file.")
        if alt.get("waveform_path") and Path(str(alt["waveform_path"])).is_file():
            st.image(str(alt["waveform_path"]), caption="Altered Waveform", width="stretch")
        if alt.get("spectrogram_path") and Path(str(alt["spectrogram_path"])).is_file():
            st.image(str(alt["spectrogram_path"]), caption="Altered Mel-Spectrogram", width="stretch")


def _render_image_details(comp: Dict[str, Any]) -> None:
    orig, alt = comp.get("original") or {}, comp.get("altered") or {}
    exif_diff = (comp.get("delta") or {}).get("exif_diff") or []
    if exif_diff:
        st.markdown("**EXIF Metadata Diff (Original vs. Altered)**")
        st.dataframe(pd.DataFrame(exif_diff), hide_index=True, width="stretch")

    c1, c2 = st.columns(2)
    with c1:
        st.markdown("**Original ELA & Noise Screening Maps**")
        if orig.get("ela_heatmap_path") and Path(str(orig["ela_heatmap_path"])).is_file():
            st.image(str(orig["ela_heatmap_path"]), caption=f"Original ELA Heatmap (mean={orig.get('ela_mean', 0):.2f}, p95={orig.get('ela_p95', 0):.2f})", width="stretch")
        if orig.get("noise_map_path") and Path(str(orig["noise_map_path"])).is_file():
            st.image(str(orig["noise_map_path"]), caption=f"Original Noise Variance (std={orig.get('noise_variance_std', 0):.2f})", width="stretch")
        if orig.get("indicators"):
            st.dataframe(pd.DataFrame(orig["indicators"]), hide_index=True, width="stretch")
    with c2:
        st.markdown("**Altered ELA & Noise Screening Maps**")
        if alt.get("ela_heatmap_path") and Path(str(alt["ela_heatmap_path"])).is_file():
            st.image(str(alt["ela_heatmap_path"]), caption=f"Altered ELA Heatmap (mean={alt.get('ela_mean', 0):.2f}, p95={alt.get('ela_p95', 0):.2f})", width="stretch")
        if alt.get("noise_map_path") and Path(str(alt["noise_map_path"])).is_file():
            st.image(str(alt["noise_map_path"]), caption=f"Altered Noise Variance (std={alt.get('noise_variance_std', 0):.2f})", width="stretch")
        if alt.get("indicators"):
            st.dataframe(pd.DataFrame(alt["indicators"]), hide_index=True, width="stretch")


def _render_case_workspace(spec: demo_lab.DemoCaseSpec, operator_name: str) -> None:
    info = demo_lab.inspect_case_folder(spec.case_id)
    manifest = info["manifest"]

    st.subheader(spec.title)
    st.caption(
        f"Case ID: `{spec.case_id}` · Folder: `{spec.folder_name}` · Modality: **{spec.modality}** · "
        f"Operation: `{spec.manipulation_type}`"
    )

    with st.container(border=True):
        c_src, c_alt = st.columns(2)
        with c_src:
            st.markdown("**Dataset Source & Provenance**")
            st.write(manifest.get("dataset_source") or "Local Case Folder")
            if manifest.get("source_url"):
                st.caption(f"URL: {manifest['source_url']} · Licence: **{manifest.get('license') or 'See documentation'}**")
            st.code(f"Original SHA-256: {manifest.get('original_sha256') or 'Computed on import'}", language=None)
        with c_alt:
            st.markdown("**Controlled Alteration Ground Truth**")
            st.write(manifest.get("alteration_details") or spec.description)
            st.caption("Expected technical indicators: " + ", ".join(f"`{e}`" for e in spec.expected_indicators))
            st.code(f"Altered SHA-256:  {manifest.get('altered_sha256') or 'Computed on import'}", language=None)

    b1, b2, b3, b4 = st.columns(4)
    if b1.button("📥 Import to TRACE-AI DB", key=f"dl_imp_{spec.case_id}", disabled=not info["has_pair"], use_container_width=True):
        with st.spinner("Importing & verifying SHA-256 (idempotent)..."):
            res = demo_lab.import_case_evidence(spec.case_id, actor=operator_name)
        for w in res.get("warnings", []):
            st.warning(w)
        sync_session_from_database()
        st.toast(f"{spec.case_id} imported (Original: {res['original']['status']}, Altered: {res['altered']['status']}).")
        st.rerun()

    if b2.button("🔬 Run / Refresh Comparison", type="primary", key=f"dl_run_{spec.case_id}", disabled=not info["has_pair"], use_container_width=True):
        with st.spinner("Running TRACE-AI forensic examinations on Original and Altered..."):
            demo_lab.run_case_comparison(spec.case_id, actor=operator_name, force_reexamine=True, export_pdf=True)
        sync_session_from_database()
        st.toast(f"Completed examination & PDF export for {spec.case_id}.")
        st.rerun()

    if b3.button("📄 Export PDF Report", key=f"dl_pdf_{spec.case_id}", disabled=not info["has_snapshot"], use_container_width=True):
        pdf_out = demo_lab.export_case_pdf(spec.case_id)
        st.toast(f"Exported {Path(pdf_out['comparison_pdf']).name}")
        st.rerun()

    if b4.button("🧭 Open in Main Console", key=f"dl_act_{spec.case_id}", use_container_width=True):
        demo_lab.ensure_demo_investigation(spec.case_id, lead_investigator=f"{operator_name} (self-declared)")
        st.session_state["active_investigation_id"] = spec.case_id
        sync_session_from_database()
        st.toast(f"Active investigation set to {spec.case_id}.")
        st.rerun()

    _render_media_preview_pair(spec, info["original_file"], info["altered_file"])

    snap = demo_lab.load_comparison_snapshot(spec.case_id)
    if not snap:
        st.info("No saved comparison snapshot yet. Click **Run / Refresh Comparison** above to execute TRACE-AI engines.")
        return

    st.divider()
    st.markdown("### Side-by-Side Forensic Examination Comparison")
    col_ro, col_ra = st.columns(2)
    with col_ro:
        _render_outcome_card("Original Evidence (Baseline)", snap.get("original") or {})
    with col_ra:
        _render_outcome_card("Altered Evidence (Derivative)", snap.get("altered") or {})

    delta = snap.get("delta") or {}
    ind_eval = delta.get("indicator_evaluation") or []
    if ind_eval:
        st.markdown("**Ground-Truth Alteration vs. Actual Engine Detection**")
        st.dataframe(
            pd.DataFrame([
                {
                    "Expected Technical Indicator": r["expected_indicator"],
                    "Observed Engine Outcome": _EVAL_STYLE.get(r["outcome"], r["outcome"]),
                }
                for r in ind_eval
            ]),
            hide_index=True,
            width="stretch",
        )

    if delta.get("rows"):
        st.markdown("**Metric & Metadata Comparison**")
        st.dataframe(pd.DataFrame(delta["rows"]), hide_index=True, width="stretch")

    if spec.modality in ("CCTV", "MULTIMODAL"):
        _render_video_details(snap)
    elif spec.modality == "Audio":
        _render_audio_details(snap)
    elif spec.modality == "Photo":
        _render_image_details(snap)

    pdfs = [Path(p) for p in (info.get("result_pdfs") or []) if Path(p).is_file()]
    if pdfs:
        st.divider()
        st.markdown("**Associated Forensic PDF Reports**")
        cols = st.columns(min(3, len(pdfs)))
        for idx, pp in enumerate(pdfs[:3]):
            cols[idx].download_button(
                f"Download {pp.name}",
                data=pp.read_bytes(),
                file_name=pp.name,
                mime="application/pdf",
                key=f"dl_pdf_btn_{spec.case_id}_{idx}",
                use_container_width=True,
            )

    with st.expander("Chain of Custody, Custody Seal & Inherent Limitations", expanded=False):
        for p_text in demo_lab.FORENSIC_PRINCIPLES:
            st.markdown(f"- {p_text}")
        if info["db_registered"]:
            coc = demo_lab.get_case_custody_summary(spec.case_id)
            seal = coc["seal"]
            st.info(f"Custody seal status: **{seal.get('status')}** ({seal.get('events_now', 0)} event(s))")
            if coc["events"]:
                st.dataframe(
                    pd.DataFrame(coc["events"])[["timestamp", "source_id", "actor", "action", "sha256_before", "sha256_after", "details"]],
                    hide_index=True,
                    width="stretch",
                )
        else:
            st.caption("Case is not imported into the active SQLite database yet; click **Import to TRACE-AI DB** or **Run / Refresh Comparison**.")


def render() -> None:
    page_header(
        "Digital Forensics Demonstration Lab",
        "Controlled Original vs. Altered Digital Forensics showcase anchored to the Desktop master collection (`TRACE_AI_FORENSICS_JURY_DEMO`) "
        "and connected directly to TRACE-AI's video, audio, image, Gatekeeper, and ReportLab reporting engines.",
        eyebrow="Digital forensics 2.0",
    )

    st.info(
        "⚖️ **Forensic Jury Principle:** Every demonstration contrasts an unmodified source recording/photo against a documented controlled alteration "
        "from the same source. TRACE-AI reports technical indicators, missed detections, and container limitations — never automated verdicts of guilt or tampering intent."
    )

    root = demo_lab.resolve_demo_lab_root()
    statuses = [demo_lab.inspect_case_folder(c.case_id) for c in demo_lab.list_demo_cases()]
    populated = sum(1 for s in statuses if s["has_pair"])
    examined = sum(1 for s in statuses if s["has_snapshot"])
    persisted = sum(1 for s in statuses if s["db_registered"])

    m1, m2, m3, m4 = st.columns([3, 1, 1, 1])
    m1.text_input("Desktop Master Collection Path", value=str(root), disabled=True, key="demo_lab_root_display")
    m2.metric("Populated Cases", f"{populated} / {len(statuses)}")
    m3.metric("Examined Pairs", f"{examined} / {len(statuses)}")
    m4.metric("In Persistent DB", f"{persisted} / {len(statuses)}")

    c_op, c_init, c_import_all = st.columns([2, 1.5, 1.5])
    operator_name = c_op.text_input(
        "Demonstrator / Reviewer Name (self-declared)",
        value=st.session_state.get("reviewer_name") or "Jury Presenter",
        key="demo_lab_operator_input",
    ).strip() or "Jury Presenter"
    st.session_state["reviewer_name"] = operator_name

    if c_init.button("📁 Initialize / Verify Folders", use_container_width=True, key="demo_lab_init_btn"):
        demo_lab.ensure_demo_lab_structure()
        st.toast("Desktop demonstration folder structure verified.")
        st.rerun()

    if c_import_all.button("📦 Sync All Populated Cases to DB", use_container_width=True, disabled=(populated == 0), key="demo_lab_sync_all"):
        done = 0
        for s in statuses:
            if s["has_pair"]:
                demo_lab.import_case_evidence(s["spec"].case_id, actor=operator_name)
                done += 1
        sync_session_from_database()
        st.toast(f"Idempotently synced {done} populated demo case(s).")
        st.rerun()

    categories = [
        ("01_VIDEO_FORENSICS", "01 Video Forensics (4)"),
        ("02_AUDIO_FORENSICS", "02 Audio Forensics (3)"),
        ("03_IMAGE_FORENSICS", "03 Image Forensics (2)"),
        ("04_MULTIMODAL_FORENSICS", "04 Multimodal (1)"),
    ]
    tabs = st.tabs([lbl for _, lbl in categories] + ["05 Dataset Sources & Licences"])

    for tab, (cat_dir, _) in zip(tabs[:-1], categories):
        with tab:
            cat_cases = demo_lab.list_demo_cases(cat_dir)
            case_map = {sp.case_id: sp for sp in cat_cases}
            status_map = {}
            for sp in cat_cases:
                st_info = demo_lab.inspect_case_folder(sp.case_id)
                badge = "✅ Examined" if st_info["has_snapshot"] else ("📁 Pair Ready" if st_info["has_pair"] else "⏳ Empty")
                status_map[sp.case_id] = f"{sp.folder_name}  [{badge}]"
            picked_id = st.radio(
                "Select Demonstration Case",
                list(case_map),
                format_func=lambda cid, m=status_map: m.get(cid, cid),  # bind this tab's map (late-binding bug)
                horizontal=True,
                key=f"demo_lab_pick_{cat_dir}",
            )
            _render_case_workspace(case_map[picked_id], operator_name)

    with tabs[-1]:
        st.markdown("### Dataset Provenance, Attributions & Academic Licences")
        lic_files = demo_lab.list_licence_files()
        if not lic_files:
            st.info(f"No provenance files found yet under `{root / demo_lab.LICENCES_DIR_NAME}`.")
        else:
            for lf in lic_files:
                with st.expander(f"{lf['name']} ({lf['size_bytes']} bytes)", expanded=(lf["name"] == "SOURCES_AND_LICENCES.md")):
                    if lf["content"]:
                        st.markdown(lf["content"] if lf["name"].endswith(".md") else f"```\n{lf['content'][:8000]}\n```")


if __name__ == "__main__":
    render()
