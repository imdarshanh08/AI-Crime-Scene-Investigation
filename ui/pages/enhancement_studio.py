"""TRACE-AI 2.0: Forensic Media Enhancement Studio Workstation.

Non-destructive image and video enhancement: low-light CLAHE/Retinex,
unsharp deblurring, spatial denoising, and dual SHA-256 chain-of-custody.
"""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import streamlit as st

from core.config import EVIDENCE_FRAMES_DIR
from services.forensics.enhancement_studio import (
    apply_forensic_enhancement,
    compute_file_sha256,
)
from storage.db_manager import get_all_sources, get_enhanced_media
from ui.theme import forensic_card, inject_theme, render_hero_header, status_badge


def render() -> None:
    inject_theme()
    render_hero_header(
        "FORENSIC MEDIA ENHANCEMENT STUDIO",
        "NON-DESTRUCTIVE PROCESSING • CLAHE & RETINEX • UNSHARP DEBLUR • DUAL SHA-256 PROVENANCE",
        badge_text="ENHANCEMENT LAB V2.0",
    )

    st.markdown(
        """
        > [!IMPORTANT]
        > **Strict Non-Destructive Standard**: Original digital evidence files remain completely untouched and write-protected.
        > All enhanced derivatives are generated as independent files with strict cryptographic SHA-256 hash chains
        > for complete legal admissibility.
        """
    )

    # Gather available visual evidence files
    evidence_files = []
    if EVIDENCE_FRAMES_DIR.exists():
        for p in sorted(EVIDENCE_FRAMES_DIR.glob("*.jpg")):
            evidence_files.append(("Frame: " + p.name, str(p)))

    sources = get_all_sources()
    for s in sources:
        p_str = s.get("file_path", "")
        if p_str and Path(p_str).exists():
            evidence_files.append((f"Source: {s.get('source_name')} ({s.get('camera_id')})", p_str))

    if not evidence_files:
        st.warning("⚠️ No visual evidence files found to enhance. Please upload media in the Ingestion module.")
        return

    col_sel, col_meth = st.columns([2, 2])
    with col_sel:
        chosen_label = st.selectbox("Select Evidence Item to Enhance", [f[0] for f in evidence_files])
        chosen_path = next(f[1] for f in evidence_files if f[0] == chosen_label)
    with col_meth:
        method = st.selectbox(
            "Select Enhancement Algorithm",
            [
                ("LOW_LIGHT", "Low-Light Enhancement (CLAHE + Multi-Scale Retinex)"),
                ("SHARPEN", "Deblur & Edge Sharpening (Unsharp Masking)"),
                ("DENOISE", "Sensor Noise Attenuation (Non-Local Means)"),
                ("COMPOSITE_FORENSIC", "Full Forensic Composite (Low-Light + Denoise + Sharpen)"),
            ],
            format_func=lambda x: x[1],
        )[0]

    # Algorithm Tuning Parameters
    with st.expander("⚙️ Algorithm Parameter Calibration", expanded=True):
        pcol1, pcol2, pcol3 = st.columns(3)
        if method in ("LOW_LIGHT", "COMPOSITE_FORENSIC"):
            with pcol1:
                clip_limit = st.slider("CLAHE Clip Limit", 1.0, 6.0, 3.0, 0.5)
            with pcol2:
                retinex_weight = st.slider("Retinex Weight", 0.0, 0.8, 0.35, 0.05)
        else:
            clip_limit = 3.0
            retinex_weight = 0.35

        if method in ("SHARPEN", "COMPOSITE_FORENSIC"):
            with pcol3:
                strength = st.slider("Sharpening Strength", 0.5, 3.0, 1.4, 0.1)
        else:
            strength = 1.4

        notes = st.text_input("Investigator Rationale / Enhancement Purpose", placeholder="e.g. License plate readability under low street lighting")

    if st.button("⚡ Apply Non-Destructive Enhancement", type="primary", use_container_width=True):
        with st.spinner("Executing mathematical spatial filtering and calculating cryptographic digests..."):
            try:
                params = {
                    "clip_limit": clip_limit,
                    "retinex_weight": retinex_weight,
                    "strength": strength,
                }
                res = apply_forensic_enhancement(
                    source_path=chosen_path,
                    source_id="d1b5c159282f",  # Active source or default
                    method=method,
                    parameters=params,
                    notes=notes,
                )
                st.success(f"Enhancement complete! Generated derivative `{Path(res['enhanced_path']).name}`.")
                st.rerun()
            except Exception as e:
                st.error(f"Error during enhancement: {e}")

    # Side-by-Side Before & After Display
    enhanced_records = get_enhanced_media()
    if enhanced_records:
        latest = enhanced_records[0]
        orig_p = latest["original_path"]
        enh_p = latest["enhanced_path"]

        if Path(orig_p).exists() and Path(enh_p).exists() and Path(orig_p).suffix.lower() in [".jpg", ".png", ".jpeg"]:
            st.write("")
            st.subheader(f"Interactive Forensic Comparison: {latest['enhancement_id']}")

            c_left, c_right = st.columns(2)
            with c_left:
                st.markdown(f"**ORIGINAL EVIDENCE**  \n`SHA-256: {latest['original_sha256'][:24]}...`")
                st.image(orig_p, use_container_width=True)
            with c_right:
                st.markdown(f"**ENHANCED DERIVATIVE ({latest['method_name']})**  \n`SHA-256: {latest['enhanced_sha256'][:24]}...`")
                st.image(enh_p, use_container_width=True)

    # Historical Enhancement Audit Trail
    st.write("")
    st.subheader(f"Enhanced Derivatives Provenance Trail ({len(enhanced_records)})")
    if enhanced_records:
        t_data = []
        for r in enhanced_records:
            t_data.append({
                "ID": r["enhancement_id"],
                "Method": r["method_name"],
                "Media Type": r["media_type"],
                "Original Hash": f"{r['original_sha256'][:16]}...",
                "Enhanced Hash": f"{r['enhanced_sha256'][:16]}...",
                "Created At": r["created_at"],
                "Investigator Notes": r.get("notes", ""),
            })
        st.dataframe(pd.DataFrame(t_data), use_container_width=True, hide_index=True)


if __name__ == "__main__":
    render()

