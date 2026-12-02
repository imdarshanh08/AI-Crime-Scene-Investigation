"""TRACE-AI 2.0: Document & Digital Artifact Forensics Workstation.

Forensic analysis of document photos, receipts, security badges, and physical records:
EXIF metadata extraction, text line segmentation, regex entity recognition, and corpus search.
"""

from __future__ import annotations

import html
import json
from pathlib import Path

import pandas as pd
import streamlit as st

from services.forensics.document_forensics import (
    extract_forensic_entities,
    process_document_artifact,
    search_document_artifacts,
)
from storage.db_manager import get_document_artifacts
from ui import case_scope
from ui.state import active_investigation_id
from ui.theme import forensic_card, inject_theme, render_hero_header, status_badge, render_html


def render() -> None:
    inject_theme()
    render_hero_header(
        "DOCUMENT & DIGITAL ARTIFACT FORENSICS",
        "RECEIPT & BADGE ANALYSIS • EXIF METADATA EXTRACTION • ENTITY PARSER • FULL-TEXT SEARCH",
        badge_text="DOC FORENSICS V2.0",
    )

    st.markdown(
        """
        > [!NOTE]
        > **Document Evidence Scope**: Analyzes photographic evidence of printed matter (visitor passes, access badges,
        > receipts, paper logs). Extracted entities are cross-referenced with incident timestamps for timeline corroboration.
        """
    )

    case_id = active_investigation_id()
    if not case_id:
        st.info("No active investigation selected. Select or create an investigation in Evidence Upload.")
        return
    st.caption(f"Case Scope Active: `{case_id}`")

    # Search Bar Section
    st.subheader("🔍 Case Document Corpus Search")
    scol1, scol2 = st.columns([3, 1])
    with scol1:
        search_query = st.text_input("Search document text by keyword (e.g. VISITOR, PASS, $45, invoice number)", "",
                                     key=f"doc_search_{case_id}")
    with scol2:
        st.write("")
        st.write("")
        search_clicked = st.button("Search Corpus", type="primary", use_container_width=True)

    if search_query:
        hits = search_document_artifacts(search_query, investigation_id=case_id)
        st.info(f"Found {len(hits)} matching document artifacts for query: `{search_query}`")
        if hits:
            h_data = []
            for h in hits:
                h_data.append({
                    "Artifact ID": h["artifact_id"],
                    "Typology": h["entity_type"],
                    "Extracted Text": h["extracted_text"][:100] + "...",
                    "Date Captured": h["created_at"],
                })
            st.dataframe(pd.DataFrame(h_data), use_container_width=True, hide_index=True)

    st.write("")

    # Intake & Processing Section
    with st.expander("➕ Ingest & Analyze New Document Photo Artifact", expanded=True):
        # This investigation's photographs and stored keyframes only, each with its own source ID.
        candidate_files = [(f"Photo Evidence: {s['camera_id']} · {s['source_name']}", s["file_path"], s["source_id"])
                           for s in case_scope.sources(case_id, "Photo") if Path(s["file_path"]).is_file()]
        candidate_files += [(f["label"], f["path"], f["source_id"]) for f in case_scope.case_frames(case_id)]

        if candidate_files:
            chosen_file_label = st.selectbox("Select Evidence Photo File", [f[0] for f in candidate_files],
                                             key=f"doc_file_{case_id}")
            chosen_file_path, chosen_source_id = next((f[1], f[2]) for f in candidate_files if f[0] == chosen_file_label)

            from services.forensics import ocr_engine

            _ocr = ocr_engine.status()
            st.caption(f"OCR engine: {_ocr['engine']} {_ocr.get('version', '')} - used when the box below is empty. "
                       + ocr_engine.NOTE if _ocr["available"] == "yes" else
                       f"OCR engine: not available. {_ocr['reason']} Type the visible text below, or leave it empty "
                       "for a layout summary only.")
            ocr_input = st.text_area(
                "Document Text / OCR Transcription",
                placeholder="Enter or paste text observed on document (e.g. VISITOR PASS ID-99420 Date: 2026-11-08 Time: 14:32:00)",
            )

            if st.button("⚡ Process Document Artifact", type="primary"):
                with st.spinner("Extracting EXIF metadata, detecting text contours, and parsing entities..."):
                    try:
                        res = process_document_artifact(
                            image_path=chosen_file_path,
                            source_id=chosen_source_id,
                            ocr_text_override=ocr_input if ocr_input.strip() else None,
                            investigation_id=case_id,
                        )
                        st.success(f"Document artifact registered: `{res['artifact_id']}` ({res['entity_type']})!")
                        st.rerun()
                    except Exception as e:
                        st.error(f"Error processing artifact: {e}")
        else:
            st.info("No photographs or stored keyframes in this investigation to process.")

    # Artifact Dossiers
    artifacts = get_document_artifacts(investigation_id=case_id)
    if artifacts:
        st.write("")
        st.subheader(f"Registered Digital Document Artifacts ({len(artifacts)})")

        for art in artifacts:
            entities = json.loads(art.get("entities_json", "{}"))
            meta = json.loads(art.get("metadata_json", "{}"))

            entity_badges = []
            for d in entities.get("dates", []):
                entity_badges.append(f"<span style='color:#38bdf8;'>📅 {html.escape(str(d))}</span>")
            for t in entities.get("times", []):
                entity_badges.append(f"<span style='color:#34d399;'>⏰ {html.escape(str(t))}</span>")
            for m in entities.get("monetary_amounts", []):
                entity_badges.append(f"<span style='color:#fbbf24;'>💵 {html.escape(str(m))}</span>")
            for c in entities.get("identification_codes", []):
                entity_badges.append(f"<span style='color:#f87171;'>🏷️ {html.escape(str(c))}</span>")

            badges_html = " &nbsp;|&nbsp; ".join(entity_badges) if entity_badges else "<span style='color:#94a3b8;'>No structured entities detected</span>"

            render_html(
                forensic_card(
                    html.escape(f"{art['artifact_id']} — {art['entity_type']}"),
                    f"""
                    <div style="font-size: 0.86rem; line-height: 1.6;">
                        <div style="margin-bottom: 6px;"><b>SOURCE PATH:</b> <span style="font-family: monospace;">{html.escape(str(art.get('source_path') or ''))}</span></div>
                        <div style="background: rgba(15,23,42,0.8); border: 1px solid rgba(148,163,184,0.15); padding: 8px 12px; border-radius: 6px; margin-bottom: 8px; font-family: monospace; color: #f1f5f9;">
                            {html.escape(str(art.get('extracted_text') or ''))}
                        </div>
                        <div style="font-size: 0.82rem; margin-top: 6px;">
                            <b>EXTRACTED FORENSIC ENTITIES:</b><br/>{badges_html}
                        </div>
                    </div>
                    """,
                    badge_text=art["entity_type"].replace("_", " "),
                    badge_type="cyan",
                )
            )


if __name__ == "__main__":
    render()

