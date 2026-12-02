"""Forensic integrity reports (individual video and combined batch), ReportLab PDF.

Report contents follow the examination exactly; nothing is summarised beyond the
recorded test results, and the limitations section is always included.
"""

from __future__ import annotations

from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List

from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import mm
from reportlab.platypus import Image, PageBreak, Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle

from core.config import REPORTS_DIR
from services.forensics.findings import ASSESSMENT_LABELS, ASSESSMENT_MEANING, TEST_TITLES, fmt_time
from services.reports.report_generator import esc
from storage import forensic_store as store

LIMITATIONS = [
    "No anomaly detected does not prove a video is authentic; it means none of the implemented tests found an indicator.",
    "Indicators are consistent with editing but each has innocent explanations (recording pauses, packet loss, "
    "scene changes, export/forwarding). They direct examination; they are not proof.",
    "Manipulations that leave no temporal, encoding or visual-continuity trace (e.g. careful pixel edits inside "
    "frames, or deletions in still scenes followed by re-encoding) can go undetected.",
    "File metadata (creation time, encoder) is self-reported by the file and can be altered; it is not verified "
    "recording time.",
    "Sound-event labels come from a general-purpose classifier (PANNs CNN14, AudioSet) and are unverified.",
    "SHA-256 shows the file has not changed since it was hashed at intake; it says nothing about earlier history.",
]

_ss = getSampleStyleSheet()
H1 = ParagraphStyle("H1", parent=_ss["Heading1"], fontSize=16, leading=20, textColor=colors.HexColor("#0f172a"))
H2 = ParagraphStyle("H2", parent=_ss["Heading2"], fontSize=11.5, leading=15, textColor=colors.HexColor("#1e3a8a"),
                    spaceBefore=10, spaceAfter=4)
BODY = ParagraphStyle("B", parent=_ss["Normal"], fontSize=8.8, leading=12)
SMALL = ParagraphStyle("S", parent=_ss["Normal"], fontSize=7.5, leading=10, textColor=colors.HexColor("#475569"))
CELL = ParagraphStyle("C", parent=_ss["Normal"], fontSize=7.6, leading=10)
HEAD = ParagraphStyle("HD", parent=CELL, textColor=colors.white, fontName="Helvetica-Bold")
OUTCOME_COLOUR = {"NO_ANOMALY": "#15803d", "POTENTIAL_TAMPERING": "#b45309", "HIGH_CONCERN": "#b91c1c",
                  "INCONCLUSIVE": "#475569"}


def _table(header: List[str], rows: List[List[Any]], widths: List[float]) -> Table:
    data = [[Paragraph(esc(h), HEAD) for h in header]]
    data += [[c if isinstance(c, Paragraph) else Paragraph(esc(c), CELL) for c in r] for r in rows]
    t = Table(data, colWidths=widths, repeatRows=1)
    t.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#1e293b")),
        ("VALIGN", (0, 0), (-1, -1), "TOP"),
        ("GRID", (0, 0), (-1, -1), 0.4, colors.HexColor("#e2e8f0")),
        ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#f8fafc")]),
        ("PADDING", (0, 0), (-1, -1), 3.5),
    ]))
    return t


def _footer(title: str):
    stamp = datetime.now().strftime("%d-%b-%Y %H:%M")

    def draw(canvas, doc):
        canvas.saveState()
        canvas.setFont("Helvetica", 7)
        canvas.setFillColor(colors.HexColor("#64748b"))
        canvas.drawString(15 * mm, 9 * mm, f"{title[:70]} | generated {stamp} | automated assessment, requires examiner review")
        canvas.drawRightString(A4[0] - 15 * mm, 9 * mm, f"Page {doc.page}")
        canvas.restoreState()
    return draw


def _outcome_banner(ex: Dict[str, Any]) -> Table:
    outcome = ex.get("assessment") or "INCONCLUSIVE"
    label = ASSESSMENT_LABELS.get(outcome, outcome).upper()
    text = f"<b>{esc(label)}</b><br/>{esc(ASSESSMENT_MEANING.get(outcome, ''))}<br/><i>{esc(ex.get('assessment_reason') or '')}</i>"
    banner_bg = OUTCOME_COLOUR.get(outcome, "#475569")
    if ex.get("hash_status") == "MISMATCH":
        banner_bg = "#b91c1c"
        text = ("<b>FILE INTEGRITY MISMATCH — QUARANTINED / RESTRICTED</b><br/>"
                "File differs from its previously hashed version. Do not treat as unmodified original evidence. "
                "This integrity failure is independent of the indicator assessment below.<br/><br/>" + text)
    t = Table([[Paragraph(text, ParagraphStyle("o", parent=BODY, textColor=colors.white, fontSize=9.5, leading=13))]],
              colWidths=[180 * mm])
    t.setStyle(TableStyle([("BACKGROUND", (0, 0), (-1, -1), colors.HexColor(banner_bg)),
                           ("PADDING", (0, 0), (-1, -1), 8)]))
    return t


def _exam_story(exam_id: str) -> List[Any]:
    ex = store.get_examination(exam_id)
    tests = {t["test_key"]: t for t in store.get_tests(exam_id)}
    findings = store.get_findings(exam_id)
    story: List[Any] = [Paragraph(f"Forensic integrity report: {esc(ex['file_name'])}", H1),
                        Paragraph(f"Examination {esc(exam_id)} | {esc(ex['context'])}"
                                  f"{' (simulation)' if ex['is_simulation'] else ''} | engine {esc(ex['engine_version'])} | "
                                  f"finished {esc(ex.get('finished_at') or '-')}", SMALL), Spacer(1, 4 * mm),
                        _outcome_banner(ex)]

    def section(title: str):
        story.append(Paragraph(esc(title), H2))

    meta = tests.get("T02_metadata", {}).get("metrics", {})
    section("1. Video information")
    story.append(_table(["Field", "Value"], [
        ["File", ex["file_name"]], ["Size", f"{(ex.get('file_size_bytes') or 0) / 1024 ** 2:.2f} MB"],
        ["Format / codec", f"{meta.get('format', '-')} / {meta.get('video_codec', '-')}"],
        ["Resolution / frame rate", f"{meta.get('resolution', '-')} @ {meta.get('average_frame_rate') or '-'} fps"],
        ["Duration", f"{(meta.get('duration_s') or 0):.2f} s"], ["Audio", str(meta.get("audio") or "none")],
    ], [45 * mm, 135 * mm]))
    section("2. SHA-256 hash")
    h = tests.get("T01_hash", {}).get("metrics", {})
    story.append(_table(["Item", "Value"], [
        ["At intake (before analysis)", ex["sha256_at_intake"]], ["After analysis", h.get("sha256_after_analysis", "-")],
        ["Status", ex.get("hash_status") or "-"],
        ["Meaning", "Proves the file is unchanged since intake, not that it was genuine before upload."]],
        [45 * mm, 135 * mm]))
    section("3. Metadata examination")
    story.append(_table(["Field", "Reported by file"], [
        ["Reported creation time", meta.get("reported_creation_time") or "none"],
        ["Encoder tag", meta.get("encoder_tag") or "none"], ["Filesystem modified", meta.get("filesystem_modified", "-")],
        ["Verified recording start", meta.get("verified_recording_start", "not provided")]], [45 * mm, 135 * mm]))
    story.append(Paragraph("Metadata is self-reported by the file; only an investigator-verified start time is recording time.", SMALL))

    order = [("4. Frame continuity", "T03_continuity"), ("5. Duplicate frames", "T04_duplicates"),
             ("6. Timestamp examination", "T05_timestamps"), ("7. Compression examination", "T06_compression"),
             ("8. Tampering indicators", "T07_tampering"), ("9. Audio examination", "T08_audio"),
             ("10. Audio-video synchronisation", "T09_av_sync"), ("Coverage and evidence gaps", "T11_coverage")]
    for title, key in order:
        section(title)
        t = tests.get(key)
        if not t:
            story.append(Paragraph("Not run.", BODY))
            continue
        story.append(Paragraph(f"<b>{esc(t['status'])}</b>: {esc(t['summary'])}", BODY))
        f = findings[(findings["test_key"] == key) & (findings["strength"] != "info")] if not findings.empty else findings
        if not f.empty:
            story.append(Spacer(1, 1.5 * mm))
            story.append(_table(["Time", "Indicator", "Strength", "Measured / threshold", "Explanation"],
                                [[f"{fmt_time(r.t_start)}-{fmt_time(r.t_end)}", r.kind, r.strength,
                                  f"{r.metric_name} {r.metric_value} / {r.threshold}", r.explanation[:300]]
                                 for r in f.itertuples()],
                                [24 * mm, 32 * mm, 16 * mm, 30 * mm, 78 * mm]))
        if key == "T08_audio":
            spec = (t.get("metrics") or {}).get("spectrogram")
            if spec and Path(spec).is_file():
                story.append(Spacer(1, 2 * mm))
                story.append(Image(spec, width=170 * mm, height=55 * mm, kind="proportional"))
            events = findings[findings["kind"].str.startswith("SOUND_EVENT")] if not findings.empty else findings
            if not events.empty:
                story.append(_table(["Time", "Candidate event (unverified)", "Probability"],
                                    [[f"{fmt_time(r.t_start)}-{fmt_time(r.t_end)}", r.kind.replace("SOUND_EVENT_", "").lower(),
                                      r.metric_value] for r in events.itertuples()], [40 * mm, 100 * mm, 40 * mm]))

    section("11. Suspicious timestamps")
    sus = findings[findings["strength"].isin(["moderate", "strong"])] if not findings.empty else findings
    if sus.empty:
        story.append(Paragraph("None.", BODY))
    else:
        story.append(_table(["From", "To", "Test", "Indicator", "Strength"],
                            [[fmt_time(r.t_start), fmt_time(r.t_end), TEST_TITLES.get(r.test_key, r.test_key), r.kind,
                              r.strength] for r in sus.itertuples()], [22 * mm, 22 * mm, 60 * mm, 50 * mm, 26 * mm]))
    section("12. Relevant extracted frames (before / at / after)")
    imgs = [r for r in sus.itertuples() if r.image_path and Path(r.image_path).is_file()] if not sus.empty else []
    for r in imgs[:6]:
        story.append(Paragraph(f"{esc(r.kind)} at {fmt_time(r.t_start)}", SMALL))
        story.append(Image(r.image_path, width=175 * mm, height=40 * mm, kind="proportional"))
    if not imgs:
        story.append(Paragraph("No review frames (no suspicious findings with a timestamp).", BODY))
    section("13. Forensic limitations")
    for line in LIMITATIONS:
        story.append(Paragraph(f"- {esc(line)}", BODY))
    section("14. Final automated assessment")
    story.append(Paragraph(f"<b>{esc(ASSESSMENT_LABELS.get(ex.get('assessment'), ex.get('assessment') or '-'))}</b>: "
                           f"{esc(ex.get('assessment_reason') or '')}", BODY))
    section("15. Investigator comments and review status")
    story.append(_table(["Review status", "Notes", "Reviewed at"],
                        [[ex.get("review_status") or "Pending", ex.get("reviewer_notes") or "-", ex.get("reviewed_at") or "-"]],
                        [35 * mm, 110 * mm, 35 * mm]))
    if ex.get("error"):
        story.append(Paragraph(f"Examination error: {esc(ex['error'])}", SMALL))
    return story


def exam_pdf(exam_id: str) -> str:
    ex = store.get_examination(exam_id)
    out = REPORTS_DIR / f"Forensic_Integrity_{exam_id}.pdf"
    doc = SimpleDocTemplate(str(out), pagesize=A4, leftMargin=15 * mm, rightMargin=15 * mm, topMargin=15 * mm,
                            bottomMargin=16 * mm)
    doc.build(_exam_story(exam_id), onFirstPage=_footer(ex["file_name"]), onLaterPages=_footer(ex["file_name"]))
    return str(out)


def batch_pdf(batch_id: str) -> str:
    exams = store.list_examinations(batch_id=batch_id)
    out = REPORTS_DIR / f"Forensic_Batch_{batch_id}.pdf"
    doc = SimpleDocTemplate(str(out), pagesize=A4, leftMargin=15 * mm, rightMargin=15 * mm, topMargin=15 * mm,
                            bottomMargin=16 * mm)
    counts = exams["assessment"].value_counts().to_dict() if not exams.empty else {}
    failed = []
    for r in exams.itertuples():
        for t in store.get_tests(r.exam_id):
            if t["status"] in ("FAILED", "SKIPPED", "INCONCLUSIVE"):
                failed.append([r.file_name, TEST_TITLES.get(t["test_key"], t["test_key"]), t["status"], t["summary"][:160]])
    story: List[Any] = [
        Paragraph(f"Combined forensic examination report: {esc(batch_id)}", H1), Spacer(1, 3 * mm),
        _table(["Measure", "Count"], [
            ["Uploaded videos", len(exams)], ["Examined (completed)", int((exams["status"] == "COMPLETED").sum()) if len(exams) else 0],
            ["No anomaly detected", counts.get("NO_ANOMALY", 0)], ["Potential tampering detected", counts.get("POTENTIAL_TAMPERING", 0)],
            ["High forensic concern", counts.get("HIGH_CONCERN", 0)], ["Inconclusive", counts.get("INCONCLUSIVE", 0)],
            ["File integrity mismatches", int((exams["hash_status"] == "MISMATCH").sum()) if len(exams) else 0],
        ], [90 * mm, 90 * mm]),
        Paragraph("Individual results", H2),
        _table(["Video", "Result", "Anomalies", "SHA-256 (intake)", "Individual report"],
               [[r.file_name, ASSESSMENT_LABELS.get(r.assessment, r.assessment or r.status), r.findings_count,
                 r.sha256_at_intake[:24] + "...", f"Forensic_Integrity_{r.exam_id}.pdf"] for r in exams.itertuples()],
               [45 * mm, 38 * mm, 18 * mm, 40 * mm, 39 * mm]),
        Paragraph("Failed, skipped or inconclusive tests", H2),
        _table(["Video", "Test", "Status", "Reason"], failed, [40 * mm, 45 * mm, 22 * mm, 73 * mm]) if failed
        else Paragraph("None.", BODY),
        Paragraph("Limitations", H2),
    ] + [Paragraph(f"- {esc(x)}", BODY) for x in LIMITATIONS]
    for r in exams.itertuples():
        if r.status == "COMPLETED":
            story += [PageBreak()] + _exam_story(r.exam_id)
    doc.build(story, onFirstPage=_footer(batch_id), onLaterPages=_footer(batch_id))
    return str(out)
