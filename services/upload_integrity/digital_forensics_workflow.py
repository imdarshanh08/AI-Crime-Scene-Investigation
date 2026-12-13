"""Option A — Digital Forensics Examination Workflow (Atom-like progression).

Draws on the six TRACE-AI forensic workstations without modifying them. What each protocol actually does:
  P1  Acquisition validation: file present, SHA-256 re-computed and compared with the intake hash, Gatekeeper check.
  P2  Workstation 1 (Forensic Integrity Check): for CCTV, the 11-test video examination. A completed examination of
      the same bytes is reused; an examination already QUEUED/RUNNING is linked (never a second one beside it);
      otherwise one is queued through the shared single-worker examination queue. Photo: image ELA/EXIF audit.
      Audio: container probe + audio core test.
  P3  Workstation 2 (Acoustic Forensics): acoustic audit of the file's audio track.
  P4  Workstation 3 (Coverage): reads the coverage gaps already stored for the case (case-level context). The
      coverage audit itself is NOT re-run here, because it replaces the case's stored gap table.
  P5  Workstation 6 (Document & EXIF): photographs only (EXIF + text-region segmentation of the original, read-only).
      Not applicable to CCTV/audio; no derivative frame is written.
  P6  Workstation 4 (Hypothesis Lab): case-level context only (hypotheses are not specific to one evidence item).
  P7  Workstation 5 (Enhancement Studio): creates a derivative only when explicitly requested; otherwise informational.

Two separate outcomes are reported:
  protocol_status       did the protocols execute (COMPLETED, COMPLETED_WITH_PROTOCOL_WARNINGS,
                        AWAITING_INTEGRITY_EXAMINATION, INCONCLUSIVE, FAILED_MANDATORY_PROTOCOL)
  forensic_assessment   what Workstation 1 found (NO_ANOMALY, POTENTIAL_TAMPERING, HIGH_CONCERN, INCONCLUSIVE,
                        PENDING, NOT_ASSESSED, NOT_RUN). An anomaly is an indicator, not proof; NO_ANOMALY is not
                        proof of authenticity.
`overall_status` is kept equal to protocol_status for older readers.
Per-protocol states: COMPLETED | FAILED | SKIPPED | UNAVAILABLE | INCONCLUSIVE | NOT_APPLICABLE | INFORMATIONAL | PENDING.
"""

from __future__ import annotations

import time
from datetime import datetime
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional

from services.gatekeeper import gatekeeper
from services.upload_integrity.store import new_record_id, save_examination_record, sha256_file_readonly
from storage import db_manager, forensic_store

ATOM_PROTOCOL_ORDER = [
    ("P1_ACQUISITION_VALIDATION", "Acquisition, Availability & SHA-256 Verification", True, "Gatekeeper / Custody"),
    ("P2_INTEGRITY_WORKSTATION", "Workstation 1 — Forensic Integrity Core", True, "Forensic Integrity Check"),
    ("P3_ACOUSTIC_WORKSTATION", "Workstation 2 — Acoustic Forensics", False, "Acoustic Forensics"),
    ("P4_COVERAGE_WORKSTATION", "Workstation 3 — Camera Coverage & Blind-Spot Context", False, "Camera Blind-Spots & Gaps"),
    ("P5_DOCUMENT_WORKSTATION", "Workstation 6 — Document & EXIF Artifact Screening", False, "Document & Artifact Forensics"),
    ("P6_HYPOTHESIS_WORKSTATION", "Workstation 4 — Investigative Hypothesis Context", False, "Investigative Hypothesis Lab"),
    ("P7_ENHANCEMENT_WORKSTATION", "Workstation 5 — Non-Destructive Enhancement", False, "Forensic Enhancement Studio"),
]

FORENSIC_ASSESSMENTS = ("NO_ANOMALY", "POTENTIAL_TAMPERING", "HIGH_CONCERN", "INCONCLUSIVE")
ACTIVE_EXAM_STATES = ("QUEUED", "RUNNING")

ASSESSMENT_LABELS = {
    "NO_ANOMALY": "No anomaly detected (not proof of authenticity)",
    "POTENTIAL_TAMPERING": "Potential tampering indicators (not proof)",
    "HIGH_CONCERN": "High concern (indicators, not proof)",
    "INCONCLUSIVE": "Inconclusive",
    "PENDING": "Pending — integrity examination queued or running",
    "NOT_ASSESSED": "Not assessed — screening only for this evidence type",
    "NOT_RUN": "Not run",
}


def _make_stage(
    protocol_id: str,
    title: str,
    workstation: str,
    mandatory: bool,
    status: str,
    summary: str,
    metrics: Optional[Dict[str, Any]] = None,
    t0: Optional[float] = None,
) -> Dict[str, Any]:
    return {
        "protocol_id": protocol_id,
        "title": title,
        "workstation": workstation,
        "mandatory": bool(mandatory),
        "status": status,
        "summary": summary,
        "metrics": metrics or {},
        "duration_s": round(time.perf_counter() - t0, 3) if t0 is not None else 0.0,
    }


def _find_enhancement_target(src: Dict[str, Any], file_path: Path, modality: str) -> Optional[Path]:
    """Return an image path eligible for non-destructive derivative enhancement, or None."""
    if modality == "PHOTO" and file_path.is_file():
        return file_path
    if modality == "CCTV":
        with db_manager.get_db_connection() as conn:
            rows = conn.execute(
                "SELECT evidence_path FROM observations WHERE source_id = ? AND evidence_path != '' LIMIT 5",
                (src["source_id"],),
            ).fetchall()
        for r in rows:
            p = Path(str(r["evidence_path"]))
            if p.is_file():
                return p
    return None


def _active_exam_for(source_id: str, file_path: Path, sha: str) -> Optional[Dict[str, Any]]:
    """An examination of this source's bytes that is QUEUED or RUNNING, if any (public forensic_store API only)."""
    candidates: List[Dict[str, Any]] = []
    try:
        df = forensic_store.list_examinations(context_ref=source_id, limit=50)
        candidates.extend(df.to_dict("records"))
    except Exception:
        pass
    try:
        by_path = forensic_store.latest_for_path(str(file_path))
        if by_path:
            candidates.append(by_path)
    except Exception:
        pass
    for ex in candidates:
        if str(ex.get("status") or "") in ACTIVE_EXAM_STATES and (
            not sha or str(ex.get("sha256_at_intake") or "").lower() == sha.lower()
        ):
            return forensic_store.get_examination(str(ex["exam_id"])) or ex
    return None


def _queue_exam(src: Dict[str, Any], file_path: Path, expected_sha: str) -> str:
    """Queue one examination through the shared single-worker queue (same call as evidence intake)."""
    from services.forensics import examination as FX

    return FX.submit_file(
        str(file_path), "INVESTIGATE", src["source_id"],
        expected_sha256=expected_sha or None,
        recorded_start=src.get("recorded_start") or "",
    )


def _exam_stage_from_record(exam: Dict[str, Any], t0: float, how: str) -> Dict[str, Any]:
    status = str(exam.get("status") or "")
    exam_id = str(exam.get("exam_id") or "")
    if status == "COMPLETED":
        assessment = str(exam.get("assessment") or "INCONCLUSIVE")
        return _make_stage(
            "P2_INTEGRITY_WORKSTATION", "Workstation 1 — Forensic Integrity Core", "Forensic Integrity Check", True,
            "INCONCLUSIVE" if assessment == "INCONCLUSIVE" else "COMPLETED",
            f"{how} completed 11-test video examination {exam_id} (assessment: {assessment}).",
            {"exam_id": exam_id, "assessment": assessment, "exam_status": status,
             "context_ref": exam.get("context_ref", ""), "hash_status": exam.get("hash_status", "")},
            t0,
        )
    return _make_stage(
        "P2_INTEGRITY_WORKSTATION", "Workstation 1 — Forensic Integrity Core", "Forensic Integrity Check", True,
        "PENDING",
        f"{how} 11-test video examination {exam_id}, currently {status or 'QUEUED'}. No second examination was "
        "started. Its assessment appears in the Forensic integrity check panel when it finishes.",
        {"exam_id": exam_id, "assessment": "PENDING", "exam_status": status or "QUEUED",
         "context_ref": exam.get("context_ref", "")},
        t0,
    )


def run_digital_forensics_workflow(
    source_id: str,
    case_id: str,
    *,
    reexamine: bool = False,
    skip_protocols: Optional[List[str]] = None,
    create_enhancement_derivative: bool = False,
    enhancement_method: str = "LOW_LIGHT",
    actor: str = "Self-declared Investigator",
    progress_cb: Optional[Callable[[str, float], None]] = None,
) -> Dict[str, Any]:
    """Run the controlled Digital Forensics workflow for one registered evidence item.

    reexamine=True queues a fresh 11-test examination for CCTV, unless one is already queued or running (then that
    one is linked instead; there is never a second examination of the same bytes beside it).
    """
    src = db_manager.get_source_by_id(source_id)
    if not src:
        raise ValueError(f"Unknown evidence source '{source_id}'.")
    owner_case = str(src.get("investigation_id") or "").strip()
    if owner_case != str(case_id or "").strip():
        raise ValueError(f"Evidence source '{source_id}' does not belong to investigation '{case_id}'.")

    modality = str(src.get("modality") or "CCTV").upper()
    file_path = Path(str(src.get("file_path") or ""))
    expected_sha = str(src.get("sha256_hash") or "").strip()
    skip_set = {str(x).upper() for x in (skip_protocols or [])}

    record_id = new_record_id("UFD")
    stages: List[Dict[str, Any]] = []
    warnings: List[str] = []
    limitations: List[str] = [
        "A matching SHA-256 confirms the file bytes are unchanged since intake; it does not prove the recording is "
        "camera-original or authentic.",
        "An anomaly is an indicator, not proof of tampering; 'no anomaly detected' is not proof of authenticity.",
        "Any forensic warning or inconclusive stage does not block object detection, transcription, review, or "
        "downstream analysis.",
        "Coverage (P4) and hypothesis (P6) results are case-level context, not findings about this evidence item.",
    ]

    def _emit(label: str, frac: float) -> None:
        if progress_cb is not None:
            progress_cb(label, frac)

    # ------------------------------------------------------------------
    # Protocol 1 (Mandatory): File Availability & Acquisition SHA-256
    # ------------------------------------------------------------------
    _emit("Protocol 1/7: Validating availability & acquisition SHA-256...", 0.10)
    t0 = time.perf_counter()
    actual_sha = ""
    hash_matches = False
    gk_dec = None
    file_available = file_path.is_file() and file_path.stat().st_size > 0
    p1_title = "Acquisition, Availability & SHA-256 Verification"
    if not file_available:
        stages.append(_make_stage(
            "P1_ACQUISITION_VALIDATION", p1_title, "Gatekeeper / Custody", True, "FAILED",
            f"Original file is missing or empty on disk ({file_path.name}).",
            {"expected_sha256": expected_sha, "file_exists": file_path.is_file()}, t0,
        ))
        warnings.append("Mandatory acquisition validation failed: original file is missing or empty.")
    else:
        actual_sha = sha256_file_readonly(file_path)
        hash_matches = bool(expected_sha) and actual_sha.lower() == expected_sha.lower()
        gk_dec = gatekeeper.authorize_operation(source_id, "FORENSIC_EXAMINATION", case_id=case_id,
                                                strict_forensic_clearance=False)
        p1_metrics = {"expected_sha256": expected_sha, "actual_sha256": actual_sha,
                      "gatekeeper_allowed": gk_dec.allowed, "gatekeeper_state": gk_dec.state}
        if not expected_sha:
            stages.append(_make_stage(
                "P1_ACQUISITION_VALIDATION", p1_title, "Gatekeeper / Custody", True, "INCONCLUSIVE",
                f"No intake SHA-256 is registered for this evidence, so the file cannot be compared with its intake "
                f"state (current SHA-256 {actual_sha[:16]}...).",
                p1_metrics, t0,
            ))
            warnings.append("No intake SHA-256 registered: unchanged-since-intake cannot be confirmed.")
        elif not hash_matches:
            stages.append(_make_stage(
                "P1_ACQUISITION_VALIDATION", p1_title, "Gatekeeper / Custody", True, "FAILED",
                f"SHA-256 mismatch at acquisition check (expected {expected_sha[:12]}..., got {actual_sha[:12]}...).",
                p1_metrics, t0,
            ))
            warnings.append("SHA-256 differs from intake acquisition hash.")
        else:
            p1_summary = (
                f"SHA-256 matches the intake hash ({actual_sha[:16]}...): bytes unchanged since intake."
                if gk_dec.allowed
                else f"Gatekeeper blocked examination ({gk_dec.state}): {gk_dec.reason}"
            )
            if not gk_dec.allowed:
                warnings.append(p1_summary)
            stages.append(_make_stage(
                "P1_ACQUISITION_VALIDATION", p1_title, "Gatekeeper / Custody", True,
                "COMPLETED" if gk_dec.allowed else "FAILED", p1_summary, p1_metrics, t0,
            ))

    forensic_assessment = "NOT_RUN"

    def _finish() -> Dict[str, Any]:
        mandatory_failed = [s for s in stages if s["mandatory"] and s["status"] == "FAILED"]
        mandatory_pending = [s for s in stages if s["mandatory"] and s["status"] == "PENDING"]
        mandatory_inconclusive = [s for s in stages if s["mandatory"] and s["status"] == "INCONCLUSIVE"]
        optional_failed = [s for s in stages if (not s["mandatory"]) and s["status"] == "FAILED"]

        if mandatory_failed:
            protocol_status = "FAILED_MANDATORY_PROTOCOL"
        elif mandatory_pending:
            protocol_status = "AWAITING_INTEGRITY_EXAMINATION"
        elif mandatory_inconclusive:
            protocol_status = "INCONCLUSIVE"
        elif optional_failed:
            protocol_status = "COMPLETED_WITH_PROTOCOL_WARNINGS"
        else:
            protocol_status = "COMPLETED"

        p2 = next((s for s in stages if s["protocol_id"] == "P2_INTEGRITY_WORKSTATION"), None)
        linked_exam = str((p2 or {}).get("metrics", {}).get("exam_id") or "")

        record = {
            "record_id": record_id,
            "capability": "DIGITAL_FORENSICS_EXAMINATION",
            "examined_at": datetime.now().isoformat(timespec="seconds"),
            "actor": actor,
            "case_id": case_id,
            "source_id": source_id,
            "source_name": src.get("source_name") or file_path.name,
            "modality": modality,
            "reexamine": bool(reexamine),
            "expected_sha256": expected_sha,
            "actual_sha256": actual_sha,
            "protocol_status": protocol_status,
            "forensic_assessment": forensic_assessment,
            "forensic_assessment_label": ASSESSMENT_LABELS.get(forensic_assessment, forensic_assessment),
            "linked_exam_id": linked_exam,
            "overall_status": protocol_status,
            "non_blocking_notice": "Forensic findings do not block object detection, transcription, or case review.",
            "stages": stages,
            "warnings": warnings,
            "limitations": limitations,
        }
        report_path = save_examination_record(
            case_id=case_id,
            source_id=source_id,
            capability="DIGITAL_FORENSICS_EXAMINATION",
            record=record,
            custody_action="DF_WORKFLOW_REEXAMINED" if reexamine else "DF_WORKFLOW_EXAMINED",
            actor=actor,
            expected_sha256=expected_sha,
            actual_sha256=actual_sha,
            custody_details=(f"record={record_id}; protocol_status={protocol_status}; "
                             f"forensic_assessment={forensic_assessment}; linked_exam={linked_exam or '-'}; "
                             f"stages={len(stages)}"),
        )
        record["report_path"] = str(report_path)
        _emit("Digital Forensics Examination finished.", 1.0)
        return record

    # Gatekeeper refusal (quarantine, wrong case, lifecycle block, or a SHA-256 mismatch, which the Gatekeeper
    # escalates itself) stops the workflow after Protocol 1: no workstation runs on a file the Gatekeeper refused.
    if file_available and (bool(expected_sha) and not hash_matches or not gk_dec.allowed):
        stages.append(_make_stage(
            "P2_INTEGRITY_WORKSTATION", "Workstation 1 — Forensic Integrity Core", "Forensic Integrity Check", True,
            "FAILED",
            f"Not run: the Gatekeeper refused this examination ({gk_dec.state}). Workstations 1-6 were not "
            "executed on this file.",
            {"gatekeeper_allowed": gk_dec.allowed, "gatekeeper_state": gk_dec.state},
            time.perf_counter(),
        ))
        warnings.append("Workstations 1-6 were not run because the Gatekeeper refused the examination.")
        return _finish()

    # ------------------------------------------------------------------
    # Protocol 2 (Mandatory): Workstation 1 — Forensic Integrity Core
    # ------------------------------------------------------------------
    _emit("Protocol 2/7: Workstation 1 (Forensic Integrity Core)...", 0.28)
    t0 = time.perf_counter()
    if not file_available:
        stages.append(_make_stage(
            "P2_INTEGRITY_WORKSTATION", "Workstation 1 — Forensic Integrity Core", "Forensic Integrity Check", True,
            "FAILED", "Cannot execute Forensic Integrity Core: file unavailable.", {}, t0,
        ))
    else:
        try:
            if modality == "CCTV":
                sha_key = expected_sha or actual_sha
                active = _active_exam_for(source_id, file_path, sha_key)
                completed = None if reexamine else forensic_store.latest_for_hash(sha_key)
                if completed:
                    how = "Reused"
                    if str(completed.get("context_ref") or "") not in ("", source_id):
                        how = "Reused (byte-identical file; examination recorded under another reference)"
                    stage = _exam_stage_from_record(completed, t0, how)
                elif active:
                    stage = _exam_stage_from_record(
                        active, t0,
                        "Linked already-queued" if str(active.get("status")) == "QUEUED" else "Linked running")
                    if reexamine:
                        stage["summary"] += " (Fresh re-examination requested; not started because this one is active.)"
                else:
                    ex_id = _queue_exam(src, file_path, expected_sha)
                    queued = forensic_store.get_examination(ex_id) or {"exam_id": ex_id, "status": "QUEUED"}
                    stage = _exam_stage_from_record(queued, t0, "Queued new")
                stages.append(stage)
                forensic_assessment = str(stage["metrics"].get("assessment") or "INCONCLUSIVE")
                if forensic_assessment in ("POTENTIAL_TAMPERING", "HIGH_CONCERN", "INCONCLUSIVE"):
                    warnings.append(f"Forensic Integrity Core assessment: {forensic_assessment} "
                                    "(an indicator for review, not proof).")
            elif modality == "PHOTO":
                from services.forensics.image_forensics import run_image_forensic_audit

                rep = run_image_forensic_audit(
                    str(file_path), source_id, expected_sha256=expected_sha or actual_sha, investigation_id=case_id,
                )
                stages.append(_make_stage(
                    "P2_INTEGRITY_WORKSTATION", "Workstation 1 — Forensic Integrity Core",
                    "Forensic Integrity Check (Image ELA/EXIF)", True, "COMPLETED",
                    (rep.get("summary") or f"Image forensic report {rep.get('report_id')} recorded.")
                    + " ELA is a screening technique; it does not alone prove manipulation.",
                    {"report_id": rep.get("report_id"), "ela_mean": rep.get("ela_mean"), "ela_p95": rep.get("ela_p95"),
                     "assessment": "NOT_ASSESSED"},
                    t0,
                ))
                forensic_assessment = "NOT_ASSESSED"
            else:
                from services.forensics import audio_tests, probe as fx_probe

                pr = fx_probe.probe(str(file_path))
                if not pr.ok:
                    stages.append(_make_stage(
                        "P2_INTEGRITY_WORKSTATION", "Workstation 1 — Forensic Integrity Core",
                        "Forensic Integrity Check (Container/Stream)", True, "INCONCLUSIVE",
                        pr.error or "Container probe inconclusive.", {"assessment": "INCONCLUSIVE"}, t0,
                    ))
                    forensic_assessment = "INCONCLUSIVE"
                else:
                    ares, _ = audio_tests.run_audio_test(str(file_path), pr, classify=False)
                    ok = ares.status == "COMPLETED"
                    stages.append(_make_stage(
                        "P2_INTEGRITY_WORKSTATION", "Workstation 1 — Forensic Integrity Core",
                        "Forensic Integrity Check (Audio Core)", True, "COMPLETED" if ok else "INCONCLUSIVE",
                        ares.summary, {**(ares.metrics or {}), "assessment": "NOT_ASSESSED" if ok else "INCONCLUSIVE"},
                        t0,
                    ))
                    forensic_assessment = "NOT_ASSESSED" if ok else "INCONCLUSIVE"
        except Exception as exc:
            stages.append(_make_stage(
                "P2_INTEGRITY_WORKSTATION", "Workstation 1 — Forensic Integrity Core", "Forensic Integrity Check", True,
                "FAILED", f"Forensic Integrity Core error: {exc}", {}, t0,
            ))
            warnings.append(f"Mandatory integrity workstation failed: {exc}")
            forensic_assessment = "NOT_RUN"

    # ------------------------------------------------------------------
    # Protocol 3: Workstation 2 — Acoustic Forensics
    # ------------------------------------------------------------------
    _emit("Protocol 3/7: Workstation 2 (Acoustic Forensics)...", 0.45)
    t0 = time.perf_counter()
    p3 = ("P3_ACOUSTIC_WORKSTATION", "Workstation 2 — Acoustic Forensics", "Acoustic Forensics")
    if "P3_ACOUSTIC_WORKSTATION" in skip_set:
        stages.append(_make_stage(*p3, False, "SKIPPED", "Skipped by investigator configuration.", {}, t0))
    elif modality == "PHOTO" or not file_available:
        stages.append(_make_stage(
            *p3, False, "NOT_APPLICABLE" if modality == "PHOTO" else "UNAVAILABLE",
            "No audio modality applies to image evidence." if modality == "PHOTO" else "Source file unavailable.",
            {}, t0,
        ))
    else:
        try:
            from services.audio.acoustic_forensics import run_acoustic_forensic_audit

            aud = run_acoustic_forensic_audit(str(file_path), source_id, investigation_id=case_id)
            if not aud.get("has_audio"):
                stages.append(_make_stage(
                    *p3, False, "UNAVAILABLE", aud.get("message") or "Recording contains no audio track.", {}, t0,
                ))
            else:
                stages.append(_make_stage(
                    *p3, False, "COMPLETED",
                    f"Duration {aud.get('duration_sec', 0)}s; clipping={aud.get('clipping_ratio', 0):.4f}; "
                    f"discontinuities={aud.get('discontinuities', 0)}; events={aud.get('events_detected', 0)} "
                    "(event classes are unverified model output).",
                    {
                        "duration_sec": aud.get("duration_sec", 0),
                        "clipping_ratio": aud.get("clipping_ratio", 0),
                        "discontinuities": aud.get("discontinuities", 0),
                        "events_detected": aud.get("events_detected", 0),
                        "waveform_path": aud.get("waveform_path", ""),
                        "spectrogram_path": aud.get("spectrogram_path", ""),
                    },
                    t0,
                ))
        except Exception as exc:
            stages.append(_make_stage(*p3, False, "FAILED", f"Acoustic workstation error: {exc}", {}, t0))

    # ------------------------------------------------------------------
    # Protocol 4: Workstation 3 — Coverage context (read-only; the audit itself is not re-run here)
    # ------------------------------------------------------------------
    _emit("Protocol 4/7: Workstation 3 (Coverage context)...", 0.60)
    t0 = time.perf_counter()
    p4 = ("P4_COVERAGE_WORKSTATION", "Workstation 3 — Camera Coverage & Blind-Spot Context", "Camera Blind-Spots & Gaps")
    if "P4_COVERAGE_WORKSTATION" in skip_set:
        stages.append(_make_stage(*p4, False, "SKIPPED", "Skipped by investigator configuration.", {}, t0))
    elif modality != "CCTV":
        stages.append(_make_stage(*p4, False, "NOT_APPLICABLE",
                                  "Camera surveillance coverage applies to CCTV sources only.", {}, t0))
    else:
        try:
            gaps = db_manager.get_coverage_gaps(investigation_id=case_id)
            cam = str(src.get("camera_id") or "")
            cam_gaps = [g for g in gaps if str(g.get("camera_id") or "") == cam]
            if not gaps:
                stages.append(_make_stage(
                    *p4, False, "UNAVAILABLE",
                    "No coverage audit is stored for this case. Run the Coverage Analysis workstation; it was not "
                    "run here because it rewrites the case's stored coverage gaps.",
                    {"stored_case_gaps": 0}, t0,
                ))
            else:
                stages.append(_make_stage(
                    *p4, False, "INFORMATIONAL",
                    f"Case-level context: {len(gaps)} stored coverage/continuity gap(s) for this case, {len(cam_gaps)} "
                    f"for camera {cam or '-'}. Read from the last Coverage Analysis run; not re-run here.",
                    {"stored_case_gaps": len(gaps), "stored_camera_gaps": len(cam_gaps)}, t0,
                ))
        except Exception as exc:
            stages.append(_make_stage(*p4, False, "FAILED", f"Coverage context error: {exc}", {}, t0))

    # ------------------------------------------------------------------
    # Protocol 5: Workstation 6 — Document & EXIF screening (photographs only; read-only on the original)
    # ------------------------------------------------------------------
    _emit("Protocol 5/7: Workstation 6 (Document & Artifact Forensics)...", 0.72)
    t0 = time.perf_counter()
    p5 = ("P5_DOCUMENT_WORKSTATION", "Workstation 6 — Document & EXIF Artifact Screening", "Document & Artifact Forensics")
    if "P5_DOCUMENT_WORKSTATION" in skip_set:
        stages.append(_make_stage(*p5, False, "SKIPPED", "Skipped by investigator configuration.", {}, t0))
    elif modality != "PHOTO":
        stages.append(_make_stage(
            *p5, False, "NOT_APPLICABLE",
            "EXIF/document screening applies to photographs and documents. Video container metadata is covered by "
            "Workstation 1 and Option B; no frame derivative is written for this protocol.",
            {}, t0,
        ))
    elif not file_available:
        stages.append(_make_stage(*p5, False, "UNAVAILABLE", "Source file unavailable.", {}, t0))
    else:
        try:
            from services.forensics.document_forensics import extract_image_exif, segment_text_regions

            exif = extract_image_exif(str(file_path))
            boxes, _ = segment_text_regions(str(file_path))
            stages.append(_make_stage(
                *p5, False, "COMPLETED",
                f"Read {len(exif)} metadata key(s) from the original photograph and segmented {len(boxes)} candidate "
                "text region(s) (no OCR run).",
                {"exif_keys": len(exif), "text_regions": len(boxes)}, t0,
            ))
        except Exception as exc:
            stages.append(_make_stage(*p5, False, "FAILED", f"Document workstation error: {exc}", {}, t0))

    # ------------------------------------------------------------------
    # Protocol 6: Workstation 4 — Hypothesis Lab context (case-level)
    # ------------------------------------------------------------------
    _emit("Protocol 6/7: Workstation 4 (Hypothesis Lab context)...", 0.84)
    t0 = time.perf_counter()
    p6 = ("P6_HYPOTHESIS_WORKSTATION", "Workstation 4 — Investigative Hypothesis Context", "Investigative Hypothesis Lab")
    if "P6_HYPOTHESIS_WORKSTATION" in skip_set:
        stages.append(_make_stage(*p6, False, "SKIPPED", "Skipped by investigator configuration.", {}, t0))
    else:
        try:
            from services.forensics.hypothesis_lab import compute_hypothesis_metrics

            hyps = db_manager.get_hypotheses(investigation_id=case_id)
            if not hyps:
                stages.append(_make_stage(*p6, False, "UNAVAILABLE",
                                          "No investigative hypotheses defined for this case yet.",
                                          {"hypothesis_count": 0}, t0))
            else:
                summaries = []
                for h in hyps:
                    ev = db_manager.get_hypothesis_evidence(h["hypothesis_id"])
                    m = compute_hypothesis_metrics(ev)
                    summaries.append({"hypothesis_id": h["hypothesis_id"],
                                      "consistency_score": m.get("consistency_score", 0)})
                stages.append(_make_stage(
                    *p6, False, "INFORMATIONAL",
                    f"Case-level context: {len(summaries)} hypothesis record(s) in this case (not specific to this "
                    "evidence item; hypotheses are HYPOTHETICAL until supported).",
                    {"hypothesis_count": len(summaries), "scores": summaries}, t0,
                ))
        except Exception as exc:
            stages.append(_make_stage(*p6, False, "FAILED", f"Hypothesis context error: {exc}", {}, t0))

    # ------------------------------------------------------------------
    # Protocol 7: Workstation 5 — Enhancement Studio (derivative only on request)
    # ------------------------------------------------------------------
    _emit("Protocol 7/7: Workstation 5 (Enhancement Studio)...", 0.95)
    t0 = time.perf_counter()
    p7 = ("P7_ENHANCEMENT_WORKSTATION", "Workstation 5 — Non-Destructive Enhancement", "Forensic Enhancement Studio")
    if "P7_ENHANCEMENT_WORKSTATION" in skip_set:
        stages.append(_make_stage(*p7, False, "SKIPPED", "Skipped by investigator configuration.", {}, t0))
    else:
        try:
            from services.forensics import enhancement_studio as ES

            existing_enh = [
                e for e in db_manager.get_enhanced_media(investigation_id=case_id)
                if e.get("original_source_id") == source_id
            ]
            enh_target = _find_enhancement_target(src, file_path, modality)
            if create_enhancement_derivative and enh_target is not None:
                res = ES.apply_forensic_enhancement(
                    source_id=source_id,
                    source_path=str(enh_target),
                    method=enhancement_method,
                    notes=f"Non-destructive upload workflow derivative ({record_id})",
                    investigation_id=case_id,
                )
                stages.append(_make_stage(
                    *p7, False, "COMPLETED",
                    f"Generated separate non-destructive derivative {res['enhancement_id']}; original unchanged.",
                    {"enhancement_id": res["enhancement_id"], "enhanced_path": res["enhanced_path"],
                     "derivative_count": len(existing_enh) + 1},
                    t0,
                ))
            elif create_enhancement_derivative:
                stages.append(_make_stage(
                    *p7, False, "UNAVAILABLE",
                    "A derivative was requested but no eligible image exists (CCTV needs a stored evidence frame).",
                    {"derivative_count": len(existing_enh)}, t0,
                ))
            else:
                stages.append(_make_stage(
                    *p7, False, "INFORMATIONAL",
                    f"No derivative requested; {len(existing_enh)} existing derivative(s) for this source.",
                    {"derivative_count": len(existing_enh), "enhancement_target_available": enh_target is not None},
                    t0,
                ))
        except Exception as exc:
            stages.append(_make_stage(*p7, False, "FAILED", f"Enhancement workstation error: {exc}", {}, t0))

    return _finish()
