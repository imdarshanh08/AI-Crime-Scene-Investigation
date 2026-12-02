"""Option A — Digital Forensics Examination Workflow (Atom-like progression).

Reuses all six existing TRACE-AI forensic workstations without modifying them:
  1. Forensic Integrity Check (examination / image_forensics / audio_tests)
  2. Acoustic Forensics (acoustic_forensics)
  3. Coverage Analysis (coverage_analyzer)
  4. Investigative Hypothesis Lab (hypothesis_lab)
  5. Forensic Enhancement Studio (enhancement_studio, explicit derivative copy only)
  6. Document & Artifact Forensics (document_forensics)

Enforces controlled protocol progression:
- Validates file availability and acquisition SHA-256 hash.
- Tracks per-protocol state: COMPLETED | FAILED | SKIPPED | UNAVAILABLE | INCONCLUSIVE | NOT_APPLICABLE.
- Refuses overall COMPLETED status when any mandatory protocol fails.
- Never blocks independent valid protocols or non-forensic analysis when a protocol warns/fails.
- Supports independent re-examination of already-registered evidence with immutable history.
"""

from __future__ import annotations

import time
from datetime import datetime
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional

from core import config as _cfg
from services.gatekeeper import gatekeeper
from services.upload_integrity.store import new_record_id, save_examination_record, sha256_file_readonly
from storage import db_manager, forensic_store

ATOM_PROTOCOL_ORDER = [
    ("P1_ACQUISITION_VALIDATION", "Acquisition, Availability & SHA-256 Verification", True, "Gatekeeper / Custody"),
    ("P2_INTEGRITY_WORKSTATION", "Workstation 1 — Forensic Integrity Core", True, "Forensic Integrity Check"),
    ("P3_ACOUSTIC_WORKSTATION", "Workstation 2 — Acoustic Forensics", False, "Acoustic Forensics"),
    ("P4_COVERAGE_WORKSTATION", "Workstation 3 — Camera Coverage & Blind-Spot Audit", False, "Camera Blind-Spots & Gaps"),
    ("P5_DOCUMENT_WORKSTATION", "Workstation 6 — Document & EXIF Artifact Screening", False, "Document & Artifact Forensics"),
    ("P6_HYPOTHESIS_WORKSTATION", "Workstation 4 — Investigative Hypothesis Consistency", False, "Investigative Hypothesis Lab"),
    ("P7_ENHANCEMENT_WORKSTATION", "Workstation 5 — Non-Destructive Enhancement Readiness", False, "Forensic Enhancement Studio"),
]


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
    """Run controlled Atom-like Digital Forensics workflow reusing all 6 workstations."""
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
        "SHA-256 verification confirms file bytes have not changed since acquisition; it does not prove camera-original authenticity.",
        "Any forensic warning or inconclusive stage does not block object detection, transcription, review, or downstream analysis.",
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
    file_available = file_path.is_file() and file_path.stat().st_size > 0
    if not file_available:
        stages.append(_make_stage(
            "P1_ACQUISITION_VALIDATION",
            "Acquisition, Availability & SHA-256 Verification",
            "Gatekeeper / Custody",
            True,
            "FAILED",
            f"Original file is missing or empty on disk ({file_path.name}).",
            {"expected_sha256": expected_sha, "file_exists": file_path.is_file()},
            t0,
        ))
        warnings.append("Mandatory acquisition validation failed: original file is missing or empty.")
    else:
        actual_sha = sha256_file_readonly(file_path)
        hash_matches = (not expected_sha) or (actual_sha.lower() == expected_sha.lower())
        gk_dec = gatekeeper.authorize_operation(source_id, "FORENSIC_EXAMINATION", case_id=case_id, strict_forensic_clearance=False)
        if not hash_matches:
            stages.append(_make_stage(
                "P1_ACQUISITION_VALIDATION",
                "Acquisition, Availability & SHA-256 Verification",
                "Gatekeeper / Custody",
                True,
                "FAILED",
                f"SHA-256 mismatch at acquisition check (expected {expected_sha[:12]}..., got {actual_sha[:12]}...).",
                {"expected_sha256": expected_sha, "actual_sha256": actual_sha, "gatekeeper_state": gk_dec.state},
                t0,
            ))
            warnings.append("SHA-256 differs from intake acquisition hash.")
        else:
            p1_status = "COMPLETED" if gk_dec.allowed else "FAILED"
            p1_summary = (
                f"Acquisition reference confirmed; SHA-256 matched intake ({actual_sha[:16]}...)."
                if gk_dec.allowed
                else f"Gatekeeper blocked examination ({gk_dec.state}): {gk_dec.reason}"
            )
            if not gk_dec.allowed:
                warnings.append(p1_summary)
            stages.append(_make_stage(
                "P1_ACQUISITION_VALIDATION",
                "Acquisition, Availability & SHA-256 Verification",
                "Gatekeeper / Custody",
                True,
                p1_status,
                p1_summary,
                {
                    "expected_sha256": expected_sha,
                    "actual_sha256": actual_sha,
                    "gatekeeper_allowed": gk_dec.allowed,
                    "gatekeeper_state": gk_dec.state,
                },
                t0,
            ))

    def _finish() -> Dict[str, Any]:
        # ------------------------------------------------------------------
        # Atom-like completion gate: mandatory failure blocks COMPLETED status
        # ------------------------------------------------------------------
        mandatory_failed = [s for s in stages if s["mandatory"] and s["status"] == "FAILED"]
        mandatory_inconclusive = [s for s in stages if s["mandatory"] and s["status"] == "INCONCLUSIVE"]
        optional_failed = [s for s in stages if (not s["mandatory"]) and s["status"] == "FAILED"]

        if mandatory_failed:
            overall_status = "FAILED_MANDATORY_PROTOCOL"
        elif mandatory_inconclusive:
            overall_status = "INCONCLUSIVE"
        elif optional_failed:
            overall_status = "COMPLETED_WITH_PROTOCOL_WARNINGS"
        else:
            overall_status = "COMPLETED"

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
            "overall_status": overall_status,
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
            custody_details=f"record={record_id}; outcome={overall_status}; stages={len(stages)}",
        )
        record["report_path"] = str(report_path)
        _emit("Digital Forensics Examination finished.", 1.0)
        return record

    # Gatekeeper refusal (quarantine, wrong case, lifecycle block, or a SHA-256 mismatch, which the Gatekeeper
    # escalates itself) stops the workflow after Protocol 1: no workstation runs on a file the Gatekeeper refused.
    if file_available and not (hash_matches and gk_dec.allowed):
        stages.append(_make_stage(
            "P2_INTEGRITY_WORKSTATION",
            "Workstation 1 — Forensic Integrity Core",
            "Forensic Integrity Check",
            True,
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
    _emit("Protocol 2/7: Running Workstation 1 (Forensic Integrity Core)...", 0.28)
    t0 = time.perf_counter()
    if not file_available:
        stages.append(_make_stage(
            "P2_INTEGRITY_WORKSTATION",
            "Workstation 1 — Forensic Integrity Core",
            "Forensic Integrity Check",
            True,
            "FAILED",
            "Cannot execute Forensic Integrity Core: file unavailable.",
            {},
            t0,
        ))
    else:
        try:
            if modality == "CCTV":
                from services.forensics import examination as FX

                prev = None if reexamine else forensic_store.latest_for_hash(actual_sha or expected_sha)
                if prev and prev.get("status") == "COMPLETED":
                    tests_rows = forensic_store.get_tests(prev["exam_id"])
                    assessment = str(prev.get("assessment") or "INCONCLUSIVE")
                    fx_status = "INCONCLUSIVE" if assessment == "INCONCLUSIVE" else "COMPLETED"
                    stages.append(_make_stage(
                        "P2_INTEGRITY_WORKSTATION",
                        "Workstation 1 — Forensic Integrity Core",
                        "Forensic Integrity Check",
                        True,
                        fx_status,
                        f"Reused completed 11-test video examination {prev['exam_id']} (assessment: {assessment}).",
                        {"exam_id": prev["exam_id"], "assessment": assessment, "test_count": len(tests_rows)},
                        t0,
                    ))
                    if assessment in ("POTENTIAL_TAMPERING", "HIGH_CONCERN", "INCONCLUSIVE"):
                        warnings.append(f"Forensic Integrity Core outcome: {assessment}.")
                else:
                    ex_id = new_record_id("FX")
                    ex_dir = Path(_cfg.OUTPUT_DIR) / "forensics" / ex_id
                    forensic_store.create_examination({
                        "exam_id": ex_id,
                        "batch_id": "",
                        "context": "INVESTIGATE",
                        "context_ref": src.get("camera_id") or source_id,
                        "is_simulation": 0,
                        "file_name": src.get("source_name") or file_path.name,
                        "file_path": str(file_path),
                        "file_size_bytes": file_path.stat().st_size,
                        "sha256_at_intake": expected_sha or actual_sha,
                        "status": "RUNNING",
                        "stage": "Running",
                        "progress": 0.1,
                        "engine_version": FX.ENGINE_VERSION,
                    })
                    res = FX.run_tests(
                        str(file_path),
                        ex_dir,
                        classify_audio=True,
                        verified_recording_start=src.get("recorded_start") or "",
                    )
                    sha_after = FX.sha256_file(str(file_path))
                    h_res, h_stat = FX._hash_test(expected_sha or actual_sha, sha_after, expected_sha or actual_sha)
                    all_fx = [h_res] + list(res.get("tests", []))
                    forensic_store.save_results(
                        ex_id,
                        all_fx,
                        res.get("assessment", "INCONCLUSIVE"),
                        res.get("reason", ""),
                        FX._summary(res),
                        sha_after,
                        h_stat,
                    )
                    assessment = str(res.get("assessment") or "INCONCLUSIVE")
                    fx_status = "INCONCLUSIVE" if assessment == "INCONCLUSIVE" else "COMPLETED"
                    stages.append(_make_stage(
                        "P2_INTEGRITY_WORKSTATION",
                        "Workstation 1 — Forensic Integrity Core",
                        "Forensic Integrity Check",
                        True,
                        fx_status,
                        f"Executed fresh 11-test video examination {ex_id}: {assessment} — {res.get('reason', '')}",
                        {"exam_id": ex_id, "assessment": assessment, "hash_status": h_stat, "test_count": len(all_fx)},
                        t0,
                    ))
                    if assessment in ("POTENTIAL_TAMPERING", "HIGH_CONCERN", "INCONCLUSIVE"):
                        warnings.append(f"Forensic Integrity Core outcome: {assessment}.")
            elif modality == "PHOTO":
                from services.forensics.image_forensics import run_image_forensic_audit

                rep = run_image_forensic_audit(
                    str(file_path),
                    source_id,
                    expected_sha256=expected_sha or actual_sha,
                    investigation_id=case_id,
                )
                stages.append(_make_stage(
                    "P2_INTEGRITY_WORKSTATION",
                    "Workstation 1 — Forensic Integrity Core",
                    "Forensic Integrity Check (Image ELA/EXIF)",
                    True,
                    "COMPLETED",
                    rep.get("summary") or f"Image forensic report {rep.get('report_id')} recorded.",
                    {"report_id": rep.get("report_id"), "ela_mean": rep.get("ela_mean"), "ela_p95": rep.get("ela_p95")},
                    t0,
                ))
            else:
                from services.forensics import audio_tests, probe as fx_probe

                pr = fx_probe.probe(str(file_path))
                if not pr.ok:
                    stages.append(_make_stage(
                        "P2_INTEGRITY_WORKSTATION",
                        "Workstation 1 — Forensic Integrity Core",
                        "Forensic Integrity Check (Container/Stream)",
                        True,
                        "INCONCLUSIVE",
                        pr.error or "Container probe inconclusive.",
                        {},
                        t0,
                    ))
                else:
                    ares, _ = audio_tests.run_audio_test(str(file_path), pr, classify=False)
                    stages.append(_make_stage(
                        "P2_INTEGRITY_WORKSTATION",
                        "Workstation 1 — Forensic Integrity Core",
                        "Forensic Integrity Check (Audio Core)",
                        True,
                        "COMPLETED" if ares.status == "COMPLETED" else "INCONCLUSIVE",
                        ares.summary,
                        ares.metrics,
                        t0,
                    ))
        except Exception as exc:
            stages.append(_make_stage(
                "P2_INTEGRITY_WORKSTATION",
                "Workstation 1 — Forensic Integrity Core",
                "Forensic Integrity Check",
                True,
                "FAILED",
                f"Forensic Integrity Core error: {exc}",
                {},
                t0,
            ))
            warnings.append(f"Mandatory integrity workstation failed: {exc}")

    # ------------------------------------------------------------------
    # Protocol 3: Workstation 2 — Acoustic Forensics
    # ------------------------------------------------------------------
    _emit("Protocol 3/7: Running Workstation 2 (Acoustic Forensics)...", 0.45)
    t0 = time.perf_counter()
    if "P3_ACOUSTIC_WORKSTATION" in skip_set:
        stages.append(_make_stage(
            "P3_ACOUSTIC_WORKSTATION", "Workstation 2 — Acoustic Forensics", "Acoustic Forensics",
            False, "SKIPPED", "Skipped by investigator configuration.", {}, t0,
        ))
    elif modality == "PHOTO" or not file_available:
        stages.append(_make_stage(
            "P3_ACOUSTIC_WORKSTATION", "Workstation 2 — Acoustic Forensics", "Acoustic Forensics",
            False, "NOT_APPLICABLE" if modality == "PHOTO" else "UNAVAILABLE",
            "No audio modality applies to image evidence." if modality == "PHOTO" else "Source file unavailable.",
            {}, t0,
        ))
    else:
        try:
            from services.audio.acoustic_forensics import run_acoustic_forensic_audit

            aud = run_acoustic_forensic_audit(str(file_path), source_id, investigation_id=case_id)
            if not aud.get("has_audio"):
                stages.append(_make_stage(
                    "P3_ACOUSTIC_WORKSTATION", "Workstation 2 — Acoustic Forensics", "Acoustic Forensics",
                    False, "UNAVAILABLE", aud.get("message") or "Recording contains no audio track.", {}, t0,
                ))
            else:
                stages.append(_make_stage(
                    "P3_ACOUSTIC_WORKSTATION", "Workstation 2 — Acoustic Forensics", "Acoustic Forensics",
                    False, "COMPLETED",
                    f"Duration {aud.get('duration_sec', 0)}s; clipping={aud.get('clipping_ratio', 0):.4f}; "
                    f"discontinuities={aud.get('discontinuities', 0)}; events={aud.get('events_detected', 0)}.",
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
            stages.append(_make_stage(
                "P3_ACOUSTIC_WORKSTATION", "Workstation 2 — Acoustic Forensics", "Acoustic Forensics",
                False, "FAILED", f"Acoustic workstation error: {exc}", {}, t0,
            ))

    # ------------------------------------------------------------------
    # Protocol 4: Workstation 3 — Camera Coverage & Blind-Spot Analysis
    # ------------------------------------------------------------------
    _emit("Protocol 4/7: Running Workstation 3 (Coverage Analysis)...", 0.60)
    t0 = time.perf_counter()
    if "P4_COVERAGE_WORKSTATION" in skip_set:
        stages.append(_make_stage(
            "P4_COVERAGE_WORKSTATION", "Workstation 3 — Camera Coverage & Blind-Spot Audit",
            "Camera Blind-Spots & Gaps", False, "SKIPPED", "Skipped by investigator configuration.", {}, t0,
        ))
    elif modality != "CCTV":
        stages.append(_make_stage(
            "P4_COVERAGE_WORKSTATION", "Workstation 3 — Camera Coverage & Blind-Spot Audit",
            "Camera Blind-Spots & Gaps", False, "NOT_APPLICABLE",
            "Camera surveillance coverage applies to CCTV sources only.", {}, t0,
        ))
    else:
        try:
            from services.forensics.coverage_analyzer import run_coverage_gap_audit

            cov = run_coverage_gap_audit(investigation_id=case_id)
            stages.append(_make_stage(
                "P4_COVERAGE_WORKSTATION", "Workstation 3 — Camera Coverage & Blind-Spot Audit",
                "Camera Blind-Spots & Gaps", False, "COMPLETED",
                f"Audited {cov.get('total_sources', 0)} source(s): {cov.get('total_gaps', 0)} coverage/continuity gap(s).",
                {"total_sources": cov.get("total_sources", 0), "total_gaps": cov.get("total_gaps", 0)},
                t0,
            ))
        except Exception as exc:
            stages.append(_make_stage(
                "P4_COVERAGE_WORKSTATION", "Workstation 3 — Camera Coverage & Blind-Spot Audit",
                "Camera Blind-Spots & Gaps", False, "FAILED", f"Coverage workstation error: {exc}", {}, t0,
            ))

    # ------------------------------------------------------------------
    # Protocol 5: Workstation 6 — Document & Artifact EXIF/Layout Forensics
    # ------------------------------------------------------------------
    _emit("Protocol 5/7: Running Workstation 6 (Document & Artifact Forensics)...", 0.72)
    t0 = time.perf_counter()
    if "P5_DOCUMENT_WORKSTATION" in skip_set:
        stages.append(_make_stage(
            "P5_DOCUMENT_WORKSTATION", "Workstation 6 — Document & EXIF Artifact Screening",
            "Document & Artifact Forensics", False, "SKIPPED", "Skipped by investigator configuration.", {}, t0,
        ))
    elif modality == "AUDIO":
        stages.append(_make_stage(
            "P5_DOCUMENT_WORKSTATION", "Workstation 6 — Document & EXIF Artifact Screening",
            "Document & Artifact Forensics", False, "NOT_APPLICABLE",
            "Visual EXIF/layout segmentation does not apply to audio-only evidence.", {}, t0,
        ))
    elif not file_available:
        stages.append(_make_stage(
            "P5_DOCUMENT_WORKSTATION", "Workstation 6 — Document & EXIF Artifact Screening",
            "Document & Artifact Forensics", False, "UNAVAILABLE", "Source file unavailable.", {}, t0,
        ))
    else:
        try:
            from services.forensics.document_forensics import extract_image_exif, segment_text_regions
            from services.forensics.frame_features import extract_frame
            import cv2

            inspect_path = file_path
            temp_frame_path: Optional[Path] = None
            if modality == "CCTV":
                fr = extract_frame(str(file_path), 0.0)
                if fr is not None:
                    doc_dir = Path(_cfg.OUTPUT_DIR) / "upload_examinations" / "_tmp_doc_frames"
                    doc_dir.mkdir(parents=True, exist_ok=True)
                    temp_frame_path = doc_dir / f"{record_id}_frame0.jpg"
                    cv2.imwrite(str(temp_frame_path), fr)
                    inspect_path = temp_frame_path
            if modality == "CCTV" and temp_frame_path is None:
                stages.append(_make_stage(
                    "P5_DOCUMENT_WORKSTATION", "Workstation 6 — Document & EXIF Artifact Screening",
                    "Document & Artifact Forensics", False, "UNAVAILABLE",
                    "No frame decoded for EXIF/layout inspection.", {}, t0,
                ))
            else:
                exif = extract_image_exif(str(inspect_path))
                boxes, _ = segment_text_regions(str(inspect_path))
                stages.append(_make_stage(
                    "P5_DOCUMENT_WORKSTATION", "Workstation 6 — Document & EXIF Artifact Screening",
                    "Document & Artifact Forensics", False, "COMPLETED",
                    f"Extracted {len(exif)} metadata key(s) and segmented {len(boxes)} candidate text region(s) (no OCR run).",
                    {"exif_keys": len(exif), "text_regions": len(boxes)},
                    t0,
                ))
        except Exception as exc:
            stages.append(_make_stage(
                "P5_DOCUMENT_WORKSTATION", "Workstation 6 — Document & EXIF Artifact Screening",
                "Document & Artifact Forensics", False, "FAILED", f"Document workstation error: {exc}", {}, t0,
            ))

    # ------------------------------------------------------------------
    # Protocol 6: Workstation 4 — Investigative Hypothesis Lab Consistency
    # ------------------------------------------------------------------
    _emit("Protocol 6/7: Checking Workstation 4 (Hypothesis Lab)...", 0.84)
    t0 = time.perf_counter()
    if "P6_HYPOTHESIS_WORKSTATION" in skip_set:
        stages.append(_make_stage(
            "P6_HYPOTHESIS_WORKSTATION", "Workstation 4 — Investigative Hypothesis Consistency",
            "Investigative Hypothesis Lab", False, "SKIPPED", "Skipped by investigator configuration.", {}, t0,
        ))
    else:
        try:
            from services.forensics.hypothesis_lab import compute_hypothesis_metrics

            hyps = db_manager.get_hypotheses(investigation_id=case_id)
            if not hyps:
                stages.append(_make_stage(
                    "P6_HYPOTHESIS_WORKSTATION", "Workstation 4 — Investigative Hypothesis Consistency",
                    "Investigative Hypothesis Lab", False, "UNAVAILABLE",
                    "No investigative hypotheses defined for this case yet.", {"hypothesis_count": 0}, t0,
                ))
            else:
                summaries = []
                for h in hyps:
                    ev = db_manager.get_hypothesis_evidence(h["hypothesis_id"])
                    m = compute_hypothesis_metrics(ev)
                    summaries.append({"hypothesis_id": h["hypothesis_id"], "consistency_score": m.get("consistency_score", 0)})
                stages.append(_make_stage(
                    "P6_HYPOTHESIS_WORKSTATION", "Workstation 4 — Investigative Hypothesis Consistency",
                    "Investigative Hypothesis Lab", False, "COMPLETED",
                    f"Evaluated {len(summaries)} case hypothesis record(s) against case evidence.",
                    {"hypothesis_count": len(summaries), "scores": summaries},
                    t0,
                ))
        except Exception as exc:
            stages.append(_make_stage(
                "P6_HYPOTHESIS_WORKSTATION", "Workstation 4 — Investigative Hypothesis Consistency",
                "Investigative Hypothesis Lab", False, "FAILED", f"Hypothesis workstation error: {exc}", {}, t0,
            ))

    # ------------------------------------------------------------------
    # Protocol 7: Workstation 5 — Forensic Enhancement Studio (Derivatives Separate)
    # ------------------------------------------------------------------
    _emit("Protocol 7/7: Checking Workstation 5 (Enhancement Studio)...", 0.95)
    t0 = time.perf_counter()
    if "P7_ENHANCEMENT_WORKSTATION" in skip_set:
        stages.append(_make_stage(
            "P7_ENHANCEMENT_WORKSTATION", "Workstation 5 — Non-Destructive Enhancement Readiness",
            "Forensic Enhancement Studio", False, "SKIPPED", "Skipped by investigator configuration.", {}, t0,
        ))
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
                    "P7_ENHANCEMENT_WORKSTATION", "Workstation 5 — Non-Destructive Enhancement Readiness",
                    "Forensic Enhancement Studio", False, "COMPLETED",
                    f"Generated separate non-destructive derivative {res['enhancement_id']}; original unchanged.",
                    {"enhancement_id": res["enhancement_id"], "enhanced_path": res["enhanced_path"], "derivative_count": len(existing_enh) + 1},
                    t0,
                ))
            else:
                stages.append(_make_stage(
                    "P7_ENHANCEMENT_WORKSTATION", "Workstation 5 — Non-Destructive Enhancement Readiness",
                    "Forensic Enhancement Studio", False, "COMPLETED" if enh_target or existing_enh else "UNAVAILABLE",
                    f"Non-destructive derivative studio ready; {len(existing_enh)} existing derivative(s) for source {source_id}.",
                    {"derivative_count": len(existing_enh), "enhancement_target_available": enh_target is not None},
                    t0,
                ))
        except Exception as exc:
            stages.append(_make_stage(
                "P7_ENHANCEMENT_WORKSTATION", "Workstation 5 — Non-Destructive Enhancement Readiness",
                "Forensic Enhancement Studio", False, "FAILED", f"Enhancement workstation error: {exc}", {}, t0,
            ))

    return _finish()
