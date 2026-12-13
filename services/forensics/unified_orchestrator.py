"""Unified Digital Forensics Examination Orchestrator.

Routes Video (CCTV), Photo, Audio, and Document evidence through one central
orchestrator with controlled test statuses:
    PASS | FAIL | WARNING | NOT APPLICABLE | NOT EXECUTED | PENDING
and updates Evidence Gatekeeper lifecycle states accordingly.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Optional

from services.gatekeeper.gatekeeper import (
    authorize_operation,
    compute_sha256,
    create_job,
    complete_job,
    fail_job,
    record_custody_event,
    register_evidence_lifecycle,
    transition_lifecycle,
)
from storage import db_manager

CONTROLLED_STATUSES = (
    "PASS",
    "FAIL",
    "WARNING",
    "NOT APPLICABLE",
    "NOT EXECUTED",
    "PENDING",
)


_SIGNIFICANT_STRENGTHS = ("moderate", "strong")


def _significant_count(findings) -> int:
    """Moderate or strong findings: the same rule the examination uses for its own assessment."""
    return sum(1 for f in findings or [] if str(getattr(f, "strength", "") or "").lower() in _SIGNIFICANT_STRENGTHS)


def _map_video_status(raw_status: str, significant_findings: int = 0) -> str:
    """Map a video test's stored status to the gatekeeper vocabulary.

    A completed test is a WARNING only when it produced a moderate or strong finding. The
    summary text is not inspected: wording such as "0 suspicious findings" is not a warning,
    and a real finding is not hidden by neutral wording.
    """
    s = (raw_status or "").upper()
    if s in ("NOT_APPLICABLE", "NOT APPLICABLE", "N/A"):
        return "NOT APPLICABLE"
    if s in ("FAILED", "ERROR", "MISMATCH"):
        return "FAIL"
    if s in ("INCONCLUSIVE", "WARNING", "WARN"):
        return "WARNING"
    if s in ("PENDING", "QUEUED", "RUNNING"):
        return "PENDING"
    if s in ("NOT_EXECUTED", "SKIPPED"):
        return "NOT EXECUTED"
    return "WARNING" if significant_findings > 0 else "PASS"


def run_unified_forensic_examination(
    source_id: str,
    actor: str = "DigitalForensicsOrchestrator",
    force_reexamine: bool = True,
) -> Dict[str, Any]:
    """Execute modality-appropriate forensic checks for a registered evidence item."""
    src = db_manager.get_source_by_id(source_id)
    if not src:
        raise ValueError(f"Evidence source not found: {source_id}")

    case_id = (src.get("investigation_id") or "").strip()
    if not case_id:
        # Never file custody or lifecycle records under a default investigation.
        raise ValueError(f"Evidence source {source_id} is not assigned to an investigation.")
    modality = (src.get("modality") or "CCTV").upper()
    file_path = Path(src.get("file_path") or "")

    dec = authorize_operation(source_id, "FORENSIC_EXAMINATION", case_id=case_id, strict_forensic_clearance=False)
    if not dec.allowed:
        return {
            "source_id": source_id,
            "case_id": case_id,
            "modality": modality,
            "overall_status": "FAIL",
            "gatekeeper_state": dec.state,
            "reason": dec.reason,
            "tests": [
                {
                    "test_key": "DF_HASH_GATE",
                    "title": "Evidence Integrity & Gatekeeper Check",
                    "status": "FAIL",
                    "summary": dec.reason,
                    "metrics": dec.details,
                }
            ],
            "limitations": ["Forensic examination halted because file validation/integrity failed."],
        }

    job_id = create_job(case_id, "FORENSIC_EXAMINATION", source_id=source_id, payload={"modality": modality})
    try:
        try:
            transition_lifecycle(source_id, "EXAMINING", f"Unified forensic examination ({modality})")
        except ValueError:
            register_evidence_lifecycle(source_id, case_id, src.get("sha256_hash") or "", "EXAMINING", "Unified forensic exam")

        actual_sha = compute_sha256(file_path)
        expected_sha = src.get("sha256_hash") or actual_sha
        hash_ok = actual_sha.lower() == expected_sha.lower()

        tests: List[Dict[str, Any]] = [
            {
                "test_key": "DF01_SHA256",
                "title": "SHA-256 Cryptographic Integrity",
                "status": "PASS" if hash_ok else "FAIL",
                "summary": f"SHA-256 verified ({actual_sha[:16]}...)" if hash_ok else "SHA-256 mismatch detected",
                "metrics": {"expected": expected_sha, "actual": actual_sha},
            }
        ]
        limitations: List[str] = []

        if modality == "CCTV":
            from datetime import datetime
            import uuid
            from core.config import OUTPUT_DIR
            from services.forensics import examination
            from storage import forensic_store

            prev = None if force_reexamine else forensic_store.latest_for_hash(expected_sha)
            exam_id_created: Optional[str] = None
            if prev and prev.get("status") == "COMPLETED":
                exam_id_created = prev["exam_id"]
                raw_tests = forensic_store.get_tests(prev["exam_id"])
                stored = forensic_store.get_findings(prev["exam_id"])
                significant = (stored[stored["strength"].astype(str).str.lower().isin(_SIGNIFICANT_STRENGTHS)]
                               .groupby("test_key").size().to_dict() if not stored.empty else {})
                for row in raw_tests:
                    tests.append(
                        {
                            "test_key": row["test_key"],
                            "title": row["title"],
                            "status": _map_video_status(row["status"], int(significant.get(row["test_key"], 0))),
                            "summary": row["summary"],
                            "metrics": {"raw_status": row["status"], "duration_s": row["duration_s"]},
                        }
                    )
                limitations.append(
                    f"Video examination assessment: {prev.get('assessment', 'UNKNOWN')} ({prev.get('assessment_reason', '')})."
                )
            else:
                exam_id_created = f"FX-{datetime.now().strftime('%Y%m%d%H%M%S')}-{uuid.uuid4().hex[:6].upper()}"
                exam_dir = OUTPUT_DIR / "forensics" / exam_id_created
                forensic_store.create_examination({
                    "exam_id": exam_id_created,
                    "batch_id": "",
                    "context": "INVESTIGATE",
                    "context_ref": src.get("camera_id") or source_id,
                    "is_simulation": 0,
                    "file_name": src.get("source_name") or file_path.name,
                    "file_path": str(file_path),
                    "file_size_bytes": file_path.stat().st_size,
                    "sha256_at_intake": expected_sha,
                    "status": "RUNNING",
                    "stage": "Running",
                    "progress": 0.1,
                    "engine_version": examination.ENGINE_VERSION,
                })
                res = examination.run_tests(
                    str(file_path),
                    exam_dir,
                    classify_audio=True,
                    verified_recording_start=src.get("recorded_start") or "",
                )
                sha_after = examination.sha256_file(str(file_path))
                hash_res, hash_stat = examination._hash_test(expected_sha, sha_after, expected_sha)
                all_fx_tests = [hash_res] + list(res.get("tests", []))
                forensic_store.save_results(
                    exam_id_created,
                    all_fx_tests,
                    res.get("assessment", "INCONCLUSIVE"),
                    res.get("reason", ""),
                    examination._summary(res),
                    sha_after,
                    hash_stat,
                )
                for t in res.get("tests", []):
                    tests.append(
                        {
                            "test_key": t.test_key,
                            "title": t.title,
                            "status": _map_video_status(t.status, _significant_count(t.findings)),
                            "summary": t.summary,
                            "metrics": {"raw_status": t.status, "duration_s": t.duration_s},
                        }
                    )
                limitations.append(
                    f"Video examination assessment: {res.get('assessment', 'UNKNOWN')} ({res.get('reason', '')})."
                )

            # Orchestrate standalone video/case forensic modules
            try:
                from services.forensics.authenticity import run_authenticity_audit
                auth_rep = run_authenticity_audit(str(file_path), source_id=source_id, expected_sha256=expected_sha)
                anom_cnt = int(auth_rep.get("total_anomalies", 0) or 0)
                tests.append({
                    "test_key": "DF_AUTH_SCREEN",
                    "title": "Container & Frame Authenticity Audit",
                    "status": "WARNING" if anom_cnt > 0 else "PASS",
                    "summary": (f"{auth_rep.get('status_label') or auth_rep.get('status')}: {anom_cnt} moderate or "
                                f"strong finding(s). No anomaly does not prove that a recording is genuine."),
                    "metrics": {"report_id": auth_rep.get("report_id"), "anomalies": anom_cnt},
                })
            except Exception as auth_exc:
                tests.append({
                    "test_key": "DF_AUTH_SCREEN",
                    "title": "Container & Frame Authenticity Audit",
                    "status": "WARNING",
                    "summary": f"Authenticity screening warning: {auth_exc}",
                    "metrics": {},
                })

            try:
                from services.forensics.frame_examiner import get_frame
                kf = get_frame(str(file_path), 0.0)
                tests.append({
                    "test_key": "DF_FRAME_EXAMINER",
                    "title": "Read-Only Keyframe Extraction",
                    "status": "PASS" if kf is not None else "WARNING",
                    "summary": "Keyframe 0.0s decoded for non-destructive inspection" if kf is not None else "Unable to decode keyframe 0.0s",
                    "metrics": {"shape": list(kf.shape) if kf is not None else []},
                })
            except Exception as fe_exc:
                tests.append({
                    "test_key": "DF_FRAME_EXAMINER",
                    "title": "Read-Only Keyframe Extraction",
                    "status": "WARNING",
                    "summary": f"Frame examiner warning: {fe_exc}",
                    "metrics": {},
                })

            try:
                from services.forensics.coverage_analyzer import run_coverage_gap_audit
                cov = run_coverage_gap_audit(investigation_id=case_id)
                gap_cnt = int(cov.get("total_gaps", cov.get("gaps_detected", 0)) or 0)
                tests.append({
                    "test_key": "DF_COVERAGE_GAP",
                    "title": "Case Camera Coverage Continuity",
                    "status": "WARNING" if gap_cnt > 0 else "PASS",
                    "summary": f"Coverage gaps detected in case {case_id}: {gap_cnt}",
                    "metrics": {"gaps_detected": gap_cnt},
                })
            except Exception as cov_exc:
                tests.append({
                    "test_key": "DF_COVERAGE_GAP",
                    "title": "Case Camera Coverage Continuity",
                    "status": "WARNING",
                    "summary": f"Coverage gap check warning: {cov_exc}",
                    "metrics": {},
                })

            try:
                from services.forensics.report import exam_pdf
                pdf_ready = callable(exam_pdf) and bool(exam_id_created)
                tests.append({
                    "test_key": "DF_FORENSIC_REPORT",
                    "title": "Forensic Examination Report Readiness",
                    "status": "PASS" if pdf_ready else "NOT EXECUTED",
                    "summary": f"Examination {exam_id_created} ready for PDF export" if pdf_ready else "No exam_id available",
                    "metrics": {"exam_id": exam_id_created},
                })
            except Exception:
                tests.append({
                    "test_key": "DF_FORENSIC_REPORT",
                    "title": "Forensic Examination Report Readiness",
                    "status": "NOT EXECUTED",
                    "summary": "Report exporter not executed",
                    "metrics": {},
                })

        elif modality == "PHOTO":
            from services.forensics.image_forensics import run_image_forensic_audit

            rep = run_image_forensic_audit(
                str(file_path),
                source_id=source_id,
                expected_sha256=expected_sha,
                investigation_id=case_id,
            )
            ela_p95 = float(rep.get("ela_p95", 0.0) or 0.0)
            ela_max = float(rep.get("ela_max", 0.0) or 0.0)
            exif = rep.get("exif") or {}
            ts_flag = next((i for i in rep.get("indicators") or []
                            if isinstance(i, dict) and i.get("kind") == "EXIF_TIMESTAMP_INCONSISTENT"), None)
            tests.extend(
                [
                    {
                        "test_key": "DF_IMG_EXIF",
                        "title": "Image EXIF & Container Metadata",
                        "status": "PASS" if (exif and not ts_flag) else "WARNING",
                        "summary": f"Format {rep.get('file_format', '?')}, EXIF tags: {len(exif)}"
                                   + (f". {ts_flag['detail']}" if ts_flag else ""),
                        "metrics": {"width": rep.get("width"), "height": rep.get("height")},
                    },
                    {
                        "test_key": "DF_IMG_ELA",
                        "title": "Error Level Analysis (ELA)",
                        "status": "WARNING" if (ela_p95 > 18.0 and ela_max > 45.0) else "PASS",
                        "summary": f"ELA p95={ela_p95:.2f}, max={ela_max:.2f}",
                        "metrics": {"ela_mean": rep.get("ela_mean"), "ela_p95": ela_p95, "ela_max": ela_max},
                    },
                    {
                        "test_key": "DF_VIDEO_CONTINUITY",
                        "title": "Video Frame Continuity",
                        "status": "NOT APPLICABLE",
                        "summary": "Still image evidence; frame continuity does not apply.",
                        "metrics": {},
                    },
                    {
                        "test_key": "DF_AUDIO_STREAM",
                        "title": "Audio Stream Integrity",
                        "status": "NOT APPLICABLE",
                        "summary": "Still image evidence; audio stream does not apply.",
                        "metrics": {},
                    },
                ]
            )
            limitations.append("ELA indicates recompression variance only and is not standalone proof of tampering.")

        elif modality == "AUDIO":
            from services.audio.acoustic_forensics import extract_audio_metadata, run_acoustic_forensic_audit

            meta = extract_audio_metadata(str(file_path))
            audit = run_acoustic_forensic_audit(str(file_path), source_id=source_id, investigation_id=case_id)
            dur = float(audit.get("duration_sec") or meta.get("duration_sec") or 0.0)
            clip_ratio = float(audit.get("clipping_ratio") or 0.0)
            discont = int(audit.get("discontinuities") or 0)
            sr = int(meta.get("native_sample_rate") or meta.get("sample_rate") or 0)
            tests.extend(
                [
                    {
                        "test_key": "DF_AUD_META",
                        "title": "Audio Container & Stream Parameters",
                        "status": "PASS" if audit.get("has_audio") and dur > 0 else "WARNING",
                        "summary": f"{sr} Hz, {meta.get('channels', 0)} ch, {dur:.2f}s",
                        "metrics": meta,
                    },
                    {
                        "test_key": "DF_AUD_AUDIT",
                        "title": "Clipping, Silence & Discontinuity Check",
                        "status": "WARNING" if (clip_ratio > 0.05 or discont > 3) else "PASS",
                        "summary": f"Clipping ratio={clip_ratio:.4f}, discontinuities={discont}",
                        "metrics": {
                            "clipping_ratio": clip_ratio,
                            "silence_ratio": audit.get("silence_ratio", 0.0),
                            "discontinuities": discont,
                            "events_detected": audit.get("events_detected", 0),
                        },
                    },
                    {
                        "test_key": "DF_VIDEO_CONTINUITY",
                        "title": "Video Frame Continuity",
                        "status": "NOT APPLICABLE",
                        "summary": "Audio-only evidence; video frame continuity does not apply.",
                        "metrics": {},
                    },
                ]
            )
            limitations.append("Acoustic discontinuity metrics reflect signal amplitude jumps and require human listening review.")

        else:
            from services.forensics.document_forensics import extract_image_exif, segment_text_regions

            exif = extract_image_exif(str(file_path))
            boxes, _ = segment_text_regions(str(file_path))
            tests.append(
                {
                    "test_key": "DF_DOC_LAYOUT",
                    "title": "Document Structure & Region Segmentation",
                    "status": "PASS" if boxes or exif else "WARNING",
                    "summary": f"Detected {len(boxes)} text regions; metadata keys={len(exif)}",
                    "metrics": {"text_regions": len(boxes)},
                }
            )
            limitations.append(
                "No OCR model is run; text_regions reflect morphological layout segmentation only."
            )

        # Shared non-destructive enhancement guard & hypothesis linkage checks
        from services.forensics import enhancement_studio, hypothesis_lab

        tests.append(
            {
                "test_key": "DF_ENHANCEMENT_GUARD",
                "title": "Non-Destructive Enhancement Guard",
                "status": "NOT APPLICABLE",
                "summary": "Read-only integrity examination; enhancement_studio runs only on explicit investigator copies.",
                "metrics": {"enhancement_module_ready": hasattr(enhancement_studio, "apply_forensic_enhancement")},
            }
        )
        hyps = db_manager.get_hypotheses(investigation_id=case_id) if hasattr(db_manager, "get_hypotheses") else []
        tests.append(
            {
                "test_key": "DF_HYPOTHESIS_LINK",
                "title": "Investigative Hypothesis Linkage",
                "status": "PASS" if hyps else "NOT EXECUTED",
                "summary": f"{len(hyps)} hypothesis record(s) linked in case {case_id}" if hyps else "No hypotheses formulated yet for this case.",
                "metrics": {"hypothesis_count": len(hyps), "lab_ready": hasattr(hypothesis_lab, "evaluate_evidence_for_hypothesis")},
            }
        )

        statuses = [t["status"] for t in tests]
        sha_after = compute_sha256(file_path)
        if not src.get("sha256_hash"):
            tests.append({
                "test_key": "DF_EXPECTED_HASH",
                "title": "Expected Intake Hash Presence",
                "status": "WARNING",
                "summary": "Expected intake SHA-256 hash is missing from source record.",
                "metrics": {"actual_sha256": actual_sha},
            })
            statuses = [t["status"] for t in tests]

        if sha_after.lower() != expected_sha.lower() or sha_after.lower() != actual_sha.lower():
            from services.gatekeeper.gatekeeper import escalate_hash_mismatch

            inc = escalate_hash_mismatch(
                source_id=source_id,
                expected_sha256=expected_sha,
                actual_sha256=sha_after,
                stage="UNIFIED_POST_EXAMINATION",
                exam_id=job_id,
                case_id=case_id,
                actor=actor,
                reason="Post-examination SHA-256 mismatch detected during unified examination.",
            )
            tests.append({
                "test_key": "DF02_POST_EXAM_SHA256",
                "title": "Post-Examination SHA-256 Integrity",
                "status": "FAIL",
                "summary": "File SHA-256 changed during examination; evidence quarantined.",
                "metrics": {"expected": expected_sha, "actual": sha_after, "integrity_incident": inc},
            })
            statuses = [t["status"] for t in tests]

        if "FAIL" in statuses:
            overall = "FAIL"
            target_state = "QUARANTINED"
            reason = "Forensic examination recorded FAIL test(s)."
        elif "WARNING" in statuses:
            overall = "WARNING"
            target_state = "REVIEW_REQUIRED"
            reason = "Forensic examination completed with WARNING findings requiring investigator review."
        else:
            overall = "PASS"
            target_state = "CLEARED_FOR_PROCESSING"
            reason = "Forensic examination passed all applicable checks."

        transition_lifecycle(source_id, target_state, reason)
        record_custody_event(case_id, source_id, actor, f"FORENSIC_EXAM:{overall}", sha256_after=sha_after, details=reason)
        result = {
            "source_id": source_id,
            "case_id": case_id,
            "modality": modality,
            "sha256": actual_sha,
            "overall_status": overall,
            "gatekeeper_state": target_state,
            "reason": reason,
            "tests": tests,
            "limitations": limitations,
        }
        complete_job(job_id, {"overall_status": overall, "gatekeeper_state": target_state})
        return result
    except Exception as exc:
        fail_job(job_id, str(exc))
        raise
