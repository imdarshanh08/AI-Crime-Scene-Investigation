"""Option C — Advanced CCTV Source Integrity & Native Signature Intelligence.

Strictly separate from Digital Forensics (Option A) and Standard Export Check (Option B).
Targets deeper structural/temporal inconsistencies including sophisticated re-exports that
preserve codec, resolution, frame rate, and nominal container settings.

Supports three distinct examination modes:
  1. submitted_only                — deeper submitted-footage structural/temporal forensics
  2. verified_reference_profile    — comparison vs documented, provenance-tracked reference profile
  3. original_recording_comparison — frame-by-frame alignment & structural comparison vs original video
"""

from __future__ import annotations

from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from services.forensics import audio_tests, frame_features, probe as fx_probe, video_tests
from services.upload_integrity.standard_export_check import extract_export_profile
from services.upload_integrity.store import new_record_id, save_examination_record, sha256_file_readonly
from storage import db_manager

ADVANCED_MODES = (
    "submitted_only",
    "verified_reference_profile",
    "original_recording_comparison",
)

ADVANCED_OUTCOMES = (
    "NO SIGNIFICANT ANOMALY DETECTED",
    "POTENTIAL INCONSISTENCY DETECTED",
    "HIGH FORENSIC CONCERN",
    "INCONCLUSIVE",
)


def _popcount_u64(arr: np.ndarray) -> np.ndarray:
    return np.unpackbits(arr.view(np.uint8).reshape(-1, 8), axis=1).sum(axis=1)


def _detect_reordering_and_uniform_cuts(ff: frame_features.FrameFeatures) -> List[Dict[str, Any]]:
    """Detect uniform-PTS motion spikes (deleted frames masked by re-encode) and frame-order reversals."""
    findings: List[Dict[str, Any]] = []
    n = len(ff)
    if n < 6:
        return findings

    dh = ff.dhash.astype(np.uint64)
    thumbs = ff.thumb
    mad = np.nan_to_num(ff.mad, nan=0.0)
    hd = np.nan_to_num(ff.hist_dist, nan=0.0)

    # 1. Perceptual/motion reversal: frame i+2 resembles frame i closer than i+1 does while i->i+1 has motion.
    rev_indices: List[int] = []
    for i in range(n - 2):
        d01 = int(_popcount_u64(np.asarray([dh[i] ^ dh[i + 1]], dtype=np.uint64))[0])
        d02 = int(_popcount_u64(np.asarray([dh[i] ^ dh[i + 2]], dtype=np.uint64))[0])
        b01 = frame_features.block_max_diff(thumbs[i], thumbs[i + 1])
        b02 = frame_features.block_max_diff(thumbs[i], thumbs[i + 2])
        if b01 > 8.0 and b02 < 0.45 * b01 and d01 >= 6 and d02 + 3 <= d01:
            rev_indices.append(i + 1)

    if len(rev_indices) >= 2:
        findings.append({
            "kind": "FRAME_REORDERING_INDICATOR",
            "severity": "high" if len(rev_indices) >= 4 else "moderate",
            "t_start": float(ff.t[rev_indices[0]]) if not np.isnan(ff.t[rev_indices[0]]) else None,
            "t_end": float(ff.t[rev_indices[-1]]) if not np.isnan(ff.t[rev_indices[-1]]) else None,
            "count": len(rev_indices),
            "frames": rev_indices[:15],
            "message": f"Detected {len(rev_indices)} local perceptual reversal pattern(s) consistent with reordered frames.",
        })

    # 2. Temporal continuity discontinuity inside otherwise smooth motion (survives monotonic PTS rewrite)
    if n >= 12:
        med_mad = float(np.median(mad[1:])) if n > 1 else 0.0
        med_hd = float(np.median(hd[1:])) if n > 1 else 0.0
        for i in range(2, n - 2):
            d_prev = int(_popcount_u64(np.asarray([dh[i - 1] ^ dh[i]], dtype=np.uint64))[0])
            b_prev = frame_features.block_max_diff(thumbs[i - 1], thumbs[i])
            if d_prev >= 14 and b_prev >= 18.0 and mad[i] > max(10.0, 4.0 * max(med_mad, 0.5)) and hd[i] > max(0.25, 3.0 * max(med_hd, 0.05)):
                findings.append({
                    "kind": "STRUCTURAL_MOTION_DISCONTINUITY",
                    "severity": "moderate",
                    "t_start": float(ff.t[i]) if not np.isnan(ff.t[i]) else None,
                    "t_end": float(ff.t[i]) if not np.isnan(ff.t[i]) else None,
                    "frame_idx": int(i),
                    "message": (
                        f"Sharp spatial/structural jump at frame {i} (dhash_dist={d_prev}, block_diff={b_prev:.1f}) "
                        "despite continuous container timestamps — consistent with segment deletion, insertion, or cut."
                    ),
                })
    return findings


def _inspect_gop_and_signature(pr: fx_probe.ProbeResult) -> Tuple[Dict[str, Any], List[Dict[str, Any]]]:
    """Extract deeper packet/GOP cadence metrics without fabricating camera hardware signatures."""
    findings: List[Dict[str, Any]] = []
    if not pr.ok or pr.video is None:
        return {}, findings

    v = pr.video
    order = np.argsort(np.nan_to_num(v.pts, nan=np.inf))
    key = v.keyframe[order]
    size = v.size[order]
    pts = v.pts[order]
    valid = ~np.isnan(pts)
    key, size, pts = key[valid], size[valid], pts[valid]

    kf = np.flatnonzero(key)
    gops = np.diff(kf).tolist() if len(kf) >= 2 else []
    unique_gops = sorted(set(gops))
    kf_sizes = size[kf] if len(kf) else np.asarray([], dtype=float)
    gop_cv = float(np.std(gops) / max(np.mean(gops), 1e-6)) if len(gops) >= 3 else None

    if len(gops) >= 4 and len(unique_gops) > max(3, int(0.45 * len(gops))):
        findings.append({
            "kind": "SUSPICIOUS_GOP_PATTERN",
            "severity": "moderate",
            "t_start": float(pts[0]) if len(pts) else None,
            "t_end": float(pts[-1]) if len(pts) else None,
            "message": f"Irregular GOP sequence with {len(unique_gops)} distinct lengths across {len(gops)} GOP intervals (CV={gop_cv:.2f}).",
        })

    if len(kf_sizes) >= 4:
        med_k = float(np.median(kf_sizes))
        if med_k > 0:
            outliers = [int(kf[idx]) for idx, sz in enumerate(kf_sizes) if sz < 0.25 * med_k or sz > 3.5 * med_k]
            if outliers:
                findings.append({
                    "kind": "KEYFRAME_SIZE_ANOMALY",
                    "severity": "moderate",
                    "count": len(outliers),
                    "message": f"{len(outliers)} keyframe packet(s) deviate >3.5x/<0.25x from median keyframe size ({med_k:.0f} B).",
                })

    summary = {
        "gop_count": len(gops),
        "gop_sequence_sample": gops[:30],
        "unique_gop_lengths": unique_gops[:20],
        "gop_cv": round(gop_cv, 3) if gop_cv is not None else None,
        "keyframe_size_median_b": round(float(np.median(kf_sizes)), 1) if len(kf_sizes) else None,
        "b_frame_reorderings": int(np.sum(np.diff(v.pts[~np.isnan(v.pts)]) < 0)),
    }
    return summary, findings


def _run_submitted_only(path: Path) -> Dict[str, Any]:
    pr = fx_probe.probe(str(path))
    if not pr.ok:
        return {
            "assessment": "INCONCLUSIVE",
            "findings": [{"kind": "UNREADABLE_STREAM", "severity": "high", "message": pr.error}],
            "native_signature": {},
            "core_tests": {},
        }

    ff = frame_features.extract_features(str(path))
    t_ts = video_tests.test_timestamps(pr)
    t_cont = video_tests.test_continuity(pr, ff)
    t_dup = video_tests.test_duplicates(ff)
    t_comp = video_tests.test_compression(pr)
    t_tamp = video_tests.test_tampering(ff, [t_ts, t_cont, t_dup, t_comp])
    wav, _ = audio_tests.decode_audio(str(path)) if pr.audio is not None else (None, "")
    t_av = audio_tests.run_av_sync_test(pr, wav)

    findings: List[Dict[str, Any]] = []
    for t in (t_ts, t_cont, t_dup, t_comp, t_tamp, t_av):
        for f in t.findings:
            if f.strength in ("weak", "moderate", "strong"):
                sev = "high" if f.strength == "strong" else ("moderate" if f.strength == "moderate" else "low")
                findings.append({
                    "kind": f.kind,
                    "source_test": f.test_key,
                    "severity": sev,
                    "t_start": f.t_start,
                    "t_end": f.t_end,
                    "metric": f"{f.metric_name}={f.metric_value}" if f.metric_name else "",
                    "message": f.explanation,
                })

    deep_findings = _detect_reordering_and_uniform_cuts(ff)
    findings.extend(deep_findings)

    sig, gop_findings = _inspect_gop_and_signature(pr)
    findings.extend(gop_findings)

    high_cnt = sum(1 for f in findings if f.get("severity") == "high")
    mod_cnt = sum(1 for f in findings if f.get("severity") == "moderate")
    if len(ff) < 6 and len(t_ts.metrics.get("presentation_frames", []) if isinstance(t_ts.metrics.get("presentation_frames"), list) else []) == 0 and t_cont.status == "INCONCLUSIVE":
        assessment = "INCONCLUSIVE"
    elif high_cnt >= 2 or (high_cnt >= 1 and mod_cnt >= 1):
        assessment = "HIGH FORENSIC CONCERN"
    elif high_cnt >= 1 or mod_cnt >= 2:
        assessment = "POTENTIAL INCONSISTENCY DETECTED"
    elif mod_cnt == 1:
        assessment = "POTENTIAL INCONSISTENCY DETECTED"
    else:
        assessment = "NO SIGNIFICANT ANOMALY DETECTED"

    return {
        "assessment": assessment,
        "findings": findings,
        "native_signature": {
            **sig,
            "decoded_frames": int(len(ff)),
            "identical_consecutive_frames": t_cont.metrics.get("identical_consecutive_frames", 0),
            "repeated_sequences": t_dup.metrics.get("repeated_sequences", 0),
            "encoder_tag": (pr.container.get("metadata") or {}).get("encoder", ""),
        },
        "core_tests": {
            t.test_key: {"status": t.status, "summary": t.summary}
            for t in (t_ts, t_cont, t_dup, t_comp, t_tamp, t_av)
        },
    }


def _run_verified_reference_profile(
    submitted_path: Path,
    ref_profile: Optional[Dict[str, Any]],
) -> Dict[str, Any]:
    if not ref_profile:
        return {
            "assessment": "INCONCLUSIVE",
            "findings": [{"kind": "MISSING_REFERENCE_PROFILE", "severity": "moderate", "message": "No verified reference profile provided."}],
            "reference_provenance": {},
            "coverage": {"verified_fields_checked": 0, "confidence_note": "No reference profile available."},
            "matched_fields": [],
            "mismatched_fields": [],
        }

    doc_source = str(ref_profile.get("source_documentation") or ref_profile.get("provenance") or "").strip()
    version = str(ref_profile.get("version") or "").strip()
    verified_fields = dict(ref_profile.get("verified_fields") or {})
    inferred_fields = dict(ref_profile.get("inferred_fields") or {})

    if not doc_source or len(verified_fields) < 2:
        return {
            "assessment": "INCONCLUSIVE",
            "findings": [{
                "kind": "INSUFFICIENT_REFERENCE_PROVENANCE",
                "severity": "moderate",
                "message": "Reference profile lacks documented provenance or has < 2 verifiable fields; refusing unverified signature matching.",
            }],
            "reference_provenance": {
                "profile_id": ref_profile.get("profile_id", ""),
                "source_documentation": doc_source,
                "version": version,
                "verified": False,
            },
            "coverage": {"verified_fields_checked": len(verified_fields), "inferred_fields_noted": len(inferred_fields)},
            "matched_fields": [],
            "mismatched_fields": [],
        }

    sub_prof = extract_export_profile(submitted_path)
    if not sub_prof.get("ok"):
        return {
            "assessment": "INCONCLUSIVE",
            "findings": [{"kind": "UNREADABLE_STREAM", "severity": "high", "message": sub_prof.get("error")}],
            "reference_provenance": {"profile_id": ref_profile.get("profile_id", ""), "source_documentation": doc_source, "version": version, "verified": True},
            "coverage": {"verified_fields_checked": 0},
            "matched_fields": [],
            "mismatched_fields": [],
        }

    matched: List[Dict[str, Any]] = []
    mismatched: List[Dict[str, Any]] = []
    inferred_notes: List[Dict[str, Any]] = []
    findings: List[Dict[str, Any]] = []

    for field, expected_val in verified_fields.items():
        actual_val = sub_prof.get(field)
        if actual_val is None or actual_val == "":
            mismatched.append({"field": field, "expected": expected_val, "actual": actual_val, "origin": "VERIFIED", "severity": "moderate"})
        elif isinstance(expected_val, (int, float)) and isinstance(actual_val, (int, float)):
            tol = max(0.5, 0.1 * abs(float(expected_val)))
            if abs(float(actual_val) - float(expected_val)) <= tol:
                matched.append({"field": field, "value": actual_val, "origin": "VERIFIED"})
            else:
                mismatched.append({"field": field, "expected": expected_val, "actual": actual_val, "origin": "VERIFIED", "severity": "high"})
        elif str(actual_val).lower() == str(expected_val).lower():
            matched.append({"field": field, "value": actual_val, "origin": "VERIFIED"})
        else:
            mismatched.append({"field": field, "expected": expected_val, "actual": actual_val, "origin": "VERIFIED", "severity": "high"})

    for field, inf_val in inferred_fields.items():
        inferred_notes.append({
            "field": field,
            "inferred_reference": inf_val,
            "submitted_value": sub_prof.get(field),
            "origin": "INFERRED_NOT_VERIFIED",
        })

    for m in mismatched:
        findings.append({
            "kind": f"REFERENCE_DEVIATION_{str(m['field']).upper()}",
            "severity": m.get("severity", "moderate"),
            "message": f"Verified reference field '{m['field']}' differs: expected={m['expected']}, submitted={m['actual']}.",
        })

    # Also run deeper submitted-footage structural checks so matching profile doesn't mask internal edits
    sub_internal = _run_submitted_only(submitted_path)
    findings.extend(sub_internal.get("findings") or [])

    high_m = sum(1 for f in findings if f.get("severity") == "high")
    mod_m = sum(1 for f in findings if f.get("severity") == "moderate")
    if high_m >= 2 or (len(mismatched) >= 2 and (high_m + mod_m) >= 2):
        assessment = "HIGH FORENSIC CONCERN"
    elif mismatched or high_m >= 1 or mod_m >= 1:
        assessment = "POTENTIAL INCONSISTENCY DETECTED"
    else:
        assessment = "NO SIGNIFICANT ANOMALY DETECTED"

    return {
        "assessment": assessment,
        "findings": findings,
        "reference_provenance": {
            "profile_id": ref_profile.get("profile_id", "REF-PROFILE"),
            "source_documentation": doc_source,
            "version": version,
            "verified": True,
        },
        "coverage": {
            "verified_fields_checked": len(verified_fields),
            "verified_matched": len(matched),
            "verified_mismatched": len(mismatched),
            "inferred_fields_noted": len(inferred_notes),
        },
        "matched_fields": matched,
        "mismatched_fields": mismatched,
        "inferred_observations": inferred_notes,
        "submitted_structural_summary": sub_internal.get("native_signature", {}),
    }


def _run_original_comparison(submitted_path: Path, original_path: Optional[Path]) -> Dict[str, Any]:
    if original_path is None or not Path(original_path).is_file():
        return {
            "assessment": "INCONCLUSIVE",
            "findings": [{"kind": "ORIGINAL_RECORDING_UNAVAILABLE", "severity": "moderate", "message": "Verified original recording not found on disk."}],
            "frame_comparison": {},
        }

    orig_path = Path(original_path)
    orig_sha = sha256_file_readonly(orig_path)
    sub_sha = sha256_file_readonly(submitted_path)

    pr_o = fx_probe.probe(str(orig_path))
    pr_s = fx_probe.probe(str(submitted_path))
    if not pr_o.ok or not pr_s.ok:
        return {
            "assessment": "INCONCLUSIVE",
            "findings": [{"kind": "UNREADABLE_STREAM", "severity": "high", "message": "Could not probe both original and submitted videos."}],
            "original_sha256": orig_sha,
            "submitted_sha256": sub_sha,
            "frame_comparison": {},
        }

    ff_o = frame_features.extract_features(str(orig_path))
    ff_s = frame_features.extract_features(str(submitted_path))
    no, ns = len(ff_o), len(ff_s)
    if no == 0 or ns == 0:
        return {
            "assessment": "INCONCLUSIVE",
            "findings": [{"kind": "NO_DECODED_FRAMES", "severity": "high", "message": "Zero decoded frames in original or submitted video."}],
            "original_sha256": orig_sha,
            "submitted_sha256": sub_sha,
            "frame_comparison": {"original_frames": no, "submitted_frames": ns},
        }

    # Build nearest perceptual matches from each submitted frame s -> best original frame o
    dh_o = ff_o.dhash.astype(np.uint64)
    dh_s = ff_s.dhash.astype(np.uint64)

    sub_to_orig: List[Optional[int]] = []
    matched_orig_indices: List[int] = []
    seen_orig_counts: Dict[int, int] = {}
    additional_frames: List[int] = []
    duplicated_orig_frames: List[int] = []

    for si in range(ns):
        ham = _popcount_u64(dh_o ^ dh_s[si])
        best_o = int(np.argmin(ham))
        min_h = int(ham[best_o])
        bdiff = frame_features.block_max_diff(ff_o.thumb[best_o], ff_s.thumb[si])
        # Visual equivalence check across potential re-encoding
        if min_h <= 10 and bdiff <= 18.0:
            sub_to_orig.append(best_o)
            matched_orig_indices.append(best_o)
            seen_orig_counts[best_o] = seen_orig_counts.get(best_o, 0) + 1
        else:
            sub_to_orig.append(None)
            additional_frames.append(si)

    # Identify duplicated original frames (when source scene wasn't static or count increased significantly vs original)
    for o_idx, cnt in seen_orig_counts.items():
        if cnt > 1:
            # Check if original itself was static around o_idx
            orig_static = o_idx + 1 < no and ff_o.digest[o_idx] == ff_o.digest[o_idx + 1]
            if not orig_static or cnt > 2:
                duplicated_orig_frames.append(o_idx)

    matched_orig_set = set(matched_orig_indices)
    missing_orig_frames = [oi for oi in range(no) if oi not in matched_orig_set]

    # Detect out-of-order / reordered sequences in matched_orig_indices
    reordered_steps = 0
    for k in range(1, len(matched_orig_indices)):
        if matched_orig_indices[k] < matched_orig_indices[k - 1]:
            reordered_steps += 1

    # Detect encoding / audio / structural differences
    prof_o = extract_export_profile(orig_path)
    prof_s = extract_export_profile(submitted_path)
    encoding_diffs: List[str] = []
    for k in ("video_codec", "resolution", "nominal_fps", "audio_codec", "audio_sample_rate", "regular_gop_frames"):
        if prof_o.get(k) != prof_s.get(k):
            encoding_diffs.append(f"{k}: orig={prof_o.get(k)} vs sub={prof_s.get(k)}")

    findings: List[Dict[str, Any]] = []
    if orig_sha == sub_sha:
        findings.append({
            "kind": "BIT_EXACT_MATCH",
            "severity": "info",
            "message": "Submitted video is byte-for-byte identical to the original recording (SHA-256 identical).",
        })
    else:
        if missing_orig_frames:
            findings.append({
                "kind": "MISSING_FRAMES_VS_ORIGINAL",
                "severity": "high" if len(missing_orig_frames) >= 3 else "moderate",
                "count": len(missing_orig_frames),
                "sample_indices": missing_orig_frames[:20],
                "message": f"{len(missing_orig_frames)} frame(s) present in original recording are missing in submitted footage (earliest idx={missing_orig_frames[0]}).",
            })
        if additional_frames:
            findings.append({
                "kind": "ADDITIONAL_OR_SUBSTITUTED_FRAMES",
                "severity": "high" if len(additional_frames) >= 3 else "moderate",
                "count": len(additional_frames),
                "sample_indices": additional_frames[:20],
                "message": f"{len(additional_frames)} frame(s) in submitted footage do not match any frame in original recording (consistent with insertion or segment replacement).",
            })
        if duplicated_orig_frames:
            findings.append({
                "kind": "REPEATED_ORIGINAL_FRAMES",
                "severity": "moderate",
                "count": len(duplicated_orig_frames),
                "sample_indices": duplicated_orig_frames[:20],
                "message": f"{len(duplicated_orig_frames)} original moving frame(s) appear duplicated multiple times in submitted footage.",
            })
        if reordered_steps > 0:
            findings.append({
                "kind": "REORDERED_FRAME_SEQUENCE",
                "severity": "high",
                "count": reordered_steps,
                "message": f"Matched frame sequence moves backwards relative to the original recording {reordered_steps} time(s).",
            })
        if encoding_diffs:
            findings.append({
                "kind": "ENCODING_OR_AV_DIFFERENCE",
                "severity": "moderate",
                "differences": encoding_diffs,
                "message": "Container/encoding/audio properties differ from original: " + "; ".join(encoding_diffs),
            })

    high_cnt = sum(1 for f in findings if f.get("severity") == "high")
    mod_cnt = sum(1 for f in findings if f.get("severity") == "moderate")
    if high_cnt >= 1:
        assessment = "HIGH FORENSIC CONCERN"
    elif mod_cnt >= 1:
        assessment = "POTENTIAL INCONSISTENCY DETECTED"
    else:
        assessment = "NO SIGNIFICANT ANOMALY DETECTED"

    return {
        "assessment": assessment,
        "original_sha256": orig_sha,
        "submitted_sha256": sub_sha,
        "findings": findings,
        "encoding_differences": encoding_diffs,
        "frame_comparison": {
            "original_frames": no,
            "submitted_frames": ns,
            "matched_unique_original_frames": len(matched_orig_set),
            "missing_from_submitted_count": len(missing_orig_frames),
            "additional_or_substituted_count": len(additional_frames),
            "duplicated_frame_count": len(duplicated_orig_frames),
            "reordered_steps": reordered_steps,
        },
    }


def run_advanced_source_integrity(
    source_id: str,
    case_id: str,
    *,
    mode: str = "submitted_only",
    submitted_file_path: Optional[str | Path] = None,
    reference_profile: Optional[Dict[str, Any]] = None,
    original_source_id: Optional[str] = None,
    original_file_path: Optional[str | Path] = None,
    actor: str = "Self-declared Investigator",
) -> Dict[str, Any]:
    """Run Advanced CCTV Source Integrity & Native Signature Intelligence in Mode 1, 2, or 3."""
    if mode not in ADVANCED_MODES:
        raise ValueError(f"Unsupported advanced examination mode '{mode}'. Must be one of {ADVANCED_MODES}.")

    src = db_manager.get_source_by_id(source_id)
    if not src:
        raise ValueError(f"Unknown evidence source '{source_id}'.")
    if str(src.get("investigation_id") or "").strip() != str(case_id or "").strip():
        raise ValueError(f"Evidence source '{source_id}' does not belong to investigation '{case_id}'.")

    from services.gatekeeper import gatekeeper

    gk_dec = gatekeeper.authorize_operation(source_id, "ADVANCED_SOURCE_INTEGRITY", case_id=case_id)
    if not gk_dec.allowed:
        raise ValueError(f"Gatekeeper refused the examination of '{source_id}' ({gk_dec.state}): {gk_dec.reason}")

    target_path = Path(submitted_file_path) if submitted_file_path else Path(str(src.get("file_path") or ""))
    record_id = new_record_id("ADVINT")
    submitted_sha = sha256_file_readonly(target_path) if target_path.is_file() else ""

    if mode == "submitted_only":
        detail = _run_submitted_only(target_path)
    elif mode == "verified_reference_profile":
        detail = _run_verified_reference_profile(target_path, reference_profile)
    else:
        orig_path: Optional[Path] = Path(original_file_path) if original_file_path else None
        if orig_path is None and original_source_id:
            orig_src = db_manager.get_source_by_id(original_source_id)
            if not orig_src or str(orig_src.get("investigation_id") or "").strip() != str(case_id or "").strip():
                raise ValueError(f"Original source '{original_source_id}' does not belong to investigation '{case_id}'.")
            orig_path = Path(str(orig_src.get("file_path") or ""))
        detail = _run_original_comparison(target_path, orig_path)

    assessment = detail.get("assessment") or "INCONCLUSIVE"
    record = {
        "record_id": record_id,
        "capability": "ADVANCED_CCTV_SOURCE_INTEGRITY",
        "mode": mode,
        "examined_at": datetime.now().isoformat(timespec="seconds"),
        "actor": actor,
        "evidence_id": source_id,
        "examined_file": str(target_path),
        "sha256_examined": submitted_sha,
        "assessment": assessment,
        "findings": detail.get("findings") or [],
        "detail": detail,
        "limitations": [
            "Re-encoding with identical codec/resolution/fps can mask metadata cues; deeper frame/GOP indicators still require human corroboration.",
            "The absence of detectable anomalies must NEVER be interpreted as a guarantee that footage is authentic.",
        ],
    }
    report_path = save_examination_record(
        case_id=case_id,
        source_id=source_id,
        capability="ADVANCED_CCTV_SOURCE_INTEGRITY",
        record=record,
        custody_action="ADVANCED_CCTV_SOURCE_INTEGRITY",
        actor=actor,
        expected_sha256=str(src.get("sha256_hash") or ""),
        actual_sha256=submitted_sha,
        custody_details=f"record={record_id}; mode={mode}; outcome={assessment}; findings={len(record['findings'])}",
    )
    record["report_path"] = str(report_path)
    return record
