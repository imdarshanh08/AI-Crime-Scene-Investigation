"""Option C — Advanced CCTV Source Integrity & Native Signature Intelligence.

Strictly separate from Digital Forensics (Option A) and Standard Export Check (Option B).
Targets deeper structural/temporal inconsistencies including re-exports that preserve codec,
resolution, frame rate, and nominal container settings.

Three distinct examination modes (each needs only its own input):
  1. submitted_only                — structural/temporal forensics of the submitted footage alone
  2. reference_profile_comparison  — comparison against a reference profile JSON supplied by the investigator
                                     (self-declared: hashed and kept as an exact copy, never labelled verified)
  3. original_recording_comparison — monotonic frame alignment against another registered recording of the case,
                                     selected by the investigator as the original (Gatekeeper-checked)

Every outcome is an indicator for review: a mismatch is not proof of tampering, and the absence of anomalies is
not proof of authenticity. INCONCLUSIVE is a valid outcome (for example when the two recordings in Mode 3 do not
appear to depict the same footage).
"""

from __future__ import annotations

import json
import math
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from services.forensics import audio_tests, frame_features, probe as fx_probe, video_tests
from services.upload_integrity.export_characteristics import (
    CANONICAL_EXPORT_CHARACTERISTICS,
    ILLUSTRATIVE_EXPORT_PRESETS,
    _norm_codec,
    _norm_container_tokens,
    build_epistemic_breakdown,
    evaluate_11_characteristics,
    validate_selected_characteristics,
)
from services.upload_integrity.standard_export_check import extract_export_profile
from services.upload_integrity.store import (
    new_record_id,
    retain_reference_profile,
    save_examination_record,
    sha256_file_readonly,
)
from storage import db_manager

ADVANCED_MODES = (
    "submitted_only",
    "reference_profile_comparison",
    "original_recording_comparison",
)
# Older records and callers used "verified_reference_profile"; the profile was never verified, so the mode is renamed.
LEGACY_MODE_ALIASES = {"verified_reference_profile": "reference_profile_comparison"}

MODE_LABELS = {
    "submitted_only": "Mode 1 — Submitted footage only",
    "reference_profile_comparison": "Mode 2 — Compare with a reference profile (self-declared JSON)",
    "original_recording_comparison": "Mode 3 — Compare with an original recording registered in this case",
}

# Properties TRACE-AI measures (keys of extract_export_profile) that a reference profile may state.
MEASURABLE_FIELDS = {
    "container_format", "video_codec", "video_profile", "pixel_format", "width", "height", "resolution",
    "average_frame_rate", "guessed_frame_rate", "nominal_fps", "frame_rate_mode", "duration_s",
    "video_bitrate_kbps", "container_bitrate_kbps", "regular_gop_frames", "encoder_tag", "reported_creation_time",
    "has_audio", "audio_codec", "audio_sample_rate", "audio_channels", "audio_bitrate_kbps", "stream_count",
    "video_time_base", "pts_gaps", "dts_reversals", "duplicate_pts", "missing_pts",
    "av_start_offset_s", "av_duration_diff_s",
}
_EXACT_INT_FIELDS = {
    "width", "height", "audio_sample_rate", "audio_channels", "stream_count",
    "pts_gaps", "dts_reversals", "duplicate_pts", "missing_pts",
}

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
    export_profile = extract_export_profile(path)
    if not pr.ok:
        char_eval = evaluate_11_characteristics(export_profile, expected_spec=None, comparison_context="standalone")
        findings = [{"kind": "UNREADABLE_STREAM", "severity": "high", "message": pr.error}]
        return {
            "assessment": "INCONCLUSIVE",
            "findings": findings,
            "native_signature": {},
            "core_tests": {},
            "export_profile": export_profile,
            "characteristics_table": char_eval["rows"],
            "characteristics_summary": char_eval["summary"],
            "epistemic_breakdown": build_epistemic_breakdown("submitted_only", export_profile, char_eval["rows"], findings),
        }

    ff = frame_features.extract_features(str(path))
    t_ts = video_tests.test_timestamps(pr)
    t_cont = video_tests.test_continuity(pr, ff)
    t_dup = video_tests.test_duplicates(ff)
    t_comp = video_tests.test_compression(pr)
    t_tamp = video_tests.test_tampering(ff, [t_ts, t_cont, t_dup, t_comp])
    wav, _ = audio_tests.decode_audio(str(path)) if pr.audio is not None else (None, "")
    audio_decoded_ok = (wav is not None) if pr.audio is not None else None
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

    char_eval = evaluate_11_characteristics(
        export_profile,
        expected_spec=None,
        audio_decoded_ok=audio_decoded_ok,
        comparison_context="standalone",
    )
    epistemic = build_epistemic_breakdown("submitted_only", export_profile, char_eval["rows"], findings)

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
        "export_profile": export_profile,
        "characteristics_table": char_eval["rows"],
        "characteristics_summary": char_eval["summary"],
        "epistemic_breakdown": epistemic,
    }


def validate_reference_profile(profile: Any) -> Tuple[Dict[str, Any], Dict[str, Any], str, List[str]]:
    """Validate a Mode 2 reference profile. Returns (reference_fields, inferred_fields, provenance_claim, errors).

    Accepted layout: {"profile_id", "provenance_claim", "version", "reference_fields": {...}, "inferred_fields": {...}}.
    Legacy names are accepted: "source_documentation"/"provenance" for provenance_claim and "verified_fields" for
    reference_fields. Field names must be properties TRACE-AI can measure (see extract_export_profile).
    """
    errors: List[str] = []
    if not isinstance(profile, dict):
        return {}, {}, "", ["The reference profile must be a JSON object."]
    claim = str(profile.get("provenance_claim") or profile.get("source_documentation") or profile.get("provenance") or "").strip()
    ref_fields = profile.get("reference_fields", profile.get("verified_fields")) or {}
    inf_fields = profile.get("inferred_fields") or {}
    if not isinstance(ref_fields, dict):
        errors.append("'reference_fields' must be an object of field: value")
        ref_fields = {}
    if not isinstance(inf_fields, dict):
        errors.append("'inferred_fields' must be an object of field: value")
        inf_fields = {}
    for name in list(ref_fields) + list(inf_fields):
        if name not in MEASURABLE_FIELDS:
            errors.append(f"Unknown field '{name}' (not a property TRACE-AI measures)")
    for name, val in ref_fields.items():
        if isinstance(val, (dict, list)):
            errors.append(f"'{name}' must be a single value")
    return dict(ref_fields), dict(inf_fields), claim, errors


def _field_matches(field: str, expected: Any, actual: Any) -> bool:
    if field == "container_format":
        return bool(_norm_container_tokens(actual) & _norm_container_tokens(expected))
    if field == "video_codec":
        return _norm_codec(actual) == _norm_codec(expected)
    if field in _EXACT_INT_FIELDS:
        try:
            return int(float(actual)) == int(float(expected))
        except (TypeError, ValueError):
            return False
    if field in ("nominal_fps", "average_frame_rate", "guessed_frame_rate"):
        try:
            return abs(float(actual) - float(expected)) <= max(0.5, 0.05 * abs(float(expected)))
        except (TypeError, ValueError):
            return False
    if field == "regular_gop_frames":
        try:
            return abs(int(actual) - int(expected)) <= 2
        except (TypeError, ValueError):
            return False
    if field in ("video_bitrate_kbps", "container_bitrate_kbps", "audio_bitrate_kbps"):
        try:
            a, e = float(actual), float(expected)
            return min(a, e) > 0 and (max(a, e) / min(a, e)) <= 2.0
        except (TypeError, ValueError):
            return False
    if isinstance(expected, bool) or isinstance(actual, bool):
        return str(actual).lower() == str(expected).lower()
    if isinstance(expected, (int, float)) and isinstance(actual, (int, float)):
        return abs(float(actual) - float(expected)) <= max(0.5, 0.1 * abs(float(expected)))
    return str(actual).strip().lower() == str(expected).strip().lower()


def _run_reference_profile(
    submitted_path: Path,
    ref_profile: Optional[Dict[str, Any]],
    provenance: Dict[str, Any],
    *,
    selected_characteristics: Optional[Dict[str, Any]] = None,
    characteristic_keys: Optional[List[str]] = None,
) -> Dict[str, Any]:
    if not ref_profile and not selected_characteristics:
        return {
            "assessment": "INCONCLUSIVE",
            "findings": [{"kind": "MISSING_REFERENCE_PROFILE", "severity": "moderate",
                          "message": "No reference profile was provided, so no comparison was made."}],
            "reference_provenance": provenance,
            "coverage": {"reference_fields_checked": 0, "confidence_note": "No reference profile available."},
            "matched_fields": [],
            "mismatched_fields": [],
            "characteristics_table": [],
            "characteristics_summary": {},
            "epistemic_breakdown": build_epistemic_breakdown(
                "reference_profile_comparison", {"ok": False, "error": "No reference profile"}, [], [], provenance
            ),
        }

    ref_fields, inferred_fields, claim, errors = validate_reference_profile(ref_profile or {})
    if errors:
        raise ValueError("Invalid reference profile: " + "; ".join(errors))

    has_structured = isinstance(selected_characteristics, dict) and len(selected_characteristics) >= 2
    if not has_structured and (not claim or len(ref_fields) < 2):
        return {
            "assessment": "INCONCLUSIVE",
            "findings": [{
                "kind": "INSUFFICIENT_REFERENCE_PROFILE",
                "severity": "moderate",
                "message": "The reference profile states no provenance claim or has fewer than 2 reference fields; "
                           "no comparison was made.",
            }],
            "reference_provenance": provenance,
            "coverage": {"reference_fields_checked": len(ref_fields), "inferred_fields_noted": len(inferred_fields)},
            "matched_fields": [],
            "mismatched_fields": [],
            "characteristics_table": [],
            "characteristics_summary": {},
            "epistemic_breakdown": build_epistemic_breakdown(
                "reference_profile_comparison", {"ok": False, "error": "Insufficient reference profile"}, [], [], provenance
            ),
        }

    sub_prof = extract_export_profile(submitted_path)
    if not sub_prof.get("ok"):
        findings = [{"kind": "UNREADABLE_STREAM", "severity": "high", "message": sub_prof.get("error")}]
        char_eval = evaluate_11_characteristics(sub_prof, expected_spec=None, comparison_context="mode2")
        return {
            "assessment": "INCONCLUSIVE",
            "findings": findings,
            "reference_provenance": provenance,
            "coverage": {"reference_fields_checked": 0},
            "matched_fields": [],
            "mismatched_fields": [],
            "characteristics_table": char_eval["rows"],
            "characteristics_summary": char_eval["summary"],
            "epistemic_breakdown": build_epistemic_breakdown(
                "reference_profile_comparison", sub_prof, char_eval["rows"], findings, provenance
            ),
        }

    matched: List[Dict[str, Any]] = []
    mismatched: List[Dict[str, Any]] = []
    inferred_notes: List[Dict[str, Any]] = []
    unmeasured: List[Dict[str, Any]] = []
    findings: List[Dict[str, Any]] = []

    for field, expected_val in ref_fields.items():
        actual_val = sub_prof.get(field)
        if actual_val is None or actual_val == "":
            # TRACE-AI could not measure this property in the submitted file: not compared, never a mismatch.
            unmeasured.append({"field": field, "expected": expected_val, "origin": "REFERENCE_SELF_DECLARED",
                               "note": "Not measurable in the submitted file; not compared."})
        elif _field_matches(field, expected_val, actual_val):
            matched.append({"field": field, "value": actual_val, "origin": "REFERENCE_SELF_DECLARED"})
        else:
            mismatched.append({"field": field, "expected": expected_val, "actual": actual_val,
                               "origin": "REFERENCE_SELF_DECLARED", "severity": "high"})

    for field, inf_val in inferred_fields.items():
        inferred_notes.append({
            "field": field,
            "inferred_reference": inf_val,
            "submitted_value": sub_prof.get(field),
            "origin": "INFERRED_NOT_COMPARED",
        })

    for m in mismatched:
        findings.append({
            "kind": f"REFERENCE_DEVIATION_{str(m['field']).upper()}",
            "severity": m.get("severity", "moderate"),
            "message": f"Reference-profile field '{m['field']}' differs: expected={m['expected']}, "
                       f"submitted={m['actual']} (an indicator for review, not proof).",
        })

    # Also run deeper submitted-footage structural checks so a matching profile does not mask internal edits
    sub_internal = _run_submitted_only(submitted_path)
    findings.extend(sub_internal.get("findings") or [])

    expected_spec: Dict[str, Any] = dict(ref_fields)
    if isinstance(selected_characteristics, dict):
        expected_spec.update(selected_characteristics)
    sel_keys = characteristic_keys
    if sel_keys is None and isinstance(selected_characteristics, dict):
        sel_keys = list(selected_characteristics.keys())

    char_eval = evaluate_11_characteristics(
        sub_prof,
        expected_spec=expected_spec,
        selected_keys=sel_keys,
        comparison_context="mode2",
    )
    char_rows = char_eval["rows"]
    already_flagged = {str(m.get("field") or "").lower() for m in mismatched}
    for row in char_rows:
        if row["selected"] and row["status"] == "DEVIATION":
            rkey = row["key"]
            # Avoid duplicating a finding already emitted from flat ref_fields when covered by it
            covered_fields = set(CANONICAL_EXPORT_CHARACTERISTICS[rkey]["profile_fields"])
            if not (covered_fields & already_flagged):
                mismatched.append({
                    "field": rkey,
                    "expected": row["expected_value"],
                    "actual": row["actual_value"],
                    "origin": "REFERENCE_SELF_DECLARED",
                    "severity": row.get("severity", "moderate"),
                })
                findings.append({
                    "kind": f"REFERENCE_DEVIATION_{rkey.upper()}",
                    "severity": row.get("severity", "moderate"),
                    "message": row["explanation"],
                })

    if unmeasured:
        findings.append({
            "kind": "REFERENCE_FIELDS_NOT_MEASURED",
            "severity": "info",
            "count": len(unmeasured),
            "message": "Reference field(s) not measurable in the submitted file and therefore not compared: "
                       + ", ".join(str(u["field"]) for u in unmeasured) + ".",
        })

    high_m = sum(1 for f in findings if f.get("severity") == "high")
    mod_m = sum(1 for f in findings if f.get("severity") == "moderate")
    char_matches = char_eval["summary"]["match_count"]
    char_devs = char_eval["summary"]["deviation_count"]
    if not matched and not mismatched and char_matches == 0 and char_devs == 0:
        assessment = "INCONCLUSIVE"
    elif high_m >= 2 or (len(mismatched) >= 2 and (high_m + mod_m) >= 2):
        assessment = "HIGH FORENSIC CONCERN"
    elif mismatched or high_m >= 1 or mod_m >= 1:
        assessment = "POTENTIAL INCONSISTENCY DETECTED"
    else:
        assessment = "NO SIGNIFICANT ANOMALY DETECTED"

    epistemic = build_epistemic_breakdown(
        "reference_profile_comparison", sub_prof, char_rows, findings, baseline_info=provenance
    )

    return {
        "assessment": assessment,
        "findings": findings,
        "reference_provenance": provenance,
        "coverage": {
            "reference_fields_checked": len(ref_fields) if ref_fields else len(selected_characteristics or {}),
            "reference_matched": len(matched),
            "reference_mismatched": len(mismatched),
            "reference_not_measured": len(unmeasured),
            "inferred_fields_noted": len(inferred_notes),
        },
        "matched_fields": matched,
        "unmeasured_fields": unmeasured,
        "mismatched_fields": mismatched,
        "inferred_observations": inferred_notes,
        "submitted_structural_summary": sub_internal.get("native_signature", {}),
        "characteristics_table": char_rows,
        "characteristics_summary": char_eval["summary"],
        "epistemic_breakdown": epistemic,
    }


# ---------------------------------------------------------------------------
# Mode 3: frame alignment against an original recording
# ---------------------------------------------------------------------------
MODE3_THRESHOLDS: Dict[str, Any] = {
    "dhash_match_max_bits": 10,
    "block_diff_match_max": 18.0,
    "static_equivalence_max_bits": 2,
    "static_equivalence_max_block_diff": 3.0,
    "min_overlap_ratio_submitted": 0.5,
    "min_matched_original_frames": 3,
    "interior_gap_high_severity_frames": 3,
}

_POP8 = np.array([bin(i).count("1") for i in range(256)], dtype=np.uint8)


def _hamming_row(dh_all: np.ndarray, one: np.uint64) -> np.ndarray:
    x = np.bitwise_xor(dh_all, np.uint64(one))
    return _POP8[x.view(np.uint8).reshape(-1, 8)].sum(axis=1).astype(np.int32)


def _hamming(a: np.uint64, b: np.uint64) -> int:
    return int(_POP8[np.asarray([np.bitwise_xor(np.uint64(a), np.uint64(b))], dtype=np.uint64).view(np.uint8)].sum())


def _static_runs(dh: np.ndarray, thumbs: Any, digest: Any = None) -> np.ndarray:
    """Run id per frame: consecutive frames that are perceptually equivalent share a run id (static scene).

    Equivalent = identical decoded digest, or dhash within 2 bits AND block difference <= 3 (a small moving
    object changes the block difference even when the dhash barely changes).
    """
    n = len(dh)
    run = np.zeros(n, dtype=np.int64)
    rid, start = 0, 0
    lim = MODE3_THRESHOLDS["static_equivalence_max_bits"]
    blim = MODE3_THRESHOLDS["static_equivalence_max_block_diff"]
    for i in range(1, n):
        same_digest = digest is not None and digest[i] == digest[i - 1]
        if same_digest or (_hamming(dh[i], dh[i - 1]) <= lim and _hamming(dh[i], dh[start]) <= lim + 1
                           and frame_features.block_max_diff(thumbs[i - 1], thumbs[i]) <= blim
                           and frame_features.block_max_diff(thumbs[start], thumbs[i]) <= blim):
            run[i] = rid
        else:
            rid += 1
            start = i
            run[i] = rid
    return run


def _segments(indices: List[int]) -> List[Tuple[int, int]]:
    out: List[Tuple[int, int]] = []
    for i in sorted(indices):
        if out and i == out[-1][1] + 1:
            out[-1] = (out[-1][0], i)
        else:
            out.append((i, i))
    return out


def _t(ff: frame_features.FrameFeatures, idx: int) -> Optional[float]:
    try:
        v = float(ff.t[idx])
        return None if np.isnan(v) else round(v, 3)
    except Exception:
        return None


def _align(
    ff_o: frame_features.FrameFeatures,
    ff_s: frame_features.FrameFeatures,
    *,
    expected_step: float = 1.0,
) -> Dict[str, Any]:
    """Monotonic alignment of submitted frames onto original frames.

    Each submitted frame takes the original frame closest by block difference among the plausible dhash matches
    near the expected position and the best dhash matches (ties broken towards the next expected original index).
    Inside a static run of equivalent original frames (when frame rates match) the next unused frame of the run
    is used, so static scenes align sequentially instead of piling onto the first static frame.
    """
    dh_o = ff_o.dhash.astype(np.uint64)
    dh_s = ff_s.dhash.astype(np.uint64)
    no, ns = len(dh_o), len(dh_s)
    run_o = _static_runs(dh_o, ff_o.thumb, getattr(ff_o, "digest", None))
    run_start: Dict[int, int] = {}
    run_end: Dict[int, int] = {}
    for i, r in enumerate(run_o.tolist()):
        run_start.setdefault(r, i)
        run_end[r] = i

    mapping: List[Optional[int]] = []
    last = -1
    max_bits = MODE3_THRESHOLDS["dhash_match_max_bits"]
    max_block = MODE3_THRESHOLDS["block_diff_match_max"]
    step = float(expected_step) if expected_step and expected_step > 0 else 1.0
    same_cadence = abs(step - 1.0) <= 0.08
    for si in range(ns):
        ham = _hamming_row(dh_o, dh_s[si])
        dmin = int(ham.min())
        if dmin > max_bits:
            mapping.append(None)
            continue
        expected = 0 if last < 0 else min(no - 1, max(0, int(round(last + step))))
        plausible = np.flatnonzero(ham <= max_bits)
        near = plausible[np.argsort(np.abs(plausible - expected), kind="stable")[:24]]
        best = np.flatnonzero(ham == dmin)
        best = best[np.argsort(np.abs(best - expected), kind="stable")[:8]]
        cand = np.unique(np.concatenate([near, best]))
        scored = sorted(
            (round(frame_features.block_max_diff(ff_o.thumb[c], ff_s.thumb[si]), 1), 0 if c >= expected else 1,
             abs(int(c) - expected), int(c))
            for c in cand
        )
        o = scored[0][3]
        r = int(run_o[o])
        if same_cadence and run_start[r] <= expected <= run_end[r] and run_end[r] > run_start[r]:
            o = expected                        # static run: take the next unused (equivalent) frame of the run
        if frame_features.block_max_diff(ff_o.thumb[o], ff_s.thumb[si]) > max_block:
            mapping.append(None)
            continue
        mapping.append(o)
        last = max(last, o) if o >= last else o
    return {"mapping": mapping, "run_o": run_o, "run_start": run_start, "run_end": run_end}


def _build_mode3_stream_and_timestamp_comparison(
    prof_o: Dict[str, Any],
    prof_s: Dict[str, Any],
    *,
    fps_resampled: bool = False,
) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    orig_fps = prof_o.get("nominal_fps") or prof_o.get("average_frame_rate")
    sub_fps = prof_s.get("nominal_fps") or prof_s.get("average_frame_rate")
    fps_delta = round(float(sub_fps) - float(orig_fps), 3) if (orig_fps and sub_fps) else None

    orig_dur = prof_o.get("duration_s")
    sub_dur = prof_s.get("duration_s")
    dur_delta = round(float(sub_dur) - float(orig_dur), 3) if (orig_dur is not None and sub_dur is not None) else None

    orig_first_pts = prof_o.get("first_pts_s")
    sub_first_pts = prof_s.get("first_pts_s")
    first_pts_delta = (
        round(float(sub_first_pts) - float(orig_first_pts), 4)
        if (orig_first_pts is not None and sub_first_pts is not None) else None
    )

    orig_av_off = prof_o.get("av_start_offset_s")
    sub_av_off = prof_s.get("av_start_offset_s")
    av_off_delta = (
        round(float(sub_av_off) - float(orig_av_off), 4)
        if (orig_av_off is not None and sub_av_off is not None) else None
    )
    orig_av_dd = prof_o.get("av_duration_diff_s")
    sub_av_dd = prof_s.get("av_duration_diff_s")
    av_dd_delta = (
        round(float(sub_av_dd) - float(orig_av_dd), 4)
        if (orig_av_dd is not None and sub_av_dd is not None) else None
    )

    stream_cmp = {
        "orig_container": prof_o.get("container_format"),
        "sub_container": prof_s.get("container_format"),
        "orig_codec": prof_o.get("video_codec"),
        "sub_codec": prof_s.get("video_codec"),
        "orig_resolution": prof_o.get("resolution"),
        "sub_resolution": prof_s.get("resolution"),
        "orig_fps": orig_fps,
        "sub_fps": sub_fps,
        "fps_delta": fps_delta,
        "fps_resampled": fps_resampled,
        "orig_duration_s": orig_dur,
        "sub_duration_s": sub_dur,
        "duration_delta_s": dur_delta,
        "orig_bitrate_kbps": prof_o.get("video_bitrate_kbps"),
        "sub_bitrate_kbps": prof_s.get("video_bitrate_kbps"),
        "orig_gop_frames": prof_o.get("regular_gop_frames"),
        "sub_gop_frames": prof_s.get("regular_gop_frames"),
        "orig_has_audio": prof_o.get("has_audio"),
        "sub_has_audio": prof_s.get("has_audio"),
    }
    ts_cmp = {
        "orig_first_pts_s": orig_first_pts,
        "sub_first_pts_s": sub_first_pts,
        "first_pts_delta_s": first_pts_delta,
        "orig_time_base": prof_o.get("video_time_base"),
        "sub_time_base": prof_s.get("video_time_base"),
        "orig_frame_rate_mode": prof_o.get("frame_rate_mode"),
        "sub_frame_rate_mode": prof_s.get("frame_rate_mode"),
        "orig_pts_gaps": prof_o.get("pts_gaps"),
        "sub_pts_gaps": prof_s.get("pts_gaps"),
        "orig_dts_reversals": prof_o.get("dts_reversals"),
        "sub_dts_reversals": prof_s.get("dts_reversals"),
        "orig_duplicate_pts": prof_o.get("duplicate_pts"),
        "sub_duplicate_pts": prof_s.get("duplicate_pts"),
        "av_sync_delta": {
            "orig_av_start_offset_s": orig_av_off,
            "sub_av_start_offset_s": sub_av_off,
            "start_offset_delta_s": av_off_delta,
            "orig_av_duration_diff_s": orig_av_dd,
            "sub_av_duration_diff_s": sub_av_dd,
            "duration_diff_delta_s": av_dd_delta,
        },
    }
    return stream_cmp, ts_cmp


def _run_original_comparison(
    submitted_path: Path,
    original_path: Optional[Path],
    original_info: Dict[str, Any],
) -> Dict[str, Any]:
    if original_path is None:
        return {
            "assessment": "INCONCLUSIVE",
            "findings": [{"kind": "ORIGINAL_RECORDING_NOT_SELECTED", "severity": "moderate",
                          "message": "No original recording was selected, so no frame comparison was made."}],
            "original": original_info,
            "frame_comparison": {},
            "stream_comparison": {},
            "timestamp_comparison": {},
            "characteristics_table": [],
            "characteristics_summary": {},
            "epistemic_breakdown": build_epistemic_breakdown(
                "original_recording_comparison", {"ok": False, "error": "No original recording selected"}, [], [],
                original_info,
            ),
            "thresholds": MODE3_THRESHOLDS,
        }

    orig_path = Path(original_path)
    orig_sha = sha256_file_readonly(orig_path)
    sub_sha = sha256_file_readonly(submitted_path)
    base = {"original": original_info, "original_sha256": orig_sha, "submitted_sha256": sub_sha,
            "thresholds": MODE3_THRESHOLDS}

    prof_o = extract_export_profile(orig_path)
    prof_s = extract_export_profile(submitted_path)

    if orig_sha == sub_sha:
        char_eval = evaluate_11_characteristics(prof_s, prof_o if prof_o.get("ok") else None, comparison_context="mode3")
        stream_cmp, ts_cmp = _build_mode3_stream_and_timestamp_comparison(prof_o, prof_s, fps_resampled=False)
        findings = [{
            "kind": "BIT_EXACT_MATCH",
            "severity": "info",
            "message": "Submitted video is byte-for-byte identical to the selected original recording (SHA-256 identical). "
                       "This does not establish that the original itself is authentic.",
        }]
        return {
            **base,
            "assessment": "NO SIGNIFICANT ANOMALY DETECTED",
            "findings": findings,
            "frame_comparison": {},
            "stream_comparison": stream_cmp,
            "timestamp_comparison": ts_cmp,
            "characteristics_table": char_eval["rows"],
            "characteristics_summary": char_eval["summary"],
            "epistemic_breakdown": build_epistemic_breakdown(
                "original_recording_comparison", prof_s, char_eval["rows"], findings, original_info
            ),
        }

    pr_o = fx_probe.probe(str(orig_path))
    pr_s = fx_probe.probe(str(submitted_path))
    if not pr_o.ok or not pr_s.ok:
        findings = [{"kind": "UNREADABLE_STREAM", "severity": "high",
                     "message": "Could not probe both original and submitted videos."}]
        char_eval = evaluate_11_characteristics(prof_s, prof_o if prof_o.get("ok") else None, comparison_context="mode3")
        return {
            **base,
            "assessment": "INCONCLUSIVE",
            "findings": findings,
            "frame_comparison": {},
            "stream_comparison": {},
            "timestamp_comparison": {},
            "characteristics_table": char_eval["rows"],
            "characteristics_summary": char_eval["summary"],
            "epistemic_breakdown": build_epistemic_breakdown(
                "original_recording_comparison", prof_s, char_eval["rows"], findings, original_info
            ),
        }

    ff_o = frame_features.extract_features(str(orig_path))
    ff_s = frame_features.extract_features(str(submitted_path))
    no, ns = len(ff_o), len(ff_s)
    if no == 0 or ns == 0:
        findings = [{"kind": "NO_DECODED_FRAMES", "severity": "high",
                     "message": "Zero decoded frames in original or submitted video."}]
        char_eval = evaluate_11_characteristics(prof_s, prof_o, comparison_context="mode3")
        return {
            **base,
            "assessment": "INCONCLUSIVE",
            "findings": findings,
            "frame_comparison": {"original_frames": no, "submitted_frames": ns},
            "stream_comparison": {},
            "timestamp_comparison": {},
            "characteristics_table": char_eval["rows"],
            "characteristics_summary": char_eval["summary"],
            "epistemic_breakdown": build_epistemic_breakdown(
                "original_recording_comparison", prof_s, char_eval["rows"], findings, original_info
            ),
        }

    fps_o = prof_o.get("nominal_fps") or prof_o.get("average_frame_rate")
    fps_s = prof_s.get("nominal_fps") or prof_s.get("average_frame_rate")
    fps_resampled = bool(
        fps_o and fps_s and float(fps_o) > 0 and float(fps_s) > 0
        and abs(float(fps_o) - float(fps_s)) > max(0.5, 0.05 * float(fps_o))
    )
    expected_step = (float(fps_o) / float(fps_s)) if fps_resampled else 1.0

    al = _align(ff_o, ff_s, expected_step=expected_step)
    mapping: List[Optional[int]] = al["mapping"]
    run_o = al["run_o"]
    matched_pairs = [(si, o) for si, o in enumerate(mapping) if o is not None]
    matched_sub = len(matched_pairs)
    matched_orig = sorted({o for _, o in matched_pairs})
    overlap_ratio = matched_sub / float(ns)

    encoding_diffs: List[str] = []
    for k in ("video_codec", "resolution", "nominal_fps", "audio_codec", "audio_sample_rate", "regular_gop_frames"):
        if prof_o.get(k) != prof_s.get(k):
            encoding_diffs.append(f"{k}: orig={prof_o.get(k)} vs sub={prof_s.get(k)}")

    char_eval = evaluate_11_characteristics(prof_s, prof_o, comparison_context="mode3")
    stream_cmp, ts_cmp = _build_mode3_stream_and_timestamp_comparison(prof_o, prof_s, fps_resampled=fps_resampled)

    comparison: Dict[str, Any] = {
        "original_frames": no,
        "submitted_frames": ns,
        "matched_submitted_frames": matched_sub,
        "overlap_ratio_submitted": round(overlap_ratio, 3),
        "matched_unique_original_frames": len(matched_orig),
        "fps_resampled": fps_resampled,
    }

    if overlap_ratio < MODE3_THRESHOLDS["min_overlap_ratio_submitted"] or \
            len(matched_orig) < MODE3_THRESHOLDS["min_matched_original_frames"]:
        findings = [{
            "kind": "NOT_SAME_FOOTAGE",
            "severity": "info",
            "message": (
                f"The recordings do not appear to depict the same footage: only "
                f"{matched_sub} of {ns} submitted frame(s) ({overlap_ratio:.0%}) match the "
                "selected original. No frame-level conclusion is drawn; check that the "
                "correct original recording was selected."
            ),
        }]
        return {
            **base,
            "assessment": "INCONCLUSIVE",
            "findings": findings,
            "encoding_differences": encoding_diffs,
            "frame_comparison": comparison,
            "stream_comparison": stream_cmp,
            "timestamp_comparison": ts_cmp,
            "characteristics_table": char_eval["rows"],
            "characteristics_summary": char_eval["summary"],
            "epistemic_breakdown": build_epistemic_breakdown(
                "original_recording_comparison", prof_s, char_eval["rows"], findings, original_info
            ),
        }

    first_o, last_o = matched_orig[0], matched_orig[-1]
    matched_runs = {int(run_o[o]) for o in matched_orig}
    head_trim = list(range(0, first_o))
    tail_trim = list(range(last_o + 1, no))
    if not fps_resampled:
        # Interior original frames not matched, excluding frames of a static run that is represented
        interior_missing = [
            o for o in range(first_o, last_o + 1)
            if o not in set(matched_orig) and int(run_o[o]) not in matched_runs
        ]
    else:
        # Under FPS resampling, uniform stride gaps are expected; flag only genuine temporal gaps.
        interior_missing = []
        min_fps = min(float(fps_o), float(fps_s))
        gap_tol_s = max(3.0 / max(min_fps, 1.0), 0.35)
        for (si_a, o_a), (si_b, o_b) in zip(matched_pairs, matched_pairs[1:]):
            if o_b <= o_a + 1:
                continue
            dt_o = float(ff_o.t[o_b] - ff_o.t[o_a]) if (not np.isnan(ff_o.t[o_a]) and not np.isnan(ff_o.t[o_b])) else (o_b - o_a) / float(fps_o)
            dt_s = float(ff_s.t[si_b] - ff_s.t[si_a]) if (not np.isnan(ff_s.t[si_a]) and not np.isnan(ff_s.t[si_b])) else (si_b - si_a) / float(fps_s)
            if (dt_o - dt_s) > gap_tol_s:
                for o_mid in range(o_a + 1, o_b):
                    if int(run_o[o_mid]) not in matched_runs:
                        interior_missing.append(o_mid)

    first_s = matched_pairs[0][0]
    last_s = matched_pairs[-1][0]
    interior_additional = [si for si in range(first_s, last_s + 1) if mapping[si] is None]
    edge_additional = [si for si in range(ns) if mapping[si] is None and (si < first_s or si > last_s)]

    reordered_steps = 0
    repeated: List[int] = []
    prev_o: Optional[int] = None
    repeat_streak = 0
    max_upsample_repeat = (math.ceil(float(fps_s) / float(fps_o)) + 1) if (fps_resampled and float(fps_s) > float(fps_o)) else 1
    for _si, o in matched_pairs:
        if prev_o is not None:
            if o < prev_o and int(run_o[o]) != int(run_o[prev_o]):
                reordered_steps += 1
                repeat_streak = 0
            elif o == prev_o and al["run_end"][int(run_o[o])] == al["run_start"][int(run_o[o])]:
                repeat_streak += 1
                if not fps_resampled or repeat_streak >= max_upsample_repeat:
                    repeated.append(o)
            else:
                repeat_streak = 0
        prev_o = o

    findings: List[Dict[str, Any]] = []
    if fps_resampled:
        findings.append({
            "kind": "FPS_RESAMPLED_COMPARISON",
            "severity": "info",
            "orig_fps": fps_o,
            "sub_fps": fps_s,
            "message": (
                f"Original and submitted recordings have different frame rates (orig={fps_o} fps vs sub={fps_s} fps). "
                "Frame alignment was adjusted for resampling; cadence-consistent skipped or duplicated frames are not "
                "flagged as deletions, though 1:1 frame-exact verification is limited."
            ),
        })
    if head_trim or tail_trim:
        findings.append({
            "kind": "PARTIAL_COVERAGE_OF_ORIGINAL",
            "severity": "info",
            "covered_original_frames": [first_o, last_o],
            "t_start": _t(ff_o, first_o),
            "t_end": _t(ff_o, last_o),
            "message": (f"Submitted footage covers original frames {first_o}-{last_o} "
                        f"(t={_t(ff_o, first_o)}s to {_t(ff_o, last_o)}s); {len(head_trim)} frame(s) before and "
                        f"{len(tail_trim)} after are not included (consistent with exporting a time window)."),
        })
    gap_hi = MODE3_THRESHOLDS["interior_gap_high_severity_frames"]
    if interior_missing:
        segs = _segments(interior_missing)
        findings.append({
            "kind": "MISSING_FRAMES_VS_ORIGINAL",
            "severity": "high" if len(interior_missing) >= gap_hi else "moderate",
            "count": len(interior_missing),
            "segments": [{"original_frames": [a, b], "t_start": _t(ff_o, a), "t_end": _t(ff_o, b)} for a, b in segs[:20]],
            "message": (f"{len(interior_missing)} original frame(s) inside the covered window have no match in the "
                        f"submitted footage ({len(segs)} segment(s), first at original frame {segs[0][0]}). "
                        "An indicator for review (deletion is one possible explanation), not proof."),
        })
    if interior_additional:
        findings.append({
            "kind": "ADDITIONAL_OR_SUBSTITUTED_FRAMES",
            "severity": "high" if len(interior_additional) >= gap_hi else "moderate",
            "count": len(interior_additional),
            "sample_indices": interior_additional[:20],
            "message": (f"{len(interior_additional)} submitted frame(s) inside the aligned window match no original "
                        "frame. An indicator for review (insertion or substitution are possible explanations), not proof."),
        })
    if edge_additional:
        findings.append({
            "kind": "UNMATCHED_FRAMES_AT_EDGES",
            "severity": "low",
            "count": len(edge_additional),
            "sample_indices": edge_additional[:20],
            "message": f"{len(edge_additional)} submitted frame(s) before/after the aligned window match no original frame.",
        })
    if repeated:
        findings.append({
            "kind": "REPEATED_ORIGINAL_FRAMES",
            "severity": "moderate",
            "count": len(repeated),
            "sample_indices": sorted(set(repeated))[:20],
            "message": f"{len(repeated)} repeat(s) of non-static original frame(s) in the submitted footage.",
        })
    if reordered_steps > 0:
        findings.append({
            "kind": "REORDERED_FRAME_SEQUENCE",
            "severity": "high",
            "count": reordered_steps,
            "message": (f"The aligned frame sequence moves backwards relative to the original {reordered_steps} "
                        "time(s), outside static runs. An indicator for review, not proof."),
        })
    if encoding_diffs:
        findings.append({
            "kind": "ENCODING_DIFFERENCE",
            "severity": "low",
            "differences": encoding_diffs,
            "message": "The submitted file is not bit-identical and its encoding differs from the original "
                       "(consistent with re-export/transcoding): " + "; ".join(encoding_diffs),
        })
    elif orig_sha != sub_sha:
        findings.append({
            "kind": "NOT_BIT_IDENTICAL",
            "severity": "info",
            "message": "The submitted file is not byte-identical to the original although the measured encoding "
                       "parameters agree.",
        })

    high_cnt = sum(1 for f in findings if f.get("severity") == "high")
    mod_cnt = sum(1 for f in findings if f.get("severity") == "moderate")
    if high_cnt >= 1:
        assessment = "HIGH FORENSIC CONCERN"
    elif mod_cnt >= 1:
        assessment = "POTENTIAL INCONSISTENCY DETECTED"
    else:
        assessment = "NO SIGNIFICANT ANOMALY DETECTED"

    comparison.update({
        "covered_original_frames": [first_o, last_o],
        "head_frames_not_covered": len(head_trim),
        "tail_frames_not_covered": len(tail_trim),
        "missing_from_submitted_count": len(interior_missing),
        "additional_or_substituted_count": len(interior_additional),
        "unmatched_edge_frames": len(edge_additional),
        "duplicated_frame_count": len(repeated),
        "reordered_steps": reordered_steps,
    })
    epistemic = build_epistemic_breakdown(
        "original_recording_comparison", prof_s, char_eval["rows"], findings, baseline_info=original_info
    )
    return {
        **base,
        "assessment": assessment,
        "findings": findings,
        "encoding_differences": encoding_diffs,
        "frame_comparison": comparison,
        "stream_comparison": stream_cmp,
        "timestamp_comparison": ts_cmp,
        "characteristics_table": char_eval["rows"],
        "characteristics_summary": char_eval["summary"],
        "epistemic_breakdown": epistemic,
    }


def run_advanced_source_integrity(
    source_id: str,
    case_id: str,
    *,
    mode: str = "submitted_only",
    reference_profile: Optional[Dict[str, Any]] = None,
    reference_profile_bytes: Optional[bytes] = None,
    reference_profile_name: str = "",
    selected_characteristics: Optional[Dict[str, Any]] = None,
    characteristic_keys: Optional[List[str]] = None,
    preset_id: Optional[str] = None,
    provenance_claim: str = "",
    original_source_id: Optional[str] = None,
    actor: str = "Self-declared Investigator",
) -> Dict[str, Any]:
    """Run Advanced CCTV Source Integrity in Mode 1, 2, or 3 on a registered case recording.

    Mode 2 compares against an investigator-supplied reference profile JSON OR structured
    selected_characteristics / illustrative preset (all self-declared; hashed and kept, never labelled verified).
    Mode 3 compares against another registered CCTV recording of the same case selected by the investigator as the
    original; it must pass the Gatekeeper (intake hash re-verified). Arbitrary file paths are not accepted.
    Raises ValueError (no record written) for invalid input or a Gatekeeper refusal.
    """
    mode = LEGACY_MODE_ALIASES.get(mode, mode)
    if mode not in ADVANCED_MODES:
        raise ValueError(f"Unsupported advanced examination mode '{mode}'. Must be one of {ADVANCED_MODES}.")

    if not str(case_id or "").strip():
        raise ValueError("case_id is required.")
    src = db_manager.get_source_by_id(source_id)
    if not src:
        raise ValueError(f"Unknown evidence source '{source_id}'.")
    if str(src.get("investigation_id") or "").strip() != str(case_id or "").strip():
        raise ValueError(f"Evidence source '{source_id}' does not belong to investigation '{case_id}'.")

    profile_dict: Optional[Dict[str, Any]] = None
    norm_selected_chars: Optional[Dict[str, Any]] = None
    resolved_char_keys: Optional[List[str]] = None
    used_preset: Optional[Dict[str, Any]] = None

    if mode == "reference_profile_comparison":
        has_json_input = (reference_profile_bytes is not None) or (reference_profile is not None)
        has_ui_input = (selected_characteristics is not None) or bool(preset_id)
        if has_json_input and has_ui_input:
            raise ValueError("Choose either a reference profile JSON or characteristic/preset selection, not both.")
        if characteristic_keys is not None:
            if not isinstance(characteristic_keys, (list, tuple, set)) or not characteristic_keys:
                raise ValueError("characteristic_keys must be a non-empty list of canonical characteristic keys.")
            bad_keys = [k for k in characteristic_keys if k not in CANONICAL_EXPORT_CHARACTERISTICS]
            if bad_keys:
                raise ValueError("Unknown characteristic key(s): " + ", ".join(str(k) for k in bad_keys))
            resolved_char_keys = [k for k in CANONICAL_EXPORT_CHARACTERISTICS if k in set(characteristic_keys)]

        if has_ui_input:
            if preset_id:
                if preset_id not in ILLUSTRATIVE_EXPORT_PRESETS:
                    raise ValueError(f"Unknown illustrative export preset '{preset_id}'.")
                used_preset = ILLUSTRATIVE_EXPORT_PRESETS[preset_id]
                raw_sel = dict(used_preset["characteristics"])
                if isinstance(selected_characteristics, dict):
                    raw_sel = dict(selected_characteristics)
            else:
                raw_sel = selected_characteristics

            norm_selected_chars, flat_fields, sel_errors = validate_selected_characteristics(raw_sel)
            if sel_errors:
                raise ValueError("Invalid characteristic selection: " + "; ".join(sel_errors))
            if len(norm_selected_chars) < 2:
                raise ValueError("Select at least 2 export characteristics for Mode 2 comparison.")
            if resolved_char_keys is None:
                resolved_char_keys = list(norm_selected_chars.keys())
            claim_txt = str(provenance_claim or (used_preset["provenance_claim"] if used_preset else "")
                            or "Illustrative self-selected profile").strip()
            profile_dict = {
                "profile_id": preset_id or "UI-CHARACTERISTIC-SELECTION",
                "provenance_claim": claim_txt,
                "version": "1.0",
                "selection_origin": used_preset["origin"] if used_preset else "SELF_DECLARED_CHARACTERISTIC_SELECTION",
                "independently_verified": False,
                "reference_fields": flat_fields,
            }
        else:
            if reference_profile_bytes is not None:
                try:
                    profile_dict = json.loads(reference_profile_bytes.decode("utf-8"))
                except Exception as exc:
                    raise ValueError(f"The reference profile is not valid UTF-8 JSON: {exc}") from exc
            else:
                profile_dict = reference_profile
            if profile_dict is not None:
                _rf, _if, _claim, errors = validate_reference_profile(profile_dict)
                if errors:
                    raise ValueError("Invalid reference profile: " + "; ".join(errors))

    from services.gatekeeper import gatekeeper

    gk_dec = gatekeeper.authorize_operation(source_id, "ADVANCED_SOURCE_INTEGRITY", case_id=case_id)
    if not gk_dec.allowed:
        raise ValueError(f"Gatekeeper refused the examination of '{source_id}' ({gk_dec.state}): {gk_dec.reason}")

    orig_src = None
    if mode == "original_recording_comparison" and original_source_id is not None:
        if not str(original_source_id).strip():
            raise ValueError("Original source ID cannot be empty.")
        if original_source_id == source_id:
            raise ValueError("The original recording must be a different registered recording from the one examined.")
        orig_src = db_manager.get_source_by_id(original_source_id)
        if not orig_src or str(orig_src.get("investigation_id") or "").strip() != str(case_id or "").strip():
            raise ValueError(f"Original source '{original_source_id}' does not belong to investigation '{case_id}'.")
        if str(orig_src.get("modality") or "").upper() != "CCTV":
            raise ValueError(f"Original source '{original_source_id}' is not a CCTV recording.")
        gk_orig = gatekeeper.authorize_operation(original_source_id, "ADVANCED_SOURCE_INTEGRITY_ORIGINAL", case_id=case_id)
        if not gk_orig.allowed:
            raise ValueError(f"Gatekeeper refused the original recording '{original_source_id}' "
                             f"({gk_orig.state}): {gk_orig.reason}")

    target_path = Path(str(src.get("file_path") or ""))
    record_id = new_record_id("ADVINT")
    submitted_sha = sha256_file_readonly(target_path) if target_path.is_file() else ""
    limitations = [
        "Re-encoding with identical codec/resolution/fps can mask metadata cues; frame/GOP indicators still require "
        "human corroboration.",
        "An anomaly is an indicator for review, not proof of tampering.",
        "The absence of detectable anomalies must NEVER be interpreted as a guarantee that footage is authentic.",
    ]

    if mode == "submitted_only":
        detail = _run_submitted_only(target_path)
    elif mode == "reference_profile_comparison":
        provenance: Dict[str, Any] = {
            "origin": used_preset["origin"] if used_preset else "SELF_DECLARED",
            "independently_verified": False,
        }
        if used_preset:
            provenance["preset_id"] = used_preset["preset_id"]
            provenance["preset_disclaimer"] = used_preset["disclaimer"]
        if profile_dict is not None:
            retained_payload = dict(profile_dict)
            if norm_selected_chars is not None:
                retained_payload["selected_characteristics"] = norm_selected_chars
            raw = reference_profile_bytes if reference_profile_bytes is not None else \
                json.dumps(retained_payload, sort_keys=True, indent=2, default=str).encode("utf-8")
            prof_sha, kept = retain_reference_profile(
                case_id, source_id, raw,
                reference_profile_name or (f"{preset_id}.json" if preset_id else "ui_selection.json"),
            )
            _rf, _if, claim, _e = validate_reference_profile(profile_dict)
            provenance.update({
                "profile_id": str(profile_dict.get("profile_id") or ""),
                "provenance_claim": claim,
                "version": str(profile_dict.get("version") or ""),
                "file_name": reference_profile_name or (f"{preset_id}.json" if preset_id else ""),
                "sha256": prof_sha,
                "retained_copy": str(kept),
            })
        limitations.append("The reference profile or characteristic preset is self-declared/self-selected by the "
                           "investigator and is NOT a universal CCTV standard; its provenance was not verified by TRACE-AI.")
        detail = _run_reference_profile(
            target_path,
            profile_dict,
            provenance,
            selected_characteristics=norm_selected_chars,
            characteristic_keys=resolved_char_keys,
        )
    else:
        original_info: Dict[str, Any] = {}
        orig_path: Optional[Path] = None
        if orig_src is not None:
            orig_path = Path(str(orig_src.get("file_path") or ""))
            original_info = {
                "source_id": original_source_id,
                "source_name": orig_src.get("source_name"),
                "camera_id": orig_src.get("camera_id"),
                "intake_sha256": orig_src.get("sha256_hash"),
                "selection": "Selected by the investigator as the original; not independently established as "
                             "camera-original.",
                "gatekeeper": "allowed (intake hash re-verified)",
            }
        limitations.append("The 'original' is the registered recording the investigator selected; TRACE-AI does not "
                           "establish that it is camera-original.")
        detail = _run_original_comparison(target_path, orig_path, original_info)

    assessment = detail.get("assessment") or "INCONCLUSIVE"
    post_sha = sha256_file_readonly(target_path) if target_path.is_file() else ""
    hash_preserved = bool(submitted_sha and post_sha and post_sha == submitted_sha)
    findings_out = list(detail.get("findings") or [])
    if submitted_sha and post_sha != submitted_sha:
        findings_out.insert(0, {
            "kind": "POST_ANALYSIS_HASH_MISMATCH",
            "severity": "high",
            "message": f"Submitted file SHA-256 changed during examination (before={submitted_sha}, after={post_sha}).",
        })
        assessment = ADVANCED_OUTCOMES[2]
    record = {
        "record_id": record_id,
        "capability": "ADVANCED_CCTV_SOURCE_INTEGRITY",
        "mode": mode,
        "mode_label": MODE_LABELS.get(mode, mode),
        "examined_at": datetime.now().isoformat(timespec="seconds"),
        "actor": actor,
        "evidence_id": source_id,
        "examined_file": str(target_path),
        "sha256_examined": submitted_sha,
        "sha256_post_analysis": post_sha,
        "hash_preserved_during_analysis": hash_preserved,
        "assessment": assessment,
        "findings": findings_out,
        "detail": detail,
        "limitations": limitations,
    }
    extra = ""
    if mode == "reference_profile_comparison":
        extra = f"; profile_sha256={(detail.get('reference_provenance') or {}).get('sha256', '-')}"
    elif mode == "original_recording_comparison":
        extra = f"; original_source={original_source_id or '-'}"
    report_path = save_examination_record(
        case_id=case_id,
        source_id=source_id,
        capability="ADVANCED_CCTV_SOURCE_INTEGRITY",
        record=record,
        custody_action="ADVANCED_CCTV_SOURCE_INTEGRITY",
        actor=actor,
        expected_sha256=str(src.get("sha256_hash") or ""),
        actual_sha256=submitted_sha,
        custody_details=f"record={record_id}; mode={mode}; outcome={assessment}; findings={len(record['findings'])}{extra}",
    )
    record["report_path"] = str(report_path)
    return record
