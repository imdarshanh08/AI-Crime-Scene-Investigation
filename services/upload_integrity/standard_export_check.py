"""Option B — Standard CCTV Export Integrity Check.

Separate from Digital Forensics (Option A) and SHA-256 verification.
Extracts real container, stream, GOP/keyframe, bitrate, timing, and A/V sync
characteristics using PyAV (`services.forensics.probe`) + `video_tests` / `audio_tests`
and compares them against ONE of three baselines:

  registered_source      another CCTV recording registered in the same case (Gatekeeper-checked)
  investigator_profile   an export-profile JSON supplied by the investigator (self-declared; validated,
                         hashed and kept as an exact copy; never treated as verified)
  no_external_baseline   no baseline: only internal stream checks, plus agreement with the metadata registered
                         at intake (which was derived from the same file, so it is not independent corroboration)

There are no built-in "universal CCTV settings". Missing reference properties are listed, never invented.
Matching export characteristics never prove authenticity; a mismatch is an indicator, never proof of tampering.
When nothing could be compared, the outcome is INCONCLUSIVE.
"""

from __future__ import annotations

import json
import re
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from services.forensics import audio_tests, probe as fx_probe, video_tests
from services.upload_integrity.export_characteristics import (
    CANONICAL_EXPORT_CHARACTERISTICS,
    build_epistemic_breakdown,
    evaluate_11_characteristics,
)
from services.upload_integrity.store import (
    new_record_id,
    retain_reference_profile,
    save_examination_record,
    sha256_file_readonly,
)
from storage import db_manager

STANDARD_OUTCOMES = (
    "NO SIGNIFICANT ANOMALY DETECTED",
    "POTENTIAL INCONSISTENCY DETECTED",
    "HIGH FORENSIC CONCERN",
    "INCONCLUSIVE",
)

BASELINE_MODES = ("registered_source", "investigator_profile", "no_external_baseline")

# Every tolerance used by the comparison; written into each report.
COMPARISON_THRESHOLDS: Dict[str, Any] = {
    "frame_rate_tolerance_fps": "max(0.5 fps, 5% of reference)",
    "gop_tolerance_frames": 2,
    "bitrate_max_ratio": 2.0,
    "duration_tolerance_s": "max(0.5 s, 2% of reference)",
    "av_start_offset_tolerance_s": 0.1,
    "vfr_interval_cov_threshold": 0.15,
}

# Comparable fields: key -> (label, severity of a mismatch, expected type)
_EXACT_FIELDS: List[Tuple[str, str, str, str]] = [
    ("container_format", "Container format", "high", "str"),
    ("video_codec", "Video codec", "high", "str"),
    ("resolution", "Resolution & dimensions", "high", "resolution"),
    ("frame_rate_mode", "Frame-rate mode (CFR/VFR)", "moderate", "fps_mode"),
    ("pixel_format", "Pixel format", "low", "str"),
    ("has_audio", "Audio stream presence", "moderate", "bool"),
    ("audio_codec", "Audio codec", "moderate", "str"),
    ("audio_sample_rate", "Audio sample rate", "moderate", "posint"),
    ("encoder_tag", "Encoder tag metadata", "low", "str"),
    ("reported_creation_time", "Container creation_time metadata", "low", "str"),
]
_NUMERIC_FIELDS: Dict[str, str] = {
    "nominal_fps": "posnum",
    "average_frame_rate": "posnum",
    "regular_gop_frames": "posint",
    "video_bitrate_kbps": "posnum",
    "duration_s": "posnum",
    "av_start_offset_s": "num",
}
# Descriptive keys allowed in an investigator profile (not compared).
_DESCRIPTIVE_KEYS = {"profile_id", "provenance_claim", "source_documentation", "provenance", "version", "notes",
                     "system", "exported_by", "export_software"}
# Keys produced by extract_export_profile that are accepted in a profile but not compared.
_PROFILE_OUTPUT_KEYS = {
    "ok", "error", "file_name", "size_bytes", "container_format_long", "video_codec_long", "video_profile", "width",
    "height", "guessed_frame_rate", "interval_cov", "container_bitrate_bps", "container_bitrate_kbps",
    "stream_bitrate_bps", "video_packets",
    "keyframe_count", "gop_min_frames", "gop_max_frames", "gop_std_frames", "off_cadence_keyframes", "mean_frame_kb",
    "nonkey_p95_kb", "encoding_regime_changes", "pts_gaps", "dts_reversals", "duplicate_pts", "missing_pts",
    "video_time_base", "first_pts_s", "last_pts_s", "b_frame_reorderings", "pts_monotonic",
    "stream_count", "audio_channels", "audio_bitrate_kbps", "av_duration_diff_s", "timestamps_of_interest",
}
COMPARABLE_KEYS = {k for k, *_ in _EXACT_FIELDS} | set(_NUMERIC_FIELDS)

_CHAR_TO_PROFILE_FIELDS: Dict[str, Tuple[str, ...]] = {
    "container_format": ("container_format",),
    "video_codec": ("video_codec", "pixel_format"),
    "resolution": ("resolution",),
    "frame_rate": ("nominal_fps", "average_frame_rate", "frame_rate_mode"),
    "bitrate": ("video_bitrate_kbps",),
    "gop_keyframe_interval": ("regular_gop_frames",),
    "timestamp_convention": (),
    "metadata_expectations": ("encoder_tag", "reported_creation_time"),
    "audio_codec": ("audio_codec",),
    "audio_properties": ("has_audio", "audio_sample_rate"),
    "av_sync": ("av_start_offset_s",),
}


def extract_export_profile(video_path: str | Path) -> Dict[str, Any]:
    """Extract factual technical export characteristics without fabricating missing tags."""
    p = Path(video_path)
    if not p.is_file():
        return {"ok": False, "error": f"File not found: {p}", "file_name": p.name}

    pr = fx_probe.probe(str(p))
    if not pr.ok or pr.video is None:
        return {"ok": False, "error": pr.error or "Container/video stream unreadable", "file_name": p.name}

    v = pr.video
    c = pr.container
    meta_test = video_tests.test_metadata(pr)
    ts_test = video_tests.test_timestamps(pr)
    comp_test = video_tests.test_compression(pr)
    av_test = audio_tests.run_av_sync_test(pr, None)

    order = np.argsort(np.nan_to_num(v.pts, nan=np.inf))
    pts_sorted = v.pts[order]
    key_sorted = v.keyframe[order]
    size_sorted = v.size[order]
    valid = ~np.isnan(pts_sorted)
    key_v = key_sorted[valid]
    size_v = size_sorted[valid]

    kf_idx = np.flatnonzero(key_v)
    gops = np.diff(kf_idx) if len(kf_idx) >= 2 else np.asarray([], dtype=int)
    nonkey = size_v[~key_v]

    width = v.info.get("width")
    height = v.info.get("height")
    interval_cov = ts_test.metrics.get("interval_cov")
    fps_mode = None
    if interval_cov is not None:
        fps_mode = "VFR" if float(interval_cov) > 0.15 else "CFR"

    profile: Dict[str, Any] = {
        "ok": True,
        "file_name": p.name,
        "size_bytes": pr.file.get("size_bytes"),
        "container_format": c.get("format"),
        "container_format_long": c.get("format_long"),
        "video_codec": v.codec,
        "video_codec_long": v.info.get("codec_long"),
        "video_profile": v.info.get("profile"),
        "pixel_format": v.info.get("pix_fmt"),
        "width": width,
        "height": height,
        "resolution": f"{width}x{height}" if width and height else None,
        "average_frame_rate": round(float(v.info["average_rate"]), 3) if v.info.get("average_rate") else None,
        "guessed_frame_rate": round(float(v.info["guessed_rate"]), 3) if v.info.get("guessed_rate") else None,
        "nominal_fps": ts_test.metrics.get("nominal_fps"),
        "frame_rate_mode": fps_mode,
        "interval_cov": interval_cov,
        "duration_s": round(float(meta_test.metrics.get("duration_s") or 0.0), 3) if meta_test.metrics.get("duration_s") is not None else None,
        "container_bitrate_bps": c.get("bit_rate"),
        "container_bitrate_kbps": round(float(c["bit_rate"]) / 1000.0, 1) if c.get("bit_rate") else None,
        "video_bitrate_kbps": comp_test.metrics.get("bitrate_kbps"),
        "stream_bitrate_bps": v.info.get("bit_rate"),
        "video_packets": int(len(v.pts)),
        "keyframe_count": int(len(kf_idx)),
        "regular_gop_frames": comp_test.metrics.get("regular_gop_frames"),
        "gop_min_frames": int(gops.min()) if len(gops) else None,
        "gop_max_frames": int(gops.max()) if len(gops) else None,
        "gop_std_frames": round(float(gops.std()), 3) if len(gops) else None,
        "off_cadence_keyframes": comp_test.metrics.get("off_cadence_keyframes"),
        "mean_frame_kb": comp_test.metrics.get("mean_frame_kb"),
        "nonkey_p95_kb": round(float(np.percentile(nonkey, 95)) / 1024.0, 2) if len(nonkey) else None,
        "encoding_regime_changes": comp_test.metrics.get("encoding_regime_changes"),
        "pts_gaps": ts_test.metrics.get("gaps"),
        "dts_reversals": ts_test.metrics.get("dts_reversals"),
        "duplicate_pts": ts_test.metrics.get("duplicate_pts"),
        "missing_pts": ts_test.metrics.get("missing_pts"),
        "video_time_base": round(float(v.time_base), 8) if v.time_base else None,
        "first_pts_s": ts_test.metrics.get("first_pts"),
        "last_pts_s": ts_test.metrics.get("last_pts"),
        "b_frame_reorderings": ts_test.metrics.get("b_frame_reorderings"),
        "pts_monotonic": (
            bool(
                (ts_test.metrics.get("gaps") or 0) == 0
                and (ts_test.metrics.get("dts_reversals") or 0) == 0
                and (ts_test.metrics.get("duplicate_pts") or 0) == 0
                and (ts_test.metrics.get("missing_pts") or 0) == 0
            )
            if ts_test.status == "COMPLETED" else None
        ),
        "encoder_tag": meta_test.metrics.get("encoder_tag") or "",
        "reported_creation_time": meta_test.metrics.get("reported_creation_time") or "",
        "stream_count": len(c.get("streams") or []),
        "has_audio": pr.audio is not None,
        "audio_codec": pr.audio.codec if pr.audio else None,
        "audio_sample_rate": pr.audio.info.get("sample_rate") if pr.audio else None,
        "audio_channels": pr.audio.info.get("channels") if pr.audio else None,
        "audio_bitrate_kbps": (
            round(float(pr.audio.info["bit_rate"]) / 1000.0, 1)
            if pr.audio and pr.audio.info.get("bit_rate") else None
        ),
        "av_start_offset_s": av_test.metrics.get("start_offset_s") if pr.audio else None,
        "av_duration_diff_s": av_test.metrics.get("duration_diff_s") if pr.audio else None,
        "timestamps_of_interest": [
            {"test_key": f.test_key, "kind": f.kind, "strength": f.strength, "t_start": f.t_start, "t_end": f.t_end, "message": f.explanation}
            for t in (meta_test, ts_test, comp_test, av_test)
            for f in t.findings
        ],
    }
    return profile


def _is_num(v: Any) -> bool:
    return isinstance(v, (int, float)) and not isinstance(v, bool) and np.isfinite(float(v))


def _check_type(key: str, kind: str, v: Any) -> Optional[str]:
    if kind == "str":
        return None if isinstance(v, str) else f"'{key}' must be text"
    if kind == "bool":
        return None if isinstance(v, bool) else f"'{key}' must be true or false"
    if kind == "resolution":
        return None if isinstance(v, str) and re.fullmatch(r"\d{1,5}x\d{1,5}", v.strip()) else \
            f"'{key}' must look like 1920x1080"
    if kind == "fps_mode":
        return None if isinstance(v, str) and v.strip().upper() in ("CFR", "VFR") else f"'{key}' must be CFR or VFR"
    if kind == "posint":
        return None if (_is_num(v) and float(v) > 0 and float(v) == int(v)) else f"'{key}' must be a positive whole number"
    if kind == "posnum":
        return None if (_is_num(v) and float(v) > 0) else f"'{key}' must be a positive number"
    if kind == "num":
        return None if _is_num(v) else f"'{key}' must be a number"
    return None


def validate_export_profile(profile: Any) -> Tuple[Dict[str, Any], List[str]]:
    """Validate an investigator-supplied export profile. Returns (comparable_fields, errors).

    Unknown keys and wrong value types are errors (nothing is silently ignored or coerced). Descriptive keys
    (profile_id, provenance_claim, version, notes, ...) and the keys produced by extract_export_profile are allowed;
    only comparable keys are returned. null values mean "not stated" and are skipped.
    """
    errors: List[str] = []
    if not isinstance(profile, dict):
        return {}, ["The export profile must be a JSON object."]
    kinds = {k: kind for k, _l, _s, kind in _EXACT_FIELDS}
    kinds.update(_NUMERIC_FIELDS)
    clean: Dict[str, Any] = {}
    for key, val in profile.items():
        if key in _DESCRIPTIVE_KEYS:
            if val is not None and not isinstance(val, (str, int, float)):
                errors.append(f"'{key}' must be text")
            continue
        if key in _PROFILE_OUTPUT_KEYS:
            continue
        if key not in kinds:
            errors.append(f"Unknown field '{key}'")
            continue
        if val is None or val == "":
            continue
        err = _check_type(key, kinds[key], val)
        if err:
            errors.append(err)
        else:
            clean[key] = val.strip() if isinstance(val, str) else val
    return clean, errors


def _compare_profiles(
    examined: Dict[str, Any],
    reference: Dict[str, Any],
    *,
    compare_duration: bool = True,
    skip_keys: Tuple[str, ...] = (),
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]], List[str]]:
    """Compare examined export profile against reference/baseline CCTV characteristics."""
    matched: List[Dict[str, Any]] = []
    deviations: List[Dict[str, Any]] = []
    missing_ref: List[str] = []

    for key, label, sev, _kind in _EXACT_FIELDS:
        if key in skip_keys:
            continue
        ev = examined.get(key)
        rv = reference.get(key)
        if rv in (None, ""):
            missing_ref.append(label)
            continue
        if ev in (None, ""):
            deviations.append({
                "characteristic": label,
                "severity": sev,
                "examined_value": ev,
                "reference_value": rv,
                "note": f"{label} present in reference ({rv}) but absent in the examined export.",
            })
        elif str(ev).lower() == str(rv).lower():
            matched.append({"characteristic": label, "value": ev})
        else:
            deviations.append({
                "characteristic": label,
                "severity": sev,
                "examined_value": ev,
                "reference_value": rv,
                "note": f"{label} differs: examined={ev}, reference={rv}.",
            })

    fps_e = examined.get("nominal_fps") or examined.get("average_frame_rate")
    fps_r = reference.get("nominal_fps") or reference.get("average_frame_rate")
    if "nominal_fps" not in skip_keys and "average_frame_rate" not in skip_keys:
        if fps_r in (None, 0):
            missing_ref.append("Frame rate (fps)")
        elif fps_e in (None, 0):
            deviations.append({
                "characteristic": "Frame rate (fps)", "severity": "moderate",
                "examined_value": fps_e, "reference_value": fps_r, "note": "Examined export frame rate unavailable.",
            })
        elif abs(float(fps_e) - float(fps_r)) <= max(0.5, 0.05 * float(fps_r)):
            matched.append({"characteristic": "Frame rate (fps)", "value": f"{fps_e} fps (ref {fps_r} fps)"})
        else:
            deviations.append({
                "characteristic": "Frame rate (fps)", "severity": "high",
                "examined_value": fps_e, "reference_value": fps_r,
                "note": f"Frame-rate difference: examined={fps_e} fps vs reference={fps_r} fps.",
            })

    gop_e = examined.get("regular_gop_frames")
    gop_r = reference.get("regular_gop_frames")
    if "regular_gop_frames" not in skip_keys:
        if gop_r is None:
            missing_ref.append("GOP length (frames)")
        elif gop_e is None:
            deviations.append({
                "characteristic": "GOP structure", "severity": "moderate",
                "examined_value": "irregular/missing", "reference_value": gop_r,
                "note": f"Examined export lacks a regular GOP cadence; reference states {gop_r} frames.",
            })
        elif abs(int(gop_e) - int(gop_r)) <= 2:
            matched.append({"characteristic": "GOP structure", "value": f"{gop_e} frames"})
        else:
            deviations.append({
                "characteristic": "GOP structure", "severity": "moderate",
                "examined_value": gop_e, "reference_value": gop_r,
                "note": f"GOP cadence differs: examined={gop_e} frames vs reference={gop_r} frames.",
            })

    br_e = examined.get("video_bitrate_kbps")
    br_r = reference.get("video_bitrate_kbps")
    if "video_bitrate_kbps" not in skip_keys:
        if br_r in (None, 0):
            missing_ref.append("Video bitrate (kbps)")
        elif br_e:
            ratio = max(float(br_e), float(br_r)) / max(min(float(br_e), float(br_r)), 1e-6)
            if ratio <= 2.0:
                matched.append({"characteristic": "Video bitrate (kbps)", "value": f"{br_e} kbps (ref {br_r} kbps)"})
            else:
                deviations.append({
                    "characteristic": "Compression / Bitrate", "severity": "moderate",
                    "examined_value": br_e, "reference_value": br_r,
                    "note": f"Bitrate differs by {ratio:.2f}x (examined={br_e} kbps vs reference={br_r} kbps).",
                })
        else:
            deviations.append({
                "characteristic": "Compression / Bitrate", "severity": "low",
                "examined_value": br_e, "reference_value": br_r, "note": "Examined export bitrate unavailable.",
            })

    if compare_duration and "duration_s" not in skip_keys:
        du_e = examined.get("duration_s")
        du_r = reference.get("duration_s")
        if du_r in (None, 0):
            missing_ref.append("Duration (s)")
        elif du_e in (None, 0):
            deviations.append({
                "characteristic": "Duration (s)", "severity": "moderate",
                "examined_value": du_e, "reference_value": du_r, "note": "Examined export duration unavailable.",
            })
        elif abs(float(du_e) - float(du_r)) <= max(0.5, 0.02 * float(du_r)):
            matched.append({"characteristic": "Duration (s)", "value": f"{du_e} s (ref {du_r} s)"})
        else:
            deviations.append({
                "characteristic": "Duration (s)", "severity": "moderate",
                "examined_value": du_e, "reference_value": du_r,
                "note": f"Duration differs: examined={du_e} s vs reference={du_r} s.",
            })

    av_r = reference.get("av_start_offset_s")
    av_e = examined.get("av_start_offset_s")
    if "av_start_offset_s" not in skip_keys:
        if av_r is None:
            missing_ref.append("A/V start offset (s)")
        elif av_e is None:
            deviations.append({
                "characteristic": "A/V start offset (s)", "severity": "moderate",
                "examined_value": None, "reference_value": av_r,
                "note": "Reference states an A/V start offset, but the examined export has no measurable audio offset.",
            })
        elif abs(float(av_e) - float(av_r)) <= 0.1:
            matched.append({"characteristic": "A/V start offset (s)", "value": f"{av_e} s (ref {av_r} s)"})
        else:
            deviations.append({
                "characteristic": "A/V start offset (s)", "severity": "moderate",
                "examined_value": av_e, "reference_value": av_r,
                "note": f"A/V start offset differs: examined={av_e} s vs reference={av_r} s.",
            })

    return matched, deviations, sorted(set(missing_ref))


def _stream_anomalies(examined_profile: Dict[str, Any]) -> List[Dict[str, Any]]:
    """Own stream-level export anomaly indicators (PTS gaps, DTS reversals, regime shifts, A/V offsets)."""
    anomalies: List[Dict[str, Any]] = []
    if int(examined_profile.get("dts_reversals") or 0) > 0:
        anomalies.append({"kind": "DECODE_ORDER_VIOLATION", "severity": "high",
                          "message": f"{examined_profile['dts_reversals']} DTS decode-order reversal(s) in container packets."})
    if int(examined_profile.get("pts_gaps") or 0) > 0:
        anomalies.append({"kind": "PTS_TIMESTAMP_GAPS", "severity": "moderate",
                          "message": f"{examined_profile['pts_gaps']} presentation timestamp gap(s) detected."})
    if int(examined_profile.get("encoding_regime_changes") or 0) > 0:
        anomalies.append({"kind": "COMPRESSION_REGIME_SHIFT", "severity": "moderate",
                          "message": f"{examined_profile['encoding_regime_changes']} compressed P-frame size regime shift(s)."})
    if int(examined_profile.get("off_cadence_keyframes") or 0) > 0:
        anomalies.append({"kind": "OFF_CADENCE_KEYFRAME", "severity": "low",
                          "message": f"{examined_profile['off_cadence_keyframes']} off-cadence keyframe(s) outside regular GOP interval."})
    for toi in examined_profile.get("timestamps_of_interest") or []:
        if toi.get("strength") in ("moderate", "strong"):
            anomalies.append({"kind": toi.get("kind"),
                              "severity": "high" if toi.get("strength") == "strong" else "moderate",
                              "message": toi.get("message")})
    return anomalies


def _assess(matched, deviations, anomalies, external_baseline: bool) -> Tuple[str, str]:
    high_devs = sum(1 for d in deviations if d.get("severity") == "high")
    mod_devs = sum(1 for d in deviations if d.get("severity") == "moderate")
    high_anom = sum(1 for a in anomalies if a.get("severity") == "high")
    mod_anom = sum(1 for a in anomalies if a.get("severity") == "moderate")
    if high_devs >= 1 and (high_anom >= 1 or mod_anom >= 1 or high_devs >= 2):
        return "HIGH FORENSIC CONCERN", "Several high-severity differences and/or stream indicators (indicators, not proof)."
    if high_anom >= 1 and mod_devs >= 1:
        return "HIGH FORENSIC CONCERN", "High-severity stream indicator with export differences (indicators, not proof)."
    if high_devs or mod_devs or high_anom or mod_anom:
        return "POTENTIAL INCONSISTENCY DETECTED", "At least one moderate/high difference or stream indicator (not proof)."
    if not external_baseline:
        return "INCONCLUSIVE", ("No external baseline was available, so export characteristics could not be compared; "
                                "internal stream checks found no indicators.")
    if not matched:
        return "INCONCLUSIVE", "Nothing comparable: the baseline states none of the examined properties."
    return "NO SIGNIFICANT ANOMALY DETECTED", (f"{len(matched)} compared propert(ies) agree with the baseline and no "
                                               "stream indicators were found (not proof of authenticity).")


def run_standard_export_integrity_check(
    source_id: str,
    case_id: str,
    *,
    reference_source_id: Optional[str] = None,
    reference_profile: Optional[Dict[str, Any]] = None,
    reference_profile_bytes: Optional[bytes] = None,
    reference_profile_name: str = "",
    selected_characteristics: Optional[List[str]] = None,
    actor: str = "Self-declared Investigator",
) -> Dict[str, Any]:
    """Compare the registered CCTV export against one baseline (see module docstring).

    Raises ValueError (and writes no record) for invalid input: unknown source, wrong case, Gatekeeper refusal of
    the examined or the reference source, both baselines given, invalid characteristic selection, or an invalid profile.
    """
    selected_set: Optional[List[str]] = None
    if selected_characteristics is not None:
        if not isinstance(selected_characteristics, (list, tuple, set)) or not selected_characteristics:
            raise ValueError("selected_characteristics must be a non-empty list of canonical characteristic keys.")
        unknown_sel = [k for k in selected_characteristics if k not in CANONICAL_EXPORT_CHARACTERISTICS]
        if unknown_sel:
            raise ValueError("Unknown characteristic key(s): " + ", ".join(str(k) for k in unknown_sel))
        selected_set = [k for k in CANONICAL_EXPORT_CHARACTERISTICS if k in set(selected_characteristics)]

    if not str(case_id or "").strip():
        raise ValueError("case_id is required.")
    src = db_manager.get_source_by_id(source_id)
    if not src:
        raise ValueError(f"Unknown evidence source '{source_id}'.")
    if str(src.get("investigation_id") or "").strip() != str(case_id or "").strip():
        raise ValueError(f"Evidence source '{source_id}' does not belong to investigation '{case_id}'.")
    if reference_source_id and (reference_profile is not None or reference_profile_bytes is not None):
        raise ValueError("Choose one baseline: a registered recording or an export-profile JSON, not both.")

    profile_dict: Optional[Dict[str, Any]] = None
    if reference_profile_bytes is not None:
        try:
            profile_dict = json.loads(reference_profile_bytes.decode("utf-8"))
        except Exception as exc:
            raise ValueError(f"The export profile is not valid UTF-8 JSON: {exc}") from exc
    elif reference_profile is not None:
        profile_dict = reference_profile
    profile_fields: Dict[str, Any] = {}
    if profile_dict is not None:
        profile_fields, errors = validate_export_profile(profile_dict)
        if errors:
            raise ValueError("Invalid export profile: " + "; ".join(errors))

    from services.gatekeeper import gatekeeper

    gk_dec = gatekeeper.authorize_operation(source_id, "STANDARD_EXPORT_CHECK", case_id=case_id)
    if not gk_dec.allowed:
        raise ValueError(f"Gatekeeper refused the examination of '{source_id}' ({gk_dec.state}): {gk_dec.reason}")

    ref_src = None
    if reference_source_id:
        if reference_source_id == source_id:
            raise ValueError("The baseline recording must be a different recording from the one examined.")
        ref_src = db_manager.get_source_by_id(reference_source_id)
        if not ref_src or str(ref_src.get("investigation_id") or "").strip() != str(case_id or "").strip():
            raise ValueError(f"Reference source '{reference_source_id}' is not in investigation '{case_id}'.")
        if str(ref_src.get("modality") or "").upper() != "CCTV":
            raise ValueError(f"Reference source '{reference_source_id}' is not a CCTV recording.")
        gk_ref = gatekeeper.authorize_operation(reference_source_id, "STANDARD_EXPORT_CHECK_BASELINE", case_id=case_id)
        if not gk_ref.allowed:
            raise ValueError(f"Gatekeeper refused the baseline recording '{reference_source_id}' "
                             f"({gk_ref.state}): {gk_ref.reason}")

    target_path = Path(str(src.get("file_path") or ""))
    record_id = new_record_id("STDEXP")
    actual_sha = sha256_file_readonly(target_path) if target_path.is_file() else ""

    limitations = [
        "Only container/stream characteristics actually present in the file are reported; no camera/NVR brand "
        "signatures or universal CCTV settings are assumed.",
        "Missing reference properties are listed explicitly and excluded from matching/mismatch scoring.",
        "A matching export profile does NOT prove authenticity; a mismatch is an indicator for review, NOT proof of "
        "tampering.",
    ]
    baseline_info: Dict[str, Any] = {}
    if profile_dict is not None:
        mode = "investigator_profile"
        raw = reference_profile_bytes if reference_profile_bytes is not None else \
            json.dumps(profile_dict, sort_keys=True, indent=2, default=str).encode("utf-8")
        prof_sha, kept = retain_reference_profile(case_id, source_id, raw, reference_profile_name)
        claim = str(profile_dict.get("provenance_claim") or profile_dict.get("source_documentation")
                    or profile_dict.get("provenance") or "").strip()
        baseline_info = {
            "type": "INVESTIGATOR_SUPPLIED_EXPORT_PROFILE",
            "origin": "SELF_DECLARED",
            "independently_verified": False,
            "profile_id": str(profile_dict.get("profile_id") or ""),
            "provenance_claim": claim,
            "file_name": reference_profile_name,
            "sha256": prof_sha,
            "retained_copy": str(kept),
            "compared_fields": profile_fields,
        }
        limitations.append("The export profile was supplied by the investigator and is self-declared; TRACE-AI did "
                           "not verify where it came from.")
    elif ref_src is not None:
        mode = "registered_source"
        baseline_info = {
            "type": "REGISTERED_CASE_RECORDING",
            "reference_source_id": reference_source_id,
            "reference_source_name": ref_src.get("source_name"),
            "reference_sha256": ref_src.get("sha256_hash"),
            "gatekeeper": "allowed (intake hash re-verified)",
        }
        limitations.append("Duration and container creation_time are not compared against another recording (they are "
                           "properties of each individual export).")
    else:
        mode = "no_external_baseline"
        baseline_info = {"type": "NONE", "note": "No external baseline; registered metadata comes from this same file."}
        limitations.append("Registered metadata was derived from this same file at intake; agreement with it is "
                           "expected and is not independent corroboration.")

    examined_profile = extract_export_profile(target_path)
    common = {
        "record_id": record_id,
        "capability": "STANDARD_CCTV_EXPORT_INTEGRITY",
        "examined_at": datetime.now().isoformat(timespec="seconds"),
        "actor": actor,
        "evidence_id": source_id,
        "examined_file": str(target_path),
        "sha256_examined": actual_sha,
        "comparison_mode": mode,
        "baseline": baseline_info,
        "comparison_thresholds": COMPARISON_THRESHOLDS,
        "limitations": limitations,
    }
    if not examined_profile.get("ok"):
        rec = {
            **common,
            "assessment": "INCONCLUSIVE",
            "assessment_reason": "Export characteristics could not be extracted from the examined file.",
            "export_characteristics": examined_profile,
            "matched_characteristics": [],
            "deviations": [],
            "missing_reference_characteristics": [],
            "anomaly_indicators": [{"kind": "UNREADABLE_STREAM", "severity": "high", "message": examined_profile.get("error")}],
            "timestamps_or_segments": [],
        }
        p = save_examination_record(
            case_id, source_id, "STANDARD_CCTV_EXPORT_INTEGRITY", rec,
            custody_action="STANDARD_EXPORT_INTEGRITY_CHECK", actor=actor,
            expected_sha256=str(src.get("sha256_hash") or ""), actual_sha256=actual_sha,
            custody_details=f"record={record_id}; mode={mode}; outcome=INCONCLUSIVE (unreadable)",
        )
        rec["report_path"] = str(p)
        return rec

    anomalies = _stream_anomalies(examined_profile)
    extra_skip: Tuple[str, ...] = ()
    if selected_set is not None:
        unselected = [k for k in CANONICAL_EXPORT_CHARACTERISTICS if k not in set(selected_set)]
        extra_skip = tuple(f for k in unselected for f in _CHAR_TO_PROFILE_FIELDS.get(k, ()))

    expected_spec: Optional[Dict[str, Any]] = None
    eval_context = "standalone"
    if mode == "investigator_profile":
        matched, deviations, missing_ref = _compare_profiles(examined_profile, profile_fields, skip_keys=extra_skip)
        expected_spec = profile_fields
        eval_context = "mode2"
        external = True
    elif mode == "registered_source":
        ref_prof = extract_export_profile(ref_src["file_path"])
        if not ref_prof.get("ok"):
            matched, deviations, missing_ref = [], [], ["(baseline recording unreadable)"]
            anomalies.append({"kind": "BASELINE_UNREADABLE", "severity": "info",
                              "message": f"Baseline recording could not be read: {ref_prof.get('error')}"})
        else:
            matched, deviations, missing_ref = _compare_profiles(
                examined_profile, ref_prof, compare_duration=False,
                skip_keys=("reported_creation_time",) + extra_skip,
            )
            expected_spec = ref_prof
            eval_context = "mode3"
        external = True
    else:
        baseline = {
            "resolution": f"{src.get('width')}x{src.get('height')}" if src.get("width") and src.get("height") else None,
            "average_frame_rate": src.get("fps") or None,
            "duration_s": src.get("duration_seconds") or None,
        }
        matched, deviations, missing_ref = _compare_profiles(examined_profile, baseline, skip_keys=extra_skip)
        external = False

    char_eval = evaluate_11_characteristics(
        examined_profile,
        expected_spec=expected_spec,
        selected_keys=selected_set,
        comparison_context=eval_context,
    )
    epistemic = build_epistemic_breakdown(
        mode,
        examined_profile,
        char_eval["rows"],
        anomalies,
        baseline_info=baseline_info,
    )

    assessment, reason = _assess(matched, deviations, anomalies, external)
    post_sha = sha256_file_readonly(target_path) if target_path.is_file() else ""
    hash_preserved = bool(actual_sha and post_sha and post_sha == actual_sha)
    if actual_sha and post_sha != actual_sha:
        anomalies.append({
            "kind": "POST_ANALYSIS_HASH_MISMATCH",
            "severity": "high",
            "message": f"File SHA-256 changed during examination (before={actual_sha}, after={post_sha}).",
        })
        assessment = STANDARD_OUTCOMES[2]
    record = {
        **common,
        "sha256_post_analysis": post_sha,
        "hash_preserved_during_analysis": hash_preserved,
        "assessment": assessment,
        "assessment_reason": reason,
        "export_characteristics": examined_profile,
        "selected_characteristics": selected_set if selected_set is not None else list(CANONICAL_EXPORT_CHARACTERISTICS),
        "characteristics_table": char_eval["rows"],
        "characteristics_summary": char_eval["summary"],
        "epistemic_breakdown": epistemic,
        "matched_characteristics": matched,
        "deviations": deviations,
        "missing_reference_characteristics": missing_ref,
        "anomaly_indicators": anomalies,
        "timestamps_or_segments": examined_profile.get("timestamps_of_interest") or [],
    }
    report_path = save_examination_record(
        case_id=case_id,
        source_id=source_id,
        capability="STANDARD_CCTV_EXPORT_INTEGRITY",
        record=record,
        custody_action="STANDARD_EXPORT_INTEGRITY_CHECK",
        actor=actor,
        expected_sha256=str(src.get("sha256_hash") or ""),
        actual_sha256=actual_sha,
        custody_details=(f"record={record_id}; mode={mode}; outcome={assessment}; deviations={len(deviations)}"
                         + (f"; profile_sha256={baseline_info.get('sha256')}" if mode == "investigator_profile" else "")
                         + (f"; baseline_source={reference_source_id}" if mode == "registered_source" else "")),
    )
    record["report_path"] = str(report_path)
    return record
