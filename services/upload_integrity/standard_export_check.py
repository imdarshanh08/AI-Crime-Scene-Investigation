"""Option B — Standard CCTV Export Integrity Check.

Separate from Digital Forensics (Option A) and SHA-256 verification.
Extracts real container, stream, GOP/keyframe, bitrate, timing, and A/V sync
characteristics using PyAV (`services.forensics.probe`) + `video_tests` / `audio_tests`
and compares them against uploaded/baseline CCTV export properties.

Does not invent manufacturer/NVR signatures or assume every export carries full metadata.
Matching export characteristics never prove authenticity; mismatches do not prove guilt.
"""

from __future__ import annotations

from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from services.forensics import audio_tests, probe as fx_probe, video_tests
from services.upload_integrity.store import new_record_id, save_examination_record, sha256_file_readonly
from storage import db_manager

STANDARD_OUTCOMES = (
    "NO SIGNIFICANT ANOMALY DETECTED",
    "POTENTIAL INCONSISTENCY DETECTED",
    "HIGH FORENSIC CONCERN",
    "INCONCLUSIVE",
)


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
    pts_v = pts_sorted[valid]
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
        "encoder_tag": meta_test.metrics.get("encoder_tag") or "",
        "reported_creation_time": meta_test.metrics.get("reported_creation_time") or "",
        "stream_count": len(c.get("streams") or []),
        "has_audio": pr.audio is not None,
        "audio_codec": pr.audio.codec if pr.audio else None,
        "audio_sample_rate": pr.audio.info.get("sample_rate") if pr.audio else None,
        "audio_channels": pr.audio.info.get("channels") if pr.audio else None,
        "av_start_offset_s": av_test.metrics.get("start_offset_s") if pr.audio else None,
        "av_duration_diff_s": av_test.metrics.get("duration_diff_s") if pr.audio else None,
        "timestamps_of_interest": [
            {"test_key": f.test_key, "kind": f.kind, "strength": f.strength, "t_start": f.t_start, "t_end": f.t_end, "message": f.explanation}
            for t in (meta_test, ts_test, comp_test, av_test)
            for f in t.findings
        ],
    }
    return profile


def _compare_profiles(
    examined: Dict[str, Any],
    reference: Dict[str, Any],
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]], List[str]]:
    """Compare examined export profile against reference/baseline CCTV characteristics."""
    matched: List[Dict[str, Any]] = []
    deviations: List[Dict[str, Any]] = []
    missing_ref: List[str] = []

    exact_fields = [
        ("container_format", "Container format", "high"),
        ("video_codec", "Video codec", "high"),
        ("resolution", "Resolution & dimensions", "high"),
        ("frame_rate_mode", "Frame-rate mode (CFR/VFR)", "moderate"),
        ("pixel_format", "Pixel format", "low"),
        ("has_audio", "Audio stream presence", "moderate"),
        ("audio_codec", "Audio codec", "moderate"),
        ("audio_sample_rate", "Audio sample rate", "moderate"),
        ("encoder_tag", "Encoder tag metadata", "low"),
        ("reported_creation_time", "Container creation_time metadata", "low"),
    ]
    for key, label, sev in exact_fields:
        ev = examined.get(key)
        rv = reference.get(key)
        if rv in (None, ""):
            missing_ref.append(label)
            continue
        if ev in (None, ""):
            deviations.append({
                "characteristic": label,
                "severity": "moderate",
                "examined_value": ev,
                "reference_value": rv,
                "note": f"{label} present in reference ({rv}) but missing in examined export.",
            })
        elif str(ev).lower() == str(rv).lower():
            matched.append({"characteristic": label, "value": ev})
        else:
            deviations.append({
                "characteristic": label,
                "severity": sev,
                "examined_value": ev,
                "reference_value": rv,
                "note": f"{label} mismatch: examined={ev}, reference={rv}.",
            })

    # Numeric tolerance comparisons
    fps_e = examined.get("nominal_fps") or examined.get("average_frame_rate")
    fps_r = reference.get("nominal_fps") or reference.get("average_frame_rate")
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
            "note": f"Frame-rate discrepancy: examined={fps_e} fps vs reference={fps_r} fps.",
        })

    gop_e = examined.get("regular_gop_frames")
    gop_r = reference.get("regular_gop_frames")
    if gop_r is None:
        missing_ref.append("GOP length (frames)")
    elif gop_e is None:
        deviations.append({
            "characteristic": "GOP structure", "severity": "moderate",
            "examined_value": "irregular/missing", "reference_value": gop_r,
            "note": f"Examined export lacks regular GOP cadence matching reference ({gop_r} frames).",
        })
    elif abs(int(gop_e) - int(gop_r)) <= 2:
        matched.append({"characteristic": "GOP structure", "value": f"{gop_e} frames"})
    else:
        deviations.append({
            "characteristic": "GOP structure", "severity": "moderate",
            "examined_value": gop_e, "reference_value": gop_r,
            "note": f"GOP cadence deviation: examined={gop_e} frames vs reference={gop_r} frames.",
        })

    br_e = examined.get("video_bitrate_kbps")
    br_r = reference.get("video_bitrate_kbps")
    if br_r in (None, 0):
        missing_ref.append("Video bitrate (kbps)")
    elif br_e and br_r:
        ratio = max(float(br_e), float(br_r)) / max(min(float(br_e), float(br_r)), 1e-6)
        if ratio <= 2.0:
            matched.append({"characteristic": "Video bitrate (kbps)", "value": f"{br_e} kbps (ref {br_r} kbps)"})
        else:
            deviations.append({
                "characteristic": "Compression / Bitrate", "severity": "moderate",
                "examined_value": br_e, "reference_value": br_r,
                "note": f"Bitrate differs by {ratio:.2f}x (examined={br_e} kbps vs reference={br_r} kbps).",
            })

    return matched, deviations, sorted(set(missing_ref))


def run_standard_export_integrity_check(
    source_id: str,
    case_id: str,
    *,
    examined_file_path: Optional[str | Path] = None,
    reference_source_id: Optional[str] = None,
    reference_profile: Optional[Dict[str, Any]] = None,
    actor: str = "Self-declared Investigator",
) -> Dict[str, Any]:
    """Compare exported CCTV characteristics against uploaded CCTV evidence / baseline profile."""
    src = db_manager.get_source_by_id(source_id)
    if not src:
        raise ValueError(f"Unknown evidence source '{source_id}'.")
    if str(src.get("investigation_id") or "").strip() != str(case_id or "").strip():
        raise ValueError(f"Evidence source '{source_id}' does not belong to investigation '{case_id}'.")

    from services.gatekeeper import gatekeeper

    gk_dec = gatekeeper.authorize_operation(source_id, "STANDARD_EXPORT_CHECK", case_id=case_id)
    if not gk_dec.allowed:
        raise ValueError(f"Gatekeeper refused the examination of '{source_id}' ({gk_dec.state}): {gk_dec.reason}")

    src_path = Path(str(src.get("file_path") or ""))
    target_path = Path(examined_file_path) if examined_file_path else src_path
    record_id = new_record_id("STDEXP")
    actual_sha = sha256_file_readonly(target_path) if target_path.is_file() else ""

    examined_profile = extract_export_profile(target_path)
    if not examined_profile.get("ok"):
        rec = {
            "record_id": record_id,
            "capability": "STANDARD_CCTV_EXPORT_INTEGRITY",
            "examined_at": datetime.now().isoformat(timespec="seconds"),
            "evidence_id": source_id,
            "examined_file": str(target_path),
            "sha256_examined": actual_sha,
            "assessment": "INCONCLUSIVE",
            "export_characteristics": examined_profile,
            "comparison_mode": "unreadable",
            "matched_characteristics": [],
            "deviations": [],
            "missing_reference_characteristics": [],
            "anomaly_indicators": [{"kind": "UNREADABLE_STREAM", "severity": "high", "message": examined_profile.get("error")}],
            "timestamps_or_segments": [],
            "limitations": [
                "Export characteristics could not be extracted from the examined file.",
                "A matching export profile does not prove authenticity; a mismatch does not prove tampering.",
            ],
        }
        p = save_examination_record(
            case_id, source_id, "STANDARD_CCTV_EXPORT_INTEGRITY", rec,
            custody_action="STANDARD_EXPORT_INTEGRITY_CHECK", actor=actor,
            expected_sha256=str(src.get("sha256_hash") or ""), actual_sha256=actual_sha,
        )
        rec["report_path"] = str(p)
        return rec

    # Resolve comparison reference:
    # 1) explicit reference_profile dict, OR
    # 2) companion registered source in same case (`reference_source_id`), OR
    # 3) if an external export file was supplied (`examined_file_path`), compare it against uploaded `src_path`, OR
    # 4) internal export-consistency check against registered source metadata (dimensions/fps/duration).
    matched: List[Dict[str, Any]] = []
    deviations: List[Dict[str, Any]] = []
    missing_ref: List[str] = []
    comparison_mode = "registered_source_self_export_check"

    if reference_profile is not None:
        comparison_mode = "explicit_reference_profile"
        matched, deviations, missing_ref = _compare_profiles(examined_profile, reference_profile)
    elif reference_source_id:
        ref_src = db_manager.get_source_by_id(reference_source_id)
        if not ref_src or str(ref_src.get("investigation_id") or "").strip() != str(case_id or "").strip():
            raise ValueError(f"Reference source '{reference_source_id}' is not in investigation '{case_id}'.")
        comparison_mode = f"case_source_baseline:{reference_source_id}"
        ref_prof = extract_export_profile(ref_src["file_path"])
        matched, deviations, missing_ref = _compare_profiles(examined_profile, ref_prof)
    elif examined_file_path and src_path.is_file() and Path(examined_file_path).resolve() != src_path.resolve():
        comparison_mode = f"uploaded_evidence_baseline:{source_id}"
        ref_prof = extract_export_profile(src_path)
        matched, deviations, missing_ref = _compare_profiles(examined_profile, ref_prof)
    else:
        baseline = {
            "resolution": f"{src.get('width')}x{src.get('height')}" if src.get("width") and src.get("height") else None,
            "average_frame_rate": src.get("fps") or None,
        }
        matched, deviations, missing_ref = _compare_profiles(examined_profile, baseline)

    # Own stream-level export anomaly indicators (PTS gaps, DTS reversals, regime shifts, A/V offsets)
    anomalies: List[Dict[str, Any]] = []
    if int(examined_profile.get("dts_reversals") or 0) > 0:
        anomalies.append({
            "kind": "DECODE_ORDER_VIOLATION",
            "severity": "high",
            "message": f"{examined_profile['dts_reversals']} DTS decode-order reversal(s) in container packets.",
        })
    if int(examined_profile.get("pts_gaps") or 0) > 0:
        anomalies.append({
            "kind": "PTS_TIMESTAMP_GAPS",
            "severity": "moderate",
            "message": f"{examined_profile['pts_gaps']} presentation timestamp gap(s) detected.",
        })
    if int(examined_profile.get("encoding_regime_changes") or 0) > 0:
        anomalies.append({
            "kind": "COMPRESSION_REGIME_SHIFT",
            "severity": "moderate",
            "message": f"{examined_profile['encoding_regime_changes']} compressed P-frame size regime shift(s).",
        })
    if int(examined_profile.get("off_cadence_keyframes") or 0) > 0:
        anomalies.append({
            "kind": "OFF_CADENCE_KEYFRAME",
            "severity": "low",
            "message": f"{examined_profile['off_cadence_keyframes']} off-cadence keyframe(s) outside regular GOP interval.",
        })
    for toi in examined_profile.get("timestamps_of_interest") or []:
        if toi.get("strength") in ("moderate", "strong"):
            anomalies.append({
                "kind": toi.get("kind"),
                "severity": "high" if toi.get("strength") == "strong" else "moderate",
                "message": toi.get("message"),
            })

    high_devs = sum(1 for d in deviations if d.get("severity") == "high")
    mod_devs = sum(1 for d in deviations if d.get("severity") == "moderate")
    high_anom = sum(1 for a in anomalies if a.get("severity") == "high")
    mod_anom = sum(1 for a in anomalies if a.get("severity") == "moderate")

    if len(matched) == 0 and len(deviations) == 0 and comparison_mode == "explicit_reference_profile":
        assessment = "INCONCLUSIVE"
    elif high_devs >= 1 and (high_anom >= 1 or mod_anom >= 1 or high_devs >= 2):
        assessment = "HIGH FORENSIC CONCERN"
    elif high_anom >= 1 and mod_devs >= 1:
        assessment = "HIGH FORENSIC CONCERN"
    elif high_devs >= 1 or mod_devs >= 1 or high_anom >= 1 or mod_anom >= 1:
        assessment = "POTENTIAL INCONSISTENCY DETECTED"
    elif not examined_profile.get("video_packets"):
        assessment = "INCONCLUSIVE"
    else:
        assessment = "NO SIGNIFICANT ANOMALY DETECTED"

    record = {
        "record_id": record_id,
        "capability": "STANDARD_CCTV_EXPORT_INTEGRITY",
        "examined_at": datetime.now().isoformat(timespec="seconds"),
        "actor": actor,
        "evidence_id": source_id,
        "examined_file": str(target_path),
        "sha256_examined": actual_sha,
        "comparison_mode": comparison_mode,
        "assessment": assessment,
        "export_characteristics": examined_profile,
        "matched_characteristics": matched,
        "deviations": deviations,
        "missing_reference_characteristics": missing_ref,
        "anomaly_indicators": anomalies,
        "timestamps_or_segments": examined_profile.get("timestamps_of_interest") or [],
        "limitations": [
            "Only container/stream characteristics actually present in the file are reported; no camera/NVR brand signatures are fabricated.",
            "Missing reference properties are listed explicitly and excluded from matching/mismatch scoring.",
            "A matching export profile does NOT prove authenticity; a mismatch does NOT automatically prove criminal manipulation.",
        ],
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
        custody_details=f"record={record_id}; mode={comparison_mode}; outcome={assessment}; deviations={len(deviations)}",
    )
    record["report_path"] = str(report_path)
    return record
