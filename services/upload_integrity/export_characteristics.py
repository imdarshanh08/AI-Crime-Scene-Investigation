"""Canonical 11-characteristic CCTV export comparison, illustrative presets, and epistemic breakdown.

Every characteristic comparison uses exactly four factual statuses:
  - MATCH          : Measured property agrees with the supplied baseline within documented tolerance.
  - DEVIATION      : Measured property differs beyond documented tolerance (an indicator, never proof of tampering).
  - NOT VERIFIABLE : Property is absent/unmeasured on either side, not selected, or audio is absent in both.
  - INCONCLUSIVE   : Evidence is ambiguous or unstable (e.g., <10 video packets, severe VFR timing jitter, or
                     inconclusive audio decoding).

No universal CCTV standard is assumed: built-in presets are explicitly marked illustrative and self-selected.
No numeric authenticity percentages or "verified" claims are ever emitted.
"""

from __future__ import annotations

import re
from typing import Any, Dict, Iterable, List, Optional, Tuple

COMPARISON_STATUSES: Tuple[str, ...] = (
    "MATCH",
    "DEVIATION",
    "NOT VERIFIABLE",
    "INCONCLUSIVE",
)

DEFAULT_CHARACTERISTIC_THRESHOLDS: Dict[str, Any] = {
    "frame_rate_tolerance_fps_min": 0.5,
    "frame_rate_tolerance_ratio": 0.05,
    "gop_tolerance_frames": 2,
    "bitrate_max_ratio": 2.0,
    "av_start_offset_tolerance_s": 0.1,
    "av_start_offset_standalone_s": 0.5,
    "av_duration_diff_tolerance_s": 1.0,
    "vfr_interval_cov_threshold": 0.15,
    "severe_vfr_cov_threshold": 0.35,
    "min_packets_for_timing": 10,
}

# Ordered 1..11 canonical export characteristics.
CANONICAL_EXPORT_CHARACTERISTICS: Dict[str, Dict[str, Any]] = {
    "container_format": {
        "number": 1,
        "key": "container_format",
        "label": "Container format",
        "short_label": "Container",
        "description": "Muxed container format family (e.g. MP4/MOV, Matroska/MKV, AVI, MPEG-TS).",
        "profile_fields": ("container_format",),
        "severity_default": "high",
        "placeholder": "e.g. mp4",
    },
    "video_codec": {
        "number": 2,
        "key": "video_codec",
        "label": "Video codec",
        "short_label": "Video codec",
        "description": "Video compression codec (e.g. h264, hevc, mpeg4, mjpeg).",
        "profile_fields": ("video_codec", "video_profile"),
        "severity_default": "high",
        "placeholder": "e.g. h264",
    },
    "resolution": {
        "number": 3,
        "key": "resolution",
        "label": "Resolution",
        "short_label": "Resolution",
        "description": "Coded frame dimensions (WIDTHxHEIGHT).",
        "profile_fields": ("resolution", "width", "height"),
        "severity_default": "high",
        "placeholder": "e.g. 1920x1080",
    },
    "frame_rate": {
        "number": 4,
        "key": "frame_rate",
        "label": "Frame rate",
        "short_label": "Frame rate",
        "description": "Nominal frame rate (fps) and timing mode (CFR vs VFR).",
        "profile_fields": ("nominal_fps", "average_frame_rate", "frame_rate_mode", "interval_cov"),
        "severity_default": "high",
        "placeholder": "e.g. 25",
    },
    "bitrate": {
        "number": 5,
        "key": "bitrate",
        "label": "Bitrate",
        "short_label": "Bitrate",
        "description": "Video stream and container bitrate (kbps).",
        "profile_fields": ("video_bitrate_kbps", "container_bitrate_kbps"),
        "severity_default": "moderate",
        "placeholder": "e.g. 2000",
    },
    "gop_keyframe_interval": {
        "number": 6,
        "key": "gop_keyframe_interval",
        "label": "GOP / keyframe interval",
        "short_label": "GOP / keyframe",
        "description": "Regular keyframe cadence (frames), GOP spread, and keyframe count.",
        "profile_fields": ("regular_gop_frames", "gop_std_frames", "keyframe_count", "off_cadence_keyframes"),
        "severity_default": "moderate",
        "placeholder": "e.g. 25",
    },
    "timestamp_convention": {
        "number": 7,
        "key": "timestamp_convention",
        "label": "Timestamp format / convention",
        "short_label": "Timestamps",
        "description": "Monotonic presentation timestamps, PTS gaps, DTS reversals, duplicate/missing PTS, and time_base.",
        "profile_fields": ("pts_gaps", "dts_reversals", "duplicate_pts", "missing_pts", "video_time_base"),
        "severity_default": "moderate",
        "placeholder": "e.g. monotonic_pts_cfr",
    },
    "metadata_expectations": {
        "number": 8,
        "key": "metadata_expectations",
        "label": "Metadata expectations",
        "short_label": "Metadata",
        "description": "Self-reported encoder tag, container creation_time, and stream count.",
        "profile_fields": ("encoder_tag", "reported_creation_time", "stream_count"),
        "severity_default": "low",
        "placeholder": "e.g. Lavf",
    },
    "audio_codec": {
        "number": 9,
        "key": "audio_codec",
        "label": "Audio codec",
        "short_label": "Audio codec",
        "description": "Audio stream codec (e.g. aac, pcm_s16le, mp3); NOT VERIFIABLE when no audio exists.",
        "profile_fields": ("audio_codec",),
        "severity_default": "moderate",
        "placeholder": "e.g. aac",
    },
    "audio_properties": {
        "number": 10,
        "key": "audio_properties",
        "label": "Audio properties",
        "short_label": "Audio props",
        "description": "Audio stream presence, sample rate (Hz), channel count, and audio bitrate (kbps).",
        "profile_fields": ("has_audio", "audio_sample_rate", "audio_channels", "audio_bitrate_kbps"),
        "severity_default": "moderate",
        "placeholder": "e.g. 16000 Hz, 1 ch",
    },
    "av_sync": {
        "number": 11,
        "key": "av_sync",
        "label": "A/V synchronization expectations",
        "short_label": "A/V sync",
        "description": "Container stream start offset (s) and duration difference (s). Lip/impact sync is not measured.",
        "profile_fields": ("av_start_offset_s", "av_duration_diff_s"),
        "severity_default": "moderate",
        "placeholder": "e.g. 0.0",
    },
}

ILLUSTRATIVE_PRESET_DISCLAIMER = (
    "Illustrative only - NOT a universal CCTV standard. Camera/NVR export settings vary by manufacturer, "
    "firmware, VMS transcode pipeline, and operator configuration."
)

ILLUSTRATIVE_EXPORT_PRESETS: Dict[str, Dict[str, Any]] = {
    "h264_mp4_1080p_25cfr": {
        "preset_id": "h264_mp4_1080p_25cfr",
        "label": "H.264 / MP4 · 1920x1080 · 25 fps CFR (Illustrative only - NOT a universal CCTV standard)",
        "origin": "ILLUSTRATIVE_PRESET_SELF_SELECTED",
        "independently_verified": False,
        "disclaimer": ILLUSTRATIVE_PRESET_DISCLAIMER,
        "provenance_claim": "Illustrative preset: H.264 / MP4 1080p 25 fps CFR (self-selected; not a universal standard)",
        "characteristics": {
            "container_format": "mp4",
            "video_codec": "h264",
            "resolution": "1920x1080",
            "frame_rate": {"nominal_fps": 25.0, "frame_rate_mode": "CFR"},
            "bitrate": {"video_bitrate_kbps": 2000.0},
            "gop_keyframe_interval": {"regular_gop_frames": 25},
            "timestamp_convention": {"mode": "monotonic_pts_cfr"},
            "audio_properties": {"has_audio": False},
        },
        "reference_fields": {
            "container_format": "mp4",
            "video_codec": "h264",
            "resolution": "1920x1080",
            "nominal_fps": 25.0,
            "frame_rate_mode": "CFR",
            "video_bitrate_kbps": 2000.0,
            "regular_gop_frames": 25,
            "has_audio": False,
        },
    },
    "h264_mp4_720p_15cfr": {
        "preset_id": "h264_mp4_720p_15cfr",
        "label": "H.264 / MP4 · 1280x720 · 15 fps CFR (Illustrative only - NOT a universal CCTV standard)",
        "origin": "ILLUSTRATIVE_PRESET_SELF_SELECTED",
        "independently_verified": False,
        "disclaimer": ILLUSTRATIVE_PRESET_DISCLAIMER,
        "provenance_claim": "Illustrative preset: H.264 / MP4 720p 15 fps CFR (self-selected; not a universal standard)",
        "characteristics": {
            "container_format": "mp4",
            "video_codec": "h264",
            "resolution": "1280x720",
            "frame_rate": {"nominal_fps": 15.0, "frame_rate_mode": "CFR"},
            "bitrate": {"video_bitrate_kbps": 1000.0},
            "gop_keyframe_interval": {"regular_gop_frames": 30},
            "timestamp_convention": {"mode": "monotonic_pts_cfr"},
        },
        "reference_fields": {
            "container_format": "mp4",
            "video_codec": "h264",
            "resolution": "1280x720",
            "nominal_fps": 15.0,
            "frame_rate_mode": "CFR",
            "video_bitrate_kbps": 1000.0,
            "regular_gop_frames": 30,
        },
    },
    "hevc_mkv_4k_25cfr": {
        "preset_id": "hevc_mkv_4k_25cfr",
        "label": "HEVC (H.265) / Matroska · 3840x2160 · 25 fps CFR (Illustrative only - NOT a universal CCTV standard)",
        "origin": "ILLUSTRATIVE_PRESET_SELF_SELECTED",
        "independently_verified": False,
        "disclaimer": ILLUSTRATIVE_PRESET_DISCLAIMER,
        "provenance_claim": "Illustrative preset: HEVC / Matroska 4K 25 fps CFR (self-selected; not a universal standard)",
        "characteristics": {
            "container_format": "matroska",
            "video_codec": "hevc",
            "resolution": "3840x2160",
            "frame_rate": {"nominal_fps": 25.0, "frame_rate_mode": "CFR"},
            "bitrate": {"video_bitrate_kbps": 4000.0},
            "gop_keyframe_interval": {"regular_gop_frames": 25},
            "timestamp_convention": {"mode": "monotonic_pts_cfr"},
        },
        "reference_fields": {
            "container_format": "matroska",
            "video_codec": "hevc",
            "resolution": "3840x2160",
            "nominal_fps": 25.0,
            "frame_rate_mode": "CFR",
            "video_bitrate_kbps": 4000.0,
            "regular_gop_frames": 25,
        },
    },
    "mpeg4_mp4_vga_24cfr_aac": {
        "preset_id": "mpeg4_mp4_vga_24cfr_aac",
        "label": "MPEG-4 / MP4 · 640x480 · 24 fps CFR + AAC Audio (Illustrative only - NOT a universal CCTV standard)",
        "origin": "ILLUSTRATIVE_PRESET_SELF_SELECTED",
        "independently_verified": False,
        "disclaimer": ILLUSTRATIVE_PRESET_DISCLAIMER,
        "provenance_claim": "Illustrative preset: MPEG-4 / MP4 640x480 24 fps CFR + AAC (self-selected; not a universal standard)",
        "characteristics": {
            "container_format": "mp4",
            "video_codec": "mpeg4",
            "resolution": "640x480",
            "frame_rate": {"nominal_fps": 24.0, "frame_rate_mode": "CFR"},
            "bitrate": {"video_bitrate_kbps": 400.0},
            "gop_keyframe_interval": {"regular_gop_frames": 12},
            "timestamp_convention": {"mode": "monotonic_pts_cfr"},
            "audio_codec": "aac",
            "audio_properties": {"has_audio": True, "audio_sample_rate": 16000, "audio_channels": 1},
            "av_sync": {"av_start_offset_s": 0.0},
        },
        "reference_fields": {
            "container_format": "mp4",
            "video_codec": "mpeg4",
            "resolution": "640x480",
            "nominal_fps": 24.0,
            "frame_rate_mode": "CFR",
            "video_bitrate_kbps": 400.0,
            "regular_gop_frames": 12,
            "audio_codec": "aac",
            "has_audio": True,
            "audio_sample_rate": 16000,
            "audio_channels": 1,
            "av_start_offset_s": 0.0,
        },
    },
}

_CONTAINER_ALIASES = {
    "mkv": {"matroska", "webm", "mkv"},
    "matroska": {"matroska", "webm", "mkv"},
    "mp4": {"mov", "mp4", "m4a", "3gp", "3g2", "mj2"},
    "mov": {"mov", "mp4", "m4a", "3gp", "3g2", "mj2"},
}

_CODEC_ALIASES = {
    "h.264": "h264",
    "avc": "h264",
    "avc1": "h264",
    "x264": "h264",
    "h.265": "hevc",
    "h265": "hevc",
    "x265": "hevc",
    "mp4v": "mpeg4",
}


def _norm_container_tokens(value: Any) -> set[str]:
    raw = str(value or "").strip().lower()
    if not raw:
        return set()
    tokens = {t.strip() for t in raw.split(",") if t.strip()}
    expanded = set(tokens)
    for t in list(tokens):
        expanded.update(_CONTAINER_ALIASES.get(t, ()))
    return expanded


def _norm_codec(value: Any) -> str:
    s = str(value or "").strip().lower()
    return _CODEC_ALIASES.get(s, s)


def _is_finite_num(value: Any) -> bool:
    if isinstance(value, bool) or value is None:
        return False
    try:
        f = float(value)
        return f == f and abs(f) != float("inf")
    except (TypeError, ValueError):
        return False


def _to_float(value: Any) -> Optional[float]:
    if not _is_finite_num(value):
        return None
    return float(value)


def _to_int(value: Any) -> Optional[int]:
    f = _to_float(value)
    if f is None:
        return None
    return int(round(f))


def _format_actual_fps(prof: Dict[str, Any]) -> str:
    fps = prof.get("nominal_fps") or prof.get("average_frame_rate")
    mode = prof.get("frame_rate_mode")
    if fps is None and not mode:
        return "not measured"
    parts = []
    if fps is not None:
        parts.append(f"{fps} fps")
    if mode:
        parts.append(str(mode))
    return " ".join(parts)


def validate_selected_characteristics(
    selected_characteristics: Any,
) -> Tuple[Dict[str, Any], Dict[str, Any], List[str]]:
    """Validate structured UI/API characteristic selections before running Gatekeeper or writing files.

    Returns (normalized_characteristic_map, flat_reference_fields, errors).
    """
    errors: List[str] = []
    if not isinstance(selected_characteristics, dict):
        return {}, {}, ["selected_characteristics must be an object mapping characteristic keys to expected values."]

    flat_fields: Dict[str, Any] = {}
    norm_chars: Dict[str, Any] = {}

    for key, val in selected_characteristics.items():
        if key not in CANONICAL_EXPORT_CHARACTERISTICS:
            errors.append(f"Unknown characteristic '{key}'")
            continue
        if val is None or val == "":
            errors.append(f"Selected characteristic '{key}' has an empty expected value.")
            continue

        if key == "container_format":
            if not isinstance(val, str):
                errors.append("'container_format' must be text")
            else:
                norm_chars[key] = val.strip()
                flat_fields["container_format"] = val.strip()
        elif key == "video_codec":
            if not isinstance(val, str):
                errors.append("'video_codec' must be text")
            else:
                norm_chars[key] = val.strip()
                flat_fields["video_codec"] = val.strip()
        elif key == "resolution":
            if not isinstance(val, str) or not re.fullmatch(r"\d{1,5}x\d{1,5}", val.strip()):
                errors.append("'resolution' must look like 1920x1080")
            else:
                norm_chars[key] = val.strip()
                flat_fields["resolution"] = val.strip()
        elif key == "frame_rate":
            if isinstance(val, dict):
                fps_v = val.get("nominal_fps", val.get("average_frame_rate", val.get("fps")))
                mode_v = val.get("frame_rate_mode")
                entry: Dict[str, Any] = {}
                if fps_v not in (None, ""):
                    f = _to_float(fps_v)
                    if f is None or f <= 0:
                        errors.append("'frame_rate.nominal_fps' must be a positive number")
                    else:
                        entry["nominal_fps"] = f
                        flat_fields["nominal_fps"] = f
                if mode_v not in (None, ""):
                    if str(mode_v).strip().upper() not in ("CFR", "VFR"):
                        errors.append("'frame_rate.frame_rate_mode' must be CFR or VFR")
                    else:
                        entry["frame_rate_mode"] = str(mode_v).strip().upper()
                        flat_fields["frame_rate_mode"] = entry["frame_rate_mode"]
                if not entry:
                    errors.append("'frame_rate' must state nominal_fps and/or frame_rate_mode")
                else:
                    norm_chars[key] = entry
            else:
                f = _to_float(val)
                if f is None or f <= 0:
                    errors.append("'frame_rate' must be a positive fps number or {nominal_fps, frame_rate_mode}")
                else:
                    norm_chars[key] = {"nominal_fps": f}
                    flat_fields["nominal_fps"] = f
        elif key == "bitrate":
            raw_b = val.get("video_bitrate_kbps", val.get("container_bitrate_kbps")) if isinstance(val, dict) else val
            b = _to_float(raw_b)
            if b is None or b <= 0:
                errors.append("'bitrate' must be a positive kbps number")
            else:
                norm_chars[key] = {"video_bitrate_kbps": b}
                flat_fields["video_bitrate_kbps"] = b
        elif key == "gop_keyframe_interval":
            raw_g = val.get("regular_gop_frames") if isinstance(val, dict) else val
            g = _to_float(raw_g)
            if g is None or g <= 0 or g != int(g):
                errors.append("'gop_keyframe_interval' must be a positive whole number of frames")
            else:
                norm_chars[key] = {"regular_gop_frames": int(g)}
                flat_fields["regular_gop_frames"] = int(g)
        elif key == "timestamp_convention":
            if isinstance(val, dict):
                norm_chars[key] = dict(val)
                mode_v = str(val.get("mode") or "").strip().lower()
                if "cfr" in mode_v and "frame_rate_mode" not in flat_fields:
                    flat_fields["frame_rate_mode"] = "CFR"
                elif "vfr" in mode_v and "frame_rate_mode" not in flat_fields:
                    flat_fields["frame_rate_mode"] = "VFR"
            elif isinstance(val, str):
                norm_chars[key] = {"mode": val.strip()}
            else:
                errors.append("'timestamp_convention' must be text or an object")
        elif key == "metadata_expectations":
            if isinstance(val, dict):
                entry_m: Dict[str, Any] = {}
                if val.get("encoder_tag") not in (None, ""):
                    entry_m["encoder_tag"] = str(val["encoder_tag"]).strip()
                    flat_fields["encoder_tag"] = entry_m["encoder_tag"]
                if val.get("reported_creation_time") not in (None, ""):
                    entry_m["reported_creation_time"] = str(val["reported_creation_time"]).strip()
                    flat_fields["reported_creation_time"] = entry_m["reported_creation_time"]
                if val.get("stream_count") not in (None, ""):
                    sc = _to_float(val["stream_count"])
                    if sc is None or sc <= 0 or sc != int(sc):
                        errors.append("'metadata_expectations.stream_count' must be a positive integer")
                    else:
                        entry_m["stream_count"] = int(sc)
                        flat_fields["stream_count"] = int(sc)
                if not entry_m:
                    errors.append("'metadata_expectations' must state encoder_tag, reported_creation_time, or stream_count")
                else:
                    norm_chars[key] = entry_m
            elif isinstance(val, str):
                norm_chars[key] = {"encoder_tag": val.strip()}
                flat_fields["encoder_tag"] = val.strip()
            else:
                errors.append("'metadata_expectations' must be an encoder tag string or metadata object")
        elif key == "audio_codec":
            if not isinstance(val, str):
                errors.append("'audio_codec' must be text")
            else:
                norm_chars[key] = val.strip()
                flat_fields["audio_codec"] = val.strip()
        elif key == "audio_properties":
            if isinstance(val, dict):
                entry_a: Dict[str, Any] = {}
                if "has_audio" in val and val["has_audio"] is not None:
                    if not isinstance(val["has_audio"], bool):
                        errors.append("'audio_properties.has_audio' must be boolean")
                    else:
                        entry_a["has_audio"] = val["has_audio"]
                        flat_fields["has_audio"] = val["has_audio"]
                if val.get("audio_sample_rate") not in (None, ""):
                    sr = _to_float(val["audio_sample_rate"])
                    if sr is None or sr <= 0 or sr != int(sr):
                        errors.append("'audio_properties.audio_sample_rate' must be a positive integer")
                    else:
                        entry_a["audio_sample_rate"] = int(sr)
                        flat_fields["audio_sample_rate"] = int(sr)
                if val.get("audio_channels") not in (None, ""):
                    ch = _to_float(val["audio_channels"])
                    if ch is None or ch <= 0 or ch != int(ch):
                        errors.append("'audio_properties.audio_channels' must be a positive integer")
                    else:
                        entry_a["audio_channels"] = int(ch)
                        flat_fields["audio_channels"] = int(ch)
                if val.get("audio_bitrate_kbps") not in (None, ""):
                    abr = _to_float(val["audio_bitrate_kbps"])
                    if abr is None or abr <= 0:
                        errors.append("'audio_properties.audio_bitrate_kbps' must be a positive number")
                    else:
                        entry_a["audio_bitrate_kbps"] = abr
                if not entry_a:
                    errors.append("'audio_properties' must state has_audio, audio_sample_rate, audio_channels, or audio_bitrate_kbps")
                else:
                    norm_chars[key] = entry_a
            elif isinstance(val, bool):
                norm_chars[key] = {"has_audio": val}
                flat_fields["has_audio"] = val
            else:
                errors.append("'audio_properties' must be a boolean or object")
        elif key == "av_sync":
            if isinstance(val, dict):
                entry_av: Dict[str, Any] = {}
                if val.get("av_start_offset_s") not in (None, ""):
                    off = _to_float(val["av_start_offset_s"])
                    if off is None:
                        errors.append("'av_sync.av_start_offset_s' must be numeric")
                    else:
                        entry_av["av_start_offset_s"] = off
                if val.get("av_duration_diff_s") not in (None, ""):
                    dd = _to_float(val["av_duration_diff_s"])
                    if dd is None:
                        errors.append("'av_sync.av_duration_diff_s' must be numeric")
                    else:
                        entry_av["av_duration_diff_s"] = dd
                if val.get("mode"):
                    entry_av["mode"] = str(val["mode"]).strip()
                if not entry_av:
                    errors.append("'av_sync' must state av_start_offset_s, av_duration_diff_s, or mode")
                else:
                    norm_chars[key] = entry_av
            elif isinstance(val, str) and val.strip().lower() in ("within_tolerance", "synchronized", "sync"):
                norm_chars[key] = {"mode": val.strip().lower(), "av_start_offset_s": 0.0}
            else:
                off = _to_float(val)
                if off is None:
                    errors.append("'av_sync' must be a numeric offset (s) or 'within_tolerance'")
                else:
                    norm_chars[key] = {"av_start_offset_s": off}

    return norm_chars, flat_fields, errors


def _extract_expected_for_key(expected_spec: Dict[str, Any], key: str) -> Any:
    """Resolve expected value(s) from either flat extract_export_profile keys or structured 11-characteristic dict."""
    if not isinstance(expected_spec, dict):
        return None
    if key in expected_spec and expected_spec[key] not in (None, ""):
        return expected_spec[key]
    return None


def evaluate_11_characteristics(
    actual_profile: Dict[str, Any],
    expected_spec: Optional[Dict[str, Any]] = None,
    *,
    selected_keys: Optional[Iterable[str]] = None,
    thresholds: Optional[Dict[str, Any]] = None,
    audio_decoded_ok: Optional[bool] = None,
    comparison_context: str = "mode2",
) -> Dict[str, Any]:
    """Evaluate all 11 canonical CCTV export characteristics using the 4 comparison statuses.

    Statuses: MATCH, DEVIATION, NOT VERIFIABLE, INCONCLUSIVE.
    """
    thr = {**DEFAULT_CHARACTERISTIC_THRESHOLDS, **(thresholds or {})}
    selected_set: Optional[set[str]] = set(selected_keys) if selected_keys is not None else None
    has_expected = isinstance(expected_spec, dict) and len(expected_spec) > 0
    exp = expected_spec if isinstance(expected_spec, dict) else {}

    packets = _to_int(actual_profile.get("video_packets")) or 0
    too_few_packets = (not actual_profile.get("ok", True)) or (packets < int(thr["min_packets_for_timing"]))
    interval_cov = _to_float(actual_profile.get("interval_cov"))
    severe_vfr = interval_cov is not None and interval_cov > float(thr["severe_vfr_cov_threshold"])

    rows: List[Dict[str, Any]] = []

    def _add(
        key: str,
        is_selected: bool,
        expected_val: Any,
        actual_val: Any,
        status: str,
        explanation: str,
        evidence: Optional[Dict[str, Any]] = None,
        severity: str = "info",
    ) -> None:
        if status not in COMPARISON_STATUSES:
            status = "INCONCLUSIVE"
        rows.append({
            "key": key,
            "characteristic": CANONICAL_EXPORT_CHARACTERISTICS[key]["label"],
            "selected": is_selected,
            "expected_value": expected_val,
            "actual_value": actual_val,
            "status": status,
            "verifiable": status in ("MATCH", "DEVIATION"),
            "severity": severity if status == "DEVIATION" else "info",
            "explanation": explanation,
            "technical_evidence": evidence or {},
        })

    for key in CANONICAL_EXPORT_CHARACTERISTICS:
        is_sel = True if selected_set is None else (key in selected_set)
        if not is_sel:
            _add(
                key,
                False,
                None,
                None,
                "NOT VERIFIABLE",
                "Characteristic was not selected for comparison.",
                {"selected": False},
            )
            continue

        # 1. Container format
        if key == "container_format":
            act = actual_profile.get("container_format")
            exp_v = _extract_expected_for_key(exp, "container_format") if has_expected else None
            if not has_expected or exp_v in (None, "") or act in (None, ""):
                _add(key, True, exp_v, act, "NOT VERIFIABLE",
                     "Missing container format on baseline or examined side." if has_expected
                     else "No external baseline supplied; observed container format recorded as technical fact.",
                     {"actual": act, "expected": exp_v})
            elif _norm_container_tokens(act) & _norm_container_tokens(exp_v):
                _add(key, True, exp_v, act, "MATCH",
                     f"Container format agrees ({act} matches {exp_v}).",
                     {"actual": act, "expected": exp_v})
            else:
                _add(key, True, exp_v, act, "DEVIATION",
                     f"Container format differs: examined '{act}' vs expected '{exp_v}' (indicator only, e.g. remux/re-export).",
                     {"actual": act, "expected": exp_v}, severity="high")

        # 2. Video codec
        elif key == "video_codec":
            act = actual_profile.get("video_codec")
            exp_v = _extract_expected_for_key(exp, "video_codec") if has_expected else None
            if not has_expected or exp_v in (None, "") or act in (None, ""):
                _add(key, True, exp_v, act, "NOT VERIFIABLE",
                     "Missing video codec on baseline or examined side." if has_expected
                     else "No external baseline supplied; observed video codec recorded.",
                     {"actual": act, "video_profile": actual_profile.get("video_profile"), "expected": exp_v})
            elif _norm_codec(act) == _norm_codec(exp_v):
                _add(key, True, exp_v, act, "MATCH",
                     f"Video codec agrees ({act}).",
                     {"actual": act, "video_profile": actual_profile.get("video_profile"), "expected": exp_v})
            else:
                _add(key, True, exp_v, act, "DEVIATION",
                     f"Video codec differs: examined '{act}' vs expected '{exp_v}' (consistent with transcoding/re-export).",
                     {"actual": act, "video_profile": actual_profile.get("video_profile"), "expected": exp_v},
                     severity="high")

        # 3. Resolution
        elif key == "resolution":
            act = actual_profile.get("resolution")
            if not act and actual_profile.get("width") and actual_profile.get("height"):
                act = f"{actual_profile['width']}x{actual_profile['height']}"
            exp_v = _extract_expected_for_key(exp, "resolution") if has_expected else None
            if not exp_v and has_expected and exp.get("width") and exp.get("height"):
                exp_v = f"{exp['width']}x{exp['height']}"
            if not has_expected or exp_v in (None, "") or act in (None, ""):
                _add(key, True, exp_v, act, "NOT VERIFIABLE",
                     "Missing resolution on baseline or examined side." if has_expected
                     else "No external baseline supplied; observed resolution recorded.",
                     {"actual": act, "expected": exp_v})
            elif str(act).strip().lower() == str(exp_v).strip().lower():
                _add(key, True, exp_v, act, "MATCH",
                     f"Resolution agrees ({act}).",
                     {"actual": act, "expected": exp_v})
            else:
                _add(key, True, exp_v, act, "DEVIATION",
                     f"Resolution differs: examined '{act}' vs expected '{exp_v}'.",
                     {"actual": act, "expected": exp_v}, severity="high")

        # 4. Frame rate
        elif key == "frame_rate":
            act_fps = _to_float(actual_profile.get("nominal_fps")) or _to_float(actual_profile.get("average_frame_rate"))
            act_mode = actual_profile.get("frame_rate_mode")
            act_disp = _format_actual_fps(actual_profile)

            exp_raw = exp.get("frame_rate") if has_expected else None
            if isinstance(exp_raw, dict):
                exp_fps = _to_float(exp_raw.get("nominal_fps") or exp_raw.get("average_frame_rate") or exp_raw.get("fps"))
                exp_mode = exp_raw.get("frame_rate_mode")
            else:
                exp_fps = _to_float(exp_raw) if _is_finite_num(exp_raw) else (
                    _to_float(exp.get("nominal_fps")) or _to_float(exp.get("average_frame_rate"))
                )
                exp_mode = exp.get("frame_rate_mode")
            exp_parts = []
            if exp_fps is not None:
                exp_parts.append(f"{exp_fps} fps")
            if exp_mode:
                exp_parts.append(str(exp_mode).upper())
            exp_disp = " ".join(exp_parts) if exp_parts else None

            if too_few_packets:
                _add(key, True, exp_disp, act_disp, "INCONCLUSIVE",
                     f"Too few video packets ({packets} < {thr['min_packets_for_timing']}) to measure frame rate reliably.",
                     {"video_packets": packets, "actual_fps": act_fps, "interval_cov": interval_cov})
            elif not has_expected or (exp_fps is None and not exp_mode):
                if severe_vfr:
                    _add(key, True, exp_disp, act_disp, "INCONCLUSIVE",
                         f"Severe variable frame-rate timing jitter (interval CoV={interval_cov:.3f}); frame rate unstable.",
                         {"actual_fps": act_fps, "frame_rate_mode": act_mode, "interval_cov": interval_cov})
                else:
                    _add(key, True, None, act_disp, "NOT VERIFIABLE",
                         "No external frame-rate baseline supplied; observed rate recorded.",
                         {"actual_fps": act_fps, "frame_rate_mode": act_mode, "interval_cov": interval_cov})
            elif act_fps is None:
                _add(key, True, exp_disp, act_disp, "INCONCLUSIVE",
                     "Examined frame rate could not be measured reliably.",
                     {"actual_fps": act_fps, "expected_fps": exp_fps})
            else:
                tol = max(float(thr["frame_rate_tolerance_fps_min"]), float(thr["frame_rate_tolerance_ratio"]) * exp_fps) if exp_fps else 0.0
                fps_mismatch = (exp_fps is not None) and (abs(act_fps - exp_fps) > tol)
                mode_mismatch = bool(exp_mode and act_mode and str(exp_mode).strip().upper() != str(act_mode).strip().upper())
                if fps_mismatch or mode_mismatch:
                    reasons = []
                    if fps_mismatch:
                        reasons.append(f"fps examined={act_fps} vs expected={exp_fps} (tol +/-{tol:.2f})")
                    if mode_mismatch:
                        reasons.append(f"mode examined={act_mode} vs expected={exp_mode}")
                    _add(key, True, exp_disp, act_disp, "DEVIATION",
                         "Frame rate differs: " + "; ".join(reasons) + ".",
                         {"actual_fps": act_fps, "expected_fps": exp_fps, "tolerance_fps": round(tol, 3),
                          "actual_mode": act_mode, "expected_mode": exp_mode, "interval_cov": interval_cov},
                         severity="high" if fps_mismatch else "moderate")
                elif severe_vfr:
                    _add(key, True, exp_disp, act_disp, "INCONCLUSIVE",
                         f"Severe frame-interval variability (interval CoV={interval_cov:.3f}); frame-rate stability is inconclusive.",
                         {"actual_fps": act_fps, "expected_fps": exp_fps, "interval_cov": interval_cov})
                else:
                    _add(key, True, exp_disp, act_disp, "MATCH",
                         f"Frame rate agrees within tolerance ({act_disp} vs {exp_disp}).",
                         {"actual_fps": act_fps, "expected_fps": exp_fps, "actual_mode": act_mode,
                          "expected_mode": exp_mode, "interval_cov": interval_cov})

        # 5. Bitrate
        elif key == "bitrate":
            act_v = _to_float(actual_profile.get("video_bitrate_kbps"))
            act_c = _to_float(actual_profile.get("container_bitrate_kbps"))
            act_br = act_v if act_v is not None else act_c
            act_disp = f"{act_br:.1f} kbps" if act_br is not None else None

            exp_raw = exp.get("bitrate") if has_expected else None
            if isinstance(exp_raw, dict):
                exp_br = _to_float(exp_raw.get("video_bitrate_kbps") or exp_raw.get("container_bitrate_kbps"))
            else:
                exp_br = _to_float(exp_raw) if _is_finite_num(exp_raw) else (
                    _to_float(exp.get("video_bitrate_kbps")) or _to_float(exp.get("container_bitrate_kbps"))
                )
            exp_disp = f"{exp_br:.1f} kbps" if exp_br is not None else None

            if not has_expected or exp_br is None or act_br is None or exp_br <= 0 or act_br <= 0:
                _add(key, True, exp_disp, act_disp, "NOT VERIFIABLE",
                     "Bitrate not stated or unavailable on one side." if has_expected
                     else "No external bitrate baseline supplied; measured bitrate recorded.",
                     {"actual_video_bitrate_kbps": act_v, "actual_container_bitrate_kbps": act_c, "expected_kbps": exp_br})
            else:
                ratio = max(act_br, exp_br) / max(min(act_br, exp_br), 1e-6)
                max_ratio = float(thr["bitrate_max_ratio"])
                if ratio <= max_ratio:
                    _add(key, True, exp_disp, act_disp, "MATCH",
                         f"Bitrate is within {max_ratio:.1f}x ratio ({act_disp} vs {exp_disp}, ratio {ratio:.2f}x).",
                         {"actual_kbps": act_br, "expected_kbps": exp_br, "ratio": round(ratio, 3), "max_ratio": max_ratio})
                else:
                    _add(key, True, exp_disp, act_disp, "DEVIATION",
                         f"Bitrate differs by {ratio:.2f}x ({act_disp} vs {exp_disp}, threshold {max_ratio:.1f}x).",
                         {"actual_kbps": act_br, "expected_kbps": exp_br, "ratio": round(ratio, 3), "max_ratio": max_ratio},
                         severity="moderate")

        # 6. GOP / keyframe interval
        elif key == "gop_keyframe_interval":
            act_gop = _to_int(actual_profile.get("regular_gop_frames"))
            kf_cnt = _to_int(actual_profile.get("keyframe_count"))
            gop_std = _to_float(actual_profile.get("gop_std_frames"))
            off_cad = _to_int(actual_profile.get("off_cadence_keyframes"))
            act_disp = (
                f"{act_gop} frames (keyframes={kf_cnt}, std={gop_std})" if act_gop is not None
                else (f"irregular/none (keyframes={kf_cnt}, std={gop_std})" if kf_cnt is not None else None)
            )

            exp_raw = exp.get("gop_keyframe_interval") if has_expected else None
            if isinstance(exp_raw, dict):
                exp_gop = _to_int(exp_raw.get("regular_gop_frames"))
            else:
                exp_gop = _to_int(exp_raw) if _is_finite_num(exp_raw) else _to_int(exp.get("regular_gop_frames"))
            exp_disp = f"{exp_gop} frames" if exp_gop is not None else None

            if too_few_packets or (kf_cnt is not None and kf_cnt < 2):
                _add(key, True, exp_disp, act_disp, "INCONCLUSIVE",
                     f"Too few packets/keyframes (packets={packets}, keyframes={kf_cnt}) to establish GOP cadence.",
                     {"regular_gop_frames": act_gop, "keyframe_count": kf_cnt, "gop_std_frames": gop_std})
            elif not has_expected or exp_gop is None:
                _add(key, True, exp_disp, act_disp, "NOT VERIFIABLE",
                     "No baseline GOP interval supplied." if has_expected
                     else "No external GOP baseline supplied; observed keyframe cadence recorded.",
                     {"regular_gop_frames": act_gop, "keyframe_count": kf_cnt, "gop_std_frames": gop_std,
                      "off_cadence_keyframes": off_cad})
            elif act_gop is None:
                _add(key, True, exp_disp, act_disp, "DEVIATION",
                     f"Examined recording lacks a regular GOP cadence while baseline states {exp_gop} frames.",
                     {"regular_gop_frames": act_gop, "expected_gop_frames": exp_gop, "keyframe_count": kf_cnt,
                      "gop_std_frames": gop_std},
                     severity="moderate")
            else:
                tol_g = int(thr["gop_tolerance_frames"])
                if abs(act_gop - exp_gop) <= tol_g:
                    _add(key, True, exp_disp, act_disp, "MATCH",
                         f"Regular GOP cadence agrees ({act_gop} vs {exp_gop} frames, tol +/-{tol_g}).",
                         {"regular_gop_frames": act_gop, "expected_gop_frames": exp_gop, "gop_std_frames": gop_std,
                          "keyframe_count": kf_cnt})
                else:
                    _add(key, True, exp_disp, act_disp, "DEVIATION",
                         f"GOP interval differs: examined={act_gop} frames vs expected={exp_gop} frames (tol +/-{tol_g}).",
                         {"regular_gop_frames": act_gop, "expected_gop_frames": exp_gop, "gop_std_frames": gop_std,
                          "keyframe_count": kf_cnt},
                         severity="moderate")

        # 7. Timestamp format / convention
        elif key == "timestamp_convention":
            pts_gaps = _to_int(actual_profile.get("pts_gaps")) or 0
            dts_rev = _to_int(actual_profile.get("dts_reversals")) or 0
            dup_pts = _to_int(actual_profile.get("duplicate_pts")) or 0
            miss_pts = _to_int(actual_profile.get("missing_pts")) or 0
            tb = actual_profile.get("video_time_base")
            act_mode = actual_profile.get("frame_rate_mode")
            act_disp = (
                f"gaps={pts_gaps}, dts_rev={dts_rev}, dup_pts={dup_pts}, miss_pts={miss_pts}, "
                f"mode={act_mode or '?'}, tb={tb or '?'}"
            )
            ev_ts = {
                "video_packets": packets, "pts_gaps": pts_gaps, "dts_reversals": dts_rev,
                "duplicate_pts": dup_pts, "missing_pts": miss_pts, "video_time_base": tb,
                "frame_rate_mode": act_mode, "interval_cov": interval_cov,
            }

            if too_few_packets:
                _add(key, True, None, act_disp, "INCONCLUSIVE",
                     f"Fewer than {thr['min_packets_for_timing']} video packets ({packets}); timestamp convention is inconclusive.",
                     ev_ts)
            elif severe_vfr and not (dts_rev > 0 or pts_gaps > 0 or dup_pts > 0):
                _add(key, True, None, act_disp, "INCONCLUSIVE",
                     f"Severe VFR timestamp irregularity (interval CoV={interval_cov:.3f}); timing regularity is inconclusive.",
                     ev_ts)
            elif not has_expected:
                if dts_rev > 0 or pts_gaps > 0 or dup_pts > 0 or miss_pts > 0:
                    _add(key, True, None, act_disp, "DEVIATION",
                         f"Container timestamp irregularity detected ({act_disp}); indicator for review, not proof of tampering.",
                         ev_ts, severity="high" if dts_rev > 0 else "moderate")
                else:
                    _add(key, True, None, act_disp, "NOT VERIFIABLE",
                         "No external timestamp convention baseline supplied; internal presentation timestamps are monotonic with 0 gaps/reversals.",
                         ev_ts)
            else:
                exp_ts_raw = exp.get("timestamp_convention")
                if comparison_context == "mode3" or (
                    exp_ts_raw is None and any(k in exp for k in ("pts_gaps", "dts_reversals", "duplicate_pts", "video_time_base"))
                ):
                    exp_gaps = _to_int(exp.get("pts_gaps"))
                    exp_dts = _to_int(exp.get("dts_reversals"))
                    exp_dup = _to_int(exp.get("duplicate_pts"))
                    exp_miss = _to_int(exp.get("missing_pts"))
                    exp_tb = exp.get("video_time_base")
                    exp_disp = f"gaps={exp_gaps}, dts_rev={exp_dts}, dup_pts={exp_dup}, miss_pts={exp_miss}, tb={exp_tb or '?'}"
                    if dts_rev > 0 or pts_gaps > (exp_gaps or 0) or dup_pts > (exp_dup or 0) or miss_pts > (exp_miss or 0):
                        _add(key, True, exp_disp, act_disp, "DEVIATION",
                             f"Submitted recording shows timestamp anomalies not present in baseline ({act_disp} vs {exp_disp}).",
                             {**ev_ts, "expected": exp_disp}, severity="high" if dts_rev > 0 else "moderate")
                    elif exp_gaps is None and exp_dts is None:
                        _add(key, True, exp_disp, act_disp, "NOT VERIFIABLE",
                             "Baseline timestamp packet metrics unavailable.",
                             ev_ts)
                    else:
                        _add(key, True, exp_disp, act_disp, "MATCH",
                             "Presentation timestamps are monotonic and free of new gaps/reversals relative to baseline.",
                             {**ev_ts, "expected": exp_disp})
                elif exp_ts_raw in (None, ""):
                    _add(key, True, None, act_disp, "NOT VERIFIABLE",
                         "Baseline states no timestamp convention requirement.",
                         ev_ts)
                else:
                    exp_mode_str = str(exp_ts_raw.get("mode") if isinstance(exp_ts_raw, dict) else exp_ts_raw).strip()
                    exp_tb_req = exp_ts_raw.get("video_time_base") if isinstance(exp_ts_raw, dict) else None
                    bad_reasons = []
                    if dts_rev > 0:
                        bad_reasons.append(f"{dts_rev} DTS reversal(s)")
                    if pts_gaps > 0:
                        bad_reasons.append(f"{pts_gaps} PTS gap(s)")
                    if dup_pts > 0:
                        bad_reasons.append(f"{dup_pts} duplicate PTS")
                    if miss_pts > 0:
                        bad_reasons.append(f"{miss_pts} missing PTS")
                    if "cfr" in exp_mode_str.lower() and act_mode == "VFR":
                        bad_reasons.append("expected CFR timing but observed VFR")
                    if exp_tb_req is not None and tb is not None and abs(float(exp_tb_req) - float(tb)) > 1e-7:
                        bad_reasons.append(f"time_base {tb} != {exp_tb_req}")
                    if bad_reasons:
                        _add(key, True, exp_mode_str, act_disp, "DEVIATION",
                             "Timestamp convention deviation: " + "; ".join(bad_reasons) + ".",
                             {**ev_ts, "expected_convention": exp_mode_str},
                             severity="high" if dts_rev > 0 else "moderate")
                    else:
                        _add(key, True, exp_mode_str, act_disp, "MATCH",
                             f"Timestamp timing agrees with convention '{exp_mode_str}'.",
                             {**ev_ts, "expected_convention": exp_mode_str})

        # 8. Metadata expectations
        elif key == "metadata_expectations":
            act_enc = str(actual_profile.get("encoder_tag") or "")
            act_ctime = str(actual_profile.get("reported_creation_time") or "")
            act_sc = _to_int(actual_profile.get("stream_count"))
            act_disp = f"encoder='{act_enc or '-'}', creation_time='{act_ctime or '-'}', streams={act_sc}"
            ev_m = {"encoder_tag": act_enc, "reported_creation_time": act_ctime, "stream_count": act_sc}

            if not has_expected:
                _add(key, True, None, act_disp, "NOT VERIFIABLE",
                     "No external metadata expectations supplied; container metadata is self-reported and unverified.",
                     ev_m)
            else:
                exp_meta_obj = exp.get("metadata_expectations")
                if isinstance(exp_meta_obj, dict):
                    exp_enc = exp_meta_obj.get("encoder_tag")
                    exp_ctime = exp_meta_obj.get("reported_creation_time")
                    exp_sc = _to_int(exp_meta_obj.get("stream_count"))
                elif isinstance(exp_meta_obj, str) and exp_meta_obj.strip():
                    exp_enc = exp_meta_obj.strip()
                    exp_ctime = None
                    exp_sc = None
                else:
                    exp_enc = exp.get("encoder_tag") if exp.get("encoder_tag") not in (None, "") else None
                    exp_ctime = None if comparison_context == "mode3" else (
                        exp.get("reported_creation_time") if exp.get("reported_creation_time") not in (None, "") else None
                    )
                    exp_sc = _to_int(exp.get("stream_count"))

                if exp_enc is None and exp_ctime is None and exp_sc is None:
                    _add(key, True, None, act_disp, "NOT VERIFIABLE",
                         "Baseline states no comparable metadata expectations.",
                         ev_m)
                else:
                    diffs: List[str] = []
                    exp_parts: List[str] = []
                    if exp_enc is not None:
                        exp_parts.append(f"encoder='{exp_enc}'")
                        if act_enc.strip().lower() != str(exp_enc).strip().lower():
                            diffs.append(f"encoder_tag '{act_enc or '-'}' != '{exp_enc}'")
                    if exp_ctime is not None:
                        exp_parts.append(f"creation_time='{exp_ctime}'")
                        if act_ctime.strip().lower() != str(exp_ctime).strip().lower():
                            diffs.append(f"creation_time '{act_ctime or '-'}' != '{exp_ctime}'")
                    if exp_sc is not None:
                        exp_parts.append(f"streams={exp_sc}")
                        if act_sc != exp_sc:
                            diffs.append(f"stream_count {act_sc} != {exp_sc}")
                    exp_disp = ", ".join(exp_parts)
                    if diffs:
                        _add(key, True, exp_disp, act_disp, "DEVIATION",
                             "Metadata differs (" + "; ".join(diffs) + "). Metadata tags are easily stripped or altered during export.",
                             {**ev_m, "expected": exp_disp, "diffs": diffs},
                             severity="low")
                    else:
                        _add(key, True, exp_disp, act_disp, "MATCH",
                             f"Compared metadata fields agree ({exp_disp}).",
                             {**ev_m, "expected": exp_disp})

        # 9. Audio codec
        elif key == "audio_codec":
            act_has = actual_profile.get("has_audio")
            act_ac = actual_profile.get("audio_codec")
            exp_ac = _extract_expected_for_key(exp, "audio_codec") if has_expected else None
            exp_has = exp.get("has_audio") if has_expected else None
            if isinstance(exp.get("audio_properties"), dict) and exp_has is None:
                exp_has = exp["audio_properties"].get("has_audio")

            if not has_expected:
                _add(key, True, None, act_ac or ("none (no audio)" if act_has is False else None), "NOT VERIFIABLE",
                     "No audio stream present." if act_has is False else "No external audio codec baseline supplied.",
                     {"has_audio": act_has, "audio_codec": act_ac})
            elif (act_has is False and (exp_has is False or exp_ac in (None, ""))) or exp_ac in (None, "") or act_ac in (None, ""):
                reason = (
                    "No audio stream in either examined file or baseline (NOT VERIFIABLE)."
                    if (act_has is False and exp_has is False)
                    else "Audio codec is absent or unmeasured on at least one side (NOT VERIFIABLE)."
                )
                _add(key, True, exp_ac, act_ac, "NOT VERIFIABLE", reason,
                     {"actual_has_audio": act_has, "actual_audio_codec": act_ac,
                      "expected_has_audio": exp_has, "expected_audio_codec": exp_ac})
            elif str(act_ac).strip().lower() == str(exp_ac).strip().lower():
                _add(key, True, exp_ac, act_ac, "MATCH",
                     f"Audio codec agrees ({act_ac}).",
                     {"actual_audio_codec": act_ac, "expected_audio_codec": exp_ac})
            else:
                _add(key, True, exp_ac, act_ac, "DEVIATION",
                     f"Audio codec differs: examined '{act_ac}' vs expected '{exp_ac}'.",
                     {"actual_audio_codec": act_ac, "expected_audio_codec": exp_ac}, severity="moderate")

        # 10. Audio properties
        elif key == "audio_properties":
            act_has = actual_profile.get("has_audio")
            act_sr = _to_int(actual_profile.get("audio_sample_rate"))
            act_ch = _to_int(actual_profile.get("audio_channels"))
            act_abr = _to_float(actual_profile.get("audio_bitrate_kbps"))
            act_disp = (
                f"has_audio={act_has}, sr={act_sr} Hz, ch={act_ch}" + (f", {act_abr:.1f} kbps" if act_abr else "")
                if act_has else "no audio stream"
            )
            ev_ap = {"has_audio": act_has, "audio_sample_rate": act_sr, "audio_channels": act_ch, "audio_bitrate_kbps": act_abr}

            if act_has and audio_decoded_ok is False:
                _add(key, True, None, act_disp, "INCONCLUSIVE",
                     "Audio stream is present, but decoding/audio integrity check was inconclusive or failed.",
                     ev_ap)
            elif not has_expected:
                _add(key, True, None, act_disp, "NOT VERIFIABLE",
                     "No audio stream present." if not act_has else "No external audio properties baseline supplied.",
                     ev_ap)
            else:
                ap_raw = exp.get("audio_properties")
                if isinstance(ap_raw, dict):
                    exp_has = ap_raw.get("has_audio")
                    exp_sr = _to_int(ap_raw.get("audio_sample_rate"))
                    exp_ch = _to_int(ap_raw.get("audio_channels"))
                    exp_abr = _to_float(ap_raw.get("audio_bitrate_kbps"))
                else:
                    exp_has = exp.get("has_audio")
                    exp_sr = _to_int(exp.get("audio_sample_rate"))
                    exp_ch = _to_int(exp.get("audio_channels"))
                    exp_abr = _to_float(exp.get("audio_bitrate_kbps"))

                if exp_has is None and (exp_sr is not None or exp_ch is not None or exp_abr is not None) and act_has:
                    exp_has = True

                exp_parts = []
                if exp_has is not None:
                    exp_parts.append(f"has_audio={exp_has}")
                if exp_sr is not None:
                    exp_parts.append(f"sr={exp_sr} Hz")
                if exp_ch is not None:
                    exp_parts.append(f"ch={exp_ch}")
                if exp_abr is not None:
                    exp_parts.append(f"{exp_abr:.1f} kbps")
                exp_disp = ", ".join(exp_parts) if exp_parts else None

                if act_has is False and (exp_has is False or exp_has is None):
                    _add(key, True, exp_disp, act_disp, "NOT VERIFIABLE",
                         "No audio stream present in both recordings/baseline (NOT VERIFIABLE)."
                         if exp_has is False else "Audio stream absent in examined recording and presence not asserted.",
                         ev_ap)
                elif exp_has is None and exp_sr is None and exp_ch is None and exp_abr is None:
                    _add(key, True, None, act_disp, "NOT VERIFIABLE",
                         "Baseline states no audio properties.",
                         ev_ap)
                elif exp_has is not None and bool(act_has) != bool(exp_has):
                    _add(key, True, exp_disp, act_disp, "DEVIATION",
                         f"Audio stream presence differs: examined has_audio={act_has} vs expected={exp_has}.",
                         {**ev_ap, "expected": exp_disp}, severity="moderate")
                else:
                    diffs_a = []
                    if exp_sr is not None and act_sr is not None and act_sr != exp_sr:
                        diffs_a.append(f"sample_rate {act_sr} != {exp_sr}")
                    if exp_ch is not None and act_ch is not None and act_ch != exp_ch:
                        diffs_a.append(f"channels {act_ch} != {exp_ch}")
                    if exp_abr is not None and act_abr is not None and min(act_abr, exp_abr) > 0:
                        r_a = max(act_abr, exp_abr) / min(act_abr, exp_abr)
                        if r_a > float(thr["bitrate_max_ratio"]):
                            diffs_a.append(f"audio_bitrate {act_abr:.1f} vs {exp_abr:.1f} kbps ({r_a:.2f}x)")
                    if diffs_a:
                        _add(key, True, exp_disp, act_disp, "DEVIATION",
                             "Audio properties differ: " + "; ".join(diffs_a) + ".",
                             {**ev_ap, "expected": exp_disp, "diffs": diffs_a}, severity="moderate")
                    else:
                        _add(key, True, exp_disp, act_disp, "MATCH",
                             f"Audio properties agree ({act_disp}).",
                             {**ev_ap, "expected": exp_disp})

        # 11. A/V sync
        elif key == "av_sync":
            act_has = actual_profile.get("has_audio")
            act_off = _to_float(actual_profile.get("av_start_offset_s"))
            act_dd = _to_float(actual_profile.get("av_duration_diff_s"))
            act_disp = (
                f"start_offset={act_off:+.3f}s, dur_diff={act_dd:+.3f}s"
                if (act_has and act_off is not None and act_dd is not None)
                else ("no audio stream" if not act_has else None)
            )
            ev_av = {"has_audio": act_has, "av_start_offset_s": act_off, "av_duration_diff_s": act_dd}

            if not act_has:
                _add(key, True, None, "no audio stream", "NOT VERIFIABLE",
                     "No audio stream present; A/V synchronization is not applicable (NOT VERIFIABLE).",
                     ev_av)
            elif audio_decoded_ok is False or too_few_packets:
                _add(key, True, None, act_disp, "INCONCLUSIVE",
                     "Audio decoding or video packet count insufficient for reliable A/V timing evaluation.",
                     ev_av)
            elif act_off is None:
                _add(key, True, None, act_disp, "INCONCLUSIVE",
                     "A/V stream timing offset could not be computed.",
                     ev_av)
            elif not has_expected:
                if abs(act_off) > float(thr["av_start_offset_standalone_s"]) or (
                    act_dd is not None and abs(act_dd) > float(thr["av_duration_diff_tolerance_s"])
                ):
                    _add(key, True, None, act_disp, "DEVIATION",
                         f"Container A/V stream timing offset exceeds tolerance ({act_disp}). Stream timing only; lip-sync not assessed.",
                         ev_av, severity="moderate")
                else:
                    _add(key, True, None, act_disp, "NOT VERIFIABLE",
                         "No external A/V sync baseline supplied; stream timing offset is within standalone tolerance (lip-sync not measured).",
                         ev_av)
            else:
                av_raw = exp.get("av_sync")
                if isinstance(av_raw, dict):
                    exp_off = _to_float(av_raw.get("av_start_offset_s"))
                    exp_dd = _to_float(av_raw.get("av_duration_diff_s"))
                else:
                    exp_off = _to_float(av_raw) if _is_finite_num(av_raw) else _to_float(exp.get("av_start_offset_s"))
                    exp_dd = _to_float(exp.get("av_duration_diff_s"))

                if exp_off is None and exp_dd is None:
                    _add(key, True, None, act_disp, "NOT VERIFIABLE",
                         "Baseline states no A/V synchronization expectation (or baseline has no audio).",
                         ev_av)
                else:
                    exp_parts = []
                    if exp_off is not None:
                        exp_parts.append(f"start_offset={exp_off:+.3f}s")
                    if exp_dd is not None:
                        exp_parts.append(f"dur_diff={exp_dd:+.3f}s")
                    exp_disp = ", ".join(exp_parts)
                    tol_off = float(thr["av_start_offset_tolerance_s"])
                    tol_dd = float(thr["av_duration_diff_tolerance_s"])
                    diffs_av = []
                    if exp_off is not None and abs(act_off - exp_off) > tol_off:
                        diffs_av.append(f"start_offset {act_off:+.3f}s vs {exp_off:+.3f}s (tol +/-{tol_off}s)")
                    if exp_dd is not None and act_dd is not None and abs(act_dd - exp_dd) > tol_dd:
                        diffs_av.append(f"duration_diff {act_dd:+.3f}s vs {exp_dd:+.3f}s (tol +/-{tol_dd}s)")
                    if diffs_av:
                        _add(key, True, exp_disp, act_disp, "DEVIATION",
                             "A/V container timing differs: " + "; ".join(diffs_av) + " (stream timing only).",
                             {**ev_av, "expected": exp_disp, "diffs": diffs_av}, severity="moderate")
                    else:
                        _add(key, True, exp_disp, act_disp, "MATCH",
                             f"A/V container timing agrees within tolerance ({act_disp}; content lip-sync not assessed).",
                             {**ev_av, "expected": exp_disp})

    summary = {
        "total_characteristics": len(CANONICAL_EXPORT_CHARACTERISTICS),
        "selected_count": sum(1 for r in rows if r["selected"]),
        "match_count": sum(1 for r in rows if r["selected"] and r["status"] == "MATCH"),
        "deviation_count": sum(1 for r in rows if r["selected"] and r["status"] == "DEVIATION"),
        "not_verifiable_count": sum(1 for r in rows if r["selected"] and r["status"] == "NOT VERIFIABLE"),
        "inconclusive_count": sum(1 for r in rows if r["selected"] and r["status"] == "INCONCLUSIVE"),
    }
    return {"rows": rows, "summary": summary}


def build_epistemic_breakdown(
    mode: str,
    actual_profile: Dict[str, Any],
    characteristic_rows: List[Dict[str, Any]],
    findings: List[Dict[str, Any]],
    baseline_info: Optional[Dict[str, Any]] = None,
) -> Dict[str, List[str]]:
    """Build the 4-part epistemic breakdown separating facts, anomalies, interpretations, and non-establishables."""
    observed: List[str] = []
    if actual_profile.get("ok"):
        observed.append(
            f"Raw probed container/stream: format={actual_profile.get('container_format') or '?'}, "
            f"codec={actual_profile.get('video_codec') or '?'}, resolution={actual_profile.get('resolution') or '?'}, "
            f"packets={actual_profile.get('video_packets')}, keyframes={actual_profile.get('keyframe_count')}."
        )
        observed.append(
            f"Derived/estimated timing & encoding stats (from packet PTS/sizes): "
            f"estimated_nominal_fps={actual_profile.get('nominal_fps')}, "
            f"frame_rate_mode={actual_profile.get('frame_rate_mode')}, "
            f"estimated_bitrate_kbps={actual_profile.get('video_bitrate_kbps')}, "
            f"regular_gop_frames={actual_profile.get('regular_gop_frames')}."
        )
        observed.append(
            f"Timestamp counters: pts_gaps={actual_profile.get('pts_gaps')}, "
            f"dts_reversals={actual_profile.get('dts_reversals')}, "
            f"duplicate_pts={actual_profile.get('duplicate_pts')}, "
            f"missing_pts={actual_profile.get('missing_pts')}."
        )
        if actual_profile.get("has_audio"):
            observed.append(
                f"Audio stream probed: codec={actual_profile.get('audio_codec')}, "
                f"sample_rate={actual_profile.get('audio_sample_rate')} Hz, "
                f"channels={actual_profile.get('audio_channels')}, "
                f"av_start_offset_s={actual_profile.get('av_start_offset_s')}."
            )
        else:
            observed.append("Audio stream absence: no audio stream was found in the container.")
        if actual_profile.get("encoder_tag") or actual_profile.get("reported_creation_time"):
            observed.append(
                f"Self-reported container tags (not independently verified): "
                f"encoder='{actual_profile.get('encoder_tag') or '-'}', "
                f"creation_time='{actual_profile.get('reported_creation_time') or '-'}'."
            )
        else:
            observed.append("Container metadata absence: encoder_tag and/or creation_time tags are absent.")
    else:
        observed.append(f"Stream probe failed: {actual_profile.get('error') or 'unreadable container/stream'}.")

    anomalies: List[str] = []
    for row in characteristic_rows or []:
        if row.get("status") == "DEVIATION":
            anomalies.append(f"[{row['characteristic']}] {row.get('explanation') or 'Deviation detected.'}")
    for f in findings or []:
        sev = str(f.get("severity") or "info").lower()
        if sev in ("low", "moderate", "high"):
            anomalies.append(f"[{f.get('kind') or 'INDICATOR'} | {sev}] {f.get('message') or ''}")

    interpretations: List[str] = [
        "Indicators are observations for human review, never proof of intentional tampering or authenticity.",
    ]
    if anomalies:
        interpretations.append(
            "Benign explanations for export deviations or stream differences include VMS/NVR transcoding, "
            "messaging/sharing re-encoding, clipped time-window export, frame-rate resampling, or software muxer changes."
        )
        interpretations.append(
            "Adverse explanations (requiring corroboration) include segment deletion, frame insertion/substitution, "
            "frame reordering, or post-capture splicing masked by re-encoding."
        )
    else:
        interpretations.append(
            "No deviations or structural indicators exceeded current thresholds; this is consistent with unmodified "
            "export relative to checked criteria, OR with re-encoding/editing that preserved tested parameters."
        )

    cannot: List[str] = [
        "Pre-intake authenticity: SHA-256 verification establishes byte-level immutability since intake, never authenticity before intake.",
        "Camera-originality or sensor attribution: no PRNU or hardware device-signature attribution is performed.",
        "Wall-clock accuracy: container creation_time is self-declared metadata, not verified recording time.",
        "Content-level A/V lip-sync or impact sync: only container stream packet start/duration timing is checked.",
    ]
    if mode in ("reference_profile_comparison", "investigator_profile"):
        cannot.append(
            "Reference baseline provenance: the reference profile or preset is self-declared/self-selected and not independently verified."
        )
    elif mode == "original_recording_comparison":
        cannot.append(
            "Originality of the selected reference recording: the comparison recording was chosen by the investigator, not proven camera-original."
        )
    elif baseline_info and baseline_info.get("type") == "NONE":
        cannot.append("External export conformity: no independent baseline was provided for comparison.")

    return {
        "observed_technical_facts": observed,
        "detected_anomalies": anomalies,
        "interpretations": interpretations,
        "cannot_be_established": cannot,
    }
