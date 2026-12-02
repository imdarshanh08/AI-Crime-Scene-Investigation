"""Module 1: Media Authenticity & Tampering Detection Engine.

Performs rigorous digital forensic analysis on video evidence:
- Container & packet PTS/DTS timestamp continuity verification
- Frame duplication & freeze sequence detection
- Abrupt frame discontinuity & splice candidate identification
- Compression & blur variance shifts (Laplacian energy proxy)
- Generation of visual difference proof artifacts
- Non-conclusive forensic indicator reporting (requires human review)
"""

from __future__ import annotations

import hashlib
import json
import logging
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import av
import cv2
import numpy as np

from core.config import AUTHENTICITY_DIR
from storage.db_manager import (
    get_authenticity_anomalies,
    get_authenticity_reports,
    log_investigator_action,
    save_authenticity_anomalies,
    save_authenticity_report,
)

logger = logging.getLogger(__name__)
AUTHENTICITY_DIR.mkdir(parents=True, exist_ok=True)


@dataclass
class AnomalyRecord:
    frame_index: int
    timestamp_sec: float
    anomaly_type: str
    severity: str  # LOW, MEDIUM, HIGH, CRITICAL
    confidence: float
    metric_name: str
    metric_value: float
    description: str
    proof_image_path: Optional[str] = None


def compute_sha256(filepath: str | Path) -> str:
    """Compute SHA-256 cryptographic digest of a media file."""
    h = hashlib.sha256()
    with open(filepath, "rb") as f:
        while chunk := f.read(65536):
            h.update(chunk)
    return h.hexdigest()


def analyze_container_packets(video_path: str) -> Tuple[List[AnomalyRecord], Dict[str, Any]]:
    """Inspect low-level container packets for PTS/DTS timeline discontinuities."""
    anomalies: List[AnomalyRecord] = []
    metadata: Dict[str, Any] = {}

    try:
        container = av.open(video_path)
        stream = container.streams.video[0]
        fps = float(stream.average_rate) if stream.average_rate else 25.0
        expected_interval = 1.0 / max(fps, 1.0)
        time_base = float(stream.time_base) if stream.time_base else (1.0 / 1000.0)

        metadata["codec"] = stream.codec_context.name if stream.codec_context else "unknown"
        metadata["duration_sec"] = float(stream.duration * time_base) if stream.duration else 0.0
        metadata["fps"] = fps
        metadata["pix_fmt"] = getattr(stream, "pix_fmt", "unknown")
        metadata["format_name"] = container.format.name

        # Packets arrive in decode order; with B-frames presentation timestamps are not
        # monotonic in that order. Compare them in presentation (sorted) order instead,
        # otherwise every reordered B-frame looks like a "timestamp reversal".
        presentation = sorted(float(pk.pts * time_base) for pk in container.demux(stream) if pk.pts is not None)
        last_pts = None
        packet_idx = 0
        discontinuity_count = 0

        for curr_time in presentation:
            if last_pts is not None:
                delta = curr_time - last_pts
                # If timestamp jumps backwards or gaps more than 3x expected interval
                if delta < -0.01:
                    anomalies.append(
                        AnomalyRecord(
                            frame_index=packet_idx,
                            timestamp_sec=round(curr_time, 3),
                            anomaly_type="PTS_REVERSAL",
                            severity="HIGH",
                            confidence=0.92,
                            metric_name="pts_delta_sec",
                            metric_value=round(delta, 4),
                            description=f"Negative packet presentation timestamp delta ({delta:.3f}s). Possible stream splice or editing insertion.",
                        )
                    )
                    discontinuity_count += 1
                elif delta > (expected_interval * 3.5) and delta > 0.15:
                    anomalies.append(
                        AnomalyRecord(
                            frame_index=packet_idx,
                            timestamp_sec=round(curr_time, 3),
                            anomaly_type="PTS_GAP_DISCONTINUITY",
                            severity="MEDIUM" if delta < 1.0 else "HIGH",
                            confidence=0.88,
                            metric_name="pts_gap_sec",
                            metric_value=round(delta, 4),
                            description=f"Missing packet interval of {delta:.3f}s detected in video container stream.",
                        )
                    )
                    discontinuity_count += 1

            last_pts = curr_time
            packet_idx += 1
            if packet_idx > 10000:  # Safety cap for huge streams
                break

        container.close()
        metadata["total_packets_inspected"] = packet_idx
        metadata["container_discontinuities"] = discontinuity_count

    except Exception as exc:
        logger.warning(f"Container inspection warning on {video_path}: {exc}")
        metadata["container_read_error"] = str(exc)

    return anomalies, metadata


def analyze_video_frames(
    video_path: str,
    source_id: str,
    max_frames_to_sample: int = 1200,
) -> Tuple[List[AnomalyRecord], Dict[str, Any]]:
    """Analyze frame-level visual coherence, duplicate sequences, and compression anomalies."""
    anomalies: List[AnomalyRecord] = []
    stats: Dict[str, Any] = {}

    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        return anomalies, {"error": "Failed to open video with OpenCV"}

    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    stats["total_frames"] = total_frames
    stats["fps"] = fps
    stats["resolution"] = f"{width}x{height}"

    step = max(1, total_frames // max_frames_to_sample) if total_frames > 0 else 1
    stats["sample_step"] = step

    prev_gray: Optional[np.ndarray] = None
    prev_hist: Optional[np.ndarray] = None
    prev_lap_var: Optional[float] = None
    consecutive_exact_dups = 0
    freeze_start_frame = 0

    lap_vars: List[float] = []
    frame_idx = 0

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        if frame_idx % step != 0:
            frame_idx += 1
            continue

        ts = round(frame_idx / fps, 3)

        # Scale down for ultra-fast metric calculation
        small = cv2.resize(frame, (320, 180))
        gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)

        # 1. Laplacian blur variance (compression / sharpness consistency)
        lap_var = float(cv2.Laplacian(gray, cv2.CV_64F).var())
        lap_vars.append(lap_var)

        # 2. Histogram correlation
        hist = cv2.calcHist([small], [0, 1, 2], None, [8, 8, 8], [0, 256, 0, 256, 0, 256])
        cv2.normalize(hist, hist)

        if prev_gray is not None:
            # Check for exact duplicate / freeze frames
            diff = cv2.absdiff(gray, prev_gray)
            mean_diff = float(np.mean(diff))

            if mean_diff < 0.3:  # Virtual freeze
                consecutive_exact_dups += 1
                if consecutive_exact_dups == 4:  # Freeze threshold reached
                    proof_path = _save_proof_diff(
                        source_id, frame_idx, frame, prev_gray, "freeze"
                    )
                    anomalies.append(
                        AnomalyRecord(
                            frame_index=freeze_start_frame,
                            timestamp_sec=round(freeze_start_frame / fps, 3),
                            anomaly_type="REPEATED_FRAME_SEQUENCE",
                            severity="MEDIUM",
                            confidence=0.85,
                            metric_name="mean_pixel_diff",
                            metric_value=round(mean_diff, 4),
                            description=f"Static frame repetition detected across multiple frames at {ts:.2f}s (possible dropped frame freeze or camera pause).",
                            proof_image_path=proof_path,
                        )
                    )
            else:
                consecutive_exact_dups = 0
                freeze_start_frame = frame_idx

            # Check histogram correlation for abrupt discontinuities
            hist_corr = float(cv2.compareHist(hist, prev_hist, cv2.HISTCMP_CORREL))
            if hist_corr < 0.25 and mean_diff > 45.0:
                proof_path = _save_proof_diff(
                    source_id, frame_idx, frame, prev_gray, "discontinuity"
                )
                anomalies.append(
                    AnomalyRecord(
                        frame_index=frame_idx,
                        timestamp_sec=ts,
                        anomaly_type="FRAME_DISCONTINUITY",
                        severity="MEDIUM" if hist_corr > 0.1 else "HIGH",
                        confidence=0.79,
                        metric_name="hist_correlation",
                        metric_value=round(hist_corr, 3),
                        description=f"Abrupt visual discontinuity at {ts:.2f}s (histogram correlation {hist_corr:.2f}). Potential hard cut or spliced segment.",
                        proof_image_path=proof_path,
                    )
                )

            # Check sharp blur/compression jump
            if prev_lap_var is not None and prev_lap_var > 10.0:
                lap_ratio = lap_var / (prev_lap_var + 1e-5)
                if (lap_ratio > 4.0 or lap_ratio < 0.25) and mean_diff > 15.0:
                    anomalies.append(
                        AnomalyRecord(
                            frame_index=frame_idx,
                            timestamp_sec=ts,
                            anomaly_type="COMPRESSION_BLUR_SHIFT",
                            severity="LOW" if 0.2 < lap_ratio < 4.5 else "MEDIUM",
                            confidence=0.72,
                            metric_name="laplacian_ratio",
                            metric_value=round(lap_ratio, 3),
                            description=f"Abrupt sharpness/compression shift (ratio {lap_ratio:.2f}) at {ts:.2f}s.",
                        )
                    )

        prev_gray = gray
        prev_hist = hist
        prev_lap_var = lap_var
        frame_idx += 1

    cap.release()
    stats["analyzed_samples"] = len(lap_vars)
    stats["avg_laplacian_variance"] = round(float(np.mean(lap_vars)), 2) if lap_vars else 0.0

    return anomalies, stats


def _save_proof_diff(
    source_id: str,
    frame_idx: int,
    curr_bgr: np.ndarray,
    prev_gray: np.ndarray,
    prefix: str,
) -> str:
    """Generate a side-by-side forensic proof card with difference heatmap."""
    try:
        small_curr = cv2.resize(curr_bgr, (320, 180))
        gray_curr = cv2.cvtColor(small_curr, cv2.COLOR_BGR2GRAY)
        diff = cv2.absdiff(gray_curr, prev_gray)
        heatmap = cv2.applyColorMap(diff, cv2.COLORMAP_JET)

        # Composite side-by-side: Current frame | Diff Heatmap
        proof = np.hstack([small_curr, heatmap])
        cv2.putText(
            proof,
            f"F:{frame_idx} | {prefix.upper()}",
            (10, 25),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            (0, 255, 255),
            2,
        )

        filename = f"{source_id}_{prefix}_f{frame_idx}.jpg"
        save_path = AUTHENTICITY_DIR / filename
        cv2.imwrite(str(save_path), proof)
        return str(save_path)
    except Exception as exc:
        logger.warning(f"Failed to save proof diff: {exc}")
        return ""


def run_authenticity_audit(
    video_path: str,
    source_id: str,
    investigation_id: Optional[str] = None,
    expected_sha256: Optional[str] = None,
) -> Dict[str, Any]:
    """Compatibility wrapper: runs the shared Digital Forensics Core (services.forensics.examination).

    Enforces source ownership and registered path verification when ``investigation_id`` or
    registered source metadata is present, while preserving ``expected_sha256`` checks.
    """
    from services.forensics import examination as FX
    from services.forensics.findings import ASSESSMENT_LABELS
    from storage import db_manager, forensic_store

    path_obj = Path(video_path)
    if not path_obj.exists():
        raise FileNotFoundError(f"Video file not found: {video_path}")

    src = db_manager.get_source_by_id(source_id)
    if src is None:
        raise ValueError(f"Unknown evidence source '{source_id}'.")
    if investigation_id is not None:
        db_manager.assert_source_in_case(source_id, investigation_id)
    reg_path = str(src.get("file_path") or "").strip()
    if reg_path and Path(reg_path).resolve() != path_obj.resolve():
        raise ValueError(f"File path '{video_path}' does not match registered source '{source_id}'.")

    effective_expected = expected_sha256 or (str(src.get("sha256_hash") or "").strip() or None)
    exam_id = FX.submit_file(path_obj, "INVESTIGATE", source_id, expected_sha256=effective_expected)
    FX.wait_for([exam_id], timeout=3600)

    ex = forensic_store.get_examination(exam_id)
    findings = forensic_store.get_findings(exam_id)
    sig_anoms = findings[findings["strength"].isin(["moderate", "strong"])].to_dict("records") if not findings.empty else []
    return {
        "report_id": exam_id,
        "exam_id": exam_id,
        "source_id": source_id,
        "investigation_id": src.get("investigation_id"),
        "file_sha256": ex["sha256_at_intake"],
        "status": ex["assessment"],
        "status_label": ASSESSMENT_LABELS.get(ex["assessment"], ex["assessment"]),
        "summary": ex["assessment_reason"],
        "hash_status": ex["hash_status"],
        "total_anomalies": len(sig_anoms),
        # No numeric authenticity score is computed: the old 100/70/40 was a relabelled assessment that read as
        # "100% authentic". "No anomaly" does not prove a recording is genuine.
        "authenticity_score": None,
        "assessment_basis": "Digital Forensics Core findings (moderate or strong); no numeric authenticity score",
        "anomalies": sig_anoms,
        "metadata": ex.get("summary", {}),
    }


def _legacy_run_authenticity_audit(
    video_path: str,
    source_id: str,
    investigation_id: Optional[str] = None,
) -> Dict[str, Any]:
    """Previous heuristic audit (superseded; kept for reference, not called by the application)."""
    path_obj = Path(video_path)
    if not path_obj.exists():
        raise FileNotFoundError(f"Video file not found: {video_path}")

    file_hash = compute_sha256(path_obj)

    # 1. Packet & Container Analysis
    container_anomalies, container_meta = analyze_container_packets(str(path_obj))

    # 2. Frame-level Visual Analysis
    frame_anomalies, frame_stats = analyze_video_frames(str(path_obj), source_id)

    all_anomalies = container_anomalies + frame_anomalies

    # 3. Compute Composite Integrity Score
    # Baseline 100, deducted per anomaly based on severity
    score = 100.0
    for anom in all_anomalies:
        if anom.severity == "CRITICAL":
            score -= 20.0
        elif anom.severity == "HIGH":
            score -= 10.0
        elif anom.severity == "MEDIUM":
            score -= 4.0
        elif anom.severity == "LOW":
            score -= 1.5

    score = max(0.0, min(100.0, score))

    # Determine status & summary
    if score >= 90.0:
        status = "VERIFIED_CLEAN"
        summary = (
            f"No critical stream anomalies detected across {frame_stats.get('total_frames', 0)} frames. "
            "Container PTS/DTS timeline exhibits continuous progression consistent with untampered capture."
        )
    elif score >= 70.0:
        status = "SUSPICIOUS_ANOMALIES"
        summary = (
            f"Minor anomalies detected ({len(all_anomalies)} events). Observed minor timestamp jitter or "
            "compression shifts. Does not confirm manipulation; may be caused by sensor compression or network packet loss."
        )
    else:
        status = "HIGH_ANOMALY_RISK"
        summary = (
            f"Significant forensic anomalies detected ({len(all_anomalies)} events). Frame discontinuities, "
            "PTS gap reversals, or repeated sequences identified. Detailed frame-level audit recommended."
        )

    meta_payload = {
        "container": container_meta,
        "frame_stats": frame_stats,
        "total_anomalies": len(all_anomalies),
    }

    # Count specific categories
    dup_count = sum(1 for a in all_anomalies if a.anomaly_type == "REPEATED_FRAME_SEQUENCE")
    pts_count = sum(1 for a in all_anomalies if a.anomaly_type in ("PTS_REVERSAL", "PTS_GAP_DISCONTINUITY"))
    comp_count = sum(1 for a in all_anomalies if a.anomaly_type == "COMPRESSION_BLUR_SHIFT")
    motion_count = sum(1 for a in all_anomalies if a.anomaly_type == "FRAME_DISCONTINUITY")
    total_frames = frame_stats.get("total_frames", 0)

    # Anomaly score (0.0 to 1.0, where 0 is clean and 1 is highly anomalous)
    anomaly_score = round(max(0.0, min(1.0, (100.0 - score) / 100.0)), 3)

    report_id = f"AUTH-{source_id[:8]}-{int(round(float(frame_stats.get('fps', 25.0))))}"
    inv_id = investigation_id or "INV-2026-HQ-0941"

    # Save report to database
    save_authenticity_report(
        report_id=report_id,
        source_id=source_id,
        anomaly_score=anomaly_score,
        duplicate_frames=dup_count,
        pts_discontinuities=pts_count,
        compression_shifts=comp_count,
        motion_anomalies=motion_count,
        total_frames=total_frames,
        summary=summary,
        investigation_id=inv_id,
    )

    anomalies_dicts = []
    for idx, a in enumerate(all_anomalies):
        anomalies_dicts.append({
            "anomaly_id": f"{report_id}-A{idx+1}",
            "report_id": report_id,
            "source_id": source_id,
            "frame_idx": a.frame_index,
            "timestamp_sec": a.timestamp_sec,
            "anomaly_type": a.anomaly_type,
            "confidence": a.confidence,
            "metric_value": a.metric_value,
            "explanation": a.description,
            "preview_path": a.proof_image_path or "",
        })

    if anomalies_dicts:
        save_authenticity_anomalies(anomalies_dicts)

    log_investigator_action(
        action="MEDIA_AUTHENTICITY_AUDIT",
        entity_type="MediaAuthenticity",
        entity_id=report_id,
        details=f"Audited {source_id}: Anomaly Score {anomaly_score:.3f}, Status: {status}, Anomalies: {len(all_anomalies)}",
    )

    return {
        "report_id": report_id,
        "source_id": source_id,
        "file_sha256": file_hash,
        "integrity_score": round(score, 1),
        "anomaly_score": anomaly_score,
        "status": status,
        "summary": summary,
        "anomalies": anomalies_dicts,
        "metadata": meta_payload,
    }
