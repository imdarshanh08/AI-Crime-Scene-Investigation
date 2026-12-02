"""Digital Forensics 2.0: Image Forensics Engine.

Performs read-only forensic screening on photographic evidence:
- SHA-256 integrity hashing (original file never modified)
- EXIF metadata extraction (camera make/model, software, timestamps, GPS tags)
- Image structural inspection (format, mode, dimensions, file size)
- JPEG compression / quantization indicator analysis
- Error Level Analysis (ELA) heatmap generation (screening tool only)
- Local noise-variance inconsistency mapping

Important Forensic Principle:
ELA and compression anomalies are screening indicators of re-saving, editing,
or heterogeneous compression histories. They do NOT independently constitute
conclusive proof of malicious manipulation.
"""

from __future__ import annotations

import hashlib
import io
import uuid
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional

import cv2
import numpy as np
from PIL import ExifTags, Image

from core.config import AUTHENTICITY_DIR, get_logger
from storage import db_manager

log = get_logger("image_forensics")
AUTHENTICITY_DIR.mkdir(parents=True, exist_ok=True)


def compute_sha256(path: str | Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def extract_exif_metadata(img: Image.Image) -> Dict[str, Any]:
    """Extract human-readable EXIF metadata without crashing on malformed tags."""
    exif_out: Dict[str, Any] = {}
    try:
        raw_exif = img.getexif()
        if not raw_exif:
            return exif_out
        for tag_id, val in raw_exif.items():
            tag_name = ExifTags.TAGS.get(tag_id, str(tag_id))
            if isinstance(val, bytes):
                try:
                    val_str = val.decode("utf-8", errors="replace")
                except Exception:
                    val_str = repr(val)
                exif_out[tag_name] = val_str[:200]
            else:
                exif_out[tag_name] = str(val)[:200]
    except Exception as exc:
        exif_out["_exif_parse_warning"] = str(exc)
    return exif_out


def analyze_compression_indicators(img: Image.Image, file_path: Path) -> Dict[str, Any]:
    """Inspect container format, JPEG quantization tables, and re-encoding hints."""
    fmt = (img.format or file_path.suffix.lstrip(".")).upper()
    info: Dict[str, Any] = {
        "format": fmt,
        "mode": img.mode,
        "has_icc_profile": "icc_profile" in img.info,
        "has_quantization_tables": False,
        "quantization_table_count": 0,
        "chroma_subsampling": img.info.get("subsampling", "N/A"),
        "progressive": bool(img.info.get("progressive", False)),
    }
    qtables = getattr(img, "quantization", None)
    if qtables:
        info["has_quantization_tables"] = True
        info["quantization_table_count"] = len(qtables)
        # Approximate luminance quantization mean (lower -> higher JPEG quality)
        first_table = next(iter(qtables.values()), None)
        if first_table:
            info["luminance_q_mean"] = round(float(np.mean(list(first_table))), 2)
    return info


def compute_ela_and_noise_maps(
    img: Image.Image,
    source_id: str,
    quality: int = 90,
) -> Dict[str, Any]:
    """Compute Error Level Analysis (ELA) and local block noise inconsistency maps.

    Returns metrics and file paths to derivative PNG heatmaps in AUTHENTICITY_DIR.
    """
    rgb = img.convert("RGB")
    buf = io.BytesIO()
    rgb.save(buf, format="JPEG", quality=quality)
    buf.seek(0)
    recompressed = Image.open(buf).convert("RGB")

    orig_arr = np.asarray(rgb, dtype=np.float32)
    recomp_arr = np.asarray(recompressed, dtype=np.float32)
    diff = np.abs(orig_arr - recomp_arr)

    ela_mean = float(np.mean(diff))
    ela_max = float(np.max(diff))
    ela_p95 = float(np.percentile(diff, 95))

    # Scale difference map for human visual inspection
    scale = 255.0 / max(ela_max, 1.0)
    ela_scaled = np.clip(diff * min(scale, 18.0), 0, 255).astype(np.uint8)
    ela_gray = cv2.cvtColor(ela_scaled, cv2.COLOR_RGB2GRAY)
    ela_heatmap = cv2.applyColorMap(ela_gray, cv2.COLORMAP_JET)

    ela_path = AUTHENTICITY_DIR / f"{source_id}_ela_heatmap.png"
    cv2.imwrite(str(ela_path), ela_heatmap)

    # Local high-frequency noise residual (Laplacian block std) for inconsistency screening
    gray = cv2.cvtColor(np.asarray(rgb, dtype=np.uint8), cv2.COLOR_RGB2GRAY)
    lap = np.abs(cv2.Laplacian(gray, cv2.CV_32F, ksize=3))
    h, w = lap.shape
    block = max(16, min(64, min(h, w) // 8))
    grid_vals: List[float] = []
    noise_grid = np.zeros_like(lap, dtype=np.float32)
    for y in range(0, h, block):
        for x in range(0, w, block):
            patch = lap[y : y + block, x : x + block]
            if patch.size > 0:
                val = float(np.std(patch))
                grid_vals.append(val)
                noise_grid[y : y + block, x : x + block] = val

    noise_std = float(np.std(grid_vals)) if grid_vals else 0.0
    n_max = float(np.max(noise_grid)) if noise_grid.size else 1.0
    noise_norm = np.clip((noise_grid / max(n_max, 1e-5)) * 255.0, 0, 255).astype(np.uint8)
    noise_heatmap = cv2.applyColorMap(noise_norm, cv2.COLORMAP_TURBO)
    noise_path = AUTHENTICITY_DIR / f"{source_id}_noise_map.png"
    cv2.imwrite(str(noise_path), noise_heatmap)

    return {
        "ela_mean": round(ela_mean, 3),
        "ela_max": round(ela_max, 3),
        "ela_p95": round(ela_p95, 3),
        "noise_variance_std": round(noise_std, 3),
        "ela_heatmap_path": str(ela_path),
        "noise_map_path": str(noise_path),
    }


def run_image_forensic_audit(
    image_path: str,
    source_id: str,
    expected_sha256: Optional[str] = None,
    investigation_id: str = "",
) -> Dict[str, Any]:
    """Execute complete read-only Digital Forensics 2.0 screening on an image file."""
    from storage import db_manager as _db

    # A registered source decides the case; there is no default investigation.
    investigation_id = (_db.get_source_by_id(source_id) or {}).get("investigation_id") or investigation_id
    p = Path(image_path)
    if not p.is_file():
        raise FileNotFoundError(f"Image file not found: {image_path}")

    sha_before = compute_sha256(p)
    hash_status = "MATCH" if (not expected_sha256 or sha_before == expected_sha256) else "MISMATCH"

    with Image.open(p) as img:
        img.load()
        width, height = img.size
        exif = extract_exif_metadata(img)
        compression = analyze_compression_indicators(img, p)
        ela_res = compute_ela_and_noise_maps(img, source_id)

    indicators: List[Dict[str, str]] = []
    if hash_status == "MISMATCH":
        indicators.append({
            "kind": "HASH_MISMATCH",
            "severity": "HIGH",
            "detail": "File SHA-256 differs from intake registration hash.",
        })
    if not exif:
        indicators.append({
            "kind": "MISSING_EXIF",
            "severity": "INFO",
            "detail": "No EXIF metadata present (common for screenshots, messaging apps, or stripped exports).",
        })
    software = str(exif.get("Software", "")).strip()
    if software:
        indicators.append({
            "kind": "SOFTWARE_TAG_PRESENT",
            "severity": "MODERATE",
            "detail": f"EXIF Software tag identifies processing tool: '{software}'.",
        })
    if ela_res["ela_p95"] > 18.0 and ela_res["ela_max"] > 45.0:
        indicators.append({
            "kind": "ELEVATED_ELA_GRADIENT",
            "severity": "MODERATE",
            "detail": (
                f"Elevated Error Level Analysis contrast (p95={ela_res['ela_p95']:.1f}, max={ela_res['ela_max']:.1f}). "
                "Screening indicator only — inspect ELA heatmap for localized regions; does NOT alone prove manipulation."
            ),
        })
    if ela_res["noise_variance_std"] > 12.0:
        indicators.append({
            "kind": "LOCAL_NOISE_VARIANCE_SPREAD",
            "severity": "INFO",
            "detail": f"Block Laplacian noise variance spread ({ela_res['noise_variance_std']:.1f}) reflects mixed texture/compression regions.",
        })

    sha_after = compute_sha256(p)
    if sha_before != sha_after:
        hash_status = "MODIFIED_DURING_READ"

    report_id = f"IMG-FX-{uuid.uuid4().hex[:10].upper()}"
    summary = (
        f"Image {p.name} ({width}x{height} {compression['format']}) screened. "
        f"SHA-256: {hash_status}. EXIF tags: {len(exif)}. "
        f"ELA mean={ela_res['ela_mean']:.2f}, p95={ela_res['ela_p95']:.2f}. "
        f"Indicators flagged: {len(indicators)}. (Screening only; human review required.)"
    )

    report = {
        "report_id": report_id,
        "investigation_id": investigation_id,
        "source_id": source_id,
        "file_name": p.name,
        "file_format": compression["format"],
        "width": width,
        "height": height,
        "sha256_hash": sha_before,
        "hash_status": hash_status,
        "exif": exif,
        "compression": compression,
        "ela_mean": ela_res["ela_mean"],
        "ela_max": ela_res["ela_max"],
        "ela_p95": ela_res["ela_p95"],
        "noise_variance_std": ela_res["noise_variance_std"],
        "ela_heatmap_path": ela_res["ela_heatmap_path"],
        "noise_map_path": ela_res["noise_map_path"],
        "screening_status": "COMPLETED",
        "indicators": indicators,
        "summary": summary,
        "created_at": datetime.now().astimezone().strftime("%Y-%m-%d %H:%M:%S %Z"),
    }

    db_manager.save_image_forensic_report(report)
    db_manager.log_investigator_action(
        action="IMAGE_FORENSIC_SCREENING",
        entity_type="ImageForensics",
        entity_id=source_id,
        details=f"Report {report_id}: {compression['format']} {width}x{height}, ELA p95={ela_res['ela_p95']:.2f}, {len(indicators)} indicator(s)",
    )
    return report
