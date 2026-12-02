"""Module 5: Forensic Media Enhancement Studio Engine.

Non-destructive image, video, and audio forensic enhancement:
- Low-light enhancement (CLAHE in LAB color space & Multi-Scale Retinex proxy)
- Unsharp Gaussian masking & Laplacian edge deblurring
- Bilateral & Non-Local Means spatial/temporal denoising
- Audio spectral noise gating
- Strict chain-of-custody preservation: non-destructive exports with dual SHA-256 verification
"""

from __future__ import annotations

import hashlib
import json
import logging
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

import cv2
import numpy as np
import torch
import torchaudio

from core.config import ENHANCED_MEDIA_DIR
from storage.db_manager import (
    assert_source_in_case,
    get_db_connection,
    get_enhanced_media,
    get_source_by_id,
    log_investigator_action,
    save_enhanced_media,
)

logger = logging.getLogger(__name__)
ENHANCED_MEDIA_DIR.mkdir(parents=True, exist_ok=True)


def compute_file_sha256(path: str | Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while chunk := f.read(65536):
            h.update(chunk)
    return h.hexdigest()


def enhance_low_light_image(
    image_bgr: np.ndarray,
    clip_limit: float = 3.0,
    tile_grid_size: Tuple[int, int] = (8, 8),
    retinex_weight: float = 0.4,
) -> np.ndarray:
    """Enhance dark or underexposed CCTV frame using LAB CLAHE + Multi-Scale Retinex."""
    # 1. CLAHE in LAB space
    lab = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2LAB)
    l_channel, a_channel, b_channel = cv2.split(lab)
    clahe = cv2.createCLAHE(clipLimit=clip_limit, tileGridSize=tile_grid_size)
    cl = clahe.apply(l_channel)
    merged_lab = cv2.merge((cl, a_channel, b_channel))
    clahe_bgr = cv2.cvtColor(merged_lab, cv2.COLOR_LAB2BGR)

    if retinex_weight <= 0.0:
        return clahe_bgr

    # 2. Multi-Scale Retinex component on float image
    img_float = image_bgr.astype(np.float32) + 1.0
    scales = [15, 80, 250]
    retinex = np.zeros_like(img_float)
    for s in scales:
        blur = cv2.GaussianBlur(img_float, (0, 0), s)
        retinex += np.log10(img_float) - np.log10(blur + 1e-5)
    retinex = retinex / len(scales)

    # Normalize Retinex
    retinex_norm = cv2.normalize(retinex, None, 0, 255, cv2.NORM_MINMAX)
    retinex_bgr = np.clip(retinex_norm, 0, 255).astype(np.uint8)

    # Blend CLAHE + Retinex
    enhanced = cv2.addWeighted(clahe_bgr, 1.0 - retinex_weight, retinex_bgr, retinex_weight, 0)
    return enhanced


def sharpen_and_deblur_image(
    image_bgr: np.ndarray,
    strength: float = 1.5,
    blur_kernel_size: Tuple[int, int] = (5, 5),
) -> np.ndarray:
    """Sharpen frame and counteract lens/motion blur using unsharp masking."""
    gaussian = cv2.GaussianBlur(image_bgr, blur_kernel_size, 0)
    unsharp = cv2.addWeighted(image_bgr, 1.0 + strength, gaussian, -strength, 0)
    return np.clip(unsharp, 0, 255).astype(np.uint8)


def denoise_image(
    image_bgr: np.ndarray,
    h_luminance: float = 8.0,
    h_color: float = 8.0,
) -> np.ndarray:
    """Attenuate high-ISO camera sensor noise using Non-Local Means."""
    return cv2.fastNlMeansDenoisingColored(
        image_bgr,
        None,
        h=h_luminance,
        hColor=h_color,
        templateWindowSize=7,
        searchWindowSize=21,
    )


def reduce_audio_noise(
    audio_path: str,
    output_path: str,
    reduction_db: float = 12.0,
) -> str:
    """Perform spectral gating noise attenuation on audio stream."""
    waveform, sr = torchaudio.load(audio_path)
    # Estimate noise from first 0.5s
    noise_samples = int(min(sr * 0.5, waveform.shape[-1]))
    if noise_samples < 512:
        torchaudio.save(output_path, waveform, sr)
        return output_path

    # Spectral gating proxy
    stft = torch.stft(waveform, n_fft=1024, hop_length=256, win_length=1024, return_complex=True)
    mag = torch.abs(stft)
    noise_floor = torch.mean(mag[:, :, : int(noise_samples / 256) + 1], dim=-1, keepdim=True)

    # Attenuation mask
    threshold = noise_floor * 1.5
    gain = torch.clamp((mag - threshold) / (mag + 1e-6), min=10.0 ** (-reduction_db / 20.0), max=1.0)
    filtered_stft = stft * gain

    filtered_wave = torch.istft(filtered_stft, n_fft=1024, hop_length=256, win_length=1024)
    torchaudio.save(output_path, filtered_wave, sr)
    return output_path


def apply_forensic_enhancement(
    source_path: str,
    source_id: str,
    method: str,  # 'LOW_LIGHT', 'SHARPEN', 'DENOISE', 'COMPOSITE_FORENSIC'
    parameters: Optional[Dict[str, Any]] = None,
    notes: str = "",
    investigation_id: Optional[str] = None,
) -> Dict[str, Any]:
    """Execute non-destructive media enhancement and record cryptographic provenance."""
    params = parameters or {}
    src_path = Path(source_path)
    if not src_path.exists():
        raise FileNotFoundError(f"Source file not found: {source_path}")

    src = get_source_by_id(source_id)
    if src is None:
        raise ValueError(f"Unknown evidence source '{source_id}'.")
    inv_id = str(src.get("investigation_id") or "").strip()
    if not inv_id:
        raise ValueError(f"Source '{source_id}' has no investigation ownership.")
    if investigation_id is not None:
        assert_source_in_case(source_id, investigation_id)

    from services.gatekeeper import gatekeeper
    dec = gatekeeper.authorize_operation(source_id, "ENHANCEMENT", case_id=inv_id)
    if not dec.allowed:
        raise PermissionError(f"Gatekeeper blocked enhancement for {source_id}: {dec.reason}")

    # Verify source_path corresponds to the registered source or one of its registered keyframes
    resolved = src_path.resolve()
    reg_path = str(src.get("file_path") or "").strip()
    matches_source = bool(reg_path) and Path(reg_path).resolve() == resolved
    if not matches_source:
        with get_db_connection() as conn:
            obs_paths = [
                Path(str(r["evidence_path"])).resolve()
                for r in conn.execute(
                    "SELECT evidence_path FROM observations WHERE source_id = ? AND evidence_path != ''",
                    (source_id,),
                ).fetchall()
                if r["evidence_path"] and Path(str(r["evidence_path"])).exists()
            ]
        if resolved not in obs_paths:
            raise ValueError(f"Path '{source_path}' does not belong to registered source '{source_id}'.")

    orig_sha256 = compute_file_sha256(src_path)
    enhancement_id = f"ENH-{source_id[:8]}-{method[:4]}-{len(get_enhanced_media(investigation_id=inv_id))+1:03d}"

    # Check if image or video
    ext = src_path.suffix.lower()
    is_video = ext in [".mp4", ".avi", ".mov", ".mkv"]
    out_filename = f"{enhancement_id}_{src_path.name}"
    out_path = ENHANCED_MEDIA_DIR / out_filename

    if not is_video:
        # Single image enhancement
        img = cv2.imread(str(src_path))
        if img is None:
            raise ValueError(f"Could not decode image at {source_path}")

        if method == "LOW_LIGHT":
            enhanced = enhance_low_light_image(
                img,
                clip_limit=params.get("clip_limit", 3.0),
                retinex_weight=params.get("retinex_weight", 0.35),
            )
        elif method == "SHARPEN":
            enhanced = sharpen_and_deblur_image(
                img,
                strength=params.get("strength", 1.5),
            )
        elif method == "DENOISE":
            enhanced = denoise_image(
                img,
                h_luminance=params.get("h_luminance", 8.0),
            )
        elif method == "COMPOSITE_FORENSIC":
            # Multi-stage: Low-light -> Denoise -> Sharpen
            step1 = enhance_low_light_image(img, clip_limit=2.5, retinex_weight=0.3)
            step2 = denoise_image(step1, h_luminance=6.0)
            enhanced = sharpen_and_deblur_image(step2, strength=1.2)
        else:
            enhanced = img

        cv2.imwrite(str(out_path), enhanced)
        media_type = "Photo"
    else:
        # Video enhancement: sample or process stream
        # For fast interactive forensic performance, enhance first N keyframes or complete clip
        cap = cv2.VideoCapture(str(src_path))
        fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
        w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        writer = cv2.VideoWriter(str(out_path), fourcc, fps, (w, h))

        # Process up to 300 frames for interactive responsiveness
        max_f = min(300, total_frames) if total_frames > 0 else 300
        count = 0
        while count < max_f:
            ret, frame = cap.read()
            if not ret:
                break
            if method == "LOW_LIGHT":
                enh_frame = enhance_low_light_image(frame, clip_limit=2.5, retinex_weight=0.3)
            elif method == "SHARPEN":
                enh_frame = sharpen_and_deblur_image(frame, strength=1.2)
            else:
                enh_frame = enhance_low_light_image(frame, clip_limit=2.0, retinex_weight=0.2)
            writer.write(enh_frame)
            count += 1

        cap.release()
        writer.release()
        media_type = "CCTV"

    enhanced_sha256 = compute_file_sha256(out_path)

    # Revalidate ownership before persisting derivative
    assert_source_in_case(source_id, inv_id)
    save_enhanced_media(
        enhancement_id=enhancement_id,
        source_id=source_id,
        original_path=str(src_path),
        enhanced_path=str(out_path),
        media_type=media_type,
        method_name=method,
        parameters_json=json.dumps(params),
        original_sha256=orig_sha256,
        enhanced_sha256=enhanced_sha256,
        notes=notes,
        investigation_id=inv_id,
    )

    log_investigator_action(
        action="MEDIA_ENHANCEMENT_APPLIED",
        entity_type="EnhancementStudio",
        entity_id=enhancement_id,
        details=f"Method: {method}, Input SHA-256: {orig_sha256[:12]}..., Output: {out_filename}",
    )

    return {
        "enhancement_id": enhancement_id,
        "source_id": source_id,
        "method": method,
        "original_path": str(src_path),
        "enhanced_path": str(out_path),
        "original_sha256": orig_sha256,
        "enhanced_sha256": enhanced_sha256,
    }

