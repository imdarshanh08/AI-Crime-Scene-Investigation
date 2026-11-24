"""Forensic frame examination (Test 10): extract a frame and enhance a copy of it.

Enhancement is applied to an in-memory copy; the evidence video is only read. Saved
enhanced frames record the SHA-256 of the source video and of the enhanced image, and
the exact operations applied, so the result is reproducible and auditable.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass
from datetime import datetime
from typing import Optional, Tuple

import cv2
import numpy as np

from core.config import OUTPUT_DIR
from services.forensics.frame_features import extract_frame
from storage import db_manager

ENHANCED_FRAMES_DIR = OUTPUT_DIR / "forensics" / "enhanced_frames"


@dataclass
class Adjustments:
    brightness: int = 0          # -100..100, added to every pixel
    contrast: float = 1.0        # 0.5..3.0, multiplies around mid-grey
    clahe: bool = False          # local contrast (dark scenes)
    denoise: int = 0             # 0..15 non-local-means strength
    sharpen: float = 0.0         # 0..3 unsharp-mask amount
    zoom_x: float = 0.5          # region of interest centre (0..1)
    zoom_y: float = 0.5
    zoom: float = 1.0            # 1 = whole frame; 4 = quarter width, enlarged 4x (Lanczos)

    def is_identity(self) -> bool:
        return self == Adjustments()


def roi(img: np.ndarray, a: Adjustments) -> Tuple[np.ndarray, Tuple[int, int, int, int]]:
    h, w = img.shape[:2]
    if a.zoom <= 1.0:
        return img, (0, 0, w, h)
    rw, rh = int(w / a.zoom), int(h / a.zoom)
    cx, cy = int(a.zoom_x * w), int(a.zoom_y * h)
    x0 = min(max(cx - rw // 2, 0), w - rw)
    y0 = min(max(cy - rh // 2, 0), h - rh)
    return img[y0:y0 + rh, x0:x0 + rw], (x0, y0, rw, rh)


def enhance(img: np.ndarray, a: Adjustments) -> np.ndarray:
    out, (_, _, rw, rh) = roi(img, a)
    out = out.copy()
    if a.zoom > 1.0:
        h, w = img.shape[:2]
        scale = min(w / rw, h / rh)
        out = cv2.resize(out, (int(rw * scale), int(rh * scale)), interpolation=cv2.INTER_LANCZOS4)
    if a.denoise > 0:
        out = cv2.fastNlMeansDenoisingColored(out, None, a.denoise, a.denoise, 7, 21)
    if a.clahe:
        lab = cv2.cvtColor(out, cv2.COLOR_BGR2LAB)
        lab[:, :, 0] = cv2.createCLAHE(clipLimit=2.5, tileGridSize=(8, 8)).apply(lab[:, :, 0])
        out = cv2.cvtColor(lab, cv2.COLOR_LAB2BGR)
    if a.contrast != 1.0 or a.brightness != 0:
        out = cv2.convertScaleAbs(out.astype(np.float32) - 128.0, alpha=a.contrast, beta=128.0 + a.brightness)
    if a.sharpen > 0:
        blur = cv2.GaussianBlur(out, (0, 0), 2.0)
        out = cv2.addWeighted(out, 1 + a.sharpen, blur, -a.sharpen, 0)
    return out


def side_by_side(original_roi: np.ndarray, enhanced: np.ndarray) -> np.ndarray:
    h = enhanced.shape[0]
    left = cv2.resize(original_roi, (int(original_roi.shape[1] * h / original_roi.shape[0]), h),
                      interpolation=cv2.INTER_NEAREST)
    for im, label in ((left, "ORIGINAL (unmodified)"), (enhanced, "ENHANCED COPY")):
        cv2.putText(im, label, (10, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 255), 2)
    return np.hstack([left, np.full((h, 6, 3), 255, np.uint8), enhanced])


def get_frame(video_path: str, t: float) -> Optional[np.ndarray]:
    return extract_frame(video_path, t)


def save_enhanced(video_path: str, exam_id: str, t: float, a: Adjustments, enhanced: np.ndarray,
                  source_sha256: str) -> dict:
    ENHANCED_FRAMES_DIR.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    out = ENHANCED_FRAMES_DIR / f"{exam_id}_t{t:.2f}s_{stamp}.png"   # PNG: no further lossy compression
    cv2.imwrite(str(out), enhanced)
    digest = hashlib.sha256(out.read_bytes()).hexdigest()
    record = {"exam_id": exam_id, "video": video_path, "source_sha256": source_sha256, "time_s": round(t, 3),
              "adjustments": asdict(a), "enhanced_path": str(out), "enhanced_sha256": digest}
    out.with_suffix(".json").write_text(json.dumps(record, indent=2), encoding="utf-8")
    db_manager.log_investigator_action("Enhanced frame exported", "ForensicExamination", exam_id,
                                       f"t={t:.2f}s, ops={json.dumps(asdict(a))}, enhanced SHA-256 {digest}")
    return record
