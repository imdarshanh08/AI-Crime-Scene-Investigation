"""Per-frame features from one decode pass (inputs to Tests 3, 4, 7 and 11).

Every decoded frame is reduced to a 160x90 greyscale thumbnail, from which small
features are kept; the full-resolution frame is discarded immediately, so memory use
does not grow with video length.

Per frame:
  t            presentation time (s)
  digest       hash of the 160x90 thumbnail (identical digest = visually identical frame)
  dhash        64-bit difference hash (perceptual; robust to re-encoding noise)
  mad          mean absolute luminance difference to the previous frame (0-255)
  hist_dist    Bhattacharyya distance between consecutive 32-bin luminance histograms
  edge_density share of Canny edge pixels (camera obstruction indicator)
  luma, luma_std  mean and spread of luminance
  thumb        32x18 greyscale micro-thumbnail (576 bytes) used to verify repeated-sequence candidates
  motion       largest mean change over 4x4-pixel blocks of consecutive thumbnails (local motion:
               a small moving person registers even when the frame-wide average barely changes)
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Optional

import av
import cv2
import numpy as np

THUMB_W, THUMB_H = 160, 90
DEFAULT_MAX_FRAMES = 108_000  # one hour at 30 fps


@dataclass
class FrameFeatures:
    t: np.ndarray
    digest: list
    dhash: np.ndarray
    mad: np.ndarray
    hist_dist: np.ndarray
    edge_density: np.ndarray
    luma: np.ndarray
    luma_std: np.ndarray
    thumb: np.ndarray
    motion: np.ndarray
    decoded: int
    truncated: bool
    decode_errors: int

    def __len__(self) -> int:
        return int(self.decoded)


def _dhash(gray: np.ndarray) -> int:
    small = cv2.resize(gray, (9, 8), interpolation=cv2.INTER_AREA)
    bits = (small[:, 1:] > small[:, :-1]).flatten()
    return int(np.packbits(bits).view(">u8")[0])


def block_max_diff(a: np.ndarray, b: np.ndarray) -> float:
    """Largest mean absolute difference over 4x4-pixel blocks of two 32x18 thumbnails."""
    d = np.abs(a.astype(np.int16) - b.astype(np.int16))[:16, :32].reshape(4, 4, 8, 4).mean(axis=(1, 3))
    return float(d.max())


def _local_motion(thumbs) -> np.ndarray:
    if not thumbs:
        return np.zeros(0)
    arr = np.stack(thumbs).astype(np.int16)[:, :16, :32]
    d = np.abs(np.diff(arr, axis=0)).reshape(-1, 4, 4, 8, 4).mean(axis=(2, 4)).max(axis=(1, 2))
    return np.concatenate([[np.nan], d]).astype(float)


def extract_features(path: str | Path, max_frames: int = DEFAULT_MAX_FRAMES,
                     progress: Optional[Callable[[float], None]] = None) -> FrameFeatures:
    container = av.open(str(path))
    stream = container.streams.video[0]
    stream.thread_type = "AUTO"
    total = stream.frames or 0
    t, digest, dh, mad, hd, edge, luma, lstd, thumbs = [], [], [], [], [], [], [], [], []
    prev_gray = prev_hist = None
    errors = 0
    truncated = False
    try:
        for frame in container.decode(stream):
            try:
                gray = frame.reformat(width=THUMB_W, height=THUMB_H, format="gray").to_ndarray()
            except Exception:
                errors += 1
                continue
            t.append(float(frame.time) if frame.time is not None else np.nan)
            digest.append(hashlib.md5(gray.tobytes()).digest())
            dh.append(_dhash(gray))
            hist = cv2.calcHist([gray], [0], None, [32], [0, 256])
            cv2.normalize(hist, hist, 1.0, 0.0, cv2.NORM_L1)
            if prev_gray is None:
                mad.append(np.nan)
                hd.append(np.nan)
            else:
                mad.append(float(cv2.absdiff(gray, prev_gray).mean()))
                hd.append(float(cv2.compareHist(hist, prev_hist, cv2.HISTCMP_BHATTACHARYYA)))
            edge.append(float((cv2.Canny(gray, 60, 160) > 0).mean()))
            luma.append(float(gray.mean()))
            lstd.append(float(gray.std()))
            thumbs.append(cv2.resize(gray, (32, 18), interpolation=cv2.INTER_AREA))
            prev_gray, prev_hist = gray, hist
            if progress and total and len(t) % 200 == 0:
                progress(min(len(t) / total, 1.0))
            if len(t) >= max_frames:
                truncated = True
                break
    except av.error.InvalidDataError:
        errors += 1  # corrupt tail: keep what was decoded
    finally:
        container.close()
    return FrameFeatures(
        t=np.asarray(t, float), digest=digest, dhash=np.asarray(dh, dtype=np.uint64), mad=np.asarray(mad, float),
        hist_dist=np.asarray(hd, float), edge_density=np.asarray(edge, float), luma=np.asarray(luma, float),
        luma_std=np.asarray(lstd, float),
        thumb=np.stack(thumbs) if thumbs else np.zeros((0, 18, 32), np.uint8),
        motion=_local_motion(thumbs), decoded=len(t), truncated=truncated, decode_errors=errors,
    )


def extract_frame(path: str | Path, t_seconds: float) -> Optional[np.ndarray]:
    """Full-resolution BGR frame nearest to t_seconds (seek to keyframe, decode forward)."""
    container = av.open(str(path))
    try:
        stream = container.streams.video[0]
        tb = float(stream.time_base)
        container.seek(int(max(t_seconds - 0.5, 0) / tb), stream=stream, backward=True, any_frame=False)
        best, best_dt = None, float("inf")
        for frame in container.decode(stream):
            if frame.time is None:
                continue
            dt = abs(frame.time - t_seconds)
            if dt < best_dt:
                best, best_dt = frame.to_ndarray(format="bgr24"), dt
            if frame.time > t_seconds + 0.2:
                break
        return best
    except Exception:
        return None
    finally:
        container.close()
