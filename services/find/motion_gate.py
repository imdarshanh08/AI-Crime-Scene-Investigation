"""FIND long-video efficiency (FND-LONG): skip sampled frames in which nothing changed.

CCTV is mostly static. With motion gating on, a sampled frame is analysed only when its small
greyscale thumbnail differs from the LAST ANALYSED frame by more than ``threshold`` grey levels
(mean absolute difference), or when ``keyframe_s`` seconds have passed since the last analysed
frame. Comparing with the last analysed frame (not the previous frame) means slow change still
adds up and triggers analysis. The periodic keyframe means stationary objects are still found and
"last seen" stays accurate to about ``keyframe_s``.

Trade-off, stated to the user: a small object (a few per cent of the picture) that appears and
disappears between two keyframes may be missed.
"""
from __future__ import annotations

from typing import Optional, Tuple

import cv2
import numpy as np

THRESHOLD = 2.0
KEYFRAME_S = 1.0
THUMB = (64, 36)
NOTE = ("Unchanged frames are skipped; at least one frame per second is still analysed. A small object that "
        "appears and disappears within a second can be missed.")


class MotionGate:
    def __init__(self, threshold: float = THRESHOLD, keyframe_s: float = KEYFRAME_S,
                 thumb: Tuple[int, int] = THUMB) -> None:
        self.threshold = float(threshold)
        self.keyframe_s = float(keyframe_s)
        self.thumb = thumb
        self._last: Optional[np.ndarray] = None
        self._last_t = 0.0
        self.analysed = 0
        self.skipped = 0

    def _thumbnail(self, frame: np.ndarray) -> np.ndarray:
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY) if frame.ndim == 3 else frame
        return cv2.resize(gray, self.thumb, interpolation=cv2.INTER_AREA).astype(np.float32)

    def unchanged(self, frame: np.ndarray, t: float) -> bool:
        """True when the frame can be skipped; False means analyse it (and it becomes the new reference)."""
        thumb = self._thumbnail(frame)
        if (self._last is not None and t - self._last_t < self.keyframe_s
                and float(np.mean(np.abs(thumb - self._last))) < self.threshold):
            self.skipped += 1
            return True
        self._last, self._last_t = thumb, t
        self.analysed += 1
        return False
