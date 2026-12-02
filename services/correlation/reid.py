"""Appearance embeddings for cross-camera association.

Default: OSNet-x1.0 trained for person re-identification on MSMT17 (512-d).
Alternatives for comparison: ImageNet ResNet-50 (2048-d) / MobileNetV3 (960-d), which
are generic features and measured clearly worse on Market-1501. Crops are resized to the standard
person re-ID shape (256x128), and each embedding averages the crop and its
horizontal flip. Vectors are L2-normalised so cosine similarity is a dot product.

Why this and not a dedicated re-ID network: it needs no new dependency, runs in
<200 MB of VRAM, and its accuracy is *measured* on Market-1501 by
evaluation/bench_reid.py against a colour-histogram baseline, so its strengths and
limits are documented rather than assumed.
"""

from __future__ import annotations

from functools import lru_cache
from typing import List, Sequence

import cv2
import numpy as np

from core.config import get_logger

log = get_logger("reid")

BACKBONES = ("osnet", "resnet50", "mobilenet_v3_large")
# OSNet (re-ID trained on MSMT17) is the default because it measured best on Market-1501;
# see outputs/evaluation/reid for the comparison.
DEFAULT_BACKBONE = "osnet"
EMBED_DIM = {"osnet": 512, "resnet50": 2048, "mobilenet_v3_large": 960}
INPUT_HW = (256, 128)
_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)


@lru_cache(maxsize=2)
def _load(backbone: str):
    import torch
    import torchvision

    if backbone == "osnet":
        from services.correlation.osnet import load_osnet

        net = load_osnet()
    elif backbone == "resnet50":
        net = torchvision.models.resnet50(weights=torchvision.models.ResNet50_Weights.IMAGENET1K_V2)
        net.fc = torch.nn.Identity()
    elif backbone == "mobilenet_v3_large":
        net = torchvision.models.mobilenet_v3_large(weights=torchvision.models.MobileNet_V3_Large_Weights.IMAGENET1K_V2)
        net.classifier = torch.nn.Identity()
    else:
        raise ValueError(f"Unknown backbone {backbone}")
    from services.gpu_coordinator import choose_device
    device, _ = choose_device()
    net.eval().to(device)
    if device == "cuda":
        net.half()  # fp16 halves VRAM on the 4 GB GPU
    log.info("loaded %s on %s", backbone, device)
    return net, device


def _prep(crops_bgr: Sequence[np.ndarray]) -> np.ndarray:
    h, w = INPUT_HW
    batch = np.empty((len(crops_bgr), 3, h, w), dtype=np.float32)
    for i, c in enumerate(crops_bgr):
        rgb = cv2.cvtColor(cv2.resize(c, (w, h), interpolation=cv2.INTER_LINEAR), cv2.COLOR_BGR2RGB)
        batch[i] = ((rgb.astype(np.float32) / 255.0 - _MEAN) / _STD).transpose(2, 0, 1)
    return batch


def embed_crops(crops_bgr: Sequence[np.ndarray], backbone: str = DEFAULT_BACKBONE, batch_size: int = 64) -> np.ndarray:
    """(N, D) float32 L2-normalised embeddings. Empty input -> (0, D)."""
    import torch

    net, device = _load(backbone)
    out: List[np.ndarray] = []
    with torch.inference_mode():
        for start in range(0, len(crops_bgr), batch_size):
            x = torch.from_numpy(_prep(crops_bgr[start:start + batch_size])).to(device)
            if device == "cuda":
                x = x.half()
            feats = net(x) + net(torch.flip(x, dims=[3]))
            feats = torch.nn.functional.normalize(feats.float(), dim=1)
            out.append(feats.cpu().numpy())
    if not out:
        return np.zeros((0, EMBED_DIM[backbone]), dtype=np.float32)
    return np.concatenate(out).astype(np.float32)


def mean_embedding(vectors: np.ndarray) -> np.ndarray:
    v = vectors.mean(axis=0)
    n = np.linalg.norm(v)
    return (v / n).astype(np.float32) if n > 0 else v.astype(np.float32)


# ---------------------------------------------------------------------------
# Colour-histogram baseline (vectorised), used for comparison and as a fallback
# ---------------------------------------------------------------------------
def hs_histograms(crops_bgr: Sequence[np.ndarray]) -> np.ndarray:
    """(N, 144) L1-normalised hue/saturation histograms (18x8 bins), same as appearance.py."""
    out = np.zeros((len(crops_bgr), 144), dtype=np.float32)
    for i, c in enumerate(crops_bgr):
        hsv = cv2.cvtColor(c, cv2.COLOR_BGR2HSV)
        h = cv2.calcHist([hsv], [0, 1], None, [18, 8], [0, 180, 0, 256]).ravel()
        s = h.sum()
        out[i] = h / s if s else h
    return out


def bhattacharyya_similarity(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Pairwise similarity in [0, 1] between L1-normalised histograms: 1 - Bhattacharyya distance."""
    bc = np.sqrt(a) @ np.sqrt(b).T
    return 1.0 - np.sqrt(np.clip(1.0 - bc, 0.0, 1.0))
