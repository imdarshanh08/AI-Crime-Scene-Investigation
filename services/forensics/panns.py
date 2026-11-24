"""PANNs CNN14 AudioSet sound-event classifier (Kong et al., "PANNs: Large-Scale Pretrained
Audio Neural Networks for Audio Pattern Recognition", IEEE/ACM TASLP 2020).

Re-implemented in plain PyTorch to match the official checkpoint
(Cnn14_mAP=0.431.pth, AudioSet mAP 0.431 as reported by the authors). The STFT and
log-mel front end use the checkpoint's own stored filter weights, so the
features are identical to the original torchlibrosa pipeline without that
dependency. Weights load with strict key matching.

Input: mono float waveform at 32 kHz. Output: 527 AudioSet class probabilities.
Classifier output is an unverified indication, never proof of an event.
"""

from __future__ import annotations

import csv
import hashlib
from functools import lru_cache
from pathlib import Path
from typing import Dict, List

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from core.config import ROOT

WEIGHTS = ROOT / "models" / "Cnn14_mAP0.431.pth"
WEIGHTS_SHA256 = "0dc499e40e9761ef5ea061ffc77697697f277f6a960894903df3ada000e34b31"
WEIGHTS_URL = "https://zenodo.org/record/3987831/files/Cnn14_mAP%3D0.431.pth?download=1"
LABELS = ROOT / "models" / "audioset_class_labels_indices.csv"
LABELS_URL = "https://raw.githubusercontent.com/qiuqiangkong/audioset_tagging_cnn/master/metadata/class_labels_indices.csv"
SAMPLE_RATE = 32000
N_FFT, HOP = 1024, 320

# AudioSet classes relevant to scene forensics, grouped for reporting.
EVENTS_OF_INTEREST: Dict[str, List[str]] = {
    "glass_breaking": ["Glass", "Shatter", "Breaking"],
    "gunshot_like": ["Gunshot, gunfire", "Machine gun", "Cap gun", "Artillery fire"],
    "explosion": ["Explosion", "Burst, pop"],
    "impact": ["Smash, crash", "Bang", "Slam", "Thump, thud"],
    "scream": ["Screaming", "Yell", "Shout"],
    "alarm": ["Alarm", "Siren", "Car alarm", "Smoke detector, smoke alarm"],
}


class _ConvBlock(nn.Module):
    def __init__(self, cin: int, cout: int):
        super().__init__()
        self.conv1 = nn.Conv2d(cin, cout, 3, padding=1, bias=False)
        self.conv2 = nn.Conv2d(cout, cout, 3, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(cout)
        self.bn2 = nn.BatchNorm2d(cout)

    def forward(self, x, pool):
        x = F.relu_(self.bn1(self.conv1(x)))
        x = F.relu_(self.bn2(self.conv2(x)))
        return F.avg_pool2d(x, kernel_size=pool)


class _ConvSTFT(nn.Module):
    """Real/imaginary STFT as fixed 1-D convolutions (weights come from the checkpoint)."""

    def __init__(self):
        super().__init__()
        self.conv_real = nn.Conv1d(1, N_FFT // 2 + 1, N_FFT, stride=HOP, bias=False)
        self.conv_imag = nn.Conv1d(1, N_FFT // 2 + 1, N_FFT, stride=HOP, bias=False)

    def forward(self, wav):  # (batch, samples)
        x = F.pad(wav[:, None, :], (N_FFT // 2, N_FFT // 2), mode="reflect")
        return self.conv_real(x), self.conv_imag(x)  # (batch, freq, time)


class _Spectrogram(nn.Module):
    def __init__(self):
        super().__init__()
        self.stft = _ConvSTFT()

    def forward(self, wav):
        real, imag = self.stft(wav)
        return (real ** 2 + imag ** 2).transpose(1, 2)[:, None]  # (batch, 1, time, freq) power


class _LogMel(nn.Module):
    def __init__(self):
        super().__init__()
        self.melW = nn.Parameter(torch.zeros(N_FFT // 2 + 1, 64), requires_grad=False)

    def forward(self, power):
        mel = torch.matmul(power, self.melW)
        return 10.0 * torch.log10(torch.clamp(mel, min=1e-10))  # ref=1.0, top_db=None


class Cnn14(nn.Module):
    def __init__(self, classes: int = 527):
        super().__init__()
        self.spectrogram_extractor = _Spectrogram()
        self.logmel_extractor = _LogMel()
        self.bn0 = nn.BatchNorm2d(64)
        self.conv_block1 = _ConvBlock(1, 64)
        self.conv_block2 = _ConvBlock(64, 128)
        self.conv_block3 = _ConvBlock(128, 256)
        self.conv_block4 = _ConvBlock(256, 512)
        self.conv_block5 = _ConvBlock(512, 1024)
        self.conv_block6 = _ConvBlock(1024, 2048)
        self.fc1 = nn.Linear(2048, 2048)
        self.fc_audioset = nn.Linear(2048, classes)

    def forward(self, wav):
        x = self.logmel_extractor(self.spectrogram_extractor(wav))  # (b, 1, t, 64)
        x = self.bn0(x.transpose(1, 3)).transpose(1, 3)
        for block, pool in ((self.conv_block1, (2, 2)), (self.conv_block2, (2, 2)), (self.conv_block3, (2, 2)),
                            (self.conv_block4, (2, 2)), (self.conv_block5, (2, 2)), (self.conv_block6, (1, 1))):
            x = block(x, pool)
        x = x.mean(dim=3)
        x = x.max(dim=2).values + x.mean(dim=2)
        x = F.relu_(self.fc1(x))
        return torch.sigmoid(self.fc_audioset(x))


def available() -> bool:
    return WEIGHTS.is_file() and LABELS.is_file()


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


@lru_cache(maxsize=1)
def load_model() -> Cnn14:
    if not available():
        raise FileNotFoundError("PANNs weights/labels missing. Run: python -m evaluation.download panns")
    if _sha256(WEIGHTS) != WEIGHTS_SHA256:
        raise ValueError("PANNs weights checksum mismatch; refusing to load an unknown file.")
    state = torch.load(str(WEIGHTS), map_location="cpu", weights_only=True)
    state = state.get("model", state)
    model = Cnn14()
    model.load_state_dict(state, strict=True)
    return model.eval()  # CPU: keeps the 4 GB GPU free for YOLO


@lru_cache(maxsize=1)
def labels() -> List[str]:
    with open(LABELS, newline="", encoding="utf-8") as f:
        return [row["display_name"] for row in csv.DictReader(f)]


def classify_windows(wav: np.ndarray, window_s: float = 2.0, hop_s: float = 1.0, batch: int = 16) -> np.ndarray:
    """Per-window class probabilities, shape (windows, 527), for 32 kHz mono audio."""
    model = load_model()
    win, hop = int(window_s * SAMPLE_RATE), int(hop_s * SAMPLE_RATE)
    if len(wav) < win:
        wav = np.pad(wav, (0, win - len(wav)))
    starts = list(range(0, len(wav) - win + 1, hop)) or [0]
    out = []
    with torch.inference_mode():
        for i in range(0, len(starts), batch):
            chunk = np.stack([wav[s:s + win] for s in starts[i:i + batch]]).astype(np.float32)
            out.append(model(torch.from_numpy(chunk)).numpy())
    return np.concatenate(out)


def group_scores(probs: np.ndarray) -> Dict[str, np.ndarray]:
    """Max probability per event group, per window."""
    names = labels()
    index = {n: i for i, n in enumerate(names)}
    return {group: probs[:, [index[c] for c in classes if c in index]].max(axis=1)
            for group, classes in EVENTS_OF_INTEREST.items()}
