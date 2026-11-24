"""OSNet-x1.0 (Omni-Scale Network) for person re-identification.

Architecture from Zhou et al., "Omni-Scale Feature Learning for Person
Re-Identification", ICCV 2019, re-implemented in plain PyTorch (no torchreid
dependency) to match the official deep-person-reid checkpoint layout. The
checkpoint used here was trained on MSMT17 only, so evaluating it on Market-1501
is a cross-dataset test with no training-data overlap.

`load_osnet()` loads with strict key matching: any architectural mismatch fails loudly.
"""

from __future__ import annotations

from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F

from core.config import ROOT

WEIGHTS = ROOT / "models" / "osnet_x1_0_msmt17.pth"
WEIGHTS_SHA256 = "b7d73dc67c016fd044e4027ff856019496392a7aca8fa0ed56d862a1632c1cf2"
WEIGHTS_URL = ("https://huggingface.co/datasets/aveocr/Market-1501-v15.09.15.zip/resolve/main/"
               "osnet_x1_0_msmt17_256x128_amsgrad_ep150_stp60_lr0.0015_b64_fb10_softmax_labelsmooth_flip.pth")


class ConvLayer(nn.Module):
    def __init__(self, cin, cout, k, stride=1, padding=0, groups=1):
        super().__init__()
        self.conv = nn.Conv2d(cin, cout, k, stride=stride, padding=padding, bias=False, groups=groups)
        self.bn = nn.BatchNorm2d(cout)

    def forward(self, x):
        return F.relu(self.bn(self.conv(x)))


class Conv1x1(nn.Module):
    def __init__(self, cin, cout, stride=1):
        super().__init__()
        self.conv = nn.Conv2d(cin, cout, 1, stride=stride, padding=0, bias=False)
        self.bn = nn.BatchNorm2d(cout)

    def forward(self, x):
        return F.relu(self.bn(self.conv(x)))


class Conv1x1Linear(nn.Module):
    def __init__(self, cin, cout):
        super().__init__()
        self.conv = nn.Conv2d(cin, cout, 1, bias=False)
        self.bn = nn.BatchNorm2d(cout)

    def forward(self, x):
        return self.bn(self.conv(x))


class LightConv3x3(nn.Module):
    """1x1 pointwise followed by 3x3 depthwise convolution."""

    def __init__(self, cin, cout):
        super().__init__()
        self.conv1 = nn.Conv2d(cin, cout, 1, bias=False)
        self.conv2 = nn.Conv2d(cout, cout, 3, padding=1, bias=False, groups=cout)
        self.bn = nn.BatchNorm2d(cout)

    def forward(self, x):
        return F.relu(self.bn(self.conv2(self.conv1(x))))


class ChannelGate(nn.Module):
    """Unified aggregation gate shared across the four receptive-field streams."""

    def __init__(self, channels, reduction=16):
        super().__init__()
        self.global_avgpool = nn.AdaptiveAvgPool2d(1)
        self.fc1 = nn.Conv2d(channels, channels // reduction, 1, bias=True)
        self.fc2 = nn.Conv2d(channels // reduction, channels, 1, bias=True)

    def forward(self, x):
        w = torch.sigmoid(self.fc2(F.relu(self.fc1(self.global_avgpool(x)))))
        return x * w


class OSBlock(nn.Module):
    """Omni-scale residual block: 4 streams with 1-4 stacked lite 3x3 convs (receptive fields 3..9)."""

    def __init__(self, cin, cout, bottleneck_reduction=4):
        super().__init__()
        mid = cout // bottleneck_reduction
        self.conv1 = Conv1x1(cin, mid)
        self.conv2a = LightConv3x3(mid, mid)
        self.conv2b = nn.Sequential(*[LightConv3x3(mid, mid) for _ in range(2)])
        self.conv2c = nn.Sequential(*[LightConv3x3(mid, mid) for _ in range(3)])
        self.conv2d = nn.Sequential(*[LightConv3x3(mid, mid) for _ in range(4)])
        self.gate = ChannelGate(mid)
        self.conv3 = Conv1x1Linear(mid, cout)
        self.downsample = Conv1x1Linear(cin, cout) if cin != cout else None

    def forward(self, x):
        x1 = self.conv1(x)
        x2 = self.gate(self.conv2a(x1)) + self.gate(self.conv2b(x1)) + self.gate(self.conv2c(x1)) + self.gate(self.conv2d(x1))
        identity = self.downsample(x) if self.downsample is not None else x
        return F.relu(self.conv3(x2) + identity)


class OSNet(nn.Module):
    def __init__(self, num_classes=1041, layers=(2, 2, 2), channels=(64, 256, 384, 512), feature_dim=512):
        super().__init__()
        self.conv1 = ConvLayer(3, channels[0], 7, stride=2, padding=3)
        self.maxpool = nn.MaxPool2d(3, stride=2, padding=1)
        self.conv2 = self._make_layer(layers[0], channels[0], channels[1], reduce_spatial=True)
        self.conv3 = self._make_layer(layers[1], channels[1], channels[2], reduce_spatial=True)
        self.conv4 = self._make_layer(layers[2], channels[2], channels[3], reduce_spatial=False)
        self.conv5 = Conv1x1(channels[3], channels[3])
        self.global_avgpool = nn.AdaptiveAvgPool2d(1)
        self.fc = nn.Sequential(nn.Linear(channels[3], feature_dim), nn.BatchNorm1d(feature_dim), nn.ReLU(inplace=True))
        self.classifier = nn.Linear(feature_dim, num_classes)

    @staticmethod
    def _make_layer(n, cin, cout, reduce_spatial):
        blocks = [OSBlock(cin, cout)] + [OSBlock(cout, cout) for _ in range(1, n)]
        if reduce_spatial:
            blocks.append(nn.Sequential(Conv1x1(cout, cout), nn.AvgPool2d(2, stride=2)))
        return nn.Sequential(*blocks)

    def forward(self, x):
        """Returns the 512-d embedding (the classifier is only used in training)."""
        x = self.conv5(self.conv4(self.conv3(self.conv2(self.maxpool(self.conv1(x))))))
        return self.fc(self.global_avgpool(x).flatten(1))


def _sha256(path: Path) -> str:
    import hashlib

    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def load_osnet(weights: Path = WEIGHTS) -> OSNet:
    if not weights.is_file():
        raise FileNotFoundError(
            f"OSNet weights not found at {weights}. Download them with:\n"
            f"  python -m evaluation.download osnet")
    digest = _sha256(weights)
    if digest != WEIGHTS_SHA256:
        raise ValueError(f"OSNet weights checksum mismatch ({digest}); refusing to load an unknown file.")
    state = torch.load(str(weights), map_location="cpu", weights_only=True)  # no pickle code execution
    state = state.get("state_dict", state)
    state = {k.replace("module.", "", 1): v for k, v in state.items()}
    model = OSNet(num_classes=state["classifier.weight"].shape[0])
    model.load_state_dict(state, strict=True)
    return model.eval()
