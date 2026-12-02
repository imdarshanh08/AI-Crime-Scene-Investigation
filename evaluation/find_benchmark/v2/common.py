"""Shared constants and helpers for find_v2. Standard library + numpy only (cv2 imported lazily).

Safe to import from the CLIP evaluation venv: imports no TRACE-AI project module.
"""

from __future__ import annotations

import hashlib
import json
import os
import platform
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional

from evaluation.find_benchmark.v2 import BENCHMARK_STATUS, DATASET_VERSION

ROOT = Path(__file__).resolve().parents[3]
DATA_DIR = ROOT / "outputs" / "benchmarks" / DATASET_VERSION
COCO128_DIR = ROOT / "datasets" / "coco128"
COCO128_IMAGES = COCO128_DIR / "images" / "train2017"
COCO128_LABELS = COCO128_DIR / "labels" / "train2017"
MARKET_DIR = ROOT / "datasets" / "Market-1501-v15.09.15"
STATUS = BENCHMARK_STATUS
SEED = 20261201

# Index order of the 80 COCO classes used by coco128 YOLO labels and by yolov8n.pt (model.names);
# backend_find asserts the loaded model agrees.
COCO80 = [
    "person", "bicycle", "car", "motorcycle", "airplane", "bus", "train", "truck", "boat", "traffic light",
    "fire hydrant", "stop sign", "parking meter", "bench", "bird", "cat", "dog", "horse", "sheep", "cow",
    "elephant", "bear", "zebra", "giraffe", "backpack", "umbrella", "handbag", "tie", "suitcase", "frisbee",
    "skis", "snowboard", "sports ball", "kite", "baseball bat", "baseball glove", "skateboard", "surfboard",
    "tennis racket", "bottle", "wine glass", "cup", "fork", "knife", "spoon", "bowl", "banana", "apple",
    "sandwich", "orange", "broccoli", "carrot", "hot dog", "pizza", "donut", "cake", "chair", "couch",
    "potted plant", "bed", "dining table", "toilet", "tv", "laptop", "mouse", "remote", "keyboard",
    "cell phone", "microwave", "oven", "toaster", "sink", "refrigerator", "book", "clock", "vase", "scissors",
    "teddy bear", "hair drier", "toothbrush",
]

# Similar-looking distractor groups (owner brief 2026-12-01).
DISTRACTOR_GROUPS = {
    "drinkware_containers": ["cup", "wine glass", "bowl", "vase", "bottle"],
    "bags_luggage": ["handbag", "backpack", "suitcase"],
    "road_vehicles": ["car", "truck", "bus"],
    "quadrupeds": ["dog", "cat", "horse", "sheep", "cow"],
}

CONDITIONS = ["original", "low_light", "jpeg_q20", "blur", "down_up"]
CONDITION_NOTES = {
    "original": "unmodified coco128 image (read in place from datasets/coco128)",
    "low_light": "synthetic degradation of real images: gamma 2.5 darkening x0.6 + Gaussian noise sigma 6 (seeded)",
    "jpeg_q20": "synthetic degradation of real images: re-encoded as JPEG quality 20 (OpenCV)",
    "blur": "synthetic degradation of real images: Gaussian blur sigma 3.0 px",
    "down_up": "synthetic degradation of real images: downscaled to 1/4 (INTER_AREA) then upscaled back (INTER_LINEAR)",
}

SIZE_BUCKETS = ("small", "medium", "large")            # COCO: < 32^2, < 96^2, >= 96^2 (box area here)
OCCLUSION_BUCKETS = ("none_lt_0.05", "partial_lt_0.5", "heavy_ge_0.5")
CLUTTER_BUCKETS = ("0", "1", "2-4", "5-9", "10+")
MIN_POSITIVES_FOR_QUERY = 5
INSUFFICIENT_N = 10


def size_bucket(area_px: float) -> str:
    if area_px < 32 ** 2:
        return "small"
    if area_px < 96 ** 2:
        return "medium"
    return "large"


def occlusion_bucket(frac: float) -> str:
    if frac < 0.05:
        return "none_lt_0.05"
    if frac < 0.5:
        return "partial_lt_0.5"
    return "heavy_ge_0.5"


def clutter_bucket(n_objects: int) -> str:
    if n_objects <= 0:
        return "0"
    if n_objects == 1:
        return "1"
    if n_objects <= 4:
        return "2-4"
    if n_objects <= 9:
        return "5-9"
    return "10+"


def sha256_file(path: Path | str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def rel(path: Path | str) -> str:
    """Repo-relative POSIX path (manifest form)."""
    p = Path(path).resolve()
    try:
        return p.relative_to(ROOT.resolve()).as_posix()
    except ValueError:
        return p.as_posix()


def abspath(relpath: str) -> Path:
    p = Path(relpath)
    return p if p.is_absolute() else ROOT / p


def check_output_dir(out_dir: Path | str) -> Path:
    """Inside the project only ``outputs/benchmarks/...`` is writable (never uploads/, database/, case folders)."""
    out = Path(out_dir).resolve()
    root = ROOT.resolve()
    try:
        out.relative_to(root)
    except ValueError:
        return out
    allowed = (root / "outputs" / "benchmarks").resolve()
    if out == allowed or allowed in out.parents:
        return out
    raise ValueError(f"Refusing to write find_v2 output to {out}: inside the project only {allowed} is permitted.")


def write_json_atomic(path: Path | str, data: Any) -> Path:
    path = Path(path)
    check_output_dir(path.parent)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".partial")
    tmp.write_text(json.dumps(data, indent=1, default=str), encoding="utf-8")
    os.replace(tmp, path)
    return path


def read_json(path: Path | str) -> Any:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def now_iso() -> str:
    return datetime.now(timezone.utc).astimezone().isoformat(timespec="seconds")


def load_manifest(data_dir: Path | str = DATA_DIR) -> Dict[str, Any]:
    return read_json(Path(data_dir) / "manifest.json")


def verify_files(entries: Iterable[Dict[str, Any]]) -> List[str]:
    """Return a list of problems (missing file or sha256 mismatch); empty list = all good."""
    problems = []
    for e in entries:
        p = abspath(e["path"])
        if not p.is_file():
            problems.append(f"missing: {e['path']}")
            continue
        h = sha256_file(p)
        if h != e["sha256"]:
            problems.append(f"sha256 mismatch: {e['path']} {h[:12]} != {e['sha256'][:12]}")
    return problems


def image_entries(manifest: Dict[str, Any], condition: str) -> List[Dict[str, Any]]:
    """coco128 gallery entries for one condition, in a fixed order (by image id)."""
    out = [e for e in manifest["coco128"]["files"] if e["condition"] == condition]
    return sorted(out, key=lambda e: e["image_id"])


def forbid_project_imports() -> None:
    """Raise if a TRACE-AI module that can open the case database has been imported in this process."""
    bad = [m for m in ("core.config", "storage.db_manager", "services.find.finder_engine") if m in sys.modules]
    if bad:
        raise RuntimeError(f"find_v2 CLIP backend must not import project modules (found {bad}).")


def environment(extra: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    env: Dict[str, Any] = {"python": platform.python_version(), "executable": sys.executable,
                           "platform": platform.platform()}
    try:
        import numpy as np

        env["numpy"] = np.__version__
    except Exception:
        pass
    try:
        import cv2

        env["opencv"] = cv2.__version__
    except Exception:
        pass
    try:
        import torch

        env["torch"] = torch.__version__
        env["cuda"] = torch.cuda.is_available()
        if torch.cuda.is_available():
            env["gpu"] = torch.cuda.get_device_name(0)
            env["gpu_total_mb"] = round(torch.cuda.get_device_properties(0).total_memory / 2 ** 20)
    except Exception:
        pass
    if extra:
        env.update(extra)
    return env


def resource_snapshot() -> Dict[str, Any]:
    snap: Dict[str, Any] = {}
    try:
        import psutil

        mi = psutil.Process().memory_info()
        snap["rss_mb"] = round(mi.rss / 2 ** 20, 1)
        if hasattr(mi, "peak_wset"):
            snap["peak_working_set_mb"] = round(mi.peak_wset / 2 ** 20, 1)
    except Exception:
        pass
    return snap


def market_parse(name: str):
    """(person_id, camera) from a Market-1501 file name like ``0001_c1s1_001051_00.jpg``; None if not an image."""
    import re

    m = re.match(r"^(-?\d+)_c(\d)s\d_\d+_\d+\.jpg$", name)
    if not m:
        return None
    return int(m.group(1)), int(m.group(2))
