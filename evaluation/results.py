"""Persist benchmark results with full context (dataset, hardware, code version, date).

Each run is written to outputs/evaluation/<suite>/<timestamp>.json and never
overwritten, so earlier measurements remain available for before/after comparison.
"""

from __future__ import annotations

import json
import platform
import subprocess
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional

from core.config import OUTPUT_DIR, ROOT

RESULTS_DIR = OUTPUT_DIR / "evaluation"


def environment() -> Dict[str, Any]:
    info: Dict[str, Any] = {"python": platform.python_version(), "os": platform.platform()}
    try:
        import torch

        info["torch"] = torch.__version__
        info["cuda"] = torch.cuda.is_available()
        if torch.cuda.is_available():
            info["gpu"] = torch.cuda.get_device_name(0)
            info["gpu_memory_gb"] = round(torch.cuda.get_device_properties(0).total_memory / 1024 ** 3, 1)
    except ImportError:
        pass
    try:
        import psutil

        info["cpu_logical_cores"] = psutil.cpu_count()
        info["ram_gb"] = round(psutil.virtual_memory().total / 1024 ** 3, 1)
    except ImportError:
        pass
    try:
        info["git_commit"] = subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=ROOT, capture_output=True,
                                            text=True, timeout=5).stdout.strip()
    except (OSError, subprocess.SubprocessError):
        info["git_commit"] = ""
    try:
        import ultralytics

        info["ultralytics"] = ultralytics.__version__
    except ImportError:
        pass
    return info


def save_result(suite: str, metrics: Dict[str, Any], dataset: Dict[str, Any], method: str,
                notes: str = "", details: Optional[Dict[str, Any]] = None) -> Path:
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    out_dir = RESULTS_DIR / suite
    out_dir.mkdir(parents=True, exist_ok=True)
    record = {
        "suite": suite, "status": "measured", "measured_at": datetime.now().isoformat(timespec="seconds"),
        "method": method, "dataset": dataset, "metrics": metrics, "notes": notes,
        "environment": environment(), "details": details or {},
    }
    path = out_dir / f"{stamp}.json"
    path.write_text(json.dumps(record, indent=2, default=str), encoding="utf-8")
    return path


def list_results(suite: Optional[str] = None) -> List[Dict[str, Any]]:
    if not RESULTS_DIR.exists():
        return []
    dirs = [RESULTS_DIR / suite] if suite else [d for d in RESULTS_DIR.iterdir() if d.is_dir()]
    out = []
    for d in dirs:
        for f in sorted(d.glob("*.json")):
            try:
                rec = json.loads(f.read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError):
                continue
            # Other JSON files live next to results (for example a glTF validator report under
            # reconstruction_3d_captures/); they are not benchmark results and are left alone.
            if not isinstance(rec, dict) or "suite" not in rec:
                continue
            rec["_file"] = str(f)
            out.append(rec)
    return sorted(out, key=lambda r: r.get("measured_at", ""))


def latest(suite: str) -> Optional[Dict[str, Any]]:
    runs = list_results(suite)
    return runs[-1] if runs else None
