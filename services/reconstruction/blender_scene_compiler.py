"""Blender Scene Compiler Service: Compiles any TRACE-AI reconstruction session into a unified GLB."""

from __future__ import annotations

import json
import subprocess
import tempfile
from pathlib import Path
from typing import Any, Dict, List

from core.config import OUTPUT_DIR, ROOT, get_logger

log = get_logger("blender_compiler")

BLENDER_EXE = Path(r"C:\Program Files\Blender Foundation\Blender 5.3\blender.exe")
COMPILE_SCRIPT = ROOT / "scripts" / "blender_compile_scene.py"
SCENES_DIR = OUTPUT_DIR / "blender_scenes"
SCENES_DIR.mkdir(parents=True, exist_ok=True)


def get_compiled_scene_path(recon_id: str) -> Path:
    return SCENES_DIR / f"{recon_id}.glb"


def compile_reconstruction_to_glb(
    recon_id: str,
    scene_type: str,
    events: List[Dict[str, Any]],
    force: bool = False,
) -> Path:
    """Invoke Blender 5.3 headless to author world-space, skeletal, prop, and door animations into one GLB."""
    out_glb = get_compiled_scene_path(recon_id)
    if out_glb.is_file() and not force:
        return out_glb

    if not BLENDER_EXE.is_file():
        raise FileNotFoundError(f"Blender executable not found at {BLENDER_EXE}")
    if not COMPILE_SCRIPT.is_file():
        raise FileNotFoundError(f"Blender compile script not found at {COMPILE_SCRIPT}")

    with tempfile.NamedTemporaryFile("w", suffix=".json", delete=False, encoding="utf-8") as tf:
        json.dump({
            "recon_id": recon_id,
            "scene_type": scene_type,
            "events": events,
            "output_glb": str(out_glb),
        }, tf)
        job_file = tf.name

    try:
        proc = subprocess.run(
            [str(BLENDER_EXE), "-b", "--python-exit-code", "1", "--python", str(COMPILE_SCRIPT), "--", job_file],
            capture_output=True,
            text=True,
            timeout=120,
            check=False,
        )
        if proc.returncode != 0 or not out_glb.is_file():
            raise RuntimeError(f"Blender scene compile failed (rc={proc.returncode}): {proc.stderr[-500:] or proc.stdout[-500:]}")
        log.info("Compiled Blender scene GLB: %s", out_glb)
        return out_glb
    finally:
        try:
            Path(job_file).unlink(missing_ok=True)
        except Exception:
            pass
