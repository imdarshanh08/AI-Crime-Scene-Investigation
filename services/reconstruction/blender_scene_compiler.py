"""Blender scene compiler service: reconstruction spec -> GLB via headless Blender.

compile_spec() is the main entry point (spec from services/reconstruction/scene_spec.py).
The legacy compile_reconstruction_to_glb(recon_id, scene_type, events) keeps its signature
and converts the Event3D list to a spec first (spec_from_events), so older callers and the
hybrid narrative view keep working.

Caching: a compiled GLB is reused only when both the spec content hash and the compiler
script hash match (stored in <recon_id>.stats.json), so a changed spec or compiler always
recompiles. The Blender timeout scales with scene size instead of a fixed 120 s.

Before anything is written or Blender is started, the spec is checked by
spec_validation.enforce(): a vehicle inside an indoor preset (without a recorded, labelled
investigator override), a non-person drawn as a human avatar, or an elevated object placed on
the floor raises SpecValidationError and nothing is compiled.
"""

from __future__ import annotations

import hashlib
import json
import subprocess
import tempfile
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

from core.config import OUTPUT_DIR, ROOT, get_logger

log = get_logger("blender_compiler")

BLENDER_EXE = Path(r"C:\Program Files\Blender Foundation\Blender 5.3\blender.exe")
COMPILE_SCRIPT = ROOT / "scripts" / "blender_compile_scene.py"
SCENES_DIR = OUTPUT_DIR / "blender_scenes"
SCENES_DIR.mkdir(parents=True, exist_ok=True)


def get_compiled_scene_path(recon_id: str) -> Path:
    return SCENES_DIR / f"{recon_id}.glb"


def _paths(recon_id: str) -> Dict[str, Path]:
    return {"glb": SCENES_DIR / f"{recon_id}.glb", "spec": SCENES_DIR / f"{recon_id}.spec.json",
            "stats": SCENES_DIR / f"{recon_id}.stats.json", "blend": SCENES_DIR / f"{recon_id}.blend",
            "stills": SCENES_DIR / f"{recon_id}_stills"}


def compiler_hash() -> str:
    return hashlib.sha256(COMPILE_SCRIPT.read_bytes()).hexdigest()[:16] if COMPILE_SCRIPT.is_file() else ""


def blender_available() -> bool:
    return BLENDER_EXE.is_file() and COMPILE_SCRIPT.is_file()


def estimate_timeout(spec: Dict[str, Any], n_stills: int = 0) -> int:
    ents = spec.get("entities", [])
    rigged = sum(1 for e in ents if e.get("render") == "rigged")
    samples = sum(len(e.get("samples", [])) for e in ents)
    return int(min(1800, 90 + 8 * rigged + 2 * len(ents) + samples / 50 + 25 * n_stills))


def compile_spec(spec: Dict[str, Any], force: bool = False, stills: Optional[List[Dict[str, Any]]] = None,
                 save_blend: bool = False, still_size=(1280, 720), output_glb: Optional[Path] = None,
                 setting_override: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    """Compile a spec. Returns {"glb", "spec", "stats", "stills": [paths], "cached": bool, "validation"}.

    Raises spec_validation.SpecValidationError (nothing compiled) when the spec fails validation.
    """
    from services.reconstruction.scene_spec import spec_hash
    from services.reconstruction.spec_validation import enforce

    report = enforce(spec, setting_override)
    spec = dict(spec)
    if report["override_applied"]:
        ss = dict(spec.get("scene_setting") or {})
        ss["override"] = dict(setting_override or ss.get("override") or {})
        ss["override_label"] = "INVESTIGATOR OVERRIDE (self-declared): layout/setting conflict accepted, not resolved"
        spec["scene_setting"] = ss
    spec["validation"] = {"errors": report["errors"], "warnings": report["warnings"],
                          "override_applied": report["override_applied"], "setting": report["setting"]}
    if not blender_available():
        raise FileNotFoundError(f"Blender executable or compile script missing ({BLENDER_EXE})")
    rid = spec["recon_id"]
    p = _paths(rid)
    out_glb = Path(output_glb) if output_glb else p["glb"]
    key = {"spec_hash": spec_hash(spec), "compiler": compiler_hash()}
    if not force and not stills and out_glb.is_file() and p["stats"].is_file():
        try:
            st = json.loads(p["stats"].read_text(encoding="utf-8"))
            if st.get("cache_key") == key:
                return {"glb": out_glb, "spec": p["spec"], "stats": st, "stills": [], "cached": True,
                        "validation": spec["validation"]}
        except Exception:
            pass

    still_jobs = []
    if stills:
        p["stills"].mkdir(parents=True, exist_ok=True)
        for i, s in enumerate(stills):
            s = dict(s)
            s.setdefault("path", str(p["stills"] / f"still_{i:02d}_{s.get('view', 'view')}_{float(s.get('t', 0)):.1f}s.png"))
            still_jobs.append(s)
    p["spec"].write_text(json.dumps(spec, indent=1, default=str), encoding="utf-8")
    with tempfile.NamedTemporaryFile("w", suffix=".json", delete=False, encoding="utf-8") as tf:
        json.dump({"spec_path": str(p["spec"]), "output_glb": str(out_glb), "stats_path": str(p["stats"]),
                   "stills": still_jobs, "still_size": list(still_size),
                   "blend_path": str(p["blend"]) if save_blend else ""}, tf)
        job_file = tf.name
    timeout = estimate_timeout(spec, len(still_jobs))
    t0 = time.perf_counter()
    try:
        proc = subprocess.run([str(BLENDER_EXE), "-b", "--python-exit-code", "1", "--python", str(COMPILE_SCRIPT),
                               "--", job_file], capture_output=True, text=True, timeout=timeout, check=False)
    except subprocess.TimeoutExpired as exc:
        raise RuntimeError(f"Blender compile exceeded {timeout} s for {rid}") from exc
    finally:
        Path(job_file).unlink(missing_ok=True)
    if proc.returncode != 0 or not out_glb.is_file():
        tail = (proc.stderr or "")[-800:] or (proc.stdout or "")[-800:]
        raise RuntimeError(f"Blender scene compile failed (rc={proc.returncode}): {tail}")
    stats = json.loads(p["stats"].read_text(encoding="utf-8")) if p["stats"].is_file() else {}
    stats.update({"cache_key": key, "wall_s": round(time.perf_counter() - t0, 2), "timeout_s": timeout,
                  "glb_sha256": hashlib.sha256(out_glb.read_bytes()).hexdigest(), "title": spec.get("title", ""),
                  "time_basis": spec.get("time_basis", ""), "quality": spec.get("quality", ""),
                  "sources": spec.get("provenance", {}).get("sources", [])})
    p["stats"].write_text(json.dumps(stats, indent=1), encoding="utf-8")
    log.info("Compiled %s in %.1f s (%.1f MB)", rid, stats["wall_s"], out_glb.stat().st_size / 1e6)
    try:
        from storage import db_manager

        db_manager.log_investigator_action("3D reconstruction compiled", "Reconstruction3D", rid,
                                           f"{len(spec.get('entities', []))} entities, quality {spec.get('quality')}, "
                                           f"GLB sha256 {stats['glb_sha256'][:16]}")
    except Exception:
        pass
    return {"glb": out_glb, "spec": p["spec"], "stats": stats, "cached": False, "validation": spec["validation"],
            "stills": [s["path"] for s in still_jobs if Path(s["path"]).is_file()]}


def list_compiled() -> List[Dict[str, Any]]:
    out = []
    for st in sorted(SCENES_DIR.glob("*.stats.json"), key=lambda q: q.stat().st_mtime, reverse=True):
        try:
            d = json.loads(st.read_text(encoding="utf-8"))
        except Exception:
            continue
        rid = st.name[: -len(".stats.json")]
        p = _paths(rid)
        if p["glb"].is_file() and p["spec"].is_file():
            d["recon_id"] = rid
            out.append(d)
    return out


def load_spec(recon_id: str) -> Dict[str, Any]:
    return json.loads(_paths(recon_id)["spec"].read_text(encoding="utf-8"))


def compile_reconstruction_to_glb(
    recon_id: str,
    scene_type: str,
    events: List[Dict[str, Any]],
    force: bool = False,
    setting_override: Optional[Dict[str, Any]] = None,
    calibration: Optional[Dict[str, Dict[str, Any]]] = None,
) -> Path:
    """Legacy entry point: Event3D list -> spec -> GLB at get_compiled_scene_path(recon_id).

    Event movements keep the event's own category (a narrative walk stays HYPOTHETICAL);
    no door, pick-up or carry animation is synthesised from action names, and narrative
    interactions are never animated. Raises SpecValidationError for a semantically invalid scene
    (for example vehicles inside an indoor preset without an override).
    """
    from services.reconstruction.scene_spec import spec_from_events
    from services.reconstruction.spec_validation import enforce

    out_glb = get_compiled_scene_path(recon_id)
    spec = spec_from_events(events, scene_type=scene_type, setting_override=setting_override, calibration=calibration)
    enforce(spec, setting_override)          # a cached GLB is never returned for a refused scene
    if out_glb.is_file() and not force:
        return out_glb
    spec["recon_id"] = recon_id
    compile_spec(spec, force=True, output_glb=out_glb, setting_override=setting_override)
    return out_glb
