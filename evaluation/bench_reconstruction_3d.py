"""Benchmark: 3D reconstruction compile time, peak Blender memory and GLB size per quality level.

Usage:  python -m evaluation.bench_reconstruction_3d <source_id> [<source_id> ...]

Builds the spec from the stored evidence of the given recordings, compiles it with
Blender at draft / standard / high, and records wall time, Blender peak resident memory
(sampled every 0.1 s with psutil), GLB size and triangle count. Results are written to
outputs/evaluation/bench_reconstruction_3d.json. Nothing in the case database changes
except the audit-log line each compile writes.
"""

from __future__ import annotations

import json
import struct
import subprocess
import sys
import tempfile
import threading
import time
from pathlib import Path

import psutil

from core.config import OUTPUT_DIR
from services.reconstruction import blender_scene_compiler as BSC
from services.reconstruction import scene_spec as SPEC


def _triangles(glb: Path) -> int:
    b = glb.read_bytes()
    g = json.loads(b[20:20 + struct.unpack("<I", b[12:16])[0]])
    per_mesh = [sum(g["accessors"][p["indices"]]["count"] // 3 for p in m["primitives"] if "indices" in p)
                for m in g.get("meshes", [])]
    return sum(per_mesh[n["mesh"]] for n in g["nodes"] if "mesh" in n)   # every node instance is drawn


def run(source_ids):
    out = {"sources": source_ids, "runs": []}
    for q in SPEC.QUALITIES:
        spec = SPEC.build_spec(source_ids, quality=q, title=f"bench {q}")
        spec["recon_id"] = f"BENCH-{q.upper()}"
        with tempfile.TemporaryDirectory() as td:
            job = Path(td) / "job.json"
            glb = Path(td) / "out.glb"
            stats = Path(td) / "stats.json"
            job.write_text(json.dumps({"spec": spec, "output_glb": str(glb), "stats_path": str(stats)}), encoding="utf-8")
            t0 = time.perf_counter()
            proc = subprocess.Popen([str(BSC.BLENDER_EXE), "-b", "--python-exit-code", "1", "--python",
                                     str(BSC.COMPILE_SCRIPT), "--", str(job)], stdout=subprocess.DEVNULL,
                                    stderr=subprocess.DEVNULL)
            peak = [0]

            def watch():
                p = psutil.Process(proc.pid)
                while proc.poll() is None:
                    try:
                        rss = p.memory_info().rss + sum(c.memory_info().rss for c in p.children(recursive=True))
                        peak[0] = max(peak[0], rss)
                    except psutil.Error:
                        pass
                    time.sleep(0.1)

            th = threading.Thread(target=watch, daemon=True)
            th.start()
            rc = proc.wait(timeout=BSC.estimate_timeout(spec))
            th.join()
            wall = time.perf_counter() - t0
            st = json.loads(stats.read_text(encoding="utf-8")) if stats.is_file() else {}
            out["runs"].append({"quality": q, "rc": rc, "wall_s": round(wall, 2), "peak_rss_mb": round(peak[0] / 1e6),
                                "glb_mb": round(glb.stat().st_size / 1e6, 2) if glb.is_file() else None,
                                "triangles": _triangles(glb) if glb.is_file() else None,
                                "rigged": st.get("rigged"), "proxies": st.get("proxies"),
                                "build_s": st.get("build_s"), "export_s": st.get("export_s"),
                                "entities": len(spec["entities"]), "samples": sum(len(e["samples"]) for e in spec["entities"])})
            print(out["runs"][-1], flush=True)
    dest = OUTPUT_DIR / "evaluation" / "bench_reconstruction_3d.json"
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_text(json.dumps(out, indent=1), encoding="utf-8")
    return out


if __name__ == "__main__":
    run(sys.argv[1:] or None)
