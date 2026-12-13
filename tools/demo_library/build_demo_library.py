"""Build / refresh the TRACE-AI Complete Demonstration Library on the Desktop.

Usage:  .venv\\Scripts\\python.exe tools\\demo_library\\build_demo_library.py [--root <dir>]

- Copies (never moves) original evidence and controlled derivatives; verifies SHA-256 after copy.
- Never writes into TRACE_AI_FORENSICS_JURY_DEMO (read-only source).
- EXPECTED results come from cases.py (written from requirements before validation);
  ACTUAL results come from actual_results.json (filled only from observed runs). The two are never mixed.
Re-running is idempotent: files already present with the same hash are not copied again.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import shutil
import sys
from datetime import datetime
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from cases import CASES, DATASETS, FEATURES, LIMITATIONS, PRESENTATION  # noqa: E402

REPO = HERE.parent.parent
DEFAULT_ROOT = Path.home() / "Desktop" / "TRACE_AI_COMPLETE_DEMO_LIBRARY"
JURY = Path.home() / "Desktop" / "TRACE_AI_FORENSICS_JURY_DEMO"
TOP = ["00_MASTER_CATALOG", "01_FIND", "02_INVESTIGATE", "03_PROTECT", "04_DIGITAL_FORENSICS", "05_EVIDENCE_GRAPH",
       "06_AUDIO_INTELLIGENCE", "07_INCIDENT_RECONSTRUCTION", "08_INTEGRATION_SCENARIOS", "09_PRESENTATION_CASES",
       "98_DOCUMENTATION", "99_PRESENTATION_GUIDE"]
SUB = ["01_ORIGINAL_EVIDENCE", "02_ALTERED_DERIVATIVES", "03_EXPECTED_OUTPUT", "04_ACTUAL_OUTPUT"]


def sha256(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def resolve(src: str) -> Path:
    s = src.replace("{REPO}", str(REPO)).replace("{JURY}", str(JURY)).replace("{HOME}", str(Path.home()))
    return Path(s)


def copy_verified(src: Path, dst_dir: Path, log: list) -> dict:
    dst_dir.mkdir(parents=True, exist_ok=True)
    dst = dst_dir / src.name
    h_src = sha256(src)
    if not (dst.is_file() and sha256(dst) == h_src):
        shutil.copy2(src, dst)
        log.append(f"{datetime.now().isoformat(timespec='seconds')} COPY {src} -> {dst}")
    h_dst = sha256(dst)
    if h_dst != h_src:
        raise RuntimeError(f"hash mismatch after copy: {src}")
    return {"file": dst.name, "sha256": h_dst, "bytes": dst.stat().st_size, "source_path": str(src)}


def build(root: Path) -> None:
    actual_all = json.loads((HERE / "actual_results.json").read_text(encoding="utf-8"))
    for d in TOP:
        (root / d).mkdir(parents=True, exist_ok=True)
    log, sha_rows, matrix, missing = [], [], [], []
    for c in CASES:
        cdir = root / c["folder"] / f"{c['id']}_{c['slug']}"
        for s in SUB:
            (cdir / s).mkdir(parents=True, exist_ok=True)
        rec = {"originals": [], "derivatives": [], "actual_files": []}
        for src in c.get("originals", []):
            p = resolve(src)
            if p.is_file():
                rec["originals"].append(copy_verified(p, cdir / SUB[0], log))
            else:
                missing.append(f"{c['id']} original {p}")
        for d in c.get("derivatives", []):
            p = resolve(d["path"])
            if p.is_file():
                e = copy_verified(p, cdir / SUB[1], log)
                e.update({k: v for k, v in d.items() if k != "path"})
                rec["derivatives"].append(e)
            else:
                missing.append(f"{c['id']} derivative {p}")
        act = actual_all.get(c["id"], {})
        for src in act.get("artifacts", []):
            p = resolve(src)
            if p.is_file():
                rec["actual_files"].append(copy_verified(p, cdir / SUB[3], log))
            else:
                missing.append(f"{c['id']} actual {p}")
        (cdir / SUB[2] / "EXPECTED_RESULT.md").write_text(
            f"# Expected result — {c['id']}\n\nDefined from the feature requirement before validation.\n\n{c['expected']}\n",
            encoding="utf-8")
        (cdir / SUB[3] / "ACTUAL_RESULT.md").write_text(
            f"# Actual result — {c['id']}\n\nStatus: **{act.get('status', 'NOT YET RUN')}**\n\n"
            f"{act.get('observed', 'No observed run recorded yet. Do not infer a result.')}\n\n"
            f"Evidence of the run: {act.get('evidence', '—')}\n", encoding="utf-8")
        for kind, lst in (("ORIGINAL", rec["originals"]), ("DERIVATIVE", rec["derivatives"]), ("ACTUAL", rec["actual_files"])):
            for e in lst:
                sha_rows.append((e["sha256"], f"{cdir.relative_to(root)}/{e['file']}", kind))
        _write_manifest(cdir, c, rec, act)
        matrix.append([c["feature"], c["subfeature"], c["id"], c["title"],
                       "; ".join(e["file"] for e in rec["originals"] + rec["derivatives"]) or c.get("input_note", "—"),
                       c["expected"].split("\n")[0], act.get("observed", "NOT YET RUN").split("\n")[0],
                       act.get("status", "NOT YET RUN"), f"{c['folder']}/{c['id']}_{c['slug']}"])
    _write_catalog(root, matrix, sha_rows, log, missing)
    print(f"cases={len(CASES)} files_hashed={len(sha_rows)} missing={len(missing)} root={root}")
    for m in missing:
        print("MISSING", m)


def _write_manifest(cdir: Path, c: dict, rec: dict, act: dict) -> None:
    L = [f"# {c['id']} — {c['title']}", "",
         f"- **Feature / subfeature:** {c['feature']} / {c['subfeature']}",
         f"- **Purpose:** {c['purpose']}",
         f"- **Dataset:** {c.get('dataset', '—')}", "",
         "## How to run", c["how_to"], "", "## Original evidence (unchanged copies)"]
    L += [f"- `{e['file']}` — SHA-256 `{e['sha256']}` ({e['bytes']:,} B), copied from `{e['source_path']}`"
          for e in rec["originals"]] or ["- none (non-media or generated-input test: " + c.get("input_note", "") + ")"]
    L += ["", "## Controlled derivatives (deliberately altered — NOT naturally occurring tampering)"]
    for e in rec["derivatives"]:
        L += [f"- `{e['file']}` — SHA-256 `{e['sha256']}`",
              f"  - derived from: {e.get('derived_from', '—')} (SHA-256 `{e.get('original_sha256', '—')}`)",
              f"  - alteration: {e.get('alteration', '—')}",
              f"  - tool/params: {e.get('tool', '—')}; created: {e.get('created', '—')}",
              f"  - reason: {e.get('reason', 'controlled demonstration of a detection capability')}"]
    if not rec["derivatives"]:
        L.append("- none")
    L += ["", "## Expected result (defined before validation)", c["expected"], "",
          "## Actual result (observed)", f"**Status: {act.get('status', 'NOT YET RUN')}**", "",
          act.get("observed", "No observed run recorded yet."), "", f"Run evidence: {act.get('evidence', '—')}", "",
          "## Known limitations", c.get("limitations", "—"), ""]
    (cdir / "TEST_CASE_MANIFEST.md").write_text("\n".join(L), encoding="utf-8")


def _write_catalog(root: Path, matrix, sha_rows, log, missing) -> None:
    cat, doc, guide = root / "00_MASTER_CATALOG", root / "98_DOCUMENTATION", root / "99_PRESENTATION_GUIDE"
    hdr = ["Feature", "Subfeature", "Test case", "Title", "Input", "Expected result", "Actual result", "Status", "Folder"]
    with open(cat / "FEATURE_TO_TEST_MATRIX.csv", "w", newline="", encoding="utf-8") as f:
        csv.writer(f).writerows([hdr] + matrix)
    md = ["# Feature → Test matrix", "", "| " + " | ".join(hdr[:4] + hdr[7:8]) + " |", "|" + "---|" * 5]
    md += ["| " + " | ".join(str(x).replace("|", "/") for x in r[:4] + r[7:8]) + " |" for r in matrix]
    (cat / "FEATURE_TO_TEST_MATRIX.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    idx = ["# Master evidence index", "", f"Generated {datetime.now().isoformat(timespec='seconds')} by "
           "`tools/demo_library/build_demo_library.py`.", "",
           "Statuses: PASS = observed run met the expected result; PARTIAL = met in part / limits disclosed; "
           "FAIL = did not; NOT YET RUN = no observed run recorded.", ""]
    idx += [f"- **{r[2]}** — {r[3]} → `{r[8]}` — **{r[7]}**" for r in matrix]
    (cat / "MASTER_EVIDENCE_INDEX.md").write_text("\n".join(idx) + "\n", encoding="utf-8")
    (cat / "SHA256_MANIFEST.txt").write_text("".join(f"{h}  {p}  [{k}]\n" for h, p, k in sha_rows), encoding="utf-8")
    fi = ["# Feature inventory (implemented features covered by this library)", "",
          "| ID | Module | Feature | Library folder |", "|---|---|---|---|"]
    fi += [f"| {a} | {b} | {c} | {d} |" for a, b, c, d in FEATURES]
    (cat / "FEATURE_INVENTORY.md").write_text("\n".join(fi) + "\n", encoding="utf-8")
    ti = ["# Test-case index", ""] + [f"- {r[2]}: {r[3]} ({r[0]} / {r[1]})" for r in matrix]
    (cat / "TEST_CASE_INDEX.md").write_text("\n".join(ti) + "\n", encoding="utf-8")
    dc = ["# Dataset catalog, licence and attribution register", "",
          "| Dataset | Used for | Source | Licence / terms | Attribution | Format |", "|---|---|---|---|---|---|"]
    dc += [f"| {d['name']} | {d['used']} | {d['source']} | {d['license']} | {d['attribution']} | {d['format']} |"
           for d in DATASETS]
    dc += ["", "No dataset was downloaded for this library; all media were already present locally "
           "(project `datasets/realworld/` or the existing jury demo). Licence files copied where available."]
    (doc / "DATASET_CATALOG_AND_LICENCES.md").write_text("\n".join(dc) + "\n", encoding="utf-8")
    for lic in (JURY / "05_DATASET_SOURCES_AND_LICENCES").glob("*LICENSE*"):
        shutil.copy2(lic, doc / lic.name)
    prev = (doc / "ACQUISITION_AND_PROVENANCE_LOG.txt")
    old = prev.read_text(encoding="utf-8") if prev.is_file() else ""
    prev.write_text(old + "".join(l + "\n" for l in log) + (f"{datetime.now().isoformat(timespec='seconds')} "
                    f"BUILD complete; {len(sha_rows)} files hashed; missing={len(missing)}\n"), encoding="utf-8")
    (doc / "LIMITATIONS_REGISTER.md").write_text("# Limitations register\n\n" + "\n".join(f"- {x}" for x in LIMITATIONS)
                                                  + "\n", encoding="utf-8")
    (doc / "COMPATIBILITY_REPORT.md").write_text(
        "# Compatibility\n\n- Tested environment: Windows 11, Python 3.11.9 venv, torch 2.11 + CUDA 12.6, "
        "RTX 3050 Laptop 4 GB, 16 GB RAM, Blender 5.3, Streamlit (project pin).\n"
        "- Video: MP4/H.264, WebM/VP9, MPEG-1 decoded via PyAV (no ffmpeg CLI needed).\n"
        "- Audio: WAV PCM 16/44.1 kHz, FLAC, Opus/WebM, AAC/MP4 decoded via PyAV.\n"
        "- Images: JPEG (EXIF preserved in originals).\n"
        "- Paths in manifests are absolute for this machine; re-run the builder to refresh after moving the library.\n",
        encoding="utf-8")
    (guide / "PRESENTATION_GUIDE.md").write_text(PRESENTATION, encoding="utf-8")
    pc = root / "09_PRESENTATION_CASES" / "README.md"
    pc.write_text("# Presentation cases\n\nThe jury sequence uses the test-case folders directly (no duplicate copies). "
                  "See `99_PRESENTATION_GUIDE/PRESENTATION_GUIDE.md` for order and timing.\n", encoding="utf-8")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=str(DEFAULT_ROOT))
    a = ap.parse_args()
    r = Path(a.root)
    if r.resolve() == JURY.resolve():
        raise SystemExit("refusing to write into the existing jury demo folder")
    build(r)
