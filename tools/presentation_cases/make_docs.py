"""Write demo_presentation/SOURCES_AND_PAIRS.md from manifest.json (and ACTUAL_RESULTS.json when present).

Only copies recorded facts: provenance, licences, hashes, the alteration recipe, and the forensic outcome exactly
as the analysis runner stored it. Nothing here decides a result.
"""
from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent.parent / "demo_presentation"


def main() -> None:
    m = json.loads((ROOT / "manifest.json").read_text(encoding="utf-8"))
    res_p = ROOT / "ACTUAL_RESULTS.json"
    res = json.loads(res_p.read_text(encoding="utf-8")).get("steps", {}) if res_p.is_file() else {}
    L = ["# Presentation evidence - sources, licences and original/altered pairs", "",
         f"Generated from `manifest.json` ({m['generated_at']}). {m['notice']}", "",
         "## Genuine sources (acquired once, hashed, never modified; pinned in `_sources/SOURCES_LOCK.json`)", "",
         "| Source | Kind | Licence | SHA-256 (first 16) | Link |", "|---|---|---|---|---|"]
    for k, s in m["sources"].items():
        who = f" - {s['artist']}" if s.get("artist") else ""
        L.append(f"| {s['title']}{who} | {s['kind']} | {s['licence']} | `{s['sha256'][:16]}` | "
                 f"{s.get('page') or s.get('source')} |")
    L += ["", "## Case files", "", "| File | Case | Role | Provenance | SHA-256 (first 16) | Description |",
          "|---|---|---|---|---|---|"]
    for f in m["files"]:
        L.append(f"| `{f['file']}` | {f.get('case', '')} | {f.get('role', '')} | {f.get('provenance', '')} | "
                 f"`{f['sha256'][:16]}` | {(f.get('description') or '').replace('|', '/')} |")
    L += ["", "## Original / altered pairs", "",
          "The originals were never overwritten; each derivative is a separate file with its own SHA-256. The "
          "outcome line is copied from `ACTUAL_RESULTS.json` (what TRACE-AI returned), not predicted.", ""]
    for f in m["files"]:
        if not f.get("derived_from") or f.get("provenance") != "CONTROLLED_DERIVATIVE":
            continue
        L += [f"### {Path(f['file']).name}", "",
              f"- Original: `{f['derived_from']}` SHA-256 `{f['derived_from_sha256']}`",
              f"- Derivative: `{f['file']}` SHA-256 `{f['sha256']}`",
              f"- Alteration: {f.get('alteration')}", f"- Tool / settings: {f.get('tool')}",
              f"- Purpose: {f.get('purpose')}", f"- Expected differences: {f.get('expected_differences')}"]
        outs = [k for k in res if f.get("results_key") and k.startswith(f["results_key"])]
        L.append("- Actual forensic outcome: see `FEATURE_COVERAGE.md` (pair results section)." if not outs else
                 "- Actual forensic outcome: " + "; ".join(outs))
        L.append("")
    (ROOT / "SOURCES_AND_PAIRS.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    print("wrote", ROOT / "SOURCES_AND_PAIRS.md")


if __name__ == "__main__":
    main()
