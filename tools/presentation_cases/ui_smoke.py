"""Open every TRACE-AI page with each presentation case active (Streamlit AppTest) and report exceptions.

usage:  .venv\\Scripts\\python.exe tools\\presentation_cases\\ui_smoke.py [--out PATH]
Run it against an isolated copy (TRACE_AI_* variables): pages are rendered, no buttons are clicked.
Records, per page and case, uncaught exceptions, st.error messages and whether the case's evidence names appear.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parent.parent
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(HERE))
import scenario as SC  # noqa: E402

PAGES = [
    "ui/pages/landing.py", "ui/pages/find_workspace.py", "ui/pages/protect_workspace.py", "ui/pages/dashboard.py",
    "ui/pages/evidence_upload.py", "ui/pages/repository.py", "ui/pages/forensic_integrity.py",
    "ui/pages/acoustic_forensics.py", "ui/pages/coverage_analysis.py", "ui/pages/hypothesis_lab.py",
    "ui/pages/enhancement_studio.py", "ui/pages/document_forensics.py", "ui/pages/cctv_analysis.py",
    "ui/pages/image_evidence.py", "ui/pages/audio_analysis.py", "ui/pages/evidence_graph.py",
    "ui/pages/event_timeline.py", "ui/pages/workstation.py", "ui/pages/incident_reconstruction.py",
    "ui/pages/review.py", "ui/pages/reports.py",
]


def _texts(at) -> str:
    parts = []
    for coll in ("markdown", "caption", "info", "warning", "success", "subheader", "header", "title", "text"):
        try:
            parts += [str(e.value) for e in getattr(at, coll)]
        except Exception:
            pass
    for coll in ("selectbox", "multiselect", "radio"):
        try:
            for e in getattr(at, coll):
                parts += [str(o) for o in (e.options or [])]
        except Exception:
            pass
    try:
        for df in at.dataframe:
            parts.append(df.value.to_string()[:20000])
    except Exception:
        pass
    return "\n".join(parts)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="")
    ap.add_argument("--pages", default="")
    a = ap.parse_args()
    from streamlit.testing.v1 import AppTest
    from storage import db_manager

    pages = [p for p in PAGES if not a.pages or any(x in p for x in a.pages.split(","))]
    out = {}
    for c in SC.CASES.values():
        cid = c["investigation_id"]
        names = [s["source_name"] for s in db_manager.get_sources_for_case(cid, exclude_test=False)]
        for page in pages:
            t0 = time.time()
            at = AppTest.from_file(str(REPO / "app.py"), default_timeout=300)
            at.session_state["active_investigation_id"] = cid
            rec = {}
            try:
                at.run()
                at.switch_page(page).run()
                txt = _texts(at)
                rec = {"exceptions": [e.value.split("\n")[0][:300] for e in at.exception],
                       "errors": [str(e.value)[:300] for e in at.error],
                       "case_files_visible": sum(1 for n in names if n in txt), "case_files": len(names)}
            except Exception as exc:
                rec = {"exceptions": [f"harness: {type(exc).__name__}: {exc}"[:300]]}
            rec["seconds"] = round(time.time() - t0, 1)
            out[f"{cid} {page}"] = rec
            flag = "OK " if not rec.get("exceptions") else "EXC"
            print(f"{flag} {cid[:28]:28} {page:42} errors={len(rec.get('errors', []))} "
                  f"visible={rec.get('case_files_visible')}/{rec.get('case_files')} {rec['seconds']}s "
                  f"{(rec.get('exceptions') or [''])[0][:160]}", flush=True)
    if a.out:
        Path(a.out).write_text(json.dumps(out, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
