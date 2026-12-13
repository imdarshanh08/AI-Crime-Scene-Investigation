"""Write a readable ACTUAL_RESULTS.md from ACTUAL_RESULTS.json (copies the services' own verdict fields only).

usage: python summarize_results.py [results.json] [out.md]
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent.parent / "demo_presentation"


def _s(x, n=220):
    s = str(x if x is not None else "").replace("\n", " ").replace("|", "/")
    return s if len(s) <= n else s[:n] + "..."


def line(key: str, step: dict) -> list:
    if not step.get("ok"):
        return [f"- **{key}**: FAILED - {_s(step.get('error'), 400)}"]
    r = step.get("result") or {}
    kind = key.split(".")[1]
    out = []
    if kind == "video_exam":
        for name, ex in r.items():
            if isinstance(ex, dict):
                out.append(f"- **{key}** `{name}`: {ex.get('assessment')} - {_s(ex.get('reason'))} "
                           f"(exam {ex.get('exam_id')}, SHA-256 verified {str(ex.get('sha256_verified'))[:12]}...)")
            else:
                out.append(f"- **{key}** `{name}`: {ex}")
    elif kind == "cctv_detection":
        job = r.get("job") or {}
        res = job.get("results") if isinstance(job, dict) else None
        out.append(f"- **{key}**: job {job.get('status') if isinstance(job, dict) else job}; per recording: "
                   + "; ".join(f"{x.get('source_name')} {x.get('outcome')} {x.get('observations')} obs"
                               for x in (res or []) if isinstance(x, dict)))
        out.append(f"  - observations by source/class: {_s(r.get('observations_by_source_and_class'), 600)}")
    elif kind == "transcription":
        for name, t in r.items():
            out.append(f"- **{key}** `{name}`: Whisper {t.get('model')}, {t.get('segments')} segment(s): "
                       f"{_s(t.get('text'), 500)}")
    elif kind == "unified":
        tests = ", ".join(f"{t.get('test_key')}={t.get('status')}" for t in r.get("tests", []) if isinstance(t, dict))
        out.append(f"- **{key}** `{r.get('source')}`: {r.get('overall_status')} ({tests})")
        for t in r.get("tests", []):
            if isinstance(t, dict) and t.get("test_key") in ("DF_IMG_ELA", "DF_IMG_EXIF", "DF_AUD_AUDIT"):
                out.append(f"  - {t.get('test_key')}: {_s(t.get('summary'))}")
    elif kind == "audio_exam":
        out.append(f"- **{key}** `{r.get('source_name')}`: {r.get('assessment')} - "
                   f"{_s(r.get('assessment_reasons'), 500)}; repeated-segment pairs: "
                   f"{len(r.get('duplicate_pairs') or []) if isinstance(r.get('duplicate_pairs'), list) else r.get('duplicate_pairs')}")
    elif kind == "integrity":
        verdict = r.get("assessment") or r.get("forensic_assessment")
        why = r.get("assessment_reason") or r.get("forensic_assessment_label") or ""
        out.append(f"- **{key}**: {verdict} - {_s(why, 400)}")
        for f in (r.get("findings") or r.get("deviations") or [])[:4]:
            out.append(f"  - {_s(f, 300)}")
    elif kind == "photo_detection":
        for name, det in r.items():
            out.append(f"- **{key}** `{name}`: {_s(det, 300)}")
    elif kind == "documents":
        ents = r.get("entities") if isinstance(r.get("entities"), dict) else {}
        out.append(f"- **{key}** `{Path(str(r.get('source_path', ''))).name}`: artifact {r.get('artifact_id')}, "
                   f"type {r.get('entity_type')}, entities {_s({k: v for k, v in ents.items()}, 300)}")
    elif kind == "graph":
        out.append(f"- **{key}**: {r.get('nodes')} nodes, {r.get('edges')} edges, {r.get('contradictions')} "
                   f"contradiction(s), anchored sources {r.get('anchored_sources')}, broken references "
                   f"{len(r.get('broken_references') or [])}; node types {_s(r.get('node_types'), 300)}")
    elif kind == "report":
        out.append(f"- **{key}**: PDF `{Path(str(r.get('pdf'))).name}` ({r.get('bytes')} bytes)")
    elif key.startswith("FIND"):
        st = r.get("status") or {}
        res = st.get("result") if isinstance(st, dict) else {}
        res = res if isinstance(res, dict) else {}
        out.append(f"- **{key}**: {st.get('status')} - {_s(res.get('status_message') or st.get('error'), 400)} "
                   f"[classes {res.get('target_classes')}, mapping {res.get('mapping_kind')}, appearances "
                   f"{res.get('total_appearances')}, first {res.get('first_seen_sec')} s, reference photo used "
                   f"{res.get('reference_image_used')}]")
    else:
        out.append(f"- **{key}**: {_s(r, 400)}")
    return out


def main():
    src = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "ACTUAL_RESULTS.json"
    dst = Path(sys.argv[2]) if len(sys.argv) > 2 else ROOT / "ACTUAL_RESULTS.md"
    d = json.loads(src.read_text(encoding="utf-8"))
    steps = d["steps"]
    L = ["# Actual results of the presentation analyses", "",
         f"Database: `{d.get('db')}`. Finished: {d.get('finished_at')}. Produced by "
         "`tools/presentation_cases/run_analyses.py`, which calls the same services as the UI; each line below "
         "copies the service's own verdict. Failures are listed, not hidden.", "",
         f"Steps: {len(steps)}; failed: {sum(1 for v in steps.values() if not v.get('ok'))}.", ""]
    for k, v in steps.items():
        L += line(k, v)
    dst.write_text("\n".join(L) + "\n", encoding="utf-8")
    print("wrote", dst)


if __name__ == "__main__":
    main()
