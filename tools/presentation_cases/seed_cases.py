"""Register the presentation cases in TRACE-AI through the normal intake architecture - idempotent.

usage:  .venv\\Scripts\\python.exe tools\\presentation_cases\\seed_cases.py
        (set TRACE_AI_MASTER_DB / TRACE_AI_UPLOAD_DIR / TRACE_AI_OUTPUT_DIR to run against an isolated copy)

- Creates the investigations "Jewellery Shop Theft" and "Residential Burglary" once (never overwrites an existing
  row's title or status).
- Registers every case file from demo_presentation/manifest.json with intake.ingest_evidence (SHA-256, Gatekeeper
  lifecycle, INTAKE custody event, forensic examination queued for CCTV). A file already held by another
  investigation is linked with intake.link_existing_evidence (no copy, recorded link). A file already in the case
  is skipped - re-running writes no new source, link or custody event.
- Sets the scenario recording start time / location of each CCTV recording if not already set.
- Registers the FIND footage (HOME library) and stores the FIND reference photos, once (matched by SHA-256).
Prints a JSON summary. Writes nothing outside the TRACE-AI database, uploads/ and outputs/.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parent.parent
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(HERE))
import scenario as SC  # noqa: E402

ROOT = REPO / "demo_presentation"
ACTOR = "Presentation setup (self-declared)"


def _src_by_sha(case_id: str, sha: str):
    from storage import db_manager

    return next((s for s in db_manager.get_sources_for_case(case_id, exclude_test=False) if s["sha256_hash"] == sha), None)


def _duration(path) -> float:
    import cv2

    cap = cv2.VideoCapture(str(path))
    try:
        fps, n = cap.get(cv2.CAP_PROP_FPS) or 0.0, cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0.0
        return round(n / fps, 2) if fps > 0 else 0.0
    finally:
        cap.release()


def seed() -> dict:
    from core import config
    from services.media.intake import ingest_evidence, link_existing_evidence
    from storage import db_manager

    db_manager.init_database()
    man = json.loads((ROOT / "manifest.json").read_text(encoding="utf-8"))
    out = {"db": str(config.MASTER_DB_PATH), "cases": {}, "find": []}
    title_to_case = {v["title"]: v for v in SC.CASES.values()}

    for key, c in SC.CASES.items():
        if not db_manager.get_investigation(c["investigation_id"]):
            db_manager.create_investigation(
                title=c["title"], case_number="Demonstration", lead_investigator="Presentation demo (self-declared)",
                description="Fictional demonstration case built from genuine stock/research recordings and labelled "
                            "synthetic statements. See demo_presentation/README.md.",
                investigation_id=c["investigation_id"])
        out["cases"][c["investigation_id"]] = {"title": c["title"], "registered": [], "linked": [], "already": [],
                                               "errors": []}

    for e in man["files"]:
        case = title_to_case.get(e.get("case"))
        if not case or e["modality"] not in ("CCTV", "Photo", "Audio"):
            continue
        cid, path, rec = case["investigation_id"], ROOT / e["file"], out["cases"][case["investigation_id"]]
        name = path.name
        existing = _src_by_sha(cid, e["sha256"])
        if existing:
            rec["already"].append(f"{existing['camera_id']} {name}")
            continue
        res = ingest_evidence(path, e["modality"], "PRESENTATION SETUP", cid, origin_ref=f"demo_presentation/{e['file']}",
                              store="copy", source_name=name, queue_examination=(e["modality"] == "CCTV"),
                              actor=ACTOR, audit_details="File: {name}, ID: {device_id}, SHA-256: {sha256} "
                                                         "(presentation setup)")
        if res.status == "registered":
            rec["registered"].append(f"{res.source['camera_id']} {name}")
        elif res.status == "duplicate" and res.linkable:
            lk = link_existing_evidence(e["sha256"], cid, source_name=name, actor=ACTOR.replace(" (self-declared)", ""),
                                        reason="presentation setup: file already registered in another investigation")
            (rec["linked"] if lk.status == "linked" else rec["errors"]).append(f"{name}: {lk.message}")
        elif res.status == "duplicate":
            rec["already"].append(name)
        else:
            rec["errors"].append(f"{name}: {res.status} {res.message}")

    # Scenario recording start times (only where none is set: never overwrites an investigator's value).
    keyed = {e.get("key"): e for e in man["files"] if e.get("key")}
    for key, (start, location) in SC.RECORDED_START.items():
        e = keyed.get(key)
        case = title_to_case.get(e.get("case")) if e else None
        src = _src_by_sha(case["investigation_id"], e["sha256"]) if case else None
        if src and not (src.get("recorded_start") or "").strip():
            db_manager.update_source_metadata(src["source_id"], location=location, recorded_start=start)

    # FIND: footage into the HOME library, reference photos into the reference-image store (once, by SHA-256;
    # find_footage has no hash column, so the stored files themselves are hashed).
    from services.gatekeeper.gatekeeper import compute_sha256

    def _sha(p) -> str:
        try:
            return compute_sha256(Path(p)) if Path(p).is_file() else ""
        except OSError:
            return ""

    have = {_sha(f.get("file_path")) for f in db_manager.get_find_footage("HOME")}
    for e in man["files"]:
        if e.get("role") == "FIND_FOOTAGE":
            if e["sha256"] in have:
                out["find"].append(f"already: {Path(e['file']).name}")
                continue
            path = ROOT / e["file"]
            label = f"{e['case']} - {path.name}"
            res = ingest_evidence(
                path, "CCTV", "FIND HOME upload", unassigned=True, store="copy", target_dir=Path(config.FIND_HOME_DIR),
                origin_ref=f"demo_presentation/{e['file']}", actor=ACTOR,
                register_unassigned=lambda info, _l=label: db_manager.save_find_footage(
                    "HOME", _l, str(info["path"]), round(info["size_bytes"] / 1024 ** 2, 2),
                    duration_sec=_duration(info["path"])),
                record_id_key="footage_id")
            out["find"].append(f"{res.status}: {label} ({(res.record or {}).get('footage_id', '')})")
        elif e.get("role") == "FIND_REFERENCE_PHOTO":
            dst_dir = Path(config.FIND_REF_IMAGES_DIR)
            name = Path(e["file"]).name
            hit = next((p for p in (dst_dir / name, dst_dir / f"{e['sha256'][:12]}_{name}")
                        if _sha(p) == e["sha256"]), None)
            if hit:
                out["find"].append(f"already: reference {hit.name}")
                continue
            res = ingest_evidence(ROOT / e["file"], "Photo", "FIND reference image", unassigned=True, store="copy",
                                  target_dir=dst_dir, origin_ref=f"demo_presentation/{e['file']}", actor=ACTOR)
            out["find"].append(f"{res.status}: reference {Path(res.stored_path).name if res.stored_path else ''}")
    # Backfill the duration of this setup's own FIND rows if an earlier run stored 0 (display only).
    rows = [f for f in db_manager.get_find_footage("HOME")
            if str(f.get("filename", "")).startswith(("Missing Keys - ", "Missing Wallet - "))
            and not float(f.get("duration_sec") or 0)]
    if rows:
        with db_manager.get_db_connection() as conn:
            for f in rows:
                conn.execute("UPDATE find_footage SET duration_sec = ? WHERE footage_id = ?",
                             (_duration(f["file_path"]), f["footage_id"]))
    return out


if __name__ == "__main__":
    print(json.dumps(seed(), indent=1))
