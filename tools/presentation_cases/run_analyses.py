"""Run the real TRACE-AI analyses on the presentation cases and record what they actually returned.

usage:  .venv\\Scripts\\python.exe tools\\presentation_cases\\run_analyses.py [--force] [--out PATH]
        (set TRACE_AI_MASTER_DB / TRACE_AI_UPLOAD_DIR / TRACE_AI_OUTPUT_DIR to run against an isolated copy)

Every step calls the same service the UI calls (Gatekeeper-checked where the UI is). Nothing here writes a
result by hand: the JSON file only copies what each service returned or stored. A step already recorded in the
results file is skipped unless --force (so re-running does not repeat examinations or custody entries).
Run seed_cases.py first.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
import traceback
from datetime import datetime
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parent.parent
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(HERE))
import scenario as SC  # noqa: E402

ROOT = REPO / "demo_presentation"
ACTOR = "Presentation setup (self-declared)"


def _brief(obj, depth=0):
    """Compact copy of a service result: scalars, short lists, nested dicts to depth 3."""
    if isinstance(obj, dict):
        if depth > 3:
            return "{...}"
        return {str(k): _brief(v, depth + 1) for k, v in list(obj.items())[:40]
                if not str(k).startswith("_") and k not in ("frames", "samples", "waveform", "raw", "spectrogram")}
    if isinstance(obj, (list, tuple)):
        items = [_brief(v, depth + 1) for v in list(obj)[:12]]
        return items + ([f"... {len(obj) - 12} more"] if len(obj) > 12 else [])
    if isinstance(obj, float):
        return round(obj, 4)
    if isinstance(obj, (str, int, bool)) or obj is None:
        return obj if not isinstance(obj, str) or len(obj) < 600 else obj[:600] + "..."
    return str(obj)[:300]


class Runner:
    def __init__(self, out: Path, force: bool):
        self.out, self.force = out, force
        self.res = json.loads(out.read_text(encoding="utf-8")) if out.is_file() and not force else {}
        self.res.setdefault("steps", {})

    def step(self, key: str, fn):
        if key in self.res["steps"] and self.res["steps"][key].get("ok"):
            print(f"skip  {key} (already recorded)")
            return self.res["steps"][key].get("result")
        t0 = time.time()
        print(f"run   {key} ...", flush=True)
        try:
            r = fn()
            rec = {"ok": True, "result": _brief(r)}
        except Exception as exc:  # recorded as a failure, never hidden
            rec = {"ok": False, "error": f"{type(exc).__name__}: {exc}", "trace": traceback.format_exc()[-1500:]}
            r = None
        rec["seconds"] = round(time.time() - t0, 1)
        rec["at"] = datetime.now().isoformat(timespec="seconds")
        self.res["steps"][key] = rec
        print(f"      {'ok' if rec['ok'] else 'FAILED ' + rec['error']} ({rec['seconds']} s)", flush=True)
        self.save()
        return r

    def save(self):
        self.out.write_text(json.dumps(self.res, indent=1, default=str), encoding="utf-8")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--out", default=str(ROOT / "ACTUAL_RESULTS.json"))
    ap.add_argument("--only", default="", help="comma-separated step prefixes")
    a = ap.parse_args()

    from core import config
    from storage import db_manager, forensic_store

    db_manager.init_database()
    R = Runner(Path(a.out), a.force)
    R.res["db"] = str(config.MASTER_DB_PATH)
    only = [p for p in a.only.split(",") if p]

    def want(k):
        return not only or any(k.startswith(p) for p in only)

    for key, c in SC.CASES.items():
        cid = c["investigation_id"]
        srcs = {s["source_name"]: s for s in db_manager.get_sources_for_case(cid, exclude_test=False)}
        if not srcs:
            print(f"{cid}: no sources - run seed_cases.py first")
            continue

        def sid(fragment):
            return next(s for n, s in srcs.items() if fragment in n)

        cctv = [s for s in srcs.values() if s["modality"] == "CCTV"]

        # 1. Intake video forensic examination (queued at registration) - read its stored outcome.
        if want(f"{key}.video_exam"):
            def _exams():
                out = {}
                for s in cctv:
                    ex = forensic_store.latest_for_hash(s["sha256_hash"])
                    if not ex:
                        out[s["source_name"]] = "no examination found"
                        continue
                    out[s["source_name"]] = {
                        "exam_id": ex["exam_id"], "status": ex["status"], "assessment": ex.get("assessment"),
                        "reason": ex.get("assessment_reason"), "findings_count": ex.get("findings_count"),
                        "sha256_verified": ex.get("sha256_verified"),
                        "tests": [(t.get("test_key"), t.get("status"), (t.get("summary") or "")[:160])
                                  for t in forensic_store.get_tests(ex["exam_id"])]}
                return out
            R.step(f"{key}.video_exam", _exams)

        # 2. CCTV detection + ByteTrack (the CCTV Analysis page's background job).
        if want(f"{key}.cctv_detection"):
            def _detect():
                from services.detection import cctv_jobs
                job = cctv_jobs.submit_analysis(cid, [s["source_id"] for s in cctv], conf_threshold=0.35,
                                                frame_interval_sec=1.0, tracker="bytetrack")
                cctv_jobs.drain(timeout=1800)
                jobs = [j for j in cctv_jobs.list_jobs(cid) if j.get("job_id") == job]
                obs = db_manager.get_all_observations_df(investigation_id=cid)
                per = obs.groupby(["Source ID", "Object"]).size().to_dict() if not obs.empty else {}
                return {"job": jobs[0] if jobs else job,
                        "observations_by_source_and_class": {f"{k[0]} {k[1]}": v for k, v in per.items()}}
            R.step(f"{key}.cctv_detection", _detect)

        # 3. Speech transcription of the (SYNTHETIC) voice recordings - Audio Analysis page path.
        if want(f"{key}.transcription"):
            def _transcribe():
                from services.audio import whisper_transcriber as WT
                out = {}
                for s in srcs.values():
                    if s["modality"] != "Audio" or "SYNTHETIC" not in s["source_name"]:
                        continue
                    db_manager.assert_source_in_case(s["source_id"], cid)
                    rows = WT.transcribe_and_translate_audio(
                        audio_file_path=s["file_path"], source_id=s["source_id"], source_name=s["source_name"],
                        camera_id=s["camera_id"], model_size=config.WHISPER_DEFAULT_MODEL, device=config.WHISPER_DEVICE)
                    db_manager.save_observations_batch(rows, investigation_id=cid)
                    db_manager.set_processing_status(s["source_id"], "Processed", investigation_id=cid)
                    db_manager.log_investigator_action("Ran speech transcription", "Audio", s["source_id"],
                                                       f"{len(rows)} segment(s), presentation setup")
                    out[s["source_name"]] = {"model": WT.model_in_use(config.WHISPER_DEFAULT_MODEL),
                                             "segments": len(rows),
                                             "text": " ".join(str(r.get("Observation") or r.get("Transcript") or "")
                                                              for r in rows)[:900]}
                return out
            R.step(f"{key}.transcription", _transcribe)

        # 4. Unified Forensics (Forensic Integrity page) on every Photo and Audio exhibit.
        if want(f"{key}.unified"):
            from services.forensics.unified_orchestrator import run_unified_forensic_examination
            for s in sorted(srcs.values(), key=lambda s: s["camera_id"]):
                if s["modality"] in ("Photo", "Audio"):
                    R.step(f"{key}.unified.{s['camera_id']}",
                           lambda s=s: {"source": s["source_name"],
                                        **run_unified_forensic_examination(s["source_id"], actor=ACTOR)})

        # 5. Audio integrity examination: original alone, altered against its original (Audio Forensics page).
        if want(f"{key}.audio_exam"):
            from services.forensics.audio_examination import examine_audio
            orig, alt = sid("SYNTHETIC_ORIGINAL"), sid("SYNTHETIC_ALTERED")
            R.step(f"{key}.audio_exam.original", lambda: examine_audio(orig["source_id"], cid, actor=ACTOR))
            R.step(f"{key}.audio_exam.altered_vs_original",
                   lambda: examine_audio(alt["source_id"], cid, reference_source_id=orig["source_id"], actor=ACTOR))

        # 6. CCTV upload-integrity options on the altered recording (Evidence Upload / integrity workflow).
        if want(f"{key}.integrity"):
            from services.upload_integrity.advanced_source_integrity import run_advanced_source_integrity
            from services.upload_integrity.digital_forensics_workflow import run_digital_forensics_workflow
            from services.upload_integrity.standard_export_check import run_standard_export_integrity_check
            prefix = "JST_CAM01_lobby_counter" if key == "JST" else "RB_CAM12_living_room"
            orig, alt = sid(prefix + "_ORIGINAL"), sid(prefix + "_ALTERED")
            R.step(f"{key}.integrity.A_standard_export_altered", lambda: run_standard_export_integrity_check(
                alt["source_id"], cid, reference_source_id=orig["source_id"], actor=ACTOR))
            R.step(f"{key}.integrity.B_df_workflow_altered", lambda: run_digital_forensics_workflow(
                alt["source_id"], cid, actor=ACTOR))
            R.step(f"{key}.integrity.B_df_workflow_original", lambda: run_digital_forensics_workflow(
                orig["source_id"], cid, actor=ACTOR))
            R.step(f"{key}.integrity.C_mode3_altered_vs_original", lambda: run_advanced_source_integrity(
                alt["source_id"], cid, mode="original_recording_comparison", original_source_id=orig["source_id"],
                actor=ACTOR))

        # 7. Photo object detection on scene stills (Image Evidence page path).
        if want(f"{key}.photo_detection"):
            def _photo():
                from services.detection import yolo_detector
                from services.gatekeeper import gatekeeper
                out = {}
                for s in srcs.values():
                    if s["modality"] != "Photo" or "_DOC" in s["source_name"]:
                        continue
                    dec = gatekeeper.authorize_operation(s["source_id"], "OBJECT_DETECTION", case_id=cid)
                    if not dec.allowed:
                        out[s["source_name"]] = f"Gatekeeper refused: {dec.reason}"
                        continue
                    det, _, _ = yolo_detector.run_photo_detection(
                        image_path=s["file_path"], photo_id=s["source_id"], source_name=s["source_name"],
                        camera_id=s["camera_id"], conf_threshold=0.35)
                    db_manager.save_observations_batch(det, investigation_id=cid)
                    db_manager.set_processing_status(s["source_id"], "Processed", investigation_id=cid)
                    out[s["source_name"]] = [(d.get("Object"), d.get("Confidence")) for d in det]
                return out
            R.step(f"{key}.photo_detection", _photo)

        # 8. Document artefacts: the statement images, with the investigator's transcription (OCR not installed).
        if want(f"{key}.documents"):
            from services.forensics.document_forensics import process_document_artifact
            for s in srcs.values():
                if s["modality"] == "Photo" and "_DOC" in s["source_name"]:
                    txt = ROOT / c["folder"] / "05_WRITTEN" / s["source_name"].replace(".png", ".txt")
                    R.step(f"{key}.documents.{s['camera_id']}", lambda s=s, txt=txt: process_document_artifact(
                        s["file_path"], s["source_id"],
                        ocr_text_override=txt.read_text(encoding="utf-8") if txt.is_file() else None,
                        investigation_id=cid))

        # 9. Evidence graph (case-scoped) and 10. PDF report (Reports page path).
        if want(f"{key}.graph"):
            def _graph():
                from services.evidence_graph.engine import build_evidence_graph, load_case_data
                g = build_evidence_graph(load_case_data(investigation_id=cid))
                return {**g.summary(), "contradictions": len(g.contradictions),
                        "broken_references": g.broken_references[:5]}
            R.step(f"{key}.graph", _graph)
        if want(f"{key}.report"):
            def _report():
                from services.evidence_graph.engine import build_evidence_graph, load_case_data
                from services.reports import report_generator
                from ui import case_scope
                p = report_generator.generate_pdf_report(
                    case_title=c["title"], case_id=cid, investigator_name=ACTOR,
                    sources=case_scope.sources(cid), observations_df=case_scope.observations(cid),
                    events_df=case_scope.events(cid), audit_logs_df=case_scope.audit_trail(cid),
                    notes="Fictional demonstration case. See demo_presentation/README.md for sources.",
                    evidence_graph=build_evidence_graph(load_case_data(investigation_id=cid)),
                    audit_scope_note=case_scope.AUDIT_SCOPE_NOTE, report_ref=f"{cid}-PRESENTATION")
                return {"pdf": p, "bytes": Path(p).stat().st_size}
            R.step(f"{key}.report", _report)

    # 11. FIND searches (HOME library, the FIND page's background search).
    if want("FIND"):
        from services.find import finder_engine as FE
        foot = {f["filename"]: f for f in db_manager.get_find_footage("HOME")}
        ref_dir = Path(config.FIND_REF_IMAGES_DIR)
        plan = [
            ("FIND.MW.wallet_exact", "Missing Wallet", "MW_footage", "wallet", "MW_reference_photo_wallet.jpg", False),
            ("FIND.MW.wallet_proxy_with_reference", "Missing Wallet", "MW_footage", "wallet",
             "MW_reference_photo_wallet.jpg", True),
            ("FIND.MK.keys_exact", "Missing Keys", "MK_footage", "keys", "MK_reference_photo_keys.jpg", False),
            ("FIND.MK.keys_proxy_with_reference", "Missing Keys", "MK_footage", "keys", "MK_reference_photo_keys.jpg",
             True),
        ]
        for k, title, frag, query, ref, proxy in plan:
            f = next((v for n, v in foot.items() if n.startswith(title) and frag in n), None)

            def _find(f=f, query=query, ref=ref, proxy=proxy):
                if not f:
                    raise RuntimeError("FIND footage not registered - run seed_cases.py first")
                sid_ = FE.submit_find_search(
                    video_path=f["file_path"], source_video_id=f["footage_id"], camera_id=f.get("camera_id") or "CAM-01",
                    search_query=query, environment="HOME", reference_image_path=str(ref_dir / ref),
                    footage_id=f["footage_id"], expected_filename=f["filename"], enforce_integrity=True,
                    allow_proxy=proxy)
                FE.drain(timeout=1800)
                st = FE.get_find_job_status(sid_) or {}
                return {"search_id": sid_, "status": st}
            R.step(k, _find)

    R.res["finished_at"] = datetime.now().isoformat(timespec="seconds")
    R.save()
    bad = [k for k, v in R.res["steps"].items() if not v.get("ok")]
    print(f"\n{len(R.res['steps'])} steps recorded, {len(bad)} failed: {bad}")


if __name__ == "__main__":
    main()
