"""Investigative call analysis: one ordered, audited workflow over ONE registered recording of a case.

Order (each step recorded in ``processing`` with its outcome and method):
  1. case scope (the recording must belong to the investigation);
  2. Gatekeeper ``authorize_operation(..., "CALL_ANALYSIS")`` (lifecycle, quarantine, SHA-256);
  3. hash check of the original against the registered SHA-256 (repeated at the end: original unchanged);
  4. channel analysis (``channel_analysis``; no downmix);
  5. transcription with the existing Whisper transcriber: per channel when the channels carry separate
     activity (dual-channel call layout), otherwise mono; existing transcript rows of the same kind are reused
     unless ``retranscribe``; language identification and English translation are as Whisper produced them;
  6. anonymous speaker turns (``speaker_segments``; channel labels or baseline clustering);
  7. entities, topics, statements, co-reference and repeated entities (``conversation_intel``, rules only);
  8. a timestamped summary composed ONLY from those findings by fixed templates (no language model): every
     line cites the transcript segments it comes from.
The derived report is written to ``<outputs>/call_analysis/<source_id>_<YYYYmmdd_HHMMSS>.json`` and an audit entry
is logged. The original recording is only read.
"""
from __future__ import annotations

import hashlib
import json
import os
import time
from datetime import datetime
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional

VERSION = "aud-call-1"
LIMITATIONS = [
    "Transcripts, language identification and translations are Whisper (tiny unless another size is installed) output "
    "and can be wrong, including text heard over silence or noise; listen to the cited times before relying on any line.",
    "Speaker labels are anonymous turns within this recording from a baseline method (or recording channels); they "
    "never identify a person and have not been validated on labelled recordings.",
    "Entities, topics and statements come from fixed rules and word lists, not a trained language model; many items "
    "are missed and some are wrong. A name heard is not a person identified.",
    "The summary is assembled from the findings by templates; it adds nothing that is not in the cited segments and "
    "does not assess truthfulness, intent or guilt.",
    "Machine translation is derived text; the original-language transcript is kept next to it.",
]
UNCERTAINTY = [
    "No step produces a calibrated confidence. Whisper's mean word probability is shown per segment as reported by "
    "the model (uncalibrated); speaker labels have confidence null.",
    "Speaker turn boundaries can be off by about one analysis window (0.75 s); overlapping speech is not resolved.",
    "Relative time words ('tomorrow', 'tonight') depend on when the recording was made, which the audio does not establish.",
]


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while chunk := f.read(1024 * 1024):
            h.update(chunk)
    return h.hexdigest()


def _fmt(sec: Optional[float]) -> str:
    if sec is None:
        return "--:--"
    return f"{int(sec // 60):02d}:{sec % 60:05.2f}"


def reports_dir(output_dir: Optional[Path] = None) -> Path:
    from core import config

    return Path(output_dir or config.OUTPUT_DIR) / "call_analysis"


def list_reports(source_id: Optional[str] = None, case_id: Optional[str] = None,
                 output_dir: Optional[Path] = None) -> List[Path]:
    """Saved reports, newest first; filtered by recording and/or investigation (read from each file)."""
    folder = reports_dir(output_dir)
    if not folder.is_dir():
        return []
    out = []
    pattern = f"{source_id}_*.json" if source_id else "*.json"
    for p in sorted(folder.glob(pattern), key=lambda p: (p.stat().st_mtime, p.name), reverse=True):
        if case_id:
            try:
                if json.loads(p.read_text(encoding="utf-8")).get("case_id") != case_id:
                    continue
            except (OSError, ValueError):
                continue
        out.append(p)
    return out


def read_report(path: str | Path) -> Optional[Dict[str, Any]]:
    try:
        return json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None


def _ref(seg: Dict[str, Any]) -> Dict[str, Any]:
    return {"observation_id": seg.get("observation_id"), "start": seg.get("start"), "end": seg.get("end"),
            "timestamp": f"{_fmt(seg.get('start'))}-{_fmt(seg.get('end'))}"}


def compose_summary(segments: List[Dict[str, Any]], speakers: Optional[Dict[str, Any]], intel: Dict[str, Any],
                    source_name: str) -> List[Dict[str, Any]]:
    """Template lines built only from extracted findings; each line has the segment references it cites."""
    lines: List[Dict[str, Any]] = []
    if not segments:
        return [{"text": f"No speech segments were transcribed in {source_name}; nothing to summarise.", "refs": []}]
    langs: Dict[str, int] = {}
    for s in segments:
        langs[s.get("language") or "unknown"] = langs.get(s.get("language") or "unknown", 0) + 1
    first, last = segments[0], segments[-1]
    lines.append({"text": f"{source_name}: {len(segments)} transcript segment(s) from {_fmt(first['start'])} to "
                          f"{_fmt(last['end'])}; language(s) detected by Whisper: "
                          + ", ".join(f"{k} ({v} segment(s))" for k, v in sorted(langs.items(), key=lambda kv: -kv[1])) + ".",
                  "refs": [_ref(first), _ref(last)]})
    if speakers and speakers.get("speakers"):
        parts = []
        refs = []
        for sp in speakers["speakers"]:
            segs = [s for s in speakers["segments"] if s["speaker"] == sp["label"]]
            parts.append(f"{sp['label']} {sp['total_s']} s in {len(segs)} turn(s)")
            refs += [{"observation_id": None, "start": s["start"], "end": s["end"],
                      "timestamp": f"{_fmt(s['start'])}-{_fmt(s['end'])}"} for s in segs[:2]]
        lines.append({"text": f"Anonymous speaker labels ({speakers['mode']} method, unvalidated): " + "; ".join(parts)
                              + ". Labels do not identify anyone.", "refs": refs})
    for st in intel.get("statements", [])[:5]:
        who = f"{st['speaker']}: " if st.get("speaker") else ""
        cues = ", ".join(c["category"] for c in st.get("cues", [])) or "none"
        lines.append({"text": f"[{_fmt(st['start'])}-{_fmt(st['end'])}] {who}\"{st['excerpt']}\" (cue phrases: {cues}; "
                              f"entities: {', '.join(st.get('entity_kinds') or []) or 'none'}).",
                      "refs": [_ref(st)]})
    by_kind: Dict[str, List[Dict[str, Any]]] = {}
    for e in intel.get("entities", []):
        by_kind.setdefault(e["kind"], []).append(e)
    for kind, items in sorted(by_kind.items()):
        seen, shown = set(), []
        for e in items:
            if e["value"].lower() in seen:
                continue
            seen.add(e["value"].lower())
            shown.append(e)
        lines.append({"text": f"{kind}: " + "; ".join(f"'{e['value']}' [{_fmt(e['start'])}]" for e in shown[:8])
                              + (f" and {len(shown) - 8} more" if len(shown) > 8 else "") + ".",
                      "refs": [_ref(e) for e in shown[:8]]})
    for r in intel.get("repeated_entities", [])[:8]:
        others = [o for o in r["occurrences"]]
        lines.append({"text": f"'{r['value']}' ({r['kind']}) is heard in {len(r['sources'])} recordings of this case: "
                              + "; ".join(f"{o['recording']} [{_fmt(o['start'])}]" for o in others[:6])
                              + ". A shared mention is a lead to listen to, not a link.",
                      "refs": [_ref(o) for o in others[:6]]})
    terms = intel.get("topics", {}).get("frequent_terms", [])[:5]
    if terms:
        lines.append({"text": "Frequent words/phrases (counts, not a topic model): "
                              + ", ".join(f"'{t['term']}' x{t['count']}" for t in terms) + ".",
                      "refs": [{"observation_id": None, "start": None, "end": None, "timestamp": w}
                               for t in terms for w in t["segments"][:1]]})
    if not intel.get("statements") and not intel.get("entities"):
        lines.append({"text": "No statement matched the cue rules and no entity pattern matched.", "refs": []})
    return lines


def _rows_for_source(case_id: str, source_id: str) -> List[Dict[str, Any]]:
    from storage import db_manager

    df = db_manager.get_all_observations_df(modality="Audio", investigation_id=case_id)
    if df is None or df.empty:
        return []
    return [r for r in df.to_dict(orient="records") if str(r.get("Source ID")) == str(source_id)]


def run_call_analysis(source_id: str, case_id: str, model_size: str = "tiny", device: str = "cpu",
                      vocabulary: Optional[List[str]] = None, retranscribe: bool = False, vad: str = "silero",
                      progress: Optional[Callable[[str, float], None]] = None,
                      output_dir: Optional[Path] = None) -> Dict[str, Any]:
    """Run the ordered workflow on one recording of ``case_id`` and save the report (see module docstring)."""
    from services.audio import channel_analysis as CH
    from services.audio import conversation_intel as CI
    from services.audio import speaker_segments as SS
    from services.audio import whisper_transcriber as WT
    from services.gatekeeper import authorize_operation
    from storage import db_manager

    def say(msg: str, frac: float) -> None:
        if progress:
            progress(msg, frac)

    processing: List[Dict[str, Any]] = []

    def step(name: str, t0: float, status: str, detail: str, method: str = "") -> None:
        processing.append({"step": name, "status": status, "detail": detail, "method": method,
                           "seconds": round(time.time() - t0, 2)})

    t = time.time()
    say("Checking case scope and Gatekeeper...", 0.02)
    src = db_manager.assert_source_in_case(source_id, case_id)
    if src.get("modality") not in ("Audio", "CCTV"):
        raise ValueError(f"{source_id} is {src.get('modality')} evidence, not a recording with sound.")
    step("case scope", t, "done", f"{source_id} belongs to {case_id}")
    t = time.time()
    decision = authorize_operation(source_id, "CALL_ANALYSIS", case_id=case_id)
    if not decision.allowed:
        db_manager.log_investigator_action("Call analysis blocked", "Audio", source_id,
                                           f"Gatekeeper: {decision.state}: {decision.reason}")
        raise PermissionError(f"Gatekeeper blocked CALL_ANALYSIS: {decision.reason}")
    step("gatekeeper", t, "done", f"authorised (state {decision.state})", "authorize_operation CALL_ANALYSIS")

    t = time.time()
    original = Path(src["file_path"])
    registered = str(src.get("sha256_hash") or "").lower()
    sha_before = _sha256(original)
    if registered and registered != sha_before:
        raise PermissionError("The recording's SHA-256 no longer matches the registered hash; analysis refused.")
    step("hash check", t, "done", f"SHA-256 {sha_before[:16]}... "
         + ("matches the registered hash" if registered else "(no registered hash to compare)"), "SHA-256")

    t = time.time()
    say("Analysing channels...", 0.1)
    try:
        channels = CH.analyse_channels(str(original))
        chans = SS.separated_channels(channels)
        step("channel analysis", t, "done", f"{channels.get('channels', 0)} channel(s); "
             + ("separate activity on channels " + ", ".join(map(str, chans)) if chans else "no channel separation"),
             "PyAV per-channel decode, no downmix")
    except Exception as exc:
        channels, chans = None, []
        step("channel analysis", t, "failed", f"{type(exc).__name__}: {exc}")

    # ---- transcription
    t = time.time()
    mode = "per-channel" if chans else "mono"
    existing = _rows_for_source(case_id, source_id)
    wanted = [r for r in existing if str(r.get("Observation") or "").startswith("[Channel")] if chans else \
        [r for r in existing if not str(r.get("Observation") or "").startswith("[Channel")]
    model = WT.model_in_use(model_size)
    playback = str(original) if src["modality"] == "Audio" else None
    if wanted and not retranscribe:
        rows = wanted
        step("transcription", t, "reused", f"{len(rows)} existing {mode} transcript segment(s) of this recording",
             "Whisper (earlier run)")
    else:
        rows = []
        terms = WT.clean_vocabulary(vocabulary)
        if chans:
            for i, ch in enumerate(chans):
                say(f"Transcribing channel {ch}...", 0.2 + 0.4 * i / len(chans))
                der = CH.extract_channel_wav(str(original), ch, Path(WT.AUDIO_EVIDENCE_DIR) / "channels", source_id)
                got = WT.transcribe_and_translate_audio(
                    audio_file_path=der["path"], source_id=source_id, source_name=f"{src['source_name']} (channel {ch})",
                    camera_id=src["camera_id"], model_size=model_size, device=device, vocabulary=terms, channel=ch)
                db_manager.assert_source_in_case(source_id, case_id)
                db_manager.save_observations_batch(got, investigation_id=case_id)
                db_manager.log_investigator_action(
                    "Ran speech transcription", "Audio", source_id,
                    f"channel {ch}: {len(got)} segment(s), model {model}; derivative {der['derivative']} "
                    f"(SHA-256 {der['derivative_sha256'][:16]}), original unchanged (call analysis)")
                rows += got
        else:
            say("Transcribing...", 0.3)
            if src["modality"] == "CCTV":
                from services.media import media_processor

                playback = media_processor.extract_audio_from_cctv(str(original))
                if not playback:
                    raise ValueError(f"{src['source_name']} has no audio track.")
            rows = WT.transcribe_and_translate_audio(
                audio_file_path=playback, source_id=source_id, source_name=src["source_name"],
                camera_id=src["camera_id"], model_size=model_size, device=device, vocabulary=terms)
            db_manager.assert_source_in_case(source_id, case_id)
            db_manager.save_observations_batch(rows, investigation_id=case_id)
            db_manager.log_investigator_action("Ran speech transcription", "Audio", source_id,
                                               f"{len(rows)} segment(s), model {model} (call analysis)")
        if src["modality"] == "Audio":
            db_manager.set_processing_status(source_id, "Processed", investigation_id=case_id)
        step("transcription", t, "done", f"{len(rows)} {mode} segment(s); translation produced by Whisper for "
             "non-English speech", f"faster-whisper {model}, VAD filter, word timestamps")

    # ---- speakers
    t = time.time()
    say("Finding anonymous speaker turns...", 0.65)
    try:
        speakers = SS.segment_recording(source_id, original, case_id=case_id, channel_report=channels, vad=vad,
                                        check_gatekeeper=False, output_dir=output_dir)
        step("speaker segmentation", t, "done", f"{len(speakers['speakers'])} label(s), {len(speakers['segments'])} "
             f"turn(s), mode {speakers['mode']}; saved {Path(speakers['path']).name}", speakers["method"])
    except Exception as exc:
        speakers = None
        step("speaker segmentation", t, "failed", f"{type(exc).__name__}: {exc}")

    # ---- conversation intelligence over the case's transcripts (this recording in focus)
    t = time.time()
    say("Extracting entities, topics and statements...", 0.8)
    for r in rows:
        r.setdefault("Modality", "Audio")
    mine = CI.segments_from_observations(rows)
    for s in mine:
        s["speaker"] = SS.speaker_at(speakers, s["start"] or 0.0, s["end"] or 0.0, s.get("channel"))
    mine_ids = {s["observation_id"] for s in mine}
    from storage import db_manager as _db

    case_df = _db.get_all_observations_df(modality="Audio", investigation_id=case_id)
    others = [] if case_df is None or case_df.empty else [
        s for s in CI.segments_from_observations(case_df.to_dict(orient="records"))
        if s["source_id"] != source_id and s["observation_id"] not in mine_ids]
    vocab = WT.clean_vocabulary(list(vocabulary or []) + WT.read_vocabulary(source_id))
    intel = CI.analyse_conversation(mine + others, vocabulary=vocab, focus_source_id=source_id)
    step("conversation intelligence", t, "done",
         f"{len(intel['entities'])} entity finding(s), {len(intel['statements'])} statement(s), "
         f"{len(intel['coreferences'])} co-reference(s), {len(intel['repeated_entities'])} repeated across the case "
         f"({len(others)} segment(s) of other recordings compared)", f"rules and word lists ({CI.VERSION})")

    t = time.time()
    summary = compose_summary(mine, speakers, intel, src["source_name"])
    step("summary", t, "done", f"{len(summary)} line(s) from extracted findings", "fixed templates; no language model")

    sha_after = _sha256(original)
    created = datetime.now()
    folder = reports_dir(output_dir)
    folder.mkdir(parents=True, exist_ok=True)
    out = folder / f"{source_id}_{created.strftime('%Y%m%d_%H%M%S')}.json"
    n = 1
    while out.exists():
        n += 1
        out = folder / f"{source_id}_{created.strftime('%Y%m%d_%H%M%S')}_{n}.json"
    languages: Dict[str, Dict[str, Any]] = {}
    for r in rows:
        lang = str(r.get("Detected Language") or "unknown")
        entry = languages.setdefault(lang, {"language": lang, "segments": 0, "probability": r.get("Language Probability")})
        entry["segments"] += 1
    report = {
        "report_type": "investigative_call_analysis", "version": VERSION, "source_id": source_id, "case_id": case_id,
        "source_name": src["source_name"], "camera_id": src.get("camera_id"), "modality": src["modality"],
        "created_at": created.isoformat(timespec="seconds"), "playback_path": playback,
        "original": {"file": original.name, "sha256_registered": registered or None, "sha256_before": sha_before,
                     "sha256_after": sha_after, "unchanged": sha_before == sha_after,
                     "hash_matches_registered": (registered == sha_before) if registered else None},
        "gatekeeper": {"allowed": True, "state": decision.state, "reason": decision.reason},
        "processing": processing, "channels": channels,
        "transcription": {"mode": mode, "model": model, "reused": bool(wanted and not retranscribe),
                          "languages": list(languages.values()),
                          "segments": [{**{k: s[k] for k in ("observation_id", "start", "end", "timestamp", "channel",
                                                               "speaker", "language", "original", "translation")},
                                        "confidence": next((r.get("Confidence") for r in rows
                                                            if str(r.get("Observation ID")) == s["observation_id"]), None)}
                                       for s in mine]},
        "speakers": None if speakers is None else {
            "path": speakers.get("path"), "mode": speakers["mode"], "method": speakers["method"],
            "version": speakers["version"], "sha256": speakers["sha256"], "segments": speakers["segments"],
            "speakers": [{k: v for k, v in sp.items() if k != "mean_embedding"} for sp in speakers["speakers"]],
            "limitations": speakers["limitations"]},
        "intel": intel, "summary": summary, "uncertainty": UNCERTAINTY,
        "limitations": LIMITATIONS,
    }
    tmp = out.with_name(out.name + ".tmp")
    tmp.write_text(json.dumps(report, indent=1, default=str), encoding="utf-8")
    os.replace(tmp, out)
    report["path"] = str(out)
    db_manager.log_investigator_action(
        "Ran investigative call analysis", "Audio", source_id,
        f"report {out.name}; {len(mine)} segment(s) ({mode}, {'reused' if report['transcription']['reused'] else 'new'} "
        f"transcript); speakers: {len(speakers['speakers']) if speakers else 'failed'}; "
        f"{len(intel['entities'])} entity finding(s), {len(intel['statements'])} statement(s); original "
        f"{'unchanged' if sha_before == sha_after else 'CHANGED'} (SHA-256 {sha_after[:16]})")
    say("Done.", 1.0)
    return report
