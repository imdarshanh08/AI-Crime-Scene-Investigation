"""Evidence intake: store an uploaded file, hash it, validate it and register it.

The original upload is written once to uploads/ under its SHA-256 prefix and never
modified afterwards; all derived artefacts (frames, annotated video, WAV) go to
outputs/. Identical files (same SHA-256) are recognised and not registered twice.

``ingest_evidence`` is the one shared intake step used by every upload route
(INVESTIGATE upload, Settings sample loader, FIND footage and reference image, PROTECT
simulation upload). ``register_upload`` is kept, unchanged in signature and result, as a
thin wrapper over it.
"""

from __future__ import annotations

import shutil
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional

from core.config import UPLOAD_DIR, get_logger
from services.media import media_processor
from storage import db_manager

log = get_logger("intake")

ID_PREFIX = {"CCTV": "CAM", "Photo": "PHOTO", "Audio": "AUDIO"}


@dataclass
class IntakeResult:
    status: str                 # "registered" | "duplicate" | "invalid" | "error"
    message: str
    source: Optional[Dict[str, Any]] = None
    exam_id: Optional[str] = None   # forensic examination queued for this video
    linkable: bool = False          # identical file held by another investigation: may be linked instead
    sha256: str = ""


@dataclass
class IngestResult:
    """Outcome of one ``ingest_evidence`` call.

    status: "registered" (case-bound source written), "stored" (unassigned: the caller's own table row
    written, or a stored file with no registration), "duplicate", "invalid", "hash_mismatch" or "error".
    """
    status: str
    message: str
    route: str = ""
    sha256: str = ""
    source: Optional[Dict[str, Any]] = None      # case-bound: the evidence_sources row
    record: Optional[Dict[str, Any]] = None      # unassigned: the row returned by the caller's writer
    custody_event_id: str = ""                   # INTAKE or INTAKE_REJECTED event
    exam_id: Optional[str] = None
    stored_path: str = ""
    quarantined_path: str = ""
    reason: str = ""                             # rejection reason (validation or hash)
    rejected_by: str = ""                        # "metadata" | "gatekeeper" | "hash" | ""
    error: Optional[BaseException] = None        # storage error, for callers that re-raise it
    linkable: bool = False                       # duplicate held by another case: link_existing_evidence() applies


def _queue_examination(source: Dict[str, Any], batch_id: Optional[str]) -> Optional[str]:
    """Every registered CCTV video enters the Digital Forensics examination queue."""
    try:
        from services.forensics import examination as FX

        return FX.submit_file(source["file_path"], "INVESTIGATE", source["source_id"], batch_id=batch_id,
                              expected_sha256=source.get("sha256_hash"),
                              recorded_start=source.get("recorded_start") or "")
    except Exception as exc:  # examination failure must not lose the evidence registration
        log.error("could not queue forensic examination for %s: %s", source.get("source_id"), exc)
        return None


def ensure_lifecycle(source_id: str, case_id: str, sha256: str, reason: str) -> bool:
    """Register the Gatekeeper lifecycle at intake, ONLY when none exists.

    Never resets an existing state: re-registering would turn a QUARANTINED file back into REGISTERED.
    Returns True if a lifecycle row was created.
    """
    from services.gatekeeper.gatekeeper import get_lifecycle_state, register_evidence_lifecycle

    if get_lifecycle_state(source_id) is not None:
        return False
    register_evidence_lifecycle(source_id=source_id, case_id=case_id, sha256=sha256, state="REGISTERED", reason=reason)
    return True


def record_intake(case_id: str, source_id: str, sha256: str, route: str, origin_ref: str = "",
                  actor: str = "Self-declared Investigator", action: str = "INTAKE", note: str = "") -> str:
    """Custody event saying how a file entered the case (unified intake, step 2): route and origin reference."""
    from services.gatekeeper.gatekeeper import record_custody_event

    details = f"route={route}; origin={origin_ref or '-'}; case={case_id or 'UNASSIGNED'}"
    if note:
        details += f"; {note}"
    return record_custody_event(case_id or "", source_id, f"{actor} (self-declared)", action,
                                sha256_after=sha256, details=details)


def sources_with_sha256(sha256: str) -> List[Dict[str, Any]]:
    """Read-only: every registered evidence source with exactly this full SHA-256 (any case)."""
    sha = (sha256 or "").strip().lower()
    if not sha:
        return []
    with db_manager.get_db_connection() as conn:
        rows = conn.execute("SELECT * FROM evidence_sources WHERE sha256_hash = ? ORDER BY source_id", (sha,)).fetchall()
    return [dict(r) for r in rows]


def _copy_existing_file(src: Path, target_dir: Path, sha: str) -> Dict[str, Any]:
    """Copy an existing file into ``target_dir`` under its own name, never over a different file.

    A same-named file with the same SHA-256 is reused; a different one is left untouched and the copy is
    named ``<sha12>_<name>``. The copy is re-hashed and must equal the source hash.
    """
    from services.media.safe_upload import sha256_of_file

    target_dir = Path(target_dir)
    target_dir.mkdir(parents=True, exist_ok=True)
    target = target_dir / src.name
    if target.exists() and sha256_of_file(target) != sha:
        target = target_dir / f"{sha[:12]}_{src.name}"
    wrote = False
    if not target.exists():
        shutil.copy2(src, target)
        wrote = True
    copied_sha = sha256_of_file(target)
    if copied_sha != sha:
        raise OSError(f"the stored copy {target.name} does not hash to the source SHA-256 "
                      f"({copied_sha[:12]} != {sha[:12]})")
    return {"path": target, "sha256": sha, "size_bytes": target.stat().st_size, "reused": not wrote}


def ingest_evidence(
    payload,
    modality: str,
    route: str,
    case_id: Optional[str] = None,
    origin_ref: str = "",
    *,
    unassigned: bool = False,
    store: str = "copy",
    target_dir: Optional[Path] = None,
    dest: Optional[Path] = None,
    expected_sha256: Optional[str] = None,
    registered_source_id: Optional[str] = None,
    video_metadata: Optional[bool] = None,
    validate: bool = True,
    register_unassigned: Optional[Callable[[Dict[str, Any]], Dict[str, Any]]] = None,
    record_id_key: str = "",
    unassigned_ref: str = "",
    source_name: Optional[str] = None,
    device_prefix: Optional[str] = None,
    audit_action: Optional[str] = None,
    audit_details: Optional[str] = None,
    lifecycle_reason: Optional[str] = None,
    quarantine_context: Optional[str] = None,
    queue_examination: bool = False,
    exam_context: str = "INVESTIGATE",
    is_simulation: bool = False,
    batch_id: Optional[str] = None,
    actor: str = "Self-declared Investigator",
) -> IngestResult:
    """One intake step for every route: store or reference, hash, check, validate, register, record custody.

    payload: an upload (anything with ``read``) or a path to an existing file.
      - upload: streamed to ``dest`` (exact name, never overwriting) or to ``target_dir``/uploads under
        ``<sha12>_<name>`` (an identical file already there is reused).
      - path + store="copy": hashed in place, then copied into ``target_dir`` (default uploads/); the copy
        is verified against the source hash. path + store="reference": registered where it is.
    case_id / unassigned: case-bound unless ``unassigned=True``. An empty or unknown case ID never means
      "unassigned": the call is refused before anything is stored (fail-closed).
    expected_sha256: if given and different, nothing is registered; ``escalate_hash_mismatch`` is called
      only when ``registered_source_id`` names a registered source (pass it only when the payload IS that
      source's file).
    Case-bound: duplicate check by full SHA-256 (another case's evidence is never named or examined),
      ``save_source_record`` + ``ensure_lifecycle`` + ``record_intake``.
    Unassigned (FIND, PROTECT simulation): ``register_unassigned(info)`` writes the caller's own table
      row (or, with no writer, only the file is stored, e.g. a FIND reference image) + ``record_intake``
      with an empty case. No duplicate check against case evidence.
    A rejected file that this call wrote is moved unchanged to quarantine and an INTAKE_REJECTED custody
    event is written. Originals are never modified or deleted.
    """
    from services.media.safe_upload import sha256_of_file

    is_path = isinstance(payload, (str, Path))
    name = Path(payload).name if is_path else getattr(payload, "name", "upload")
    origin = origin_ref or name
    case_id = (case_id or "").strip()
    if unassigned:
        if case_id:
            raise ValueError("ingest_evidence: an unassigned intake cannot also name a case.")
    elif not case_id or not db_manager.get_investigation(case_id):
        return IngestResult("error", f"{name}: no valid investigation is selected, so nothing was stored or registered.",
                            route=route)
    if store not in ("copy", "reference") or (store == "reference" and not is_path):
        raise ValueError("ingest_evidence: store must be 'copy', or 'reference' for an existing path.")
    want_meta = (modality == "CCTV" and not unassigned) if video_metadata is None else video_metadata
    q_context = quarantine_context or (f"{route} ({case_id})" if case_id else route)

    def _reject(path: Optional[Path], wrote: bool, sha: str, reason: str, rejected_by: str, status: str,
                message_fn: Callable[[str], str]) -> IngestResult:
        kept_name, kept_path = "", ""
        if path is not None and wrote:   # only a file this call wrote; an existing file is left where it is
            from services.media.safe_upload import quarantine_rejected

            kept = quarantine_rejected(path, reason, q_context)
            kept_name, kept_path = kept.name, str(kept)
        ev_id = ""
        try:
            ev_id = record_intake(case_id, registered_source_id or "", sha, route, origin_ref=origin, actor=actor,
                                  action="INTAKE_REJECTED",
                                  note=f"reason={reason}; quarantined={kept_name or '-'}")
        except Exception as exc:
            log.warning("INTAKE_REJECTED custody event not written for %s: %s", name, exc)
        note = f" The file was kept unchanged in quarantine as {kept_name}." if kept_name else ""
        return IngestResult(status, message_fn(note), route=route, sha256=sha, custody_event_id=ev_id,
                            stored_path=str(path) if path is not None and not kept_path else "",
                            quarantined_path=kept_path, reason=reason, rejected_by=rejected_by)

    def _hash_mismatch(path: Optional[Path], wrote: bool, sha: str) -> IngestResult:
        reason = f"SHA-256 {sha} does not match the expected {expected_sha256}"
        if registered_source_id and db_manager.get_source_by_id(registered_source_id):
            try:
                from services.gatekeeper.gatekeeper import escalate_hash_mismatch

                escalate_hash_mismatch(registered_source_id, expected_sha256 or "", sha, stage="INTAKE",
                                       case_id=case_id, reason=f"Intake ({route}) found a SHA-256 mismatch.")
            except Exception as exc:
                log.error("hash mismatch escalation failed for %s: %s", registered_source_id, exc)
        return _reject(path, wrote, sha, reason, "hash", "hash_mismatch",
                       lambda note: f"{name}: its SHA-256 does not match the expected value, so it was not "
                                    f"registered.{note}")

    def _duplicate(sha: str, short_id: str) -> Optional[IngestResult]:
        by_id = db_manager.get_source_by_id(short_id)
        if by_id and (by_id.get("sha256_hash") or "").lower() not in ("", sha):
            return IngestResult("error", f"{name}: a different file is already registered under the ID {short_id}; "
                                         "nothing was registered.", route=route, sha256=sha)
        matches = ([by_id] if by_id else []) + [s for s in sources_with_sha256(sha) if s["source_id"] != short_id]
        if not matches:
            return None
        same = [s for s in matches if s.get("investigation_id") == case_id]
        if not same:
            # Say nothing about the other case, and never examine its evidence from here. The file is not
            # registered a second time; the caller may offer link_existing_evidence() instead.
            return IngestResult("duplicate", f"{name}: this exact file (identical SHA-256) is already registered "
                                             "as evidence in another investigation, so it was not registered again. "
                                             "You can link it to this investigation instead: the same verified "
                                             "original is used, nothing is copied, and the link is recorded in this "
                                             "case's chain of custody.", route=route, sha256=sha, linkable=True)
        existing = same[0]
        exam_id = None
        if queue_examination:
            from storage import forensic_store

            prev = forensic_store.latest_for_hash(existing.get("sha256_hash") or sha)
            exam_id = prev["exam_id"] if prev else _queue_examination(existing, batch_id)
        return IngestResult("duplicate", f"{name} is already registered as {existing['camera_id']} "
                                         "in this investigation (identical SHA-256).", route=route, sha256=sha,
                            source=existing, exam_id=exam_id, stored_path=str(existing.get("file_path") or ""))

    # 1. Store (or reference) and hash.
    try:
        if is_path:
            src = Path(payload)
            sha = sha256_of_file(src)
            if expected_sha256 and sha.lower() != expected_sha256.strip().lower():
                return _hash_mismatch(None, False, sha)      # nothing written yet
            if not unassigned:
                dup = _duplicate(sha, sha[:12])
                if dup is not None:
                    return dup
            if store == "reference":
                info = {"path": src, "sha256": sha, "size_bytes": src.stat().st_size, "reused": True}
            else:
                info = _copy_existing_file(src, Path(target_dir or UPLOAD_DIR), sha)
        else:
            if dest is not None:
                from services.media.safe_upload import stream_upload_to_disk

                info = stream_upload_to_disk(payload, Path(dest))
            else:
                saved = media_processor.save_uploaded_stream(payload, Path(target_dir or UPLOAD_DIR))
                info = {"path": saved["path"], "sha256": saved["sha256"], "size_bytes": saved["size_bytes"],
                        "reused": saved["reused"]}
    except OSError as exc:
        log.error("could not store %s: %s", name, exc)
        return IngestResult("error", f"{name}: could not be stored ({exc}).", route=route, error=exc)
    path = Path(info["path"])
    sha = info["sha256"]
    wrote = not info.get("reused")
    short_id = sha[:12]

    if not is_path:
        if expected_sha256 and sha.lower() != expected_sha256.strip().lower():
            return _hash_mismatch(path, wrote, sha)
        if not unassigned:
            dup = _duplicate(sha, short_id)
            if dup is not None:
                _discard_unregistered_copy(path, wrote, sha)
                return dup

    # 2. Validate: video metadata for case-bound CCTV, then the Gatekeeper check for every modality.
    meta: Dict[str, Any] = {}
    if want_meta:
        meta = media_processor.get_video_metadata(str(path))
        if not meta["is_valid"]:
            reason = f"not a readable video ({meta['error']})"
            return _reject(path, wrote, sha, reason, "metadata", "invalid", lambda note: f"{name}: {reason}.{note}")
        meta = {k: meta[k] for k in ("duration_seconds", "fps", "total_frames", "width", "height")}
    if validate:
        from services.gatekeeper.gatekeeper import validate_evidence_file

        ok, val_reason, _ = validate_evidence_file(path, expected_modality=modality, expected_sha256=sha)
        if not ok:
            return _reject(path, wrote, sha, val_reason, "gatekeeper", "invalid",
                           lambda note: f"{name}: rejected by the Gatekeeper ({val_reason}).{note}")

    # 3a. Unassigned: the caller's own table row (or no row), then the INTAKE event with an empty case.
    if unassigned:
        record: Optional[Dict[str, Any]] = None
        ref = unassigned_ref or path.name   # with no table row, the stored file name identifies the event
        if register_unassigned is not None:
            record = dict(register_unassigned({"path": path, "sha256": sha, "size_bytes": info["size_bytes"],
                                               "name": name}) or {})
            record["sha256_hash"] = sha
            ref = str(record.get(record_id_key, "")) if record_id_key else ref
        ev_id = ""
        try:   # custody record of the intake; unassigned footage belongs to no case until it is imported
            ev_id = record_intake("", ref, sha, route, origin_ref=origin, actor=actor)
        except Exception as exc:
            log.warning("intake custody event not written for %s (%s): %s", name, route, exc)
        exam_id = None
        if queue_examination:
            try:
                from services.forensics import examination as FX

                exam_id = FX.submit_file(path, exam_context, ref, batch_id=batch_id, is_simulation=is_simulation,
                                         expected_sha256=sha)
            except Exception as exc:
                log.error("could not queue forensic examination for %s: %s", path, exc)
        if record is not None:
            record["exam_id"] = exam_id
        return IngestResult("stored", f"{name} stored ({ref or path.name}).", route=route, sha256=sha, record=record,
                            custody_event_id=ev_id, exam_id=exam_id, stored_path=str(path))

    # 3b. Case-bound: register the source, its lifecycle and the INTAKE event.
    device_id = db_manager.next_camera_id(device_prefix or ID_PREFIX.get(modality, "SRC"))
    db_manager.save_source_record(
        source_id=short_id, source_name=source_name or name, file_path=str(path), modality=modality,
        camera_id=device_id, file_size_bytes=info["size_bytes"], sha256_hash=sha,
        investigation_id=case_id, **meta,
    )
    fmt = {"name": source_name or name, "device_id": device_id, "sha256": sha, "case_id": case_id, "modality": modality}
    db_manager.log_investigator_action(
        action=(audit_action or "Registered {modality} evidence").format(**fmt), entity_type=modality,
        entity_id=short_id,
        details=(audit_details or "File: {name}, ID: {device_id}, SHA-256: {sha256}").format(**fmt),
    )
    log.info("registered %s %s as %s (%s)", modality, name, device_id, route)
    source = db_manager.get_source_by_id(short_id)
    try:
        ensure_lifecycle(short_id, case_id, sha, lifecycle_reason or f"Intake registration ({modality})")
    except Exception as gk_exc:
        log.warning("gatekeeper registration warning for %s: %s", short_id, gk_exc)
    ev_id = ""
    try:
        ev_id = record_intake(case_id, short_id, sha, route, origin_ref=origin, actor=actor)
    except Exception as coc_exc:      # the registration stands; the missing record is logged
        log.warning("intake custody event not written for %s: %s", short_id, coc_exc)
    exam_id = _queue_examination(source, batch_id) if queue_examination and source else None
    return IngestResult("registered", f"{name} registered as {device_id}.", route=route, sha256=sha, source=source,
                        custody_event_id=ev_id, exam_id=exam_id, stored_path=str(path))


def _discard_unregistered_copy(path: Path, wrote: bool, sha: str) -> None:
    """Remove the copy an upload just wrote when that upload turned out to be a duplicate.

    Only a file this call wrote, whose bytes hash to ``sha`` and which no registered source points at, is
    removed: it is a byte-identical second copy of evidence already stored, never evidence itself.
    """
    if not wrote:
        return
    try:
        from services.media.safe_upload import sha256_of_file

        if any(str(s.get("file_path") or "") == str(path) for s in sources_with_sha256(sha)):
            return
        if path.is_file() and sha256_of_file(path) == sha:
            path.unlink()
            log.info("removed unregistered duplicate copy %s", path.name)
    except OSError as exc:
        log.warning("could not remove unregistered duplicate copy %s: %s", path, exc)


def _link_source_id(sha: str, case_id: str) -> str:
    """Deterministic exhibit ID for one file linked into one case (never a prefix of the original's ID)."""
    import hashlib

    return "lk" + hashlib.sha256(f"{sha}|{case_id}".encode()).hexdigest()[:10]


def link_existing_evidence(
    sha256: str,
    case_id: str,
    *,
    source_name: Optional[str] = None,
    actor: str = "Self-declared Investigator",
    reason: str = "",
    route: str = "INVESTIGATE case link",
    queue_examination: Optional[bool] = None,
    batch_id: Optional[str] = None,
) -> IngestResult:
    """Associate evidence already registered in another investigation with ``case_id`` (cross-case reuse).

    The file is not copied and the original record, its provenance and its custody chain are not changed.
    The stored original is re-hashed first; only an exact SHA-256 match is linked. This investigation gets its
    own exhibit row (``lk…`` ID, its own camera/device ID) pointing at the same stored file, so its analyses,
    reviews and custody events stay inside this investigation. The link itself is recorded in
    ``case_evidence_links`` and as a LINKED_EXISTING_EVIDENCE custody event. Idempotent: a file already in this
    case (registered or linked) is reported, never registered twice.
    """
    from services.media.safe_upload import sha256_of_file

    sha = (sha256 or "").strip().lower()
    case_id = (case_id or "").strip()
    if not case_id or not db_manager.get_investigation(case_id):
        return IngestResult("error", "No valid investigation is selected, so nothing was linked.", route=route, sha256=sha)
    rows = sources_with_sha256(sha)
    same = [r for r in rows if r.get("investigation_id") == case_id]
    if same:
        return IngestResult("duplicate", f"This file is already in this investigation as {same[0]['camera_id']} "
                                         "(identical SHA-256); nothing was added.", route=route, sha256=sha,
                            source=same[0], stored_path=str(same[0].get("file_path") or ""))
    linked_ids = {l["link_source_id"] for l in db_manager.get_case_evidence_links()}
    originals = [r for r in rows if r["source_id"] not in linked_ids]
    if not originals:
        return IngestResult("error", "No registered original with this SHA-256 exists, so nothing was linked.",
                            route=route, sha256=sha)
    original = next((r for r in originals if r["source_id"] == sha[:12]), originals[0])
    path = Path(str(original.get("file_path") or ""))
    if not path.is_file():
        return IngestResult("error", "The stored original file is missing, so nothing was linked.", route=route,
                            sha256=sha)
    now_sha = sha256_of_file(path)
    if now_sha != sha:
        try:
            from services.gatekeeper.gatekeeper import escalate_hash_mismatch

            escalate_hash_mismatch(original["source_id"], sha, now_sha, stage="CASE_LINK",
                                   case_id=str(original.get("investigation_id") or ""),
                                   reason="Re-verification before a cross-case link found a SHA-256 mismatch.")
        except Exception as exc:
            log.error("hash mismatch escalation failed for %s: %s", original["source_id"], exc)
        return IngestResult("hash_mismatch", "The stored original no longer matches its registered SHA-256, so it "
                                             "was not linked. The mismatch was escalated for review.", route=route,
                            sha256=now_sha, reason="stored original SHA-256 mismatch", rejected_by="hash")

    modality = str(original.get("modality") or "CCTV")
    link_id = _link_source_id(sha, case_id)
    device_id = db_manager.next_camera_id(ID_PREFIX.get(modality, "SRC"))
    name = source_name or str(original.get("source_name") or path.name)
    db_manager.save_source_record(
        source_id=link_id, source_name=name, file_path=str(path), modality=modality, camera_id=device_id,
        file_size_bytes=int(original.get("file_size_bytes") or path.stat().st_size), sha256_hash=sha,
        duration_seconds=float(original.get("duration_seconds") or 0), fps=float(original.get("fps") or 0),
        total_frames=int(original.get("total_frames") or 0), width=int(original.get("width") or 0),
        height=int(original.get("height") or 0),
        notes="Cross-case link: identical SHA-256 to a registered original held in another investigation. "
              "The stored original file is shared, not copied; its own record is unchanged.",
        investigation_id=case_id,
    )
    db_manager.save_case_evidence_link(link_id, case_id, original["source_id"], sha,
                                       linked_by=f"{actor} (self-declared)", reason=reason)
    db_manager.log_investigator_action(
        action=f"Linked existing {modality} evidence", entity_type=modality, entity_id=link_id,
        details=f"File: {name}, ID: {device_id}, SHA-256: {sha} (stored original re-verified; not copied)",
    )
    source = db_manager.get_source_by_id(link_id)
    try:
        ensure_lifecycle(link_id, case_id, sha, "Cross-case link to existing evidence (SHA-256 re-verified)")
    except Exception as gk_exc:
        log.warning("gatekeeper registration warning for %s: %s", link_id, gk_exc)
    ev_id = ""
    try:
        ev_id = record_intake(case_id, link_id, sha, route, origin_ref=name, actor=actor,
                              action="LINKED_EXISTING_EVIDENCE",
                              note="identical SHA-256 to a registered original; stored file re-verified; "
                                   "original record unchanged" + (f"; reason={reason}" if reason else ""))
    except Exception as coc_exc:
        log.warning("link custody event not written for %s: %s", link_id, coc_exc)
    want_exam = (modality == "CCTV") if queue_examination is None else queue_examination
    exam_id = _queue_examination(source, batch_id) if want_exam and source else None
    return IngestResult("linked", f"{name} linked to this investigation as {device_id} (identical SHA-256, "
                                  "re-verified; the original was not copied).", route=route, sha256=sha,
                        source=source, custody_event_id=ev_id, exam_id=exam_id, stored_path=str(path))


def register_upload(
    uploaded_file,
    modality: str,
    batch_id: Optional[str] = None,
    investigation_id: str = "",
) -> IntakeResult:
    """Persist and register one Streamlit UploadedFile as evidence of the given modality and case."""
    investigation_id = (investigation_id or "").strip()
    res = ingest_evidence(
        uploaded_file, modality, "INVESTIGATE upload", investigation_id,
        origin_ref=getattr(uploaded_file, "name", "upload"),
        quarantine_context=f"INVESTIGATE intake ({investigation_id})",
        queue_examination=(modality == "CCTV"), batch_id=batch_id,
    )
    status = "invalid" if res.status == "hash_mismatch" else res.status
    return IntakeResult(status, res.message, res.source, res.exam_id, linkable=res.linkable, sha256=res.sha256)
