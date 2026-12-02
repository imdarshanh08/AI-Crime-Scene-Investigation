"""Move FIND footage and a search's sightings into an investigation (FND-GRF, X-EVID).

FIND (home object search) keeps footage outside any investigation. This import makes the footage
case evidence without losing its identity or history:

  - the file is not copied or changed; its SHA-256 is recomputed and must equal the hash FIND's
    own intake examination recorded (if FIND examined it);
  - the source ID is the same hash-derived ID that Evidence Upload would give the file, so the
    same bytes have one identity whichever way they arrive;
  - a file already registered in ANOTHER investigation is refused without naming it; importing
    again into the same investigation reuses the record (idempotent);
  - each stored FIND sighting becomes a Pending observation carrying only stored values
    (time, class, detector confidence, box, crop, track segment); nothing is invented;
  - a custody event and an audit entry name the FIND search, and an INVESTIGATE forensic
    examination is queued as for any uploaded video.
"""
from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, Optional


def _expected_sha(footage_id: str) -> Optional[str]:
    from storage import forensic_store

    try:
        exams = forensic_store.list_examinations(context="FIND", context_ref=footage_id)
    except Exception:
        return None
    if exams is None or exams.empty:
        return None
    value = str(exams.iloc[0].get("sha256_at_intake") or "").strip()
    return value or None


def import_find_search(search_id: str, investigation_id: str,
                       actor: str = "Self-declared Investigator") -> Dict[str, Any]:
    from services.gatekeeper.gatekeeper import compute_sha256, record_custody_event
    from storage import db_manager

    investigation_id = (investigation_id or "").strip()
    if not investigation_id or not db_manager.get_investigation(investigation_id):
        raise ValueError("Select an existing investigation before importing; nothing was imported.")
    search = next((s for s in db_manager.get_find_searches(exclude_test=False) if s.get("search_id") == search_id), None)
    if not search:
        raise ValueError(f"FIND search {search_id} not found; nothing was imported.")
    footage_id = search.get("footage_id") or search.get("source_video_id") or ""
    footage = db_manager.get_find_footage_by_id(footage_id) or {}
    path = Path(footage.get("file_path") or search.get("file_path") or "")
    if not path.is_file():
        raise FileNotFoundError(f"The footage file of search {search_id} is not on disk; nothing was imported.")

    sha = compute_sha256(path)
    expected = _expected_sha(footage_id)
    if expected and expected.lower() != sha.lower():
        raise ValueError("The footage no longer matches the SHA-256 FIND recorded at intake; nothing was imported.")
    source_id = sha[:12]                                   # the same identity Evidence Upload would give it
    existing = db_manager.get_source_by_id(source_id)
    if existing and existing.get("investigation_id") != investigation_id:
        raise ValueError("This exact file is already registered in another investigation; nothing was imported.")

    created = existing is None
    if created:
        db_manager.save_source_record(
            source_id=source_id, source_name=footage.get("filename") or path.name, file_path=str(path.resolve()),
            modality="CCTV", camera_id=search.get("camera_id") or footage.get("camera_id") or "CAM-FIND",
            file_size_bytes=path.stat().st_size, sha256_hash=sha,
            notes=f"Imported from FIND footage {footage_id} (search {search_id}); file referenced in place, not copied.",
            investigation_id=investigation_id)

    appearances = db_manager.get_find_appearances(search_id)
    rows = []
    for a in appearances:
        track = a.get("track_segment_id") or a.get("tracking_id") or "Untracked"
        det_conf = a.get("detector_confidence", a.get("confidence"))
        rows.append({
            "Observation ID": f"FIND-{a['appearance_id']}", "Modality": "CCTV", "Source": path.name,
            "Source ID": source_id, "Camera ID": a.get("camera_id") or search.get("camera_id") or "CAM-FIND",
            "Timestamp": f"{float(a['timestamp_sec']):.2f}s", "Timestamp (seconds)": float(a["timestamp_sec"]),
            "Object": a["object_class"], "Track ID": f"FIND-{track}" if track != "Untracked" else "Untracked",
            "Confidence": float(det_conf) if det_conf is not None else None,
            "Bounding Box": a.get("bbox_json") or "[]", "Evidence Path": a.get("crop_path") or "",
            "Observation": f"FIND sighting of {a['object_class']} at {float(a['timestamp_sec']):.2f}s "
                           f"(search {search_id}; detector output, not reviewed)",
            "Review Status": "Pending",
        })
    if rows:
        db_manager.save_observations_batch(rows, investigation_id=investigation_id)

    details = (f"FIND search {search_id} ('{search.get('target_object_query', '')}'), footage {footage_id}; "
               f"{len(rows)} sighting(s); SHA-256 {'matches FIND intake' if expected else 'computed now (no FIND intake hash)'}; "
               f"{'new evidence source' if created else 'existing evidence source reused'}")
    record_custody_event(investigation_id, source_id, f"{actor} (self-declared)", "IMPORTED_FROM_FIND",
                         sha256_before=expected or "", sha256_after=sha, details=details)
    # Gatekeeper lifecycle at intake (after the import event, so the route stays "FIND import"); never resets an
    # existing state such as QUARANTINED.
    from services.media.intake import ensure_lifecycle

    ensure_lifecycle(source_id, investigation_id, sha, f"Imported from FIND search {search_id}")
    db_manager.log_investigator_action("Imported from FIND", "EvidenceSource", source_id, details)

    exam_id = None
    try:
        from services.forensics import examination as FX

        exam_id = FX.submit_file(path, "INVESTIGATE", source_id)
    except Exception as exc:  # the import stands; the examination can be started from Forensic integrity
        details += f"; forensic examination not queued ({exc})"
    return {"source_id": source_id, "created": created, "observations": len(rows), "sha256": sha,
            "hash_checked_against_find": bool(expected), "exam_id": exam_id, "details": details}
