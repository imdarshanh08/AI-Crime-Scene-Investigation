"""Reconstruction spec: the single, versioned description of a 3D scene, built from evidence.

The Blender compiler consumes only this spec, so every element in the GLB can be traced
to stored evidence. Four categories (forensic integrity):

  OBSERVED      the entity was detected in that camera at that time (the detection itself)
  ESTIMATED     where it was on the floor, computed from the detection: calibrated homography
                = metric with an uncertainty radius; uncalibrated = schematic (not metric)
  INFERRED      cross-camera associations (possibly the same object) - the route between the
                cameras was not observed and is never drawn as a walk
  HYPOTHETICAL  investigator narratives and illustrative environment presets

Rules enforced here:
* every tracked sample is kept; a gap longer than GAP_S splits the track and the entity is
  hidden for the gap (no invented movement);
* each sample is displayed only for its own sampling interval;
* recordings without a verified start time are not placed on a shared clock;
* no action (door, turn, pick-up, crouch) is created: avatars only stand or walk, as
  their measured floor speed indicates.
"""

from __future__ import annotations

import ast
import hashlib
import json
from collections import defaultdict
from datetime import datetime
from typing import Any, Dict, List, Optional

import numpy as np

from core.provenance import ESTIMATED, HYPOTHETICAL, INFERRED, OBSERVED, EPISTEMIC_CLASSES as CATEGORIES, normalize_epistemic_class
from core.timebase import Timebase
from services.reconstruction import calibration as CAL
from storage import db_manager

SPEC_VERSION = 2
GAP_S = 2.5                 # samples further apart than this are not connected
SCHEMATIC_ZONE_W = 8.0      # schematic (uncalibrated) zone width in scene units
ZONE_SPACING = 3.0
QUALITY_RIGGED = {"draft": 0, "standard": 6, "high": 12}
QUALITIES = tuple(QUALITY_RIGGED)

# Epistemic constants imported from core.provenance above.
PERSON_CLASSES = {"person"}
VEHICLE_CLASSES = {"car", "truck", "bus", "motorcycle", "bicycle"}
# Placeholder footprint (w, d, h in m) for detected static objects. Generic sizes: the real
# objects were not measured, and the spec says so on every object.
GENERIC_SIZE = {"couch": (1.9, 0.9, 0.85), "chair": (0.7, 0.7, 0.9), "bench": (1.5, 0.5, 0.45),
                "dining table": (1.4, 0.8, 0.75), "bed": (2.0, 1.6, 0.5), "tv": (1.1, 0.1, 0.65),
                "potted plant": (0.4, 0.4, 0.8), "refrigerator": (0.7, 0.7, 1.8), "suitcase": (0.45, 0.25, 0.65),
                "backpack": (0.3, 0.2, 0.45), "handbag": (0.3, 0.15, 0.25)}
DEFAULT_SIZE = (0.5, 0.5, 0.5)
STATIC_SPREAD = 0.25        # object moved less than this fraction of its zone -> static scene object
ASSUMED_METHODS = {"assumed_reference"}


def _bbox(raw) -> Optional[List[float]]:
    if raw is None:
        return None
    if isinstance(raw, (list, tuple)):
        v = list(raw)
    else:
        try:
            v = json.loads(raw)
        except Exception:
            try:
                v = ast.literal_eval(str(raw))
            except Exception:
                return None
    try:
        return [float(x) for x in v] if v and len(v) == 4 else None
    except (TypeError, ValueError):
        return None


def _kind(cls: str) -> str:
    c = (cls or "").lower()
    return "person" if c in PERSON_CLASSES else ("vehicle" if c in VEHICLE_CLASSES else "object")


def _segments(ts: List[float], gap: float = GAP_S) -> List[List[int]]:
    if not ts:
        return []
    segs, start = [], 0
    for i in range(1, len(ts)):
        if ts[i] - ts[i - 1] > gap:
            segs.append([start, i - 1])
            start = i
    segs.append([start, len(ts) - 1])
    return segs


def _label(cls: str, tid: str) -> str:
    parts = tid.split("-")
    raw = next((p for p in parts if p.startswith("T") and p[1:].isdigit()), tid)
    return f"{cls} {raw}"


class _Projector:
    """Image foot point -> scene floor position for one camera."""

    def __init__(self, cal: Optional[dict], zone: dict, w: float, h: float):
        self.cal, self.zone, self.w, self.h = cal, zone, w, h
        assumed = bool(cal) and cal.get("method") in ASSUMED_METHODS
        self.basis = ("calibrated homography (scale from ASSUMED reference dimensions)" if assumed
                      else "calibrated homography (measured floor points)") if cal else \
            "schematic: image position on an uncalibrated floor (not metric)"

    def __call__(self, b: List[float]):
        fx, fy = (b[0] + b[2]) / 2.0, b[3]            # foot point = bottom-centre of the box
        z = self.zone
        if self.cal:
            x, y = CAL.project(self.cal["H"], fx, fy)
            r = CAL.uncertainty_m(self.cal["H"], fx, fy, self.cal.get("reprojection_rms_m") or 0.0)
        else:
            x = fx / self.w * (z["extent"][2] - z["extent"][0])
            y = (1.0 - fy / self.h) * (z["extent"][3] - z["extent"][1])
            r = None
        return x + z["origin"][0], y + z["origin"][1], r


def usable_calibrations(sources: List[Dict[str, Any]]) -> Dict[str, Any]:
    """Calibrations that may be applied to these sources.

    Calibrations are stored per camera ID, so one recorded for another investigation's source
    must not be applied just because the camera IDs match.
    """
    return _calibration_decisions(sources)[0]


def _resolution_mismatch(cal: Dict[str, Any], sources: List[Dict[str, Any]]) -> str:
    """A homography is in pixels of the image it was measured on; another resolution makes it wrong (KI-05)."""
    cw, ch = int(cal.get("image_width") or 0), int(cal.get("image_height") or 0)
    if not (cw and ch):
        return ""
    for s in sources:
        if s.get("camera_id") != cal.get("camera_id"):
            continue
        sw, sh = int(s.get("width") or 0), int(s.get("height") or 0)
        if sw and sh and (sw, sh) != (cw, ch):
            return (f"calibrated on a {cw}x{ch} image, but {s.get('source_name') or s.get('source_id')} is {sw}x{sh}; "
                    "recalibrate on this recording")
    return ""


def _calibration_decisions(sources: List[Dict[str, Any]]):
    cases = {s.get("investigation_id") for s in sources}
    cals = CAL.get_calibrations()
    owners = db_manager.get_record_cases([c.get("source_id") for c in cals.values()])
    usable, excluded = {}, {}
    for camera, c in cals.items():
        if owners.get(str(c.get("source_id") or ""), set()) - cases:
            continue                                  # another investigation's calibration: not shown at all
        why = _resolution_mismatch(c, sources)
        if why:
            excluded[camera] = why
        else:
            usable[camera] = c
    return usable, excluded


def calibration_exclusions(sources: List[Dict[str, Any]]) -> Dict[str, str]:
    """Calibrations of this case that are NOT applied to these recordings, with the reason."""
    return _calibration_decisions(sources)[1]


def build_spec(source_ids: Optional[List[str]] = None, quality: str = "standard", title: str = "",
               hypotheticals: Optional[List[Dict[str, Any]]] = None, preset: str = "",
               max_entities: int = 60, use_dense: bool = True) -> Dict[str, Any]:
    from services.reconstruction import trajectory as TRJ

    if quality not in QUALITY_RIGGED:
        raise ValueError(f"quality must be one of {QUALITIES}")
    sources = [s for s in db_manager.get_all_sources("CCTV") if not source_ids or s["source_id"] in source_ids]
    obs = db_manager.get_all_observations_df(modality="CCTV")
    if not obs.empty:
        obs = obs[obs["Source ID"].isin([s["source_id"] for s in sources])]
    cals = usable_calibrations(sources)
    tb = Timebase.from_sources(sources)

    # ---- time basis: shared clock only when every source has a verified start time ----
    anchored = [s for s in sources if tb.is_anchored(s["source_id"])]
    all_anchored = bool(sources) and len(anchored) == len(sources)
    t0_abs = min(tb.anchors[s["source_id"]] for s in anchored) if all_anchored else None

    def scene_time(src_id: str, t: float) -> float:
        if all_anchored:
            return float((tb.to_absolute(src_id, t) - t0_abs).total_seconds())
        return float(t)  # each recording on its own clock (flagged NOT SYNCHRONISED)

    # ---- zones and cameras ----
    zones, cameras, zone_of, projectors = [], [], {}, {}
    x_cursor = 0.0
    for s in sources:
        cam, sid = s["camera_id"], s["source_id"]
        cal = cals.get(cam)
        w, h = float(s.get("width") or 1280), float(s.get("height") or 720)
        site = bool(cal) and (cal.get("camera_position") or {}).get("frame") == "site"
        if site:
            zid = "SITE"
            if not any(z["zone_id"] == "SITE" for z in zones):
                zones.append({"zone_id": "SITE", "label": "Site (shared calibrated floor frame)", "calibrated": True,
                              "origin": [0.0, 0.0], "extent": None, "epistemic": ESTIMATED,
                              "synchronised": all_anchored})
        else:
            zid = f"Z-{cam}"
            if any(z["zone_id"] == zid for z in zones):
                zid = f"Z-{cam}-{sid[:6]}"
            if cal:
                fp = np.asarray(cal["floor_points"], float)
                ext = [float(fp[:, 0].min()), float(fp[:, 1].min()), float(fp[:, 0].max()), float(fp[:, 1].max())]
            else:
                ext = [0.0, 0.0, SCHEMATIC_ZONE_W, round(SCHEMATIC_ZONE_W * h / w, 3)]
            zones.append({"zone_id": zid, "label": f"{cam} view" + ("" if cal else " (uncalibrated, schematic)"),
                          "calibrated": bool(cal), "origin": [round(x_cursor - ext[0], 3), round(-ext[1], 3)],
                          "extent": ext, "epistemic": ESTIMATED, "synchronised": all_anchored,
                          "camera_id": cam})
            x_cursor += (ext[2] - ext[0]) + ZONE_SPACING
        zone_of[sid] = zid
        zone = next(z for z in zones if z["zone_id"] == zid)
        projectors[sid] = _Projector(cal, zone, w, h)
        pos = (cal.get("camera_position") or {}).get("position") if cal else None
        cameras.append({"camera_id": cam, "source_id": sid, "source_name": s["source_name"], "zone_id": zid,
                        "calibrated": bool(cal), "calibration_method": cal.get("method") if cal else None,
                        "position": pos, "image_size": [int(w), int(h)],
                        "recorded_start": s.get("recorded_start") or "", "anchored": tb.is_anchored(sid),
                        "sha256": s.get("sha256_hash", ""), "file_path": s.get("file_path", ""),
                        "calibration_rms_m": cal.get("reprojection_rms_m") if cal else None,
                        "position_basis": ("investigator-measured" if pos else "not measured: drawn schematically")})

    # ---- dense tracker runs (used only when they reproduce the evidence records) ----
    dense: Dict[str, Dict[str, list]] = {}
    dense_info: Dict[str, dict] = {}
    if use_dense:
        for s in sources:
            run = TRJ.latest_run(s["source_id"])
            src_sha = s.get("sha256_hash") or ""
            run_sha = (run or {}).get("source_sha256") or ""
            sha_ok = not (src_sha and run_sha) or (src_sha == run_sha)
            if run and sha_ok and (run["evidence_match_rate"] is None or run["evidence_match_rate"] >= TRJ.MIN_MATCH_RATE):
                dense[s["source_id"]] = TRJ.load_points(run["run_id"])
                dense_info[s["source_id"]] = run

    # ---- entities: one per evidence track; every sample kept ----
    src_by = {s["source_id"]: s for s in sources}
    ev_by_track: Dict[tuple, List[dict]] = defaultdict(list)
    if not obs.empty:
        for r in obs.to_dict("records"):
            tid = r.get("Track ID") or ""
            if tid in ("", "Untracked", "Not applicable") or r["Source ID"] not in src_by:
                continue
            ev_by_track[(r["Source ID"], tid, r["Object"])].append(r)

    entities = []
    for (sid, tid, cls), recs in ev_by_track.items():
        s, proj = src_by[sid], projectors[sid]
        fps = float(s.get("fps") or 25.0)
        samples: List[dict] = []
        ev_frames = {}
        for r in recs:
            b = _bbox(r.get("Bounding Box"))
            t_src = r.get("Timestamp (seconds)")
            if b is None or t_src is None or t_src != t_src:
                continue
            ev_frames[int(round(float(t_src) * fps))] = (r, b)
        run = dense.get(sid, {}).get(tid)
        if run:
            sample_dt = dense_info[sid]["frame_stride"] / float(dense_info[sid]["fps"] or fps)
            used = set()
            for p in run:
                ev = ev_frames.get(p["frame_idx"])
                if ev:
                    used.add(p["frame_idx"])
                samples.append(_sample(scene_time, sid, p["timestamp_seconds"], proj, [p["x1"], p["y1"], p["x2"], p["y2"]],
                                       p["confidence"], ev[0] if ev else None, frame_idx=p["frame_idx"]))
            for f, (r, b) in ev_frames.items():          # evidence frames the stride skipped
                if f not in used:
                    samples.append(_sample(scene_time, sid, float(r["Timestamp (seconds)"]), proj, b,
                                           r.get("Confidence"), r, frame_idx=f))
            basis_src = f"dense tracker run {dense_info[sid]['run_id']} (every {dense_info[sid]['frame_stride']} frames)"
        else:
            ts_ev = sorted(float(r["Timestamp (seconds)"]) for r, _ in ev_frames.values())
            sample_dt = float(np.median(np.diff(ts_ev))) if len(ts_ev) > 1 else 1.0
            for f, (r, b) in ev_frames.items():
                samples.append(_sample(scene_time, sid, float(r["Timestamp (seconds)"]), proj, b, r.get("Confidence"),
                                       r, frame_idx=f))
            basis_src = "evidence records only (no dense tracker run)"
        if not samples:
            continue
        samples.sort(key=lambda p: p["t"])
        evid = [p for p in samples if p["obs_id"]]
        approved_cnt = sum(1 for p in evid if p["review"] == "Approved")
        rejected_cnt = sum(1 for p in evid if p["review"] == "Rejected")
        # Rejected samples must never be rendered or treated as valid detections.
        samples = [p for p in samples if p["review"] != "Rejected"]
        if not samples:
            continue
        ts = [p["t"] for p in samples]
        actions_note = (
            "stand / walk only, from calibrated floor speed; no other action is depicted"
            if proj.cal
            else "stand / walk only, from schematic (uncalibrated) floor motion; not metric speed; no other action is depicted"
        )
        entities.append({
            "entity_id": f"{sid}:{tid}", "label": _label(cls, tid), "kind": _kind(cls), "object_class": cls,
            "camera_id": s["camera_id"], "source_id": sid, "track_id": tid, "zone_id": zone_of[sid],
            "samples": samples, "sample_dt": round(sample_dt, 4), "segments": _segments(ts),
            "duration_s": round(ts[-1] - ts[0], 2),
            "presence": ESTIMATED, "position": ESTIMATED, "position_basis": proj.basis, "sample_source": basis_src,
            "evidence_samples": len(evid),
            "mean_conf": round(float(np.mean([p["conf"] for p in samples if p["conf"] is not None] or [0])), 3),
            "approved_samples": approved_cnt,
            "rejected_samples": rejected_cnt,
            "appearance": "generic avatar: body shape, clothing and face are NOT the person's",
            "actions": actions_note,
        })
    # Tracks whose every evidence record an investigator rejected are not reconstructed.
    entities = [e for e in entities if not (e["evidence_samples"] and e["rejected_samples"] == e["evidence_samples"])]
    entities.sort(key=lambda e: (-e["duration_s"], e["entity_id"]))
    dropped = max(len(entities) - max_entities, 0)
    entities = entities[:max_entities]
    n_rigged, rank = QUALITY_RIGGED[quality], 0
    for e in entities:
        if e["kind"] == "person" and rank < n_rigged:
            e["render"] = "rigged"
            rank += 1
        else:
            e["render"] = "proxy"

    # ---- static scene objects seen by the dense tracker (environment from evidence) ----
    scene_objects, tracker_only = [], 0
    ent_tracks = {(e["source_id"], e["track_id"]) for e in entities}
    for sid, tracks in dense.items():
        proj = projectors[sid]
        z = proj.zone
        zone_w = (z["extent"][2] - z["extent"][0]) if z.get("extent") else 10.0
        for tid, pts in tracks.items():
            if (sid, tid) in ent_tracks:
                continue
            cls = pts[0]["object_class"]
            if _kind(cls) != "object":
                tracker_only += 1          # a person/vehicle with no evidence record: not drawn
                continue
            if len(pts) < 3:
                continue
            xy = np.array([proj([p["x1"], p["y1"], p["x2"], p["y2"]])[:2] for p in pts])
            spread = float(np.max(np.ptp(xy, axis=0)))
            if spread > STATIC_SPREAD * zone_w:
                tracker_only += 1
                continue
            mid = pts[len(pts) // 2]
            size = GENERIC_SIZE.get(cls, DEFAULT_SIZE)
            scene_objects.append({
                "object_id": f"{sid}:{tid}", "object_class": cls, "label": _label(cls, tid),
                "x": round(float(np.median(xy[:, 0])), 3), "y": round(float(np.median(xy[:, 1])), 3),
                "size": list(size), "size_basis": "generic placeholder size (object not measured)",
                "frames_seen": len(pts), "mean_conf": round(float(np.mean([p["confidence"] for p in pts])), 3),
                "first_t": round(scene_time(sid, pts[0]["timestamp_seconds"]), 2),
                "last_t": round(scene_time(sid, pts[-1]["timestamp_seconds"]), 2),
                "reference_frame": mid["frame_idx"], "run_id": dense_info[sid]["run_id"], "camera_id": src_by[sid]["camera_id"],
                "zone_id": zone_of[sid], "presence": ESTIMATED, "position": ESTIMATED,
                "position_basis": proj.basis + "; footprint centre taken from the box bottom edge",
            })

    scene_objects = _merge_duplicate_objects(scene_objects)

    # ---- cross-camera links: INFERRED, path unknown ----
    links, orphan_links = [], 0
    ent_ids = {e["entity_id"] for e in entities}
    try:
        from services.correlation.track_association import get_associations

        for r in get_associations().itertuples():
            a, b = f"{r.source_a}:{r.track_a}", f"{r.source_b}:{r.track_b}"
            if r.review_status == "Rejected":
                continue
            if a not in ent_ids or b not in ent_ids:
                if r.source_a not in src_by or r.source_b not in src_by:
                    orphan_links += 1
                continue
            links.append({"link_id": r.association_id, "from": a, "to": b, "band": r.band, "status": r.review_status,
                          "similarity": round(float(r.appearance_similarity or 0), 3), "time_order": r.time_order,
                          "time_gap_s": r.time_gap_seconds, "epistemic": INFERRED, "path": "unknown",
                          "note": "Possibly the same object on two cameras; the route between them was not observed."})
    except Exception:
        pass

    # ---- timeline markers ----
    events = []
    for e in entities:
        nseg = len(e["segments"])
        for k, (i0, i1) in enumerate(e["segments"]):
            p0, p1 = e["samples"][i0], e["samples"][i1]
            events.append({"t": p0["t"], "kind": "appears" if k == 0 else "reappears", "entity_id": e["entity_id"],
                           "label": f"{e['label']} ({e['camera_id']}) {'first seen' if k == 0 else 'seen again'}",
                           "epistemic": ESTIMATED, "obs_id": p0["obs_id"], "camera_id": e["camera_id"]})
            events.append({"t": p1["t"], "kind": "last_seen" if k == nseg - 1 else "gap_start", "entity_id": e["entity_id"],
                           "label": f"{e['label']} ({e['camera_id']}) {'last seen' if k == nseg - 1 else 'not visible (gap)'}",
                           "epistemic": ESTIMATED, "obs_id": p1["obs_id"], "camera_id": e["camera_id"]})
    for h in hypotheticals or []:
        events.append({"t": float(h.get("timestamp_sec", 0)), "kind": "hypothesis", "entity_id": h.get("entity_id", ""),
                       "label": f"[HYPOTHESIS] {h.get('entity_label', '')} {h.get('action', '')} {h.get('location', '')}".strip(),
                       "epistemic": HYPOTHETICAL, "obs_id": "", "camera_id": ""})
    events.sort(key=lambda ev: ev["t"])
    duration = max([p["t"] for e in entities for p in e["samples"]]
                   + [float(h.get("end_sec", h.get("timestamp_sec", 0))) for h in hypotheticals or []] + [4.0])

    spec = {
        "spec_version": SPEC_VERSION, "title": title or "Incident reconstruction", "quality": quality, "fps": 24,
        "duration_s": round(duration + 1.0, 2),
        "time_basis": "shared verified clock" if all_anchored else (
            "single recording" if len(sources) <= 1 else
            "NOT SYNCHRONISED: recordings lack verified start times; each camera plays on its own clock"),
        "zones": zones, "cameras": cameras, "entities": entities, "scene_objects": scene_objects, "links": links,
        "events": events, "hypotheticals": list(hypotheticals or []),
        "environment": {"mode": "preset" if preset else "evidence_extent", "preset": preset,
                        "note": ("Illustrative preset layout (HYPOTHETICAL): not recovered from evidence."
                                 if preset else "Floors are drawn only where cameras see; walls are not drawn because "
                                                "they were not measured. Furniture blocks are detected objects at "
                                                "estimated positions with generic sizes.")},
        "provenance": {"generated_at": datetime.now().isoformat(timespec="seconds"),
                       "sources": [s["source_id"] for s in sources],
                       "trajectory_runs": {sid: {k: info[k] for k in ("run_id", "evidence_match_rate", "evidence_checked",
                                                                         "frame_stride", "model", "tracker")}
                                           for sid, info in dense_info.items()},
                       "calibrated_cameras": sorted(c["camera_id"] for c in cameras if c["calibrated"]),
                       "entities_not_shown": dropped, "tracker_only_tracks_not_shown": tracker_only,
                       "orphan_associations_ignored": orphan_links, "gap_threshold_s": GAP_S},
    }
    spec["recon_id"] = "RECON3D-" + spec_hash(spec)[:12].upper()
    return spec


MERGE_DIST = 0.5    # same class, same camera, closer than this -> one object re-tracked under new IDs


def _merge_duplicate_objects(objs: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """ByteTrack re-assigns IDs to a static object when detection flickers; keep one entry."""
    objs = sorted(objs, key=lambda o: -o["frames_seen"])
    kept: List[Dict[str, Any]] = []
    for o in objs:
        twin = next((k for k in kept if k["object_class"] == o["object_class"] and k["zone_id"] == o["zone_id"]
                     and np.hypot(k["x"] - o["x"], k["y"] - o["y"]) < MERGE_DIST), None)
        if twin is None:
            o["merged_track_ids"] = []
            kept.append(o)
        else:
            twin["merged_track_ids"].append(o["object_id"])
            twin["frames_seen"] += o["frames_seen"]
            twin["first_t"] = min(twin["first_t"], o["first_t"])
            twin["last_t"] = max(twin["last_t"], o["last_t"])
    return kept


def _sample(scene_time, sid, t_src, proj, bbox, conf, rec, frame_idx=None) -> Dict[str, Any]:
    x, y, r = proj(bbox)
    c = conf if conf is not None and conf == conf else None
    return {"t": round(scene_time(sid, float(t_src)), 3), "t_source": round(float(t_src), 3), "frame": frame_idx,
            "x": round(x, 3), "y": round(y, 3), "r": round(r, 3) if r is not None else None,
            "conf": round(float(c), 3) if c is not None else None,
            "bbox": [round(v, 1) for v in bbox],
            "obs_id": (rec or {}).get("Observation ID") or "",
            "keyframe": (rec or {}).get("Evidence Path") or "",
            "review": ((rec or {}).get("Review Status") or "Pending") if rec else ""}


def spec_from_events(events: List[Dict[str, Any]], scene_type: str = "Room", quality: str = "standard",
                     title: str = "") -> Dict[str, Any]:
    """Legacy Event3D list (narrative or hybrid events) -> spec.

    Movements between an event's start and destination come from a narrative or an
    earlier event list, not from tracked frames, so they keep the event's own category
    (INFERRED/HYPOTHETICAL); OBSERVED events keep their positions but are still labelled
    as event-list positions.
    """
    by: Dict[str, List[dict]] = defaultdict(list)
    for ev in events:
        by[str(ev.get("entity_id") or "ENT-1")].append(ev)
    entities = []
    props: List[Dict[str, Any]] = []
    n_rigged = QUALITY_RIGGED.get(quality, 6)
    for i, (eid, evs) in enumerate(by.items()):
        evs.sort(key=lambda e: float(e.get("timestamp_sec", 0)))
        samples = []
        cats = set()
        for ev_idx, ev in enumerate(evs):
            t0 = float(ev.get("timestamp_sec", 0))
            t1 = max(t0 + 0.5, float(ev.get("end_sec") or t0 + 2.5))
            raw_cat, _ = normalize_epistemic_class(ev.get("epistemic_status"), fallback=HYPOTHETICAL)
            # Legacy Event3D lists are narrative/prior-event summaries without pixel observations;
            # never allow caller-supplied OBSERVED to bypass pixel provenance.
            cat = ESTIMATED if raw_cat == OBSERVED else raw_cat
            cats.add(cat)
            px = float(ev.get("pos_x", 0) or 0)
            pz = float(ev.get("pos_z", 0) or 0)
            dx = float(ev.get("dest_x", px) if ev.get("dest_x") is not None else px)
            dz = float(ev.get("dest_z", pz) if ev.get("dest_z") is not None else pz)
            act = str(ev.get("action") or "")
            # For stationary narrative entry ('enters' with pos==dest), step smoothly 0.85m into the room toward next stop.
            if ev_idx == 0 and act == "enters" and np.hypot(dx - px, dz - pz) < 0.05 and len(evs) > 1:
                nx = float(evs[1].get("dest_x") or px)
                nz = float(evs[1].get("dest_z") or pz)
                dlen = float(np.hypot(nx - px, nz - pz))
                if dlen > 0.5:
                    dx = px + (nx - px) / dlen * 0.85
                    dz = pz + (nz - pz) / dlen * 0.85
            if ev.get("target_object") and cat in (HYPOTHETICAL, INFERRED):
                loc_low = str(ev.get("location") or "").lower()
                is_table = "table" in loc_low or "desk" in loc_low
                prop_x = 0.0 if is_table else dx
                prop_z = 0.0 if is_table else dz
                props.append({
                    "label": str(ev["target_object"]),
                    "x": prop_x,
                    "y": -prop_z,
                    "z": 0.80 if is_table else 0.0,
                    "action": act,
                    "t": round(t0, 3),
                    "epistemic": cat,
                })
            # Event coordinates are Three.js (x, z on the floor); scene floor y = -z.
            for idx_pt, (t, x, z) in enumerate(((t0, px, pz), (t1, dx, dz))):
                samples.append({"t": round(t, 3), "t_source": round(t, 3), "frame": None, "x": float(x),
                                "y": -float(z), "r": None, "conf": ev.get("confidence"), "bbox": None,
                                "obs_id": "", "keyframe": "",
                                "review": ev.get("review_status", ""), "event_id": ev.get("event_id", ""),
                                "action": act, "target_object": ev.get("target_object", ""),
                                "epistemic": cat, "phase": "start" if idx_pt == 0 else "end"})
        samples.sort(key=lambda p: p["t"])
        cat = HYPOTHETICAL if HYPOTHETICAL in cats else (INFERRED if INFERRED in cats else ESTIMATED)
        kind = "vehicle" if evs[0].get("entity_type") == "vehicle" else "person"
        has_action = any(p.get("action") in ("picks_up", "drops", "exits", "runs", "stops", "turns") for p in samples)
        entities.append({
            "entity_id": eid, "label": evs[0].get("entity_label") or eid, "kind": kind, "object_class": kind,
            "camera_id": evs[0].get("camera_id", ""), "source_id": "", "track_id": "", "zone_id": "PRESET",
            "samples": samples, "sample_dt": 0.0, "segments": _segments([p["t"] for p in samples], gap=1e9),
            "duration_s": round(samples[-1]["t"] - samples[0]["t"], 2),
            "presence": cat, "position": cat, "position_basis": "event list positions (narrative / prior event extraction)",
            "sample_source": "Event3D list", "evidence_samples": 0, "mean_conf": 0.0,
            "approved_samples": 0, "rejected_samples": 0, "render": "rigged" if kind == "person" and i < n_rigged else "proxy",
            "appearance": "generic avatar: body shape, clothing and face are NOT the person's",
            "actions": ("narrative-explicit hypothetical actions (walk/run/pickup/drop/open door)" if has_action
                        else "stand / walk only; narrative actions are listed on the timeline, not animated"),
        })
    events_out = []
    for ev in events:
        ev_cat, _ = normalize_epistemic_class(ev.get("epistemic_status"), fallback=HYPOTHETICAL)
        if ev_cat == OBSERVED:
            ev_cat = ESTIMATED
        events_out.append({
            "t": float(ev.get("timestamp_sec", 0)), "kind": str(ev.get("action", "")),
            "entity_id": str(ev.get("entity_id") or "ENT-1"),
            "label": f"{ev.get('entity_label', '')} {ev.get('action', '')} {ev.get('location', '')}".strip(),
            "epistemic": ev_cat, "obs_id": "",
            "camera_id": ev.get("camera_id", ""),
        })
    events_out.sort(key=lambda e: e["t"])
    duration = max([p["t"] for e in entities for p in e["samples"]] + [4.0])
    spec = {
        "spec_version": SPEC_VERSION, "title": title or f"{scene_type} reconstruction (event list)", "quality": quality,
        "fps": 24, "duration_s": round(duration + 1.0, 2), "time_basis": "event list times",
        "zones": [{"zone_id": "PRESET", "label": f"{scene_type} preset (illustrative)", "calibrated": False,
                   "origin": [0.0, 0.0], "extent": None, "epistemic": HYPOTHETICAL, "synchronised": False}],
        "cameras": [], "entities": entities, "scene_objects": [], "props": props, "links": [], "events": events_out,
        "hypotheticals": [], "environment": {"mode": "preset", "preset": scene_type,
                                              "note": "Illustrative preset layout (HYPOTHETICAL): not recovered from evidence."},
        "provenance": {"generated_at": datetime.now().isoformat(timespec="seconds"), "sources": [],
                       "calibrated_cameras": [], "entities_not_shown": 0, "gap_threshold_s": None,
                       "legacy_event_count": len(events)},
    }
    spec["recon_id"] = "RECON3D-" + spec_hash(spec)[:12].upper()
    return spec


def spec_hash(spec: Dict[str, Any]) -> str:
    """Content hash (excluding generation time) used as the compile cache key."""
    payload = {k: v for k, v in spec.items() if k not in ("provenance", "recon_id")}
    payload["provenance"] = {k: v for k, v in spec.get("provenance", {}).items() if k != "generated_at"}
    return hashlib.sha256(json.dumps(payload, sort_keys=True, default=str).encode()).hexdigest()


def summary(spec: Dict[str, Any]) -> Dict[str, Any]:
    ents = spec["entities"]
    by_kind: Dict[str, int] = defaultdict(int)
    for e in ents:
        by_kind[e["kind"]] += 1
    return {"entities": len(ents), "by_kind": dict(by_kind), "rigged": sum(e["render"] == "rigged" for e in ents),
            "samples": sum(len(e["samples"]) for e in ents),
            "evidence_samples": sum(e["evidence_samples"] for e in ents),
            "gaps": sum(len(e["segments"]) - 1 for e in ents), "scene_objects": len(spec.get("scene_objects", [])),
            "links": len(spec["links"]), "zones": len(spec["zones"]),
            "calibrated_cameras": len(spec["provenance"].get("calibrated_cameras", [])), "time_basis": spec["time_basis"],
            "hypotheticals": len(spec.get("hypotheticals", [])), "duration_s": spec["duration_s"]}
