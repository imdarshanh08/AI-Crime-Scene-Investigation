"""Factual comparison of two evidence-driven 3D reconstructions (R3D-INT).

Compares two reconstruction specs, typically two versions of one durable reference (KI-14) or two
reconstructions of the same case. It lists what differs: recordings, camera calibration, entities
(by camera-specific ``<source>:<track>`` ID), their sampled time span, evidence records and
review counts, scene objects, cross-camera links and provenance (dense tracker runs used).

It says nothing about which reconstruction is right: both are derived visualisations. Positions
are compared only as the span of sampled times, never as distances, because uncalibrated floors
are schematic and are not metric.
"""
from __future__ import annotations

from typing import Any, Dict, List, Optional

NOTE = ("A comparison of two derived scenes: it lists what changed between them, not which one is correct. "
        "Floor positions are not compared, because uncalibrated floors are schematic, not metric.")

_ENTITY_FIELDS = ("evidence_samples", "approved_samples", "rejected_samples", "sample_source", "position_basis")


def _span(e: Dict[str, Any]) -> Optional[List[float]]:
    ts = [float(p["t"]) for p in e.get("samples") or [] if p.get("t") is not None]
    return [round(min(ts), 2), round(max(ts), 2)] if ts else None


def _entity_row(eid: str, a: Optional[Dict[str, Any]], b: Optional[Dict[str, Any]]) -> Dict[str, Any]:
    base = a or b or {}
    row: Dict[str, Any] = {"entity_id": eid, "label": base.get("label", ""), "camera_id": base.get("camera_id", "")}
    if a is None or b is None:
        row["change"] = "only in B" if a is None else "only in A"
        row["details"] = (f"{len(base.get('samples') or [])} samples, {base.get('evidence_samples', 0)} evidence "
                          f"records, seen {_span(base)}")
        return row
    diffs = []
    if len(a.get("samples") or []) != len(b.get("samples") or []):
        diffs.append(f"samples {len(a.get('samples') or [])} → {len(b.get('samples') or [])}")
    if _span(a) != _span(b):
        diffs.append(f"seen {_span(a)} → {_span(b)} s")
    if len(a.get("segments") or []) != len(b.get("segments") or []):
        diffs.append(f"visible segments {len(a.get('segments') or [])} → {len(b.get('segments') or [])}")
    for f in _ENTITY_FIELDS:
        if a.get(f) != b.get(f):
            diffs.append(f"{f.replace('_', ' ')} {a.get(f)} → {b.get(f)}")
    row["change"] = "changed" if diffs else "same"
    row["details"] = "; ".join(diffs)
    return row


def compare_specs(a: Dict[str, Any], b: Dict[str, Any]) -> Dict[str, Any]:
    pa, pb = a.get("provenance") or {}, b.get("provenance") or {}
    header = []
    for label, key in (("Content ID", "recon_id"), ("Title", "title"), ("Quality", "quality"),
                       ("Time basis", "time_basis"), ("Duration (s)", "duration_s")):
        header.append({"Item": label, "A": a.get(key), "B": b.get(key), "Differs": a.get(key) != b.get(key)})
    header.append({"Item": "Generated", "A": pa.get("generated_at"), "B": pb.get("generated_at"),
                   "Differs": pa.get("generated_at") != pb.get("generated_at")})
    for label, key in (("Entities not shown (limit)", "entities_not_shown"),
                       ("Tracker-only tracks not shown", "tracker_only_tracks_not_shown")):
        header.append({"Item": label, "A": pa.get(key), "B": pb.get(key), "Differs": pa.get(key) != pb.get(key)})

    src_a, src_b = set(pa.get("sources") or []), set(pb.get("sources") or [])
    cams_a = {c["camera_id"]: c for c in a.get("cameras") or []}
    cams_b = {c["camera_id"]: c for c in b.get("cameras") or []}
    cameras = []
    for cam in sorted(set(cams_a) | set(cams_b)):
        ca, cb = cams_a.get(cam), cams_b.get(cam)

        def cal(c):
            if c is None:
                return "not in this scene"
            if not c.get("calibrated"):
                return "uncalibrated (schematic)"
            rms = c.get("calibration_rms_m")
            return f"{c.get('calibration_method')}" + (f", RMS {rms:.3f} m" if isinstance(rms, (int, float)) else "")

        anchored = lambda c: None if c is None else bool(c.get("anchored"))   # noqa: E731
        cameras.append({"camera_id": cam, "calibration A": cal(ca), "calibration B": cal(cb),
                        "start time verified A": anchored(ca), "start time verified B": anchored(cb),
                        "Differs": (cal(ca), anchored(ca)) != (cal(cb), anchored(cb))})

    runs_a, runs_b = pa.get("trajectory_runs") or {}, pb.get("trajectory_runs") or {}
    runs = [{"source_id": s, "dense run A": (runs_a.get(s) or {}).get("run_id"),
             "dense run B": (runs_b.get(s) or {}).get("run_id"),
             "Differs": (runs_a.get(s) or {}).get("run_id") != (runs_b.get(s) or {}).get("run_id")}
            for s in sorted(set(runs_a) | set(runs_b))]

    ents_a = {e["entity_id"]: e for e in a.get("entities") or []}
    ents_b = {e["entity_id"]: e for e in b.get("entities") or []}
    entities = [_entity_row(eid, ents_a.get(eid), ents_b.get(eid)) for eid in sorted(set(ents_a) | set(ents_b))]

    obj_a = {o["object_id"] for o in a.get("scene_objects") or []}
    obj_b = {o["object_id"] for o in b.get("scene_objects") or []}
    link_a = {str(link.get("link_id")): link for link in a.get("links") or []}
    link_b = {str(link.get("link_id")): link for link in b.get("links") or []}
    links = []
    for lid in sorted(set(link_a) | set(link_b)):
        la, lb = link_a.get(lid), link_b.get(lid)
        if la is None or lb is None:
            links.append({"link_id": lid, "change": "only in B" if la is None else "only in A"})
        elif la.get("status") != lb.get("status") or la.get("band") != lb.get("band"):
            links.append({"link_id": lid, "change": f"review {la.get('status')} → {lb.get('status')}, "
                                                    f"band {la.get('band')} → {lb.get('band')}"})

    counts = {k: sum(1 for r in entities if r["change"] == k) for k in ("only in A", "only in B", "changed", "same")}
    return {
        "header": header,
        "sources": {"only_in_a": sorted(src_a - src_b), "only_in_b": sorted(src_b - src_a), "both": sorted(src_a & src_b)},
        "cameras": cameras, "trajectory_runs": runs, "entities": entities, "entity_counts": counts,
        "scene_objects": {"only_in_a": sorted(obj_a - obj_b), "only_in_b": sorted(obj_b - obj_a), "both": len(obj_a & obj_b)},
        "links": links,
        "identical_content": a.get("recon_id") == b.get("recon_id"),
        "note": NOTE,
    }
