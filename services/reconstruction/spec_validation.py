"""Semantic validation of a reconstruction spec before it is compiled to a 3D scene.

The compiler draws exactly what the spec says, so wrong scene meaning has to be stopped here,
before Blender. validate_spec() returns a report:

errors (block compilation)
  SCENE_SETTING      a vehicle entity inside an indoor preset layout (Room, Office, Corridor,
                     Building Entrance, Custom) - unless an explicit investigator override is
                     recorded, which is then labelled on the spec and in the scene;
  NON_PERSON_AVATAR  an entity that is not a person is set to render as a human avatar;
  NON_GROUND_DRAWN   an elevated object class (traffic light, stop sign ...) drawn as a floor
                     entity: its box bottom is not a floor contact point.
warnings (shown, never block, never become events)
  PROXIMITY_NOT_INTERACTION  a vehicle footprint overlaps a person at the same time. Positions
                     converging is NOT a collision and nothing is animated as one.

Nothing here changes an entity's epistemic class; an override adds a label, it does not make
the content more certain.
"""

from __future__ import annotations

import bisect
import math
from typing import Any, Dict, List, Optional

VEHICLE_CLASSES = {"car", "truck", "bus", "motorcycle", "bicycle", "vehicle", "train", "boat"}
# Elevated or mounted objects: the bottom of their image box is not where they touch the floor.
NON_GROUND_CLASSES = {"traffic light", "stop sign", "kite", "airplane", "bird", "clock"}
INDOOR_PRESETS = {"Room", "Office", "Corridor", "Building Entrance", "Custom"}
VEHICLE_HALF_LENGTH_M = 2.05          # prop_vehicle.glb chassis is 4.1 m x 1.85 m
PERSON_RADIUS_M = 0.35
PROXIMITY_STEP_S = 0.25


class SpecValidationError(RuntimeError):
    """Raised when a spec must not be compiled; .report holds the full validation report."""

    def __init__(self, report: Dict[str, Any]):
        self.report = report
        msgs = "; ".join(e["message"] for e in report.get("errors", []))
        super().__init__(f"Reconstruction refused: {msgs}")


def scene_setting_of(spec: Dict[str, Any]) -> Dict[str, Any]:
    env = spec.get("environment") or {}
    ss = dict(spec.get("scene_setting") or {})
    if not ss.get("setting"):
        preset = env.get("preset") or ""
        if env.get("mode") == "preset" and preset:
            ss["setting"] = "indoor" if preset in INDOOR_PRESETS else (
                "unspecified" if preset.startswith("No layout") else "outdoor")
        else:
            ss["setting"] = "unspecified"
        ss.setdefault("preset", preset)
    return ss


def valid_override(override: Optional[Dict[str, Any]]) -> bool:
    """An override must be deliberate: a confirmation flag, a stated reason and a self-declared reviewer."""
    return bool(override and override.get("confirmed") and str(override.get("reason") or "").strip()
                and str(override.get("reviewer") or "").strip())


def _track(e: Dict[str, Any]):
    """(times, x, y, segment id per sample) for fast lookup."""
    s = e["samples"]
    seg = [0] * len(s)
    for n, (i0, i1) in enumerate(e.get("segments") or [[0, len(s) - 1]]):
        for k in range(i0, min(i1, len(s) - 1) + 1):
            seg[k] = n
    return [p["t"] for p in s], [p["x"] for p in s], [p["y"] for p in s], seg


def _pos_at(tr, t: float):
    ts, xs, ys, seg = tr
    i = bisect.bisect_right(ts, t) - 1
    if i < 0:
        return None
    if i >= len(ts) - 1:
        return (xs[-1], ys[-1]) if abs(t - ts[-1]) < 1e-9 else None
    if seg[i] != seg[i + 1]:
        return (xs[i], ys[i]) if abs(t - ts[i]) < 1e-9 else None      # inside a gap: not shown
    dt = ts[i + 1] - ts[i]
    u = 0.0 if dt <= 0 else (t - ts[i]) / dt
    return xs[i] + (xs[i + 1] - xs[i]) * u, ys[i] + (ys[i + 1] - ys[i]) * u


def proximity_warnings(entities: List[Dict[str, Any]], max_pairs: int = 50) -> List[Dict[str, Any]]:
    """Vehicle footprints overlapping a person at the same time (warnings, never events)."""
    veh = [e for e in entities if e.get("kind") == "vehicle" and e.get("samples")]
    ppl = [e for e in entities if e.get("kind") == "person" and e.get("samples")]
    out: List[Dict[str, Any]] = []
    tracks = {id(e): _track(e) for e in veh + ppl}
    for v in veh:
        thr = VEHICLE_HALF_LENGTH_M * float(v.get("render_scale") or 1.0) + PERSON_RADIUS_M   # drawn footprint
        for p in ppl:
            t0 = max(v["samples"][0]["t"], p["samples"][0]["t"])
            t1 = min(v["samples"][-1]["t"], p["samples"][-1]["t"])
            first = None
            n_steps = int(max(t1 - t0, 0) / PROXIMITY_STEP_S) + 1 if t1 >= t0 else 0
            for k in range(min(n_steps, 4000)):
                t = t0 + k * PROXIMITY_STEP_S
                a, b = _pos_at(tracks[id(v)], t), _pos_at(tracks[id(p)], t)
                if a and b and math.hypot(a[0] - b[0], a[1] - b[1]) < thr:
                    first = (t, math.hypot(a[0] - b[0], a[1] - b[1]))
                    break
            if first:
                out.append({
                    "code": "PROXIMITY_NOT_INTERACTION", "severity": "warning",
                    "entities": [v["entity_id"], p["entity_id"]], "t": round(first[0], 2),
                    "distance": round(first[1], 2),
                    "message": (f"{v.get('label')} and {p.get('label')} are drawn within {first[1]:.1f} scene units at "
                                f"t={first[0]:.1f}s. Positions converging is not a collision; no contact is depicted "
                                "and none is implied."),
                })
                if len(out) >= max_pairs:
                    return out
    return out


def validate_spec(spec: Dict[str, Any], override: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    """Return {"ok", "errors", "warnings", "override_applied", "setting"} for a spec."""
    errors: List[Dict[str, Any]] = []
    warnings: List[Dict[str, Any]] = []
    ss = scene_setting_of(spec)
    override = override or ss.get("override")
    ents = spec.get("entities") or []
    override_applied = False

    vehicles = [e for e in ents if e.get("kind") == "vehicle" and e.get("samples")]
    if ss.get("setting") == "indoor" and vehicles:
        msg = (f"{len(vehicles)} vehicle entit{'y' if len(vehicles) == 1 else 'ies'} "
               f"({', '.join(sorted({str(e.get('object_class') or 'vehicle') for e in vehicles}))}) would be drawn "
               f"inside the indoor preset '{ss.get('preset') or 'indoor'}'. Choose an outdoor preset or "
               f"'No layout', or record an investigator override with a reason.")
        if valid_override(override):
            override_applied = True
            warnings.append({"code": "SCENE_SETTING_OVERRIDDEN", "severity": "warning",
                             "message": "INVESTIGATOR OVERRIDE: " + msg + f" Override by {override.get('reviewer')} "
                                        f"(self-declared): {override.get('reason')}",
                             "entities": [e["entity_id"] for e in vehicles]})
        else:
            errors.append({"code": "SCENE_SETTING", "severity": "error", "message": msg,
                           "entities": [e["entity_id"] for e in vehicles]})

    for e in ents:
        if e.get("render") == "rigged" and e.get("kind") != "person":
            errors.append({"code": "NON_PERSON_AVATAR", "severity": "error", "entities": [e["entity_id"]],
                           "message": f"{e.get('label')} ({e.get('object_class') or e.get('kind')}) is not a person "
                                      "and must not be drawn as a human avatar."})
        cls = str(e.get("object_class") or "").lower()
        if cls in NON_GROUND_CLASSES and e.get("samples"):
            errors.append({"code": "NON_GROUND_DRAWN", "severity": "error", "entities": [e["entity_id"]],
                           "message": f"{e.get('label')} ({cls}) is an elevated object; its image box bottom is "
                                      "not a floor position, so it cannot be placed on the floor."})

    warnings += proximity_warnings(ents)
    return {"ok": not errors, "errors": errors, "warnings": warnings, "override_applied": override_applied,
            "setting": ss.get("setting"), "preset": ss.get("preset", "")}


def enforce(spec: Dict[str, Any], override: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    """validate_spec() and raise SpecValidationError when there is any blocking error."""
    rep = validate_spec(spec, override)
    if not rep["ok"]:
        raise SpecValidationError(rep)
    return rep
