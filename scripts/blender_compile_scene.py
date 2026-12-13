"""Blender headless compiler: reconstruction spec (JSON) -> GLB (+ optional stills / .blend).

Run:  blender -b --python-exit-code 1 --python scripts/blender_compile_scene.py -- job.json

job = {"spec": {...} | "spec_path": "...", "output_glb": "...", "stills": [{"view": "...", "t": 3.0,
       "path": "..."}], "still_size": [1280, 720], "blend_path": "...", "stats_path": "..."}

Everything drawn comes from the spec (services/reconstruction/scene_spec.py):
* entities move only along their tracked samples; between samples further apart than the
  spec's gap threshold they are hidden (scale 0, step interpolation), never animated;
* the walk clip is played at the rate the measured floor speed requires (no foot sliding
  from a fixed-rate cycle); slow or stationary samples use the idle clip; heading follows
  the measured velocity and is held when the entity is not moving;
* no door, pick-up, carry or turn animation is created; narrative interactions (hit, attack
  ...) are timeline records only and are never animated, and vehicles and people coming close
  is never presented as a collision;
* every vehicle is its own copy of the vehicle prop (meshes included) with its own action, so
  one vehicle's keyframes can never drive another; only persons are drawn as human avatars,
  objects are labelled box proxies;
* every node carries glTF extras (trace_type, trace_id, epistemic, provenance) that the
  viewer uses for inspection and layer toggles.
The whole evaluated scene is exported as ONE animation (glTF SCENE mode), so the viewer
seeks a single timeline.
"""

from __future__ import annotations

import json
import math
import sys
import time
from pathlib import Path

import bmesh
import bpy
from mathutils import Vector

ROOT = Path(__file__).resolve().parent.parent
BLENDER_ASSETS = ROOT / "outputs" / "blender_assets"
HUMAN_GLB = ROOT / "outputs" / "blender_demo" / "human_civilian.glb"

COLORS = {  # linear-ish sRGB, matching the viewer legend
    "OBSERVED": (0.13, 0.77, 0.37, 1.0),
    "ESTIMATED": (0.23, 0.51, 0.96, 1.0),
    "INFERRED": (0.96, 0.62, 0.04, 1.0),
    "HYPOTHETICAL": (0.66, 0.33, 0.97, 1.0),
}
DECIMATE = {"draft": 0.3, "standard": 0.5, "high": 1.0}
MANNEQUIN = {"body": (0.60, 0.61, 0.63, 1.0), "casualsuit": (0.20, 0.23, 0.28, 1.0), "suit": (0.20, 0.23, 0.28, 1.0),
             "shoes": (0.07, 0.07, 0.08, 1.0), "low-poly": (0.10, 0.10, 0.11, 1.0)}   # LOD: fraction of avatar BODY faces kept (clothes untouched)
MOVE_ON, MOVE_OFF = 0.35, 0.20        # floor speed (units/s) hysteresis for walk vs idle
RUN_SPEED = 2.6                       # m/s, calibrated zones only
MIN_RUN_S = 0.4
MAX_TURN_RAD_S = math.radians(300)    # avatars cannot spin faster than a person turns
SMOOTH_S = 0.5                        # moving-average window for the avatar path (raw path drawn separately)
CAM_HEIGHT_SCHEMATIC = 2.6
# Hidden = scaled to 0.001, not 0: three.js inverts a skinned mesh's world matrix every frame
# (bindMatrixInverse) and a zero scale makes that singular, which explodes the mesh.
HIDDEN = 0.001


# ---------------------------------------------------------------------------
# small helpers
# ---------------------------------------------------------------------------
def _set_interpolation(obj) -> None:
    """Visibility/scale keys step (CONSTANT); path and heading keys LINEAR between tracked samples."""
    ad = obj.animation_data
    if not ad or not ad.action:
        return
    cb = ad.action.layers[0].strips[0].channelbag(ad.action_slot)
    for fc in cb.fcurves:
        kind = "CONSTANT" if fc.data_path == "scale" else "LINEAR"
        for kp in fc.keyframe_points:
            kp.interpolation = kind


_MATS: dict = {}


def mat(name, rgba, alpha=1.0, emission=0.0, rough=0.6):
    key = (name, rgba, alpha, emission)
    if key in _MATS:
        return _MATS[key]
    m = bpy.data.materials.new(name)
    if not m.node_tree:
        m.use_nodes = True
    bsdf = m.node_tree.nodes.get("Principled BSDF")
    bsdf.inputs["Base Color"].default_value = rgba
    bsdf.inputs["Roughness"].default_value = rough
    if alpha < 1.0:
        bsdf.inputs["Alpha"].default_value = alpha
        for attr, val in (("surface_render_method", "BLENDED"), ("blend_method", "BLEND")):
            try:
                setattr(m, attr, val)
            except Exception:
                pass
    if emission > 0:
        bsdf.inputs["Emission Color"].default_value = rgba
        bsdf.inputs["Emission Strength"].default_value = emission
    m.diffuse_color = (rgba[0], rgba[1], rgba[2], alpha)
    _MATS[key] = m
    return m


def tag(obj, trace_type, trace_id, epistemic="", label="", **extra):
    obj["trace_type"] = trace_type
    obj["trace_id"] = str(trace_id)
    if epistemic:
        obj["epistemic"] = epistemic
    if label:
        obj["label"] = label
    for k, v in extra.items():
        if v is None:
            continue
        obj[k] = json.dumps(v) if isinstance(v, (dict, list)) else v
    return obj


def link(obj, coll=None):
    (coll or bpy.context.scene.collection).objects.link(obj)
    return obj


def mesh_obj(name, bm, material=None, coll=None):
    me = bpy.data.meshes.new(name)
    bm.to_mesh(me)
    bm.free()
    if material:
        me.materials.append(material)
    return link(bpy.data.objects.new(name, me), coll)


def disc_bm(r=1.0, n=32, z=0.0):
    bm = bmesh.new()
    verts = [bm.verts.new((r * math.cos(2 * math.pi * i / n), r * math.sin(2 * math.pi * i / n), z)) for i in range(n)]
    bm.faces.new(verts)
    return bm


def ring_bm(r0, r1, n=40, z=0.0):
    bm = bmesh.new()
    inner = [bm.verts.new((r0 * math.cos(2 * math.pi * i / n), r0 * math.sin(2 * math.pi * i / n), z)) for i in range(n)]
    outer = [bm.verts.new((r1 * math.cos(2 * math.pi * i / n), r1 * math.sin(2 * math.pi * i / n), z)) for i in range(n)]
    for i in range(n):
        j = (i + 1) % n
        bm.faces.new((inner[i], outer[i], outer[j], inner[j]))
    return bm


def box_bm(w, d, h, z0=0.0):
    bm = bmesh.new()
    bmesh.ops.create_cube(bm, size=1.0)
    for v in bm.verts:
        v.co.x *= w
        v.co.y *= d
        v.co.z = (v.co.z + 0.5) * h + z0
    return bm


def ribbon_bm(points, width=0.05, z=0.01, bm=None):
    """Flat strip along a polyline (3D points allowed; strip is horizontal-normal)."""
    bm = bm or bmesh.new()
    if len(points) < 2:
        return bm
    half = width / 2.0
    left, right = [], []
    for i, p in enumerate(points):
        a = Vector(points[max(i - 1, 0)])
        b = Vector(points[min(i + 1, len(points) - 1)])
        d = Vector((b.x - a.x, b.y - a.y, 0.0))
        if d.length < 1e-6:
            d = Vector((1.0, 0.0, 0.0))
        d.normalize()
        nrm = Vector((-d.y, d.x, 0.0)) * half
        pz = p[2] if len(p) > 2 else z
        left.append(bm.verts.new((p[0] + nrm.x, p[1] + nrm.y, pz)))
        right.append(bm.verts.new((p[0] - nrm.x, p[1] - nrm.y, pz)))
    for i in range(len(points) - 1):
        if (Vector(points[i + 1][:2]) - Vector(points[i][:2])).length < 1e-6 and len(points[i]) < 3:
            continue
        try:
            bm.faces.new((left[i], right[i], right[i + 1], left[i + 1]))
        except ValueError:
            pass
    return bm


def look_at(obj, target):
    d = Vector(target) - obj.location
    obj.rotation_mode = "QUATERNION"
    obj.rotation_quaternion = d.to_track_quat("-Z", "Y")


def _smooth(vals, ts, window_s):
    out = []
    for i, t in enumerate(ts):
        acc = [v for v, tt in zip(vals, ts) if abs(tt - t) <= window_s / 2]
        out.append(sum(acc) / len(acc))
    return out


def _unwrap(prev, ang):
    while ang - prev > math.pi:
        ang -= 2 * math.pi
    while ang - prev < -math.pi:
        ang += 2 * math.pi
    return ang


def _bake_shape_keys(obj):
    """Freeze the current shape-key mix (MPFB body shape) into the mesh; drops morph targets."""
    import numpy as np

    sk = obj.data.shape_keys
    if not sk:
        return
    n = len(obj.data.vertices)
    co = np.empty(n * 3, dtype=np.float32)
    sk.key_blocks[0].data.foreach_get("co", co)
    mixed = co.copy()
    for kb in sk.key_blocks[1:]:
        if kb.mute or kb.value == 0:
            continue
        k = np.empty(n * 3, dtype=np.float32)
        r = np.empty(n * 3, dtype=np.float32)
        kb.data.foreach_get("co", k)
        kb.relative_key.data.foreach_get("co", r)
        mixed += kb.value * (k - r)
    obj.shape_key_clear()
    obj.data.vertices.foreach_set("co", mixed)
    obj.data.update()


def _strip_helpers(obj) -> int:
    """MPFB base meshes carry helper geometry (hair/tights/skirt helpers, joint cubes) that MPFB
    normally hides with a mask; the glTF export lost the mask. After merging UV-seam
    duplicates the body is one connected part, the helpers are loose parts: keep the largest."""
    bm = bmesh.new()
    bm.from_mesh(obj.data)
    bmesh.ops.remove_doubles(bm, verts=bm.verts, dist=1e-5)
    bm.verts.ensure_lookup_table()
    comp = [-1] * len(bm.verts)
    sizes = []
    for v in bm.verts:
        if comp[v.index] >= 0:
            continue
        cid, stack, n = len(sizes), [v], 0
        comp[v.index] = cid
        while stack:
            cur = stack.pop()
            n += 1
            for e in cur.link_edges:
                o = e.other_vert(cur)
                if comp[o.index] < 0:
                    comp[o.index] = cid
                    stack.append(o)
        sizes.append(n)
    keep = max(range(len(sizes)), key=sizes.__getitem__)
    drop = [v for v in bm.verts if comp[v.index] != keep]
    bmesh.ops.delete(bm, geom=drop, context="VERTS")
    bm.to_mesh(obj.data)
    bm.free()
    obj.data.update()
    return len(drop)


def _decimate(obj, ratio):
    if ratio >= 0.999:
        return
    mod = obj.modifiers.new("LOD", "DECIMATE")
    mod.ratio = ratio
    mod.use_collapse_triangulate = True
    while obj.modifiers[0] != mod:                     # decimate before the armature deform
        with bpy.context.temp_override(object=obj, active_object=obj):
            bpy.ops.object.modifier_move_up(modifier=mod.name)
    with bpy.context.temp_override(object=obj, active_object=obj, selected_objects=[obj]):
        bpy.ops.object.modifier_apply(modifier=mod.name)


# ---------------------------------------------------------------------------
# human template
# ---------------------------------------------------------------------------
class HumanTemplate:
    def __init__(self, quality):
        before = set(bpy.data.objects)
        bpy.ops.import_scene.gltf(filepath=str(HUMAN_GLB))
        new = [o for o in bpy.data.objects if o not in before]
        for o in new:                      # stray helper objects in the asset
            if o.type == "MESH" and o.parent is None:
                bpy.data.objects.remove(o, do_unlink=True)
        self.rig = next(o for o in bpy.data.objects if o.type == "ARMATURE" and o in new)
        self.children = [o for o in self.rig.children]
        if self.rig.animation_data:
            self.rig.animation_data_clear()
        self.clips = {a.name.split(".")[0].lower(): a for a in bpy.data.actions}
        # Neutral mannequin: the avatar shows where a person was, never what they looked like.
        # Hair cards and eyebrows are removed; skin and clothing become flat neutral materials,
        # so no hair style, skin tone or clothing pattern is implied.
        for c in list(self.children):
            if c.type == "MESH" and any(k in c.name.lower() for k in ("short02", "eyebrow", "hair")):
                self.children.remove(c)
                bpy.data.objects.remove(c, do_unlink=True)
        for c in self.children:
            if c.type != "MESH":
                continue
            _bake_shape_keys(c)
            if c.name == "Human":                         # the body mesh only (clothes keep full detail)
                self.helper_verts_removed = _strip_helpers(c)
                _decimate(c, DECIMATE.get(quality, 0.5))
            part = c.name.split(".")[-1].lower()
            rgba = MANNEQUIN.get(next((k for k in MANNEQUIN if k in part), "body"))
            c.data.materials.clear()
            c.data.materials.append(mat(f"Mannequin_{part}", rgba, rough=0.65))
        for img in list(bpy.data.images):
            if img.users == 0:
                bpy.data.images.remove(img)
        self.helper_verts_removed = getattr(self, "helper_verts_removed", 0)
        self.faces = sum(len(c.data.polygons) for c in self.children if c.type == "MESH")
        self.walk_speed = self._measure_cycle_speed("walk", 1.3)
        self.run_speed = self._measure_cycle_speed("run", 1.55)
        self.floor_z = self._measure_floor_offset()
        self.count = 0

    def _measure_cycle_speed(self, clip_name: str, default: float) -> float:
        """Ground speed implied by a cyclic locomotion clip: foot travel / cycle time."""
        act = self.clips.get(clip_name)
        if act is None:
            return default
        rig = self.rig
        rig.animation_data_create()
        rig.animation_data.action = act
        try:
            rig.animation_data.action_slot = act.slots[0]
        except Exception:
            pass
        sc = bpy.context.scene
        foot = rig.pose.bones.get("mixamorig:LeftFoot")
        ys = []
        f0, f1 = int(act.frame_range[0]), int(act.frame_range[1])
        for f in range(f0, f1 + 1):
            sc.frame_set(f)
            ys.append((rig.matrix_world @ foot.head).y)
        rig.animation_data_clear()
        stride = (max(ys) - min(ys)) if ys else 0.6
        cycle_s = max(f1 - f0, 1) / sc.render.fps
        return max(0.6, min(3.5, 2 * stride / cycle_s))

    def _measure_floor_offset(self) -> float:
        """Offset Z so shoe soles rest on z=0 during Idle instead of sinking/hovering."""
        act = self.clips.get("idle")
        rig = self.rig
        if act is not None:
            rig.animation_data_create()
            rig.animation_data.action = act
            try:
                rig.animation_data.action_slot = act.slots[0]
            except Exception:
                pass
        sc = bpy.context.scene
        sc.frame_set(1)
        deps = bpy.context.evaluated_depsgraph_get()
        shoe_zs = []
        for c in self.children:
            if c.type == "MESH" and ("shoe" in c.name.lower() or "foot" in c.name.lower()):
                ev = c.evaluated_get(deps)
                shoe_zs.extend((ev.matrix_world @ v.co).z for v in ev.data.vertices)
        if rig.animation_data:
            rig.animation_data_clear()
        if not shoe_zs:
            return 0.0
        min_z = min(shoe_zs)
        return round(max(-0.08, min(0.08, -min_z)), 4)

    def instance(self, name):
        self.count += 1
        rig = self.rig.copy()
        rig.name = name
        link(rig)
        for c in self.children:
            m = c.copy()
            m.name = f"{name}_{c.name.split('.')[-1]}"
            m.parent = rig
            for mod in m.modifiers:
                if mod.type == "ARMATURE":
                    mod.object = rig
            link(m)
        return rig

    def remove(self):
        for c in self.children:
            bpy.data.objects.remove(c, do_unlink=True)
        bpy.data.objects.remove(self.rig, do_unlink=True)


class VehicleTemplate:
    """prop_vehicle.glb imported once; every vehicle entity gets its own root and its own mesh copies.

    The root is a new object (no animation data), so keyframes inserted on one vehicle create
    that vehicle's own action. (Object.copy() of an animated root would share the action, which
    made every vehicle follow every other vehicle's keyframes.)
    """

    def __init__(self, path):
        before = set(bpy.data.objects)
        bpy.ops.import_scene.gltf(filepath=str(path))
        self.objs = [o for o in bpy.data.objects if o not in before]
        for o in self.objs:
            if o.animation_data:
                o.animation_data_clear()
        roots = [o for o in self.objs if o.parent is None]
        self.root = roots[0] if len(roots) == 1 else None
        self.top = [c for c in (self.root.children if self.root else roots)]

    def instance(self, name):
        root = link(bpy.data.objects.new(name, None))

        def rec(src, parent):
            c = src.copy()                      # mesh data shared, object (and transform) copied
            if c.animation_data:
                c.animation_data_clear()
            c.name = f"{name}_{src.name.split('.')[0]}"
            link(c)
            c.parent = parent
            c.matrix_parent_inverse = src.matrix_parent_inverse.copy()
            for ch in src.children:
                rec(ch, c)

        for t in self.top:
            rec(t, root)
        return root

    def remove(self):
        for o in self.objs:
            bpy.data.objects.remove(o, do_unlink=True)


# ---------------------------------------------------------------------------
# compile
# ---------------------------------------------------------------------------
def compile_spec(job: dict) -> dict:
    t_start = time.perf_counter()
    spec = job.get("spec") or json.loads(Path(job["spec_path"]).read_text(encoding="utf-8"))
    out_glb = Path(job["output_glb"])
    out_glb.parent.mkdir(parents=True, exist_ok=True)
    quality = spec.get("quality", "standard")

    bpy.ops.wm.read_factory_settings(use_empty=True)
    sc = bpy.context.scene
    fps = int(spec.get("fps", 24))
    sc.render.fps = fps
    sc.frame_start = 1
    sc.frame_end = max(fps, int(math.ceil(float(spec["duration_s"]) * fps)) + 1)
    frame = lambda t: 1.0 + float(t) * fps  # noqa: E731

    stats = {"recon_id": spec.get("recon_id"), "quality": quality, "rigged": 0, "proxies": 0, "markers": 0,
             "scene_objects": 0, "links": 0, "zones": 0, "cameras": 0}
    bounds = []

    # ---- environment preset (legacy / illustrative only) ----
    env = spec.get("environment", {})
    setting = spec.get("scene_setting") or {}
    env_label = "Illustrative preset (not from evidence)"
    if setting.get("override"):
        env_label += " - " + str(setting.get("override_label") or "INVESTIGATOR OVERRIDE")
    if env.get("mode") == "preset":
        slug = str(env.get("preset") or "room").lower().replace(" ", "_")
        p = BLENDER_ASSETS / f"env_{slug}.glb"
        p = p if p.is_file() else BLENDER_ASSETS / "env_room.glb"
        if p.is_file():
            before = set(bpy.data.objects)
            bpy.ops.import_scene.gltf(filepath=str(p))
            for o in bpy.data.objects:
                if o not in before:
                    if o.animation_data:
                        o.animation_data_clear()
                    tag(o, "environment", o.name, "HYPOTHETICAL", env_label, setting=setting.get("setting", ""),
                        override=setting.get("override"))
                    if o.type == "MESH":
                        for v in o.bound_box:
                            wv = o.matrix_world @ Vector(v)
                            bounds.append((wv.x, wv.y))

    # ---- optional hypothetical props mentioned explicitly in narrative ----
    for idx_p, pr in enumerate(spec.get("props", [])):
        if (BLENDER_ASSETS / "prop_backpack.glb").is_file() and any(
            k in str(pr.get("label") or "").lower() for k in ("bag", "backpack", "handbag", "suitcase", "briefcase", "package")
        ):
            before = set(bpy.data.objects)
            bpy.ops.import_scene.gltf(filepath=str(BLENDER_ASSETS / "prop_backpack.glb"))
            for o in bpy.data.objects:
                if o not in before:
                    if o.parent is None:
                        o.location = (float(pr.get("x", 0)), float(pr.get("y", 0)), float(pr.get("z", 0)))
                    tag(o, "scene_object", f"PROP-{idx_p}", pr.get("epistemic", "HYPOTHETICAL"),
                        f"{pr.get('label', 'Object')} (HYPOTHETICAL)", action=pr.get("action", ""), t=pr.get("t", 0.0))

    # ---- zones (floors where cameras see) ----
    zone_by = {}
    for z in spec.get("zones", []):
        zone_by[z["zone_id"]] = z
        if not z.get("extent"):
            continue
        ox, oy = z["origin"]
        x0, y0, x1, y1 = z["extent"]
        X0, Y0, X1, Y1 = x0 + ox, y0 + oy, x1 + ox, y1 + oy
        bounds += [(X0, Y0), (X1, Y1)]
        bm = bmesh.new()
        vs = [bm.verts.new(v) for v in ((X0, Y0, 0), (X1, Y0, 0), (X1, Y1, 0), (X0, Y1, 0))]
        bm.faces.new(vs)
        floor = mesh_obj(f"ZONE_{z['zone_id']}", bm, mat("Floor_cal" if z["calibrated"] else "Floor_schematic",
                                                          (0.20, 0.23, 0.27, 1.0) if z["calibrated"] else (0.16, 0.17, 0.20, 1.0), rough=0.9))
        tag(floor, "zone", z["zone_id"], "ESTIMATED", z["label"], calibrated=z["calibrated"],
            synchronised=z.get("synchronised", False), extent=[X0, Y0, X1, Y1])
        # border (dashed when uncalibrated) and 1 m grid when calibrated
        edge = [(X0, Y0), (X1, Y0), (X1, Y1), (X0, Y1), (X0, Y0)]
        bm = bmesh.new()
        if z["calibrated"]:
            ribbon_bm([(*p, 0.012) for p in edge], 0.06, bm=bm)
            gx = math.floor(X0) + 1
            while gx < X1:
                ribbon_bm([(gx, Y0, 0.006), (gx, Y1, 0.006)], 0.015, bm=bm)
                gx += 1
            gy = math.floor(Y0) + 1
            while gy < Y1:
                ribbon_bm([(X0, gy, 0.006), (X1, gy, 0.006)], 0.015, bm=bm)
                gy += 1
        else:
            for (ax, ay), (bx, by) in zip(edge[:-1], edge[1:]):
                n = max(2, int(math.hypot(bx - ax, by - ay) / 0.5))
                for k in range(0, n, 2):
                    p0 = (ax + (bx - ax) * k / n, ay + (by - ay) * k / n, 0.012)
                    p1 = (ax + (bx - ax) * (k + 1) / n, ay + (by - ay) * (k + 1) / n, 0.012)
                    ribbon_bm([p0, p1], 0.06, bm=bm)
        b = mesh_obj(f"ZONE_{z['zone_id']}_border", bm, mat("ZoneBorder", (0.55, 0.62, 0.72, 1.0)))
        tag(b, "zone_border", z["zone_id"], "ESTIMATED", z["label"])
        stats["zones"] += 1

    # ---- cameras: marker, frustum, exported viewpoint ----
    for c in spec.get("cameras", []):
        z = zone_by.get(c["zone_id"])
        if not z or not z.get("extent"):
            continue
        ox, oy = z["origin"]
        x0, y0, x1, y1 = z["extent"]
        X0, Y0, X1, Y1 = x0 + ox, y0 + oy, x1 + ox, y1 + oy
        if c.get("position"):
            px, py = c["position"][0] + ox, c["position"][1] + oy
            pz = c["position"][2] if len(c["position"]) > 2 else CAM_HEIGHT_SCHEMATIC
            basis = "investigator-measured"
        else:
            px, py, pz = (X0 + X1) / 2, Y0 - 1.2, CAM_HEIGHT_SCHEMATIC
            basis = "schematic (camera position not measured)"
        body = mesh_obj(f"CAM_{c['camera_id']}", box_bm(0.35, 0.22, 0.22, -0.11), mat("CamBody", (0.85, 0.85, 0.9, 1.0), emission=0.4))
        body.location = (px, py, pz)
        look_at(body, ((X0 + X1) / 2, (Y0 + Y1) / 2, 0))
        tag(body, "camera", c["camera_id"], "OBSERVED" if c.get("position") else "ESTIMATED", c["camera_id"],
            source_id=c["source_id"], source_name=c["source_name"], sha256=c.get("sha256", ""),
            calibrated=c["calibrated"], position_basis=basis, recorded_start=c.get("recorded_start", ""),
            anchored=c.get("anchored", False), image_size=c.get("image_size"))
        bm = bmesh.new()
        for corner in ((X0, Y0), (X1, Y0), (X1, Y1), (X0, Y1)):
            ribbon_bm([(px, py, pz), (corner[0], corner[1], 0.02)], 0.025, bm=bm)
        fr = mesh_obj(f"FOV_{c['camera_id']}", bm, mat("FOV", (0.9, 0.9, 0.95, 1.0), alpha=0.35, emission=0.3))
        tag(fr, "fov", c["camera_id"], "ESTIMATED", f"{c['camera_id']} field of view",
            position_basis="frustum to the zone the camera images (" + basis + ")")
        cam_data = bpy.data.cameras.new(f"VIEW_{c['camera_id']}")
        cam_data.lens = 22
        cam = link(bpy.data.objects.new(f"VIEW_{c['camera_id']}", cam_data))
        cam.location = (px, py, pz)
        look_at(cam, ((X0 + X1) / 2, (Y0 + Y1) / 2, 0.3))
        tag(cam, "view", c["camera_id"], "ESTIMATED", f"{c['camera_id']} viewpoint", position_basis=basis)
        bounds.append((px, py))
        stats["cameras"] += 1

    # ---- static scene objects detected by the tracker ----
    for o in spec.get("scene_objects", []):
        w, d, h = o["size"]
        ob = mesh_obj(f"OBJ_{o['object_id']}", box_bm(w, d, h), mat("SceneObject", (0.55, 0.58, 0.62, 1.0), alpha=0.75))
        ob.location = (o["x"], o["y"] + d / 2.0, 0)   # box sits behind its observed front edge
        tag(ob, "scene_object", o["object_id"], "ESTIMATED", o["label"], object_class=o["object_class"],
            size_basis=o["size_basis"], position_basis=o["position_basis"], frames_seen=o["frames_seen"],
            mean_conf=o["mean_conf"], run_id=o["run_id"], reference_frame=o["reference_frame"],
            camera_id=o["camera_id"], merged_track_ids=o.get("merged_track_ids", []))
        stats["scene_objects"] += 1

    # ---- entities ----
    tmpl = None
    if any(e.get("render") == "rigged" for e in spec.get("entities", [])) and HUMAN_GLB.is_file():
        tmpl = HumanTemplate(quality)
    vtmpl = None
    disc_mat = mat("Uncertainty", COLORS["ESTIMATED"][:3] + (1.0,), alpha=0.28, emission=0.2)
    traj_mat = mat("Trajectory", COLORS["ESTIMATED"], emission=0.6)
    obs_mat = mat("EvidenceMarker", COLORS["OBSERVED"], emission=1.2)

    for idx, e in enumerate(spec.get("entities", [])):
        samples = e["samples"]
        if not samples:
            continue
        cat = e.get("presence") or "HYPOTHETICAL"     # never default an entity to OBSERVED
        z = zone_by.get(e.get("zone_id"))
        calibrated = bool(z and z.get("calibrated"))
        dt = float(e.get("sample_dt") or 0.0)
        ts = [p["t"] for p in samples]
        xs = _smooth([p["x"] for p in samples], ts, SMOOTH_S) if dt and dt < SMOOTH_S else [p["x"] for p in samples]
        ys = _smooth([p["y"] for p in samples], ts, SMOOTH_S) if dt and dt < SMOOTH_S else [p["y"] for p in samples]
        bounds += list(zip(xs, ys))
        name = f"ENT_{idx:02d}_{e['entity_id'].replace(':', '_')}"
        prov = {"source_id": e.get("source_id"), "track_id": e.get("track_id"), "camera_id": e.get("camera_id"),
                "samples": len(samples), "evidence_samples": e.get("evidence_samples"),
                "sample_source": e.get("sample_source"), "segments": e["segments"]}
        if e.get("render") == "rigged" and e.get("kind") == "person" and tmpl:
            root = tmpl.instance(name)
            stats["rigged"] += 1
        elif e["kind"] == "vehicle" and (BLENDER_ASSETS / "prop_vehicle.glb").is_file():
            if vtmpl is None:
                vtmpl = VehicleTemplate(BLENDER_ASSETS / "prop_vehicle.glb")
            root = vtmpl.instance(name)
            stats["proxies"] += 1
            stats["vehicles"] = stats.get("vehicles", 0) + 1
        elif e["kind"] == "person":
            h = 1.7
            bm = bmesh.new()
            bmesh.ops.create_cone(bm, cap_ends=True, segments=16, radius1=0.22, radius2=0.18, depth=h)
            for v in bm.verts:
                v.co.z += h / 2
            root = mesh_obj(name, bm, mat(f"Proxy_{cat}", COLORS.get(cat, COLORS["ESTIMATED"]), alpha=0.85))
            stats["proxies"] += 1
        else:                                   # generic object: labelled box proxy, never a person shape
            root = mesh_obj(name, box_bm(0.45, 0.45, 0.45), mat(f"ObjProxy_{cat}", COLORS.get(cat, COLORS["ESTIMATED"]),
                                                               alpha=0.8))
            stats["proxies"] += 1
            stats["objects"] = stats.get("objects", 0) + 1
        tag(root, "entity", e["entity_id"], cat, e["label"], kind=e["kind"], object_class=e.get("object_class"),
            position_epistemic=e.get("position"), position_basis=e.get("position_basis"),
            appearance=e.get("appearance"), actions=e.get("actions"), mean_conf=e.get("mean_conf"),
            render=e.get("render"), provenance=prov, source_type=e.get("source_type"),
            floor_position_valid=e.get("floor_position_valid", True))
        ring = mesh_obj(f"{name}_ring", ring_bm(0.30, 0.38, z=0.02), mat(f"Ring_{cat}", COLORS.get(cat, COLORS["HYPOTHETICAL"]), emission=1.0))
        ring.parent = root
        tag(ring, "entity_ring", e["entity_id"], cat, e["label"])
        disc = mesh_obj(f"{name}_uncert", disc_bm(1.0, 40, 0.015), disc_mat)
        tag(disc, "uncertainty", e["entity_id"], "ESTIMATED", f"{e['label']} position uncertainty",
            basis=("radius = local metres-per-pixel x foot-point pixel sigma (+ calibration RMS)" if calibrated
                   else "uncalibrated camera: fixed nominal radius, NOT a metric uncertainty"))

        # visibility windows: each segment shown for its own sampling interval only
        for obj in (root, disc):
            obj.rotation_mode = "XYZ"
        root.scale = (HIDDEN,) * 3
        root.keyframe_insert("scale", frame=1)
        disc.scale = (0, 0, 0)
        disc.keyframe_insert("scale", frame=1)
        half = max(dt / 2.0, 0.5 / fps) if dt else 0.5 / fps
        vis_scale = float(e.get("render_scale") or 1.0)       # < 1 only for labelled schematic markers
        if vis_scale != 1.0:
            root["size_basis"] = str(e.get("size_basis") or "not to scale")
        for i0, i1 in e["segments"]:
            f_on, f_off = frame(max(ts[i0] - half, 0)), frame(ts[i1] + half)
            root.scale = (vis_scale,) * 3
            root.keyframe_insert("scale", frame=f_on)
            root.scale = (HIDDEN,) * 3
            root.keyframe_insert("scale", frame=f_off)
            for k in range(i0, i1 + 1):
                r = samples[k].get("r")
                rad = float(r) if (r is not None and calibrated) else 0.45
                disc.scale = (rad, rad, 1)
                disc.keyframe_insert("scale", frame=frame(max(ts[k] - half, 0)) if k == i0 else frame(ts[k]))
            disc.scale = (0, 0, 0)
            disc.keyframe_insert("scale", frame=f_off)

        # floor speed per sample (within a segment only), then walk/idle runs with hysteresis
        speeds = [0.0] * len(samples)
        vel = [(0.0, 0.0)] * len(samples)
        for i0, i1 in e["segments"]:
            for k in range(i0, i1 + 1):
                a, b = max(k - 1, i0), min(k + 1, i1)
                dtk = ts[b] - ts[a]
                if dtk > 0:
                    vel[k] = ((xs[b] - xs[a]) / dtk, (ys[b] - ys[a]) / dtk)
                    speeds[k] = math.hypot(*vel[k])
        runs = []
        for i0, i1 in e["segments"]:
            state, start = None, i0
            for k in range(i0, i1 + 1):
                st = "walk" if speeds[k] > (MOVE_OFF if state == "walk" else MOVE_ON) else "idle"
                if state is None:
                    state = st
                elif st != state:
                    runs.append([state, start, k - 1])
                    state, start = st, k
            runs.append([state, start, i1])
        merged = []
        for r in runs:          # absorb flicker shorter than MIN_RUN_S into the previous run (same segment)
            if merged and merged[-1][2] + 1 == r[1] and (ts[r[2]] - ts[r[1]]) < MIN_RUN_S                     and not any(r[1] == i0 for i0, _ in e["segments"]):
                merged[-1][2] = r[2]
            else:
                merged.append(r)
        walking = [False] * len(samples)
        for st, a, b in merged:
            for k in range(a, b + 1):
                walking[k] = st == "walk"

        # heading: pre-orient initial idle to upcoming walking heading; smooth turns & ease-in/out motion
        target = [math.atan2(vel[k][0], -vel[k][1]) if walking[k] else None for k in range(len(samples))]
        known = [y for y in target if y is not None]
        last = known[0] if known else 0.0
        yaw_basis = "from measured direction of travel" if known else "not determined (entity never walked); default facing"
        floor_z = tmpl.floor_z if (root.type == "ARMATURE" and tmpl) else 0.0

        def _insert_pose(t_val: float, x_val: float, y_val: float, yaw_val: float) -> None:
            root.location = (x_val, y_val, floor_z)
            root.rotation_euler = (0, 0, yaw_val)
            disc.location = (x_val, y_val, 0)
            f_val = frame(t_val)
            root.keyframe_insert("location", frame=f_val)
            root.keyframe_insert("rotation_euler", frame=f_val)
            disc.keyframe_insert("location", frame=f_val)

        seg_of = {}
        for i0, i1 in e["segments"]:
            for kk in range(i0, i1 + 1):
                seg_of[kk] = (i0, i1)

        prev_k_time = None
        prev_yaw = last
        for k in range(len(samples)):
            if target[k] is not None:
                goal = _unwrap(last, target[k])
                step = MAX_TURN_RAD_S * max(ts[k] - ts[k - 1], 1.0 / fps) if k else math.pi
                last = last + max(-step, min(step, goal - last))

            if k > 0 and seg_of.get(k) == seg_of.get(k - 1) and (ts[k] - ts[k - 1]) > 0.30:
                seg_dt = ts[k] - ts[k - 1]
                dist_xy = math.hypot(xs[k] - xs[k - 1], ys[k] - ys[k - 1])
                if dist_xy > 0.25:
                    n_sub = min(16, max(2, int(round(seg_dt / 0.25))))
                    ease_start = not walking[k - 1] or (k - 1 == seg_of[k][0])
                    ease_end = (k + 1 >= len(samples)) or not walking[min(k + 1, len(samples) - 1)]
                    for si in range(1, n_sub):
                        u = si / n_sub
                        if ease_start and ease_end:
                            s = u * u * (3.0 - 2.0 * u)
                        elif ease_start:
                            s = u * u
                        elif ease_end:
                            s = 1.0 - (1.0 - u) * (1.0 - u)
                        else:
                            s = u
                        ix = xs[k - 1] + (xs[k] - xs[k - 1]) * s
                        iy = ys[k - 1] + (ys[k] - ys[k - 1]) * s
                        iyaw = prev_yaw + (last - prev_yaw) * (u * u * (3.0 - 2.0 * u))
                        _insert_pose(ts[k - 1] + seg_dt * u, ix, iy, iyaw)
            _insert_pose(ts[k], xs[k], ys[k], last)
            prev_k_time = ts[k]
            prev_yaw = last
        root["orientation_basis"] = yaw_basis
        for obj in (root, disc):
            _set_interpolation(obj)

        # skeletal clips: walk at measured speed / idle (plus explicit narrative actions), smooth NLA blends
        is_narrative_hyp = e.get("presence") in ("HYPOTHETICAL", "INFERRED") and e.get("sample_source") == "Event3D list"
        _NARR_CLIP = {"picks_up": "pickup", "drops": "drop", "exits": "opendoor", "stops": "lookaround", "runs": "run"}
        if root.type == "ARMATURE" and tmpl:
            tracks = [root.animation_data.nla_tracks.new() for _ in range(2)]
            for n, (st, a, b) in enumerate(merged):
                f0 = int(math.floor(frame(max(ts[a] - half, 0))))
                f1 = int(math.ceil(frame(ts[b] + half)))
                if f1 - f0 < 2:
                    f1 = f0 + 2
                mean_v = sum(speeds[a:b + 1]) / max(b - a + 1, 1)
                clip = "walk" if st == "walk" else "idle"
                if st == "walk" and calibrated and mean_v > RUN_SPEED and "run" in tmpl.clips:
                    clip = "run"
                elif is_narrative_hyp:
                    act_tag = str(samples[a].get("action") or samples[b].get("action") or "").lower()
                    if act_tag == "runs" and "run" in tmpl.clips and mean_v > 0.2:
                        clip = "run"
                    elif st == "idle" and act_tag in _NARR_CLIP and _NARR_CLIP[act_tag] in tmpl.clips:
                        clip = _NARR_CLIP[act_tag]
                act = tmpl.clips.get(clip) or tmpl.clips.get("idle")
                blend = min(8, max(2, (f1 - f0) // 3))
                s0 = max(1, f0 - (blend if n else 0))
                try:
                    strip = tracks[n % 2].strips.new(f"{clip}_{n}", s0, act)
                except RuntimeError:          # very short neighbouring run: use a fresh track
                    tracks.append(root.animation_data.nla_tracks.new())
                    strip = tracks[-1].strips.new(f"{clip}_{n}", s0, act)
                try:
                    strip.action_slot = act.slots[0]
                except Exception:
                    pass
                cyc = act.frame_range[1] - act.frame_range[0]
                scale = 1.0
                if clip in ("walk", "run") and mean_v > 0:
                    ref_spd = tmpl.walk_speed if clip == "walk" else tmpl.run_speed
                    scale = max(0.5, min(2.5, ref_spd / mean_v))
                strip.scale = scale
                length = (f1 + blend) - strip.frame_start
                strip.repeat = max(0.05, length / max(cyc * scale, 1.0))
                strip.extrapolation = "NOTHING"
                strip.blend_in = blend if n else 0
                strip.blend_out = blend
                strip.use_auto_blend = False

        # raw trajectory (every tracked sample, per segment) and evidence markers
        bm = bmesh.new()
        for i0, i1 in e["segments"]:
            pts = [(samples[k]["x"], samples[k]["y"], 0.03) for k in range(i0, i1 + 1)]
            if len(pts) >= 2:
                ribbon_bm(pts, 0.05, bm=bm)
        if bm.faces:
            tr = mesh_obj(f"{name}_path", bm, traj_mat)
            tag(tr, "trajectory", e["entity_id"], "ESTIMATED", f"{e['label']} tracked path",
                basis=e.get("position_basis"), note="raw tracked positions; breaks are gaps with no observation")
        else:
            bm.free()
        for k, p in enumerate(samples):
            if not p.get("obs_id"):
                continue
            bm = bmesh.new()
            bmesh.ops.create_icosphere(bm, subdivisions=1, radius=0.09)
            mk = mesh_obj(f"EV_{p['obs_id']}", bm, obs_mat)
            mk.location = (p["x"], p["y"], 0.12)
            tag(mk, "evidence", p["obs_id"], "OBSERVED", f"{e['label']} detection @ {p['t_source']:.2f}s",
                entity_id=e["entity_id"], t=p["t"], t_source=p["t_source"], frame=p.get("frame"),
                confidence=p.get("conf"), review=p.get("review"), keyframe=Path(p.get("keyframe") or "").name,
                bbox=p.get("bbox"), camera_id=e.get("camera_id"))
            stats["markers"] += 1

    # ---- inferred links: elevated dashed arcs, explicitly not a path ----
    ent_pos = {}
    for e in spec.get("entities", []):
        if e["samples"]:
            ent_pos[e["entity_id"]] = (e["samples"][0], e["samples"][-1])
    for ln in spec.get("links", []):
        if ln["from"] not in ent_pos or ln["to"] not in ent_pos:
            continue
        a = ent_pos[ln["from"]][1]
        b = ent_pos[ln["to"]][0]
        pts = []
        n = 24
        for i in range(n + 1):
            u = i / n
            pts.append((a["x"] + (b["x"] - a["x"]) * u, a["y"] + (b["y"] - a["y"]) * u, 0.3 + 2.6 * 4 * u * (1 - u)))
        bm = bmesh.new()
        for i in range(0, n, 2):
            ribbon_bm([pts[i], pts[i + 1]], 0.08, bm=bm)
        arc = mesh_obj(f"LINK_{ln['link_id']}", bm, mat("Inferred", COLORS["INFERRED"], emission=0.8))
        tag(arc, "link", ln["link_id"], "INFERRED", f"Possible same object ({ln['band']})", path="unknown",
            note=ln["note"], similarity=ln.get("similarity"), review=ln.get("status"), from_entity=ln["from"],
            to_entity=ln["to"])
        stats["links"] += 1

    if tmpl:
        tmpl.remove()
    if vtmpl:
        vtmpl.remove()

    # ---- overview camera and lights (lights are for Blender stills only) ----
    if bounds:
        xs_ = [p[0] for p in bounds]
        ys_ = [p[1] for p in bounds]
        cx, cy = (min(xs_) + max(xs_)) / 2, (min(ys_) + max(ys_)) / 2
        span = max(max(xs_) - min(xs_), max(ys_) - min(ys_), 6.0)
    else:
        cx, cy, span = 0.0, 0.0, 10.0
    cd = bpy.data.cameras.new("VIEW_Overview")
    cd.lens = 30
    ov = link(bpy.data.objects.new("VIEW_Overview", cd))
    ov.location = (cx, cy - span * 0.9, span * 0.85)
    look_at(ov, (cx, cy, 0))
    tag(ov, "view", "Overview", "", "Overview")
    sun = link(bpy.data.objects.new("Sun", bpy.data.lights.new("Sun", "SUN")))
    sun.data.energy = 3.0
    sun.rotation_euler = (math.radians(50), 0, math.radians(30))
    world = bpy.data.worlds.new("World")
    sc.world = world
    try:
        world.use_nodes = True
        world.node_tree.nodes["Background"].inputs[0].default_value = (0.03, 0.035, 0.045, 1)
        world.node_tree.nodes["Background"].inputs[1].default_value = 0.6
    except Exception:
        pass

    # scene-level provenance on a root empty
    meta = link(bpy.data.objects.new("TRACE_META", None))
    tag(meta, "meta", spec.get("recon_id", ""), "", spec.get("title", ""), spec_version=spec.get("spec_version"),
        time_basis=spec.get("time_basis"), environment=env, quality=quality, duration_s=spec.get("duration_s"),
        provenance=spec.get("provenance", {}), events=spec.get("events", [])[:400],
        interactions=spec.get("interactions", [])[:200], scene_setting=spec.get("scene_setting", {}),
        validation=spec.get("validation", {}),
        walk_speed_mps=round(tmpl.walk_speed, 3) if tmpl else None)
    stats["avatar_faces"] = tmpl.faces if tmpl else 0
    stats["helper_verts_removed"] = tmpl.helper_verts_removed if tmpl else 0
    stats["build_s"] = round(time.perf_counter() - t_start, 2)

    # ---- stills from Blender (actual renders of the compiled scene) ----
    for st in job.get("stills", []):
        cam = bpy.data.objects.get(f"VIEW_{st['view']}") or ov
        if st.get("loc") and st.get("target"):          # ad-hoc investigator angle (not exported)
            cam = link(bpy.data.objects.new("STILL_tmp", bpy.data.cameras.new("STILL_tmp")))
            cam.data.lens = st.get("lens", 35)
            cam.location = st["loc"]
            look_at(cam, st["target"])
        sc.camera = cam
        for o in bpy.data.objects:          # a camera's own marker would block its view
            if o.name in (f"CAM_{st['view']}", f"FOV_{st['view']}"):
                o.hide_render = True
            elif o.name.startswith(("CAM_", "FOV_")):
                o.hide_render = False
        sc.frame_set(int(round(frame(st.get("t", 0)))))
        for eng in ("BLENDER_EEVEE", "BLENDER_EEVEE_NEXT"):
            try:
                sc.render.engine = eng
                break
            except Exception:
                continue
        sc.render.resolution_x, sc.render.resolution_y = job.get("still_size", [1280, 720])
        sc.render.image_settings.file_format = "PNG"
        sc.render.filepath = st["path"]
        try:
            sc.view_settings.view_transform = "AgX"
        except Exception:
            pass
        bpy.ops.render.render(write_still=True)
        tmp = bpy.data.objects.get("STILL_tmp")
        if tmp:
            bpy.data.objects.remove(tmp, do_unlink=True)
    if job.get("stills"):
        stats["stills_s"] = round(time.perf_counter() - t_start - stats["build_s"], 2)

    if job.get("blend_path"):
        bpy.ops.wm.save_as_mainfile(filepath=job["blend_path"], compress=True)

    t_exp = time.perf_counter()
    bpy.ops.export_scene.gltf(
        filepath=str(out_glb), export_format="GLB", export_animations=True, export_animation_mode="SCENE",
        export_optimize_animation_size=True, export_anim_scene_split_object=False, export_extras=True, export_cameras=True, export_lights=False,
        export_image_format="JPEG", export_jpeg_quality=78 if quality != "high" else 88,
        export_draco_mesh_compression_enable=False,
    )
    stats["export_s"] = round(time.perf_counter() - t_exp, 2)
    stats["total_s"] = round(time.perf_counter() - t_start, 2)
    stats["glb_bytes"] = out_glb.stat().st_size
    if job.get("stats_path"):
        Path(job["stats_path"]).write_text(json.dumps(stats, indent=1), encoding="utf-8")
    print("[TRACE-STATS] " + json.dumps(stats))
    return stats


if __name__ == "__main__":
    if "--" in sys.argv:
        job_file = sys.argv[sys.argv.index("--") + 1]
        compile_spec(json.loads(Path(job_file).read_text(encoding="utf-8")))
