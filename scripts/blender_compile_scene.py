"""Blender Headless Scene Compiler: Compiles any TRACE-AI Event3D sequence into a unified GLB.

Fixes NLA multi-strip export conflict by baking the evaluated NLA skeletal strips +
world-space root movement + hand-attached backpack + door hinge into ONE clean
single-action timeline track per animated object before glTF export.
"""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import bpy
from mathutils import Euler, Vector

ROOT = Path(__file__).resolve().parent.parent
BLENDER_ASSETS = ROOT / "outputs" / "blender_assets"
HUMAN_GLB = ROOT / "outputs" / "blender_demo" / "human_civilian.glb"

ACTION_MAP = {
    "walks": "Walk",
    "enters": "Walk",
    "exits": "Walk",
    "approaches": "Walk",
    "moves": "Walk",
    "runs": "Run",
    "stops": "Idle",
    "idle": "Idle",
    "turns": "Turn",
    "looks_around": "LookAround",
    "picks_up": "PickUp",
    "drops": "Drop",
    "sits": "Sit",
    "stands_up": "StandUp",
    "opens_door": "OpenDoor",
}


def _threejs_to_blender(x: float, z: float, y: float = 0.0) -> tuple[float, float, float]:
    """Convert Three.js (X right, Y up, Z forward) to Blender (X right, Y=-Z, Z=Y up)."""
    return (float(x), -float(z), float(y))


def _env_glb_for_scene(scene_type: str) -> Path:
    slug = scene_type.lower().replace(" ", "_")
    cand = BLENDER_ASSETS / f"env_{slug}.glb"
    return cand if cand.is_file() else (BLENDER_ASSETS / "env_room.glb")


def compile_scene(job_path: str) -> None:
    job = json.loads(Path(job_path).read_text(encoding="utf-8"))
    events = job.get("events", [])
    scene_type = job.get("scene_type", "Room")
    out_glb = Path(job["output_glb"])
    out_glb.parent.mkdir(parents=True, exist_ok=True)

    bpy.ops.wm.read_factory_settings(use_empty=True)
    scene = bpy.context.scene
    fps = 24
    scene.render.fps = fps

    # 1. Import Blender-authored environment
    env_glb = _env_glb_for_scene(scene_type)
    if env_glb.is_file():
        bpy.ops.import_scene.gltf(filepath=str(env_glb))

    for obj in bpy.data.objects:
        if obj.animation_data:
            obj.animation_data_clear()

    max_sec = max([float(e.get("end_sec", e.get("timestamp_sec", 0.0))) for e in events] + [4.0]) + 1.0
    scene.frame_start = 1
    scene.frame_end = max(24, int(round(max_sec * fps)))

    by_entity: dict[str, list[dict]] = {}
    for ev in events:
        eid = str(ev.get("entity_id") or "ENT-1")
        by_entity.setdefault(eid, []).append(ev)

    has_backpack_event = any(
        "backpack" in str(e.get("target_object", "")).lower() or e.get("action") in ("picks_up", "drops")
        for e in events
    )
    pack_obj = None
    if has_backpack_event and (BLENDER_ASSETS / "prop_backpack.glb").is_file():
        before = set(bpy.data.objects)
        bpy.ops.import_scene.gltf(filepath=str(BLENDER_ASSETS / "prop_backpack.glb"))
        added = [o for o in bpy.data.objects if o not in before and o.parent is None]
        if added:
            pack_obj = added[0]
            pack_obj.name = "Incident_Backpack"
            pack_obj.location = Vector((-0.15, -0.32, 0.99))
            pack_obj.keyframe_insert(data_path="location", frame=1)

    door_pivot = bpy.data.objects.get("Door_Pivot")
    if door_pivot:
        door_pivot.rotation_mode = "XYZ"
        door_pivot.rotation_euler = Euler((0.0, 0.0, 0.0), "XYZ")
        door_pivot.keyframe_insert(data_path="rotation_euler", frame=1)

    baked_rigs: list[tuple[bpy.types.Object, list[tuple[int, int, str]]]] = []

    # 2. Import character / vehicle per entity and author NLA + root motion
    for idx, (eid, ev_list) in enumerate(by_entity.items()):
        ev_list.sort(key=lambda e: float(e.get("timestamp_sec", 0.0)))
        sample = ev_list[0]
        is_vehicle = sample.get("entity_type") == "vehicle"

        if is_vehicle and (BLENDER_ASSETS / "prop_vehicle.glb").is_file():
            before = set(bpy.data.objects)
            bpy.ops.import_scene.gltf(filepath=str(BLENDER_ASSETS / "prop_vehicle.glb"))
            added = [o for o in bpy.data.objects if o not in before and o.parent is None]
            if not added:
                continue
            rig = added[0]
            rig.name = f"Entity_{idx}_{eid}"
            rig.animation_data_create()
            for ev in ev_list:
                f0 = max(1, int(round(float(ev.get("timestamp_sec", 0.0)) * fps)) + 1)
                f1 = max(f0 + 1, int(round(float(ev.get("end_sec", 2.0)) * fps)) + 1)
                p0 = _threejs_to_blender(ev.get("pos_x", 0.0), ev.get("pos_z", 0.0))
                p1 = _threejs_to_blender(ev.get("dest_x", 0.0), ev.get("dest_z", 0.0))
                rig.location = Vector(p0); rig.keyframe_insert(data_path="location", frame=f0)
                rig.location = Vector(p1); rig.keyframe_insert(data_path="location", frame=f1)
            continue

        if not HUMAN_GLB.is_file():
            raise FileNotFoundError(f"Missing Blender character GLB: {HUMAN_GLB}")

        before_objs = set(bpy.data.objects)
        before_acts = set(bpy.data.actions)
        bpy.ops.import_scene.gltf(filepath=str(HUMAN_GLB))
        new_objs = [o for o in bpy.data.objects if o not in before_objs]
        new_acts = {a.name.split(".")[0].lower(): a for a in bpy.data.actions if a not in before_acts}

        rig = next((o for o in new_objs if o.type == "ARMATURE"), None)
        if not rig:
            continue
        rig.name = f"Human_{idx}_{eid}"
        rig.rotation_mode = "XYZ"

        # Clear imported NLA tracks from human_civilian.glb so we build one clean sequence
        if rig.animation_data:
            rig.animation_data_clear()
        rig.animation_data_create()
        root_act = bpy.data.actions.new(f"{rig.name}_Root")
        rig.animation_data.action = root_act

        track = rig.animation_data.nla_tracks.new()
        track.name = f"Seq_{idx}"
        last_yaw = 0.0
        carrying = False
        last_strip_end = 0
        carry_spans: list[tuple[int, int, str]] = []

        for ev in ev_list:
            t0 = float(ev.get("timestamp_sec", 0.0))
            t1 = max(t0 + 0.5, float(ev.get("end_sec", t0 + 2.5)))
            f0 = max(1, int(round(t0 * fps)) + 1)
            f1 = max(f0 + 2, int(round(t1 * fps)) + 1)

            p0 = _threejs_to_blender(ev.get("pos_x", 0.0), ev.get("pos_z", 0.0))
            p1 = _threejs_to_blender(ev.get("dest_x", ev.get("pos_x", 0.0)), ev.get("dest_z", ev.get("pos_z", 0.0)))
            dx = p1[0] - p0[0]
            dy = p1[1] - p0[1]
            dist = math.hypot(dx, dy)

            if dist > 0.12:
                last_yaw = math.atan2(dx, -dy)
            elif ev.get("action") == "turns":
                last_yaw += math.radians(120.0)

            rig.location = Vector(p0)
            rig.rotation_euler = Euler((0.0, 0.0, last_yaw), "XYZ")
            rig.keyframe_insert(data_path="location", frame=f0)
            rig.keyframe_insert(data_path="rotation_euler", frame=f0)

            rig.location = Vector(p1)
            rig.rotation_euler = Euler((0.0, 0.0, last_yaw), "XYZ")
            rig.keyframe_insert(data_path="location", frame=f1)
            rig.keyframe_insert(data_path="rotation_euler", frame=f1)

            act_name = str(ev.get("action", "idle")).lower()
            if act_name == "picks_up":
                carrying = True
                carry_spans.append(((f0 + f1) // 2, f1, "pickup"))
            elif act_name == "drops":
                carrying = False
                carry_spans.append((f0, f1, "drop"))
            elif carrying:
                carry_spans.append((f0, f1, "carry"))

            clip_key = ACTION_MAP.get(act_name, "Idle").lower()
            if dist > 0.12 and act_name in ("walks", "enters", "exits", "approaches", "moves"):
                clip_key = "carry" if carrying else "walk"

            act = new_acts.get(clip_key) or new_acts.get("idle")
            if act:
                s_start = f0
                if s_start < f1:
                    ev_track = rig.animation_data.nla_tracks.new()
                    ev_track.name = f"Seq_{idx}_{s_start}"
                    strip = ev_track.strips.new(f"{act.name}_{s_start}", s_start, act)
                    strip.frame_end = f1
                    strip.extrapolation = "NOTHING"
                    strip.blend_in = min(4.0, (f1 - s_start) * 0.2)
                    strip.blend_out = min(4.0, (f1 - s_start) * 0.2)
                    if clip_key in ("walk", "run", "carry", "idle", "sit"):
                        strip.repeat = max(1.0, (f1 - s_start) / max(1.0, strip.action_frame_end - strip.action_frame_start))

            if door_pivot and act_name in ("enters", "exits", "opens_door"):
                door_pivot.rotation_euler = Euler((0.0, 0.0, math.radians(-75.0)), "XYZ")
                door_pivot.keyframe_insert(data_path="rotation_euler", frame=min(f1, f0 + 18))
                door_pivot.rotation_euler = Euler((0.0, 0.0, 0.0), "XYZ")
                door_pivot.keyframe_insert(data_path="rotation_euler", frame=f1 + 12)

        # Bake NLA + root motion into ONE unified action per rig (eliminates NLA export conflicts)
        bpy.ops.object.select_all(action="DESELECT")
        rig.select_set(True)
        bpy.context.view_layer.objects.active = rig
        bpy.ops.nla.bake(
            frame_start=scene.frame_start,
            frame_end=scene.frame_end,
            step=1,
            only_selected=True,
            visual_keying=True,
            clear_constraints=False,
            use_current_action=False,
            bake_types={"POSE", "OBJECT"},
        )
        for tr in list(rig.animation_data.nla_tracks):
            rig.animation_data.nla_tracks.remove(tr)
        if rig.animation_data.action:
            rig.animation_data.action.name = f"{rig.name}_Timeline"

        baked_rigs.append((rig, carry_spans))

    # 3. Bake hand-exact backpack trajectory from evaluated mixamorig:RightHand bone world position
    if pack_obj and baked_rigs:
        rig, spans = baked_rigs[0]
        rhand = rig.pose.bones.get("mixamorig:RightHand")
        if rhand and spans:
            pack_obj.keyframe_insert(data_path="location", frame=1)
            first_pick = spans[0][0]
            pack_obj.keyframe_insert(data_path="location", frame=max(1, first_pick - 2))
            for f_start, f_end, kind in spans:
                for f in range(f_start, f_end + 1, 2):
                    scene.frame_set(f)
                    bpy.context.view_layer.update()
                    if kind == "drop" and f >= f_end - 2:
                        rig_loc = rig.matrix_world.translation
                        pack_obj.location = Vector((rig_loc.x, rig_loc.y, 0.22))
                    else:
                        hand_world = rig.matrix_world @ rhand.head
                        pack_obj.location = Vector((hand_world.x, hand_world.y, max(0.22, hand_world.z - 0.14)))
                    pack_obj.keyframe_insert(data_path="location", frame=f)

    # 4. Purge all unused actions so ONLY the baked timeline tracks are exported
    active_actions = {o.animation_data.action for o in bpy.data.objects if o.animation_data and o.animation_data.action}
    for act in list(bpy.data.actions):
        if act not in active_actions:
            bpy.data.actions.remove(act)

    bpy.ops.export_scene.gltf(
        filepath=str(out_glb),
        export_format="GLB",
        export_animations=True,
        export_nla_strips=False,
        export_image_format="JPEG",
        export_jpeg_quality=80,
    )
    print(f"[BLENDER-COMPILE] Exported single-action baked GLB: {out_glb} ({out_glb.stat().st_size / 1024:.1f} KB)")


if __name__ == "__main__":
    if "--" in sys.argv:
        idx = sys.argv.index("--")
        compile_scene(sys.argv[idx + 1])
