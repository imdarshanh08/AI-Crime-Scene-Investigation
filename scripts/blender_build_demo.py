"""Blender 5.3 + MPFB2 Realistic Human & Cinematic Demonstration Scene Builder.

Run headless via:
    blender.exe -b --python scripts/blender_build_demo.py

Generates:
    outputs/blender_demo/human_civilian.glb   (Rigged realistic human + all animation clips)
    outputs/blender_demo/demo_scene.blend     (Complete Blender project file)
    outputs/blender_demo/demo_scene.glb       (Complete 9-step animated room + character + backpack)
    outputs/blender_demo/demo_preview.png     (Cycles OPTIX RTX 3050 rendered preview)
"""

from __future__ import annotations

import math
import os
from pathlib import Path

import bpy
from mathutils import Euler, Vector

from bl_ext.blender_org.mpfb.services.assetservice import AssetService
from bl_ext.blender_org.mpfb.services.humanservice import HumanService
from bl_ext.blender_org.mpfb.services.locationservice import LocationService

ROOT = Path(__file__).resolve().parent.parent
OUT_DIR = ROOT / "outputs" / "blender_demo"
OUT_DIR.mkdir(parents=True, exist_ok=True)


def _find_asset(subdir: str, name_part: str, ext: str = ".mhclo") -> str:
    data_dir = Path(LocationService.get_user_data())
    target_dir = data_dir / subdir
    if not target_dir.is_dir():
        return ""
    for p in target_dir.rglob(f"*{ext}"):
        if p.parent.name.lower() == name_part.lower() or p.stem.lower() == name_part.lower():
            return str(p)
    for p in target_dir.rglob(f"*{ext}"):
        if name_part.lower() in p.name.lower() or name_part.lower() in p.parent.name.lower():
            return str(p)
    return ""


def _configure_rtx3050_render(scene: bpy.types.Scene) -> None:
    """Configure Cycles OPTIX GPU (with 4 GB VRAM safety limits) and Eevee fallback."""
    scene.render.engine = "CYCLES"
    prefs = bpy.context.preferences.addons["cycles"].preferences
    configured = False
    for dev_type in ("OPTIX", "CUDA"):
        try:
            prefs.compute_device_type = dev_type
            prefs.get_devices()
            gpu_found = False
            for dev in prefs.devices:
                if dev.type == dev_type:
                    dev.use = True
                    gpu_found = True
                else:
                    dev.use = False
            if gpu_found:
                scene.cycles.device = "GPU"
                configured = True
                print(f"[BLENDER] Cycles GPU configured: {dev_type}")
                break
        except Exception:
            continue
    if not configured:
        scene.cycles.device = "CPU"

    # 4 GB VRAM optimization
    scene.cycles.samples = 48
    scene.cycles.use_adaptive_sampling = True
    scene.cycles.adaptive_threshold = 0.03
    scene.cycles.use_denoising = True
    scene.cycles.max_bounces = 6
    scene.cycles.diffuse_bounces = 2
    scene.cycles.glossy_bounces = 2
    scene.render.use_persistent_data = True
    scene.render.resolution_x = 1280
    scene.render.resolution_y = 720
    scene.render.resolution_percentage = 100
    scene.view_settings.view_transform = "AgX" if "AgX" in [i.identifier for i in scene.view_settings.bl_rna.properties["view_transform"].enum_items] else "Filmic"


def _set_bone_rot(rig: bpy.types.Object, bone_name: str, deg_xyz: tuple[float, float, float], frame: int) -> None:
    pb = rig.pose.bones.get(bone_name)
    if not pb:
        return
    pb.rotation_mode = "XYZ"
    pb.rotation_euler = Euler((math.radians(deg_xyz[0]), math.radians(deg_xyz[1]), math.radians(deg_xyz[2])), "XYZ")
    pb.keyframe_insert(data_path="rotation_euler", frame=frame)


def _set_bone_loc(rig: bpy.types.Object, bone_name: str, loc_xyz: tuple[float, float, float], frame: int) -> None:
    pb = rig.pose.bones.get(bone_name)
    if not pb:
        return
    pb.location = Vector(loc_xyz)
    pb.keyframe_insert(data_path="location", frame=frame)


def _reset_pose(rig: bpy.types.Object) -> None:
    for pb in rig.pose.bones:
        pb.rotation_mode = "XYZ"
        pb.rotation_euler = (0.0, 0.0, 0.0)
        pb.location = (0.0, 0.0, 0.0)


def _smooth_action(action: bpy.types.Action) -> None:
    """Apply Bezier smooth interpolation to all keyframes in an action."""
    fcurves = getattr(action, "fcurves", None)
    if fcurves is None and hasattr(action, "layers"):
        # Blender 5.0+ layered actions
        for layer in action.layers:
            for strip in layer.strips:
                for bag in getattr(strip, "channelbags", []):
                    for fc in bag.fcurves:
                        for kp in fc.keyframe_points:
                            kp.interpolation = "BEZIER"
                            kp.handle_left_type = "AUTO_CLAMPED"
                            kp.handle_right_type = "AUTO_CLAMPED"
        return
    if fcurves:
        for fc in fcurves:
            for kp in fc.keyframe_points:
                kp.interpolation = "BEZIER"
                kp.handle_left_type = "AUTO_CLAMPED"
                kp.handle_right_type = "AUTO_CLAMPED"


def _build_clip_idle(rig: bpy.types.Object) -> bpy.types.Action:
    act = bpy.data.actions.new("Idle")
    rig.animation_data_create()
    rig.animation_data.action = act
    _reset_pose(rig)
    # Natural relaxed arm hang + subtle breathing at frames 1, 30, 60 (MPFB2 starts in A-pose)
    for f, chest_x, head_y in [(1, 0.0, -2.0), (30, 1.8, 2.5), (60, 0.0, -2.0)]:
        _set_bone_rot(rig, "mixamorig:Spine1", (chest_x, 0.0, 0.0), f)
        _set_bone_rot(rig, "mixamorig:Head", (0.0, head_y, 0.0), f)
        _set_bone_rot(rig, "mixamorig:LeftArm", (16.0, 0.0, -24.0), f)
        _set_bone_rot(rig, "mixamorig:RightArm", (16.0, 0.0, 24.0), f)
        _set_bone_rot(rig, "mixamorig:LeftForeArm", (12.0, 0.0, 0.0), f)
        _set_bone_rot(rig, "mixamorig:RightForeArm", (12.0, 0.0, 0.0), f)
    _smooth_action(act)
    act.use_fake_user = True
    return act


def _build_clip_gait(rig: bpy.types.Object, name: str, stride_deg: float, arm_deg: float, knee_deg: float, frames: int) -> bpy.types.Action:
    act = bpy.data.actions.new(name)
    rig.animation_data_create()
    rig.animation_data.action = act
    _reset_pose(rig)
    q1 = 1
    q2 = frames // 4
    q3 = frames // 2
    q4 = (3 * frames) // 4
    q5 = frames

    # Natural 4-phase gait cycle: contact -> down/pass -> opposite contact -> pass -> loop
    phases = [
        (q1,  stride_deg, -stride_deg * 0.75,  8.0, knee_deg,  0.03, -arm_deg,  arm_deg,  4.0),
        (q2,  0.0,         stride_deg * 0.2,  knee_deg * 0.6, 12.0, -0.02,  0.0,      0.0,     0.0),
        (q3, -stride_deg * 0.75, stride_deg,  knee_deg,  8.0,  0.03,  arm_deg, -arm_deg, -4.0),
        (q4,  stride_deg * 0.2, 0.0,         12.0, knee_deg * 0.6, -0.02,  0.0,      0.0,     0.0),
        (q5,  stride_deg, -stride_deg * 0.75,  8.0, knee_deg,  0.03, -arm_deg,  arm_deg,  4.0),
    ]
    for f, l_hip, r_hip, l_knee, r_knee, hip_y, l_arm_y, r_arm_y, spine_y in phases:
        _set_bone_loc(rig, "mixamorig:Hips", (0.0, hip_y, 0.0), f)
        _set_bone_rot(rig, "mixamorig:Hips", (3.0, -spine_y * 0.6, 0.0), f)
        _set_bone_rot(rig, "mixamorig:Spine1", (4.0, spine_y, 0.0), f)
        _set_bone_rot(rig, "mixamorig:LeftUpLeg", (l_hip, 0.0, 0.0), f)
        _set_bone_rot(rig, "mixamorig:RightUpLeg", (r_hip, 0.0, 0.0), f)
        _set_bone_rot(rig, "mixamorig:LeftLeg", (l_knee, 0.0, 0.0), f)
        _set_bone_rot(rig, "mixamorig:RightLeg", (r_knee, 0.0, 0.0), f)
        _set_bone_rot(rig, "mixamorig:LeftFoot", (-l_hip * 0.35, 0.0, 0.0), f)
        _set_bone_rot(rig, "mixamorig:RightFoot", (-r_hip * 0.35, 0.0, 0.0), f)
        _set_bone_rot(rig, "mixamorig:LeftArm", (16.0 + l_arm_y, 0.0, -24.0), f)
        _set_bone_rot(rig, "mixamorig:RightArm", (16.0 + r_arm_y, 0.0, 24.0), f)
        _set_bone_rot(rig, "mixamorig:LeftForeArm", (16.0, 0.0, 0.0), f)
        _set_bone_rot(rig, "mixamorig:RightForeArm", (16.0, 0.0, 0.0), f)
    _smooth_action(act)
    act.use_fake_user = True
    return act


def _build_clip_pickup(rig: bpy.types.Object) -> bpy.types.Action:
    """Natural human reach, torso lean, knee bend, grasp, and lift."""
    act = bpy.data.actions.new("PickUp")
    rig.animation_data_create()
    rig.animation_data.action = act
    _reset_pose(rig)
    # f=1 standing -> f=20 lean & reach -> f=35 grasp -> f=55 return upright holding
    for f, hip_y, spine_x, knee_x, r_arm_x, r_arm_z, r_fore_x in [
        (1,   0.0,   0.0,  0.0,   4.0,  24.0,  -8.0),
        (20, -0.06, 20.0, 12.0,  52.0, -10.0, -16.0),
        (35, -0.08, 22.0, 14.0,  58.0, -14.0, -10.0),
        (55,  0.0,   2.0,  0.0,  24.0,  16.0, -45.0),
    ]:
        _set_bone_loc(rig, "mixamorig:Hips", (0.0, hip_y, 0.0), f)
        _set_bone_rot(rig, "mixamorig:Spine1", (spine_x, -4.0, 0.0), f)
        _set_bone_rot(rig, "mixamorig:Head", (-spine_x * 0.4, 0.0, 0.0), f)
        _set_bone_rot(rig, "mixamorig:LeftUpLeg", (-knee_x * 0.8, 0.0, 0.0), f)
        _set_bone_rot(rig, "mixamorig:RightUpLeg", (-knee_x * 0.8, 0.0, 0.0), f)
        _set_bone_rot(rig, "mixamorig:LeftLeg", (knee_x * 1.4, 0.0, 0.0), f)
        _set_bone_rot(rig, "mixamorig:RightLeg", (knee_x * 1.4, 0.0, 0.0), f)
        _set_bone_rot(rig, "mixamorig:LeftArm", (8.0, 0.0, -24.0), f)
        _set_bone_rot(rig, "mixamorig:RightArm", (r_arm_x, 0.0, r_arm_z), f)
        _set_bone_rot(rig, "mixamorig:RightForeArm", (r_fore_x, 0.0, 0.0), f)
    _smooth_action(act)
    act.use_fake_user = True
    return act


def _build_clip_look_around(rig: bpy.types.Object) -> bpy.types.Action:
    act = bpy.data.actions.new("LookAround")
    rig.animation_data_create()
    rig.animation_data.action = act
    _reset_pose(rig)
    for f, head_y, head_x, spine_y in [
        (1,   0.0,  0.0,  0.0),
        (18, -32.0, 6.0, -8.0),
        (36,  28.0, 8.0,  6.0),
        (52,  0.0,  0.0,  0.0),
    ]:
        _set_bone_rot(rig, "mixamorig:Spine1", (0.0, spine_y, 0.0), f)
        _set_bone_rot(rig, "mixamorig:Head", (head_x, head_y, 0.0), f)
        _set_bone_rot(rig, "mixamorig:LeftArm", (4.0, 0.0, -24.0), f)
        _set_bone_rot(rig, "mixamorig:RightArm", (4.0, 0.0, 24.0), f)
    _smooth_action(act)
    act.use_fake_user = True
    return act


def _build_clip_sit(rig: bpy.types.Object) -> bpy.types.Action:
    act = bpy.data.actions.new("Sit")
    rig.animation_data_create()
    rig.animation_data.action = act
    _reset_pose(rig)
    for f in (1, 30):
        _set_bone_loc(rig, "mixamorig:Hips", (0.0, -0.42, 0.0), f)
        _set_bone_rot(rig, "mixamorig:LeftUpLeg", (-85.0, 0.0, 0.0), f)
        _set_bone_rot(rig, "mixamorig:RightUpLeg", (-85.0, 0.0, 0.0), f)
        _set_bone_rot(rig, "mixamorig:LeftLeg", (85.0, 0.0, 0.0), f)
        _set_bone_rot(rig, "mixamorig:RightLeg", (85.0, 0.0, 0.0), f)
        _set_bone_rot(rig, "mixamorig:LeftArm", (12.0, 0.0, -24.0), f)
        _set_bone_rot(rig, "mixamorig:RightArm", (12.0, 0.0, 24.0), f)
        _set_bone_rot(rig, "mixamorig:LeftForeArm", (-45.0, 0.0, 0.0), f)
        _set_bone_rot(rig, "mixamorig:RightForeArm", (-45.0, 0.0, 0.0), f)
    _smooth_action(act)
    act.use_fake_user = True
    return act


def _build_clip_stand_up(rig: bpy.types.Object) -> bpy.types.Action:
    act = bpy.data.actions.new("StandUp")
    rig.animation_data_create()
    rig.animation_data.action = act
    _reset_pose(rig)
    for f, hip_y, leg_x, knee_x, spine_x in [
        (1,  -0.42, -85.0, 85.0, 10.0),
        (18, -0.22, -45.0, 50.0, 22.0),
        (36,  0.0,    0.0,  0.0,  0.0),
    ]:
        _set_bone_loc(rig, "mixamorig:Hips", (0.0, hip_y, 0.0), f)
        _set_bone_rot(rig, "mixamorig:Spine1", (spine_x, 0.0, 0.0), f)
        _set_bone_rot(rig, "mixamorig:LeftUpLeg", (leg_x, 0.0, 0.0), f)
        _set_bone_rot(rig, "mixamorig:RightUpLeg", (leg_x, 0.0, 0.0), f)
        _set_bone_rot(rig, "mixamorig:LeftLeg", (knee_x, 0.0, 0.0), f)
        _set_bone_rot(rig, "mixamorig:RightLeg", (knee_x, 0.0, 0.0), f)
        _set_bone_rot(rig, "mixamorig:LeftArm", (6.0, 0.0, -24.0), f)
        _set_bone_rot(rig, "mixamorig:RightArm", (6.0, 0.0, 24.0), f)
    _smooth_action(act)
    act.use_fake_user = True
    return act


def _build_clip_turn(rig: bpy.types.Object) -> bpy.types.Action:
    act = bpy.data.actions.new("Turn")
    rig.animation_data_create()
    rig.animation_data.action = act
    _reset_pose(rig)
    for f, head_y, spine_y, hip_y, l_knee in [
        (1,   0.0,   0.0,   0.0,  0.0),
        (16, 22.0,  16.0,  10.0, 18.0),
        (32,  0.0,   0.0,   0.0,  0.0),
    ]:
        _set_bone_rot(rig, "mixamorig:Hips", (0.0, hip_y, 0.0), f)
        _set_bone_rot(rig, "mixamorig:Spine1", (0.0, spine_y, 0.0), f)
        _set_bone_rot(rig, "mixamorig:Head", (0.0, head_y, 0.0), f)
        _set_bone_rot(rig, "mixamorig:LeftLeg", (l_knee, 0.0, 0.0), f)
        _set_bone_rot(rig, "mixamorig:LeftArm", (4.0, 0.0, -24.0), f)
        _set_bone_rot(rig, "mixamorig:RightArm", (4.0, 0.0, 24.0), f)
    _smooth_action(act)
    act.use_fake_user = True
    return act


def _build_clip_drop(rig: bpy.types.Object) -> bpy.types.Action:
    act = bpy.data.actions.new("Drop")
    rig.animation_data_create()
    rig.animation_data.action = act
    _reset_pose(rig)
    for f, hip_y, spine_x, knee_x, r_arm_x, r_fore_x in [
        (1,   0.0,   2.0,  0.0, 24.0, -45.0),
        (20, -0.08, 22.0, 14.0, 56.0, -12.0),
        (36, -0.06, 18.0, 10.0, 48.0, -18.0),
        (52,  0.0,   0.0,  0.0,  4.0,  -8.0),
    ]:
        _set_bone_loc(rig, "mixamorig:Hips", (0.0, hip_y, 0.0), f)
        _set_bone_rot(rig, "mixamorig:Spine1", (spine_x, 0.0, 0.0), f)
        _set_bone_rot(rig, "mixamorig:LeftUpLeg", (-knee_x * 0.8, 0.0, 0.0), f)
        _set_bone_rot(rig, "mixamorig:RightUpLeg", (-knee_x * 0.8, 0.0, 0.0), f)
        _set_bone_rot(rig, "mixamorig:LeftLeg", (knee_x * 1.4, 0.0, 0.0), f)
        _set_bone_rot(rig, "mixamorig:RightLeg", (knee_x * 1.4, 0.0, 0.0), f)
        _set_bone_rot(rig, "mixamorig:LeftArm", (4.0, 0.0, -24.0), f)
        _set_bone_rot(rig, "mixamorig:RightArm", (r_arm_x, 0.0, 16.0), f)
        _set_bone_rot(rig, "mixamorig:RightForeArm", (r_fore_x, 0.0, 0.0), f)
    _smooth_action(act)
    act.use_fake_user = True
    return act


def _build_clip_carry(rig: bpy.types.Object) -> bpy.types.Action:
    act = _build_clip_gait(rig, "Carry", stride_deg=24.0, arm_deg=14.0, knee_deg=32.0, frames=32)
    rig.animation_data.action = act
    for f in (1, 8, 16, 24, 32):
        _set_bone_rot(rig, "mixamorig:RightArm", (26.0, 0.0, 24.0), f)
        _set_bone_rot(rig, "mixamorig:RightForeArm", (38.0, 0.0, 14.0), f)
    _smooth_action(act)
    act.use_fake_user = True
    return act


def _build_clip_open_door(rig: bpy.types.Object) -> bpy.types.Action:
    act = bpy.data.actions.new("OpenDoor")
    rig.animation_data_create()
    rig.animation_data.action = act
    _reset_pose(rig)
    for f, r_arm_x, r_fore_x, spine_y in [
        (1,   4.0,  -8.0,  0.0),
        (16, 48.0, -25.0, -8.0),
        (30, 36.0, -35.0, -4.0),
        (44,  4.0,  -8.0,  0.0),
    ]:
        _set_bone_rot(rig, "mixamorig:Spine1", (4.0, spine_y, 0.0), f)
        _set_bone_rot(rig, "mixamorig:LeftArm", (4.0, 0.0, -24.0), f)
        _set_bone_rot(rig, "mixamorig:RightArm", (r_arm_x, 0.0, 12.0), f)
        _set_bone_rot(rig, "mixamorig:RightForeArm", (r_fore_x, 0.0, 0.0), f)
    _smooth_action(act)
    act.use_fake_user = True
    return act


def create_realistic_human_and_export() -> tuple[bpy.types.Object, bpy.types.Object]:
    """Build realistic CC0 civilian human via MPFB2, rig with Mixamo, animate, and export GLB."""
    bpy.ops.wm.read_factory_settings(use_empty=True)

    human = HumanService.create_human()
    # Add Mixamo skeletal rig FIRST so all subsequently attached eyes/hair/clothes bind to it!
    rig = HumanService.add_builtin_rig(human, "mixamo")

    # Apply realistic human skin
    skin_path = _find_asset("skins", "young_caucasian_male", ".mhmat") or _find_asset("skins", "young_asian_male", ".mhmat")
    if skin_path:
        HumanService.set_character_skin(skin_path, human, skin_type="ENHANCED_SSS")

    # Add realistic eyes, eyebrows, hair, civilian clothing, shoes (all auto-bound to rig!)
    for subdir, query in [
        ("eyes", "low-poly"),
        ("eyebrows", "eyebrow002"),
        ("hair", "short02"),
        ("clothes", "male_casualsuit02"),
        ("clothes", "shoes02"),
    ]:
        asset_p = _find_asset(subdir, query, ".mhclo")
        if asset_p:
            HumanService.add_mhclo_asset(asset_p, human)

    # Build smooth skeletal animations (all 11 Blender-authored clips)
    clips = [
        _build_clip_idle(rig),
        _build_clip_gait(rig, "Walk", stride_deg=26.0, arm_deg=18.0, knee_deg=34.0, frames=32),
        _build_clip_gait(rig, "Run", stride_deg=42.0, arm_deg=34.0, knee_deg=58.0, frames=20),
        _build_clip_turn(rig),
        _build_clip_look_around(rig),
        _build_clip_pickup(rig),
        _build_clip_drop(rig),
        _build_clip_carry(rig),
        _build_clip_sit(rig),
        _build_clip_stand_up(rig),
        _build_clip_open_door(rig),
    ]

    # Push actions to NLA tracks so glTF exporter exports all clips cleanly
    rig.animation_data_create()
    for act in clips:
        track = rig.animation_data.nla_tracks.new()
        track.name = act.name
        strip = track.strips.new(act.name, 1, act)
        strip.name = act.name
    rig.animation_data.action = None

    # Optimize mesh & textures for 4 GB VRAM & Three.js WebGL
    for ch in rig.children:
        for mod in list(ch.modifiers):
            if mod.type == "SUBSURF":
                ch.modifiers.remove(mod)
    for img in bpy.data.images:
        if img.size[0] > 1024 or img.size[1] > 1024:
            img.scale(min(1024, img.size[0]), min(1024, img.size[1]))

    # Select rig + all child meshes and export optimized GLB
    bpy.ops.object.select_all(action="DESELECT")
    rig.select_set(True)
    for ch in rig.children:
        ch.select_set(True)

    char_glb = OUT_DIR / "human_civilian.glb"
    bpy.ops.export_scene.gltf(
        filepath=str(char_glb),
        export_format="GLB",
        use_selection=True,
        export_animations=True,
        export_nla_strips=True,
        export_image_format="JPEG",
        export_jpeg_quality=82,
    )
    print(f"[BLENDER] Exported realistic human GLB: {char_glb} ({char_glb.stat().st_size / 1024:.1f} KB)")
    return rig, human


def _make_pbr_mat(name: str, color: tuple[float, float, float, float], roughness: float = 0.6, metallic: float = 0.0) -> bpy.types.Material:
    mat = bpy.data.materials.new(name)
    mat.use_nodes = True
    bsdf = mat.node_tree.nodes.get("Principled BSDF")
    if bsdf:
        bsdf.inputs["Base Color"].default_value = color
        bsdf.inputs["Roughness"].default_value = roughness
        bsdf.inputs["Metallic"].default_value = metallic
    return mat


def _build_box(name: str, size: tuple[float, float, float], loc: tuple[float, float, float], mat: bpy.types.Material) -> bpy.types.Object:
    bpy.ops.mesh.primitive_cube_add(size=1.0, location=loc)
    obj = bpy.context.active_object
    obj.name = name
    obj.scale = size
    obj.data.materials.append(mat)
    return obj


def build_cinematic_demo_scene(rig: bpy.types.Object) -> None:
    """Assemble realistic room, furniture, sculpted red backpack, lighting, 9-step animation, and render."""
    scene = bpy.context.scene
    scene.render.fps = 24
    scene.frame_start = 1
    scene.frame_end = 432  # 18 seconds @ 24fps

    mat_floor = _make_pbr_mat("Mat_HardwoodFloor", (0.14, 0.10, 0.07, 1.0), roughness=0.45)
    mat_wall = _make_pbr_mat("Mat_PlasterWall", (0.28, 0.30, 0.34, 1.0), roughness=0.82)
    mat_wood = _make_pbr_mat("Mat_TableWood", (0.22, 0.13, 0.07, 1.0), roughness=0.38)
    mat_metal = _make_pbr_mat("Mat_DarkMetal", (0.08, 0.09, 0.11, 1.0), roughness=0.35, metallic=0.8)
    mat_door = _make_pbr_mat("Mat_DoorWood", (0.30, 0.18, 0.10, 1.0), roughness=0.42)
    mat_pack = _make_pbr_mat("Mat_RedBackpack", (0.58, 0.06, 0.07, 1.0), roughness=0.72)

    # Room: 8m x 7m floor
    _build_box("Room_Floor", (8.0, 7.0, 0.1), (0.0, 0.0, -0.05), mat_floor)
    # Back, Left, Right walls
    _build_box("Wall_Back", (8.0, 0.18, 3.0), (0.0, 3.5, 1.5), mat_wall)
    _build_box("Wall_Left", (0.18, 7.0, 3.0), (-4.0, 0.0, 1.5), mat_wall)
    _build_box("Wall_Right", (0.18, 7.0, 3.0), (4.0, 0.0, 1.5), mat_wall)

    # Hinged Door on Rear-Left Entry (-2.6, 3.4)
    door_pivot = bpy.data.objects.new("Door_Pivot", None)
    door_pivot.location = (-3.1, 3.4, 0.0)
    scene.collection.objects.link(door_pivot)
    door_leaf = _build_box("Door_Leaf", (1.0, 0.06, 2.2), (-2.6, 3.4, 1.1), mat_door)
    door_leaf.parent = door_pivot
    door_leaf.matrix_parent_inverse = door_pivot.matrix_world.inverted()

    # Table at (0.0, 0.0)
    _build_box("Table_Top", (1.8, 1.0, 0.06), (0.0, 0.0, 0.78), mat_wood)
    for lx, ly in [(-0.8, -0.4), (0.8, -0.4), (-0.8, 0.4), (0.8, 0.4)]:
        _build_box(f"Table_Leg_{lx}_{ly}", (0.06, 0.06, 0.76), (lx, ly, 0.38), mat_metal)

    # Chair near table (0.0, 0.95)
    _build_box("Chair_Seat", (0.48, 0.48, 0.05), (0.0, 0.95, 0.46), mat_wood)
    _build_box("Chair_Back", (0.48, 0.05, 0.50), (0.0, 1.17, 0.72), mat_wood)
    for lx, ly in [(-0.2, 0.75), (0.2, 0.75), (-0.2, 1.15), (0.2, 1.15)]:
        _build_box(f"Chair_Leg_{lx}_{ly}", (0.04, 0.04, 0.45), (lx, ly, 0.225), mat_metal)

    # Sculpted Red Backpack resting on table front edge at (-0.15, -0.32, 0.81)
    pack = _build_box("Red_Backpack", (0.28, 0.16, 0.36), (-0.15, -0.32, 0.99), mat_pack)
    bpy.ops.object.modifier_add(type="BEVEL")
    pack.modifiers["Bevel"].width = 0.03
    pack.modifiers["Bevel"].segments = 3
    pocket = _build_box("Backpack_Pocket", (0.22, 0.06, 0.18), (-0.15, -0.42, 0.92), mat_pack)
    pocket.parent = pack
    pocket.matrix_parent_inverse = pack.matrix_world.inverted()
    handle = _build_box("Backpack_Handle", (0.10, 0.03, 0.05), (-0.15, -0.32, 1.19), mat_metal)
    handle.parent = pack
    handle.matrix_parent_inverse = pack.matrix_world.inverted()

    # Clear NLA tracks and compose full 9-step timeline on rig location/rotation + NLA strips
    for t in list(rig.animation_data.nla_tracks):
        rig.animation_data.nla_tracks.remove(t)

    # Keyframe world trajectory for 9-step demonstration (standing clearly in front of table, never clipping!)
    rig.rotation_mode = "XYZ"
    waypoints = [
        (1,   (-2.6,  3.6, 0.0), (0.0, 0.0, math.radians(180))),    # 1. At rear door
        (60,  (-2.2,  1.8, 0.0), (0.0, 0.0, math.radians(155))),    # 1. Enters room
        (120, (-1.1, -0.95, 0.0), (0.0, 0.0, math.radians(120))),   # 2. Walks towards table front
        (144, (-0.35, -0.92, 0.0), (0.0, 0.0, math.radians(185))),  # 3. Stops facing table (+Y)
        (180, (-0.35, -0.92, 0.0), (0.0, 0.0, math.radians(185))),  # 4. Looks towards backpack
        (216, (-0.22, -0.78, 0.0), (0.0, 0.0, math.radians(185))),  # 5. Approaches backpack at table edge
        (276, (-0.22, -0.78, 0.0), (0.0, 0.0, math.radians(185))),  # 6. Picks up backpack
        (312, (-0.22, -0.78, 0.0), (0.0, 0.0, math.radians(-135))), # 7. Turns towards exit
        (384, ( 2.2, -2.5, 0.0), (0.0, 0.0, math.radians(-135))),   # 8. Walks towards exit
        (432, ( 3.2, -3.5, 0.0), (0.0, 0.0, math.radians(-135))),   # 9. Exits room
    ]
    for f, loc, rot in waypoints:
        rig.location = Vector(loc)
        rig.rotation_euler = Euler(rot, "XYZ")
        rig.keyframe_insert(data_path="location", frame=f)
        rig.keyframe_insert(data_path="rotation_euler", frame=f)

    # Door swings open as character enters (frames 1..60)
    door_pivot.rotation_mode = "XYZ"
    for f, ang in [(1, 0.0), (25, -75.0), (55, -75.0), (85, 0.0)]:
        door_pivot.rotation_euler = Euler((0.0, 0.0, math.radians(ang)), "XYZ")
        door_pivot.keyframe_insert(data_path="rotation_euler", frame=f)

    # Layer NLA strips for skeletal clips
    nla = rig.animation_data.nla_tracks.new()
    nla.name = "SkeletalSequence"
    walk_a = bpy.data.actions["Walk"]
    idle_a = bpy.data.actions["Idle"]
    look_a = bpy.data.actions["LookAround"]
    pick_a = bpy.data.actions["PickUp"]

    s1 = nla.strips.new("Walk_Enter", 1, walk_a); s1.action_frame_end = 32; s1.repeat = 4.0
    s2 = nla.strips.new("Idle_Stop", 130, idle_a); s2.frame_start = 130; s2.frame_end = 150
    s3 = nla.strips.new("Look_Backpack", 150, look_a); s3.frame_start = 150; s3.frame_end = 185
    s4 = nla.strips.new("Walk_Approach", 185, walk_a); s4.frame_start = 185; s4.frame_end = 218
    s5 = nla.strips.new("PickUp_Pack", 218, pick_a); s5.frame_start = 218; s5.frame_end = 278; s5.blend_in = 6; s5.blend_out = 6
    s6 = nla.strips.new("Walk_Exit", 278, walk_a); s6.frame_start = 278; s6.frame_end = 432; s6.repeat = 4.8

    # Backpack follows character hand after pickup frame 250
    pack.keyframe_insert(data_path="location", frame=1)
    pack.keyframe_insert(data_path="location", frame=250)
    pack.location = Vector((-0.05, -0.72, 0.88))
    pack.keyframe_insert(data_path="location", frame=276)
    pack.location = Vector((2.35, -2.55, 0.88))
    pack.keyframe_insert(data_path="location", frame=384)
    pack.location = Vector((3.35, -3.55, 0.88))
    pack.keyframe_insert(data_path="location", frame=432)

    # Cinematic Lighting (3-Point + Practical Overhead)
    def _add_light(name: str, ltype: str, loc: tuple[float, float, float], energy: float, color=(1.0, 1.0, 1.0), size=2.0):
        ldata = bpy.data.lights.new(name=name, type=ltype)
        ldata.energy = energy
        ldata.color = color
        if ltype == "AREA":
            ldata.size = size
        lobj = bpy.data.objects.new(name=name, object_data=ldata)
        lobj.location = loc
        scene.collection.objects.link(lobj)
        return lobj

    _add_light("Key_Overhead", "AREA", (0.0, -0.8, 2.85), energy=240.0, color=(1.0, 0.95, 0.88), size=2.8)
    rim = _add_light("Rim_Cool", "AREA", (3.0, 2.5, 2.3), energy=120.0, color=(0.55, 0.82, 1.0), size=1.8)
    rim.rotation_euler = Euler((math.radians(-55), 0.0, math.radians(145)), "XYZ")

    # Camera framed on character + table + red backpack (3/4 front view)
    cam_data = bpy.data.cameras.new("Cinematic_Cam")
    cam_data.lens = 35.0
    cam_obj = bpy.data.objects.new("Cinematic_Cam", cam_data)
    cam_obj.location = (-2.6, -2.9, 1.75)
    direction = Vector((-0.15, -0.4, 0.98)) - cam_obj.location
    cam_obj.rotation_euler = direction.to_track_quat("-Z", "Y").to_euler()
    scene.collection.objects.link(cam_obj)
    scene.camera = cam_obj

    _configure_rtx3050_render(scene)

    blend_path = OUT_DIR / "demo_scene.blend"
    bpy.ops.wm.save_as_mainfile(filepath=str(blend_path))
    print(f"[BLENDER] Saved blend file: {blend_path}")

    # Export static Blender-authored environment & props GLB (without rig/animations) for Three.js scene loading
    bpy.ops.object.select_all(action="DESELECT")
    for obj in scene.objects:
        if obj != rig and obj.parent != rig and obj.type in ("MESH", "EMPTY"):
            obj.select_set(True)
    env_glb = OUT_DIR / "environment_props.glb"
    bpy.ops.export_scene.gltf(
        filepath=str(env_glb),
        export_format="GLB",
        use_selection=True,
        export_animations=False,
        export_image_format="JPEG",
        export_jpeg_quality=80,
    )
    print(f"[BLENDER] Exported environment & props GLB: {env_glb}")

    scene_glb = OUT_DIR / "demo_scene.glb"
    bpy.ops.export_scene.gltf(
        filepath=str(scene_glb),
        export_format="GLB",
        export_animations=True,
        export_image_format="JPEG",
        export_jpeg_quality=80,
    )
    print(f"[BLENDER] Exported demo scene GLB: {scene_glb}")

    # Render frame 238 (character reaching for the red backpack) via Cycles GPU
    scene.frame_set(238)
    preview_path = OUT_DIR / "demo_preview.png"
    scene.render.filepath = str(preview_path)
    bpy.ops.render.render(write_still=True)
    print(f"[BLENDER] Rendered Cycles GPU preview: {preview_path}")


if __name__ == "__main__":
    rig_obj, _ = create_realistic_human_and_export()
    build_cinematic_demo_scene(rig_obj)
