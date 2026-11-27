"""Build all Blender-authored Environment & Prop GLBs for TRACE-AI (RTX 3050 optimized).

Run headless via:
    blender.exe -b --python scripts/blender_build_envs.py

Outputs into outputs/blender_assets/:
    env_room.glb, env_office.glb, env_corridor.glb, env_building_entrance.glb,
    env_parking_area.glb, env_outdoor_area.glb, env_custom.glb,
    prop_backpack.glb, prop_vehicle.glb
"""

from __future__ import annotations

import math
from pathlib import Path

import bpy
from mathutils import Euler, Vector

ROOT = Path(__file__).resolve().parent.parent
ASSETS_OUT = ROOT / "outputs" / "blender_assets"
ASSETS_OUT.mkdir(parents=True, exist_ok=True)


def _mat(name: str, rgba: tuple[float, float, float, float], roughness: float = 0.6, metallic: float = 0.0) -> bpy.types.Material:
    m = bpy.data.materials.new(name)
    m.use_nodes = True
    bsdf = m.node_tree.nodes.get("Principled BSDF")
    if bsdf:
        bsdf.inputs["Base Color"].default_value = rgba
        bsdf.inputs["Roughness"].default_value = roughness
        bsdf.inputs["Metallic"].default_value = metallic
    return m


def _box(name: str, size: tuple[float, float, float], loc: tuple[float, float, float], mat: bpy.types.Material, bevel: float = 0.0) -> bpy.types.Object:
    bpy.ops.mesh.primitive_cube_add(size=1.0, location=loc)
    obj = bpy.context.active_object
    obj.name = name
    obj.scale = size
    obj.data.materials.append(mat)
    if bevel > 0:
        mod = obj.modifiers.new("Bevel", "BEVEL")
        mod.width = bevel
        mod.segments = 2
    return obj


def _build_backpack_at(loc: tuple[float, float, float], name_prefix: str = "Red_Backpack") -> bpy.types.Object:
    m_pack = _mat("Mat_BackpackRed", (0.58, 0.06, 0.08, 1.0), roughness=0.72)
    m_dark = _mat("Mat_BackpackTrim", (0.08, 0.09, 0.11, 1.0), roughness=0.45, metallic=0.3)
    pack = _box(name_prefix, (0.28, 0.17, 0.36), loc, m_pack, bevel=0.025)
    pocket = _box(f"{name_prefix}_Pocket", (0.22, 0.06, 0.18), (loc[0], loc[1] - 0.10, loc[2] - 0.06), m_pack, bevel=0.015)
    pocket.parent = pack
    pocket.matrix_parent_inverse = pack.matrix_world.inverted()
    handle = _box(f"{name_prefix}_Handle", (0.10, 0.03, 0.05), (loc[0], loc[1], loc[2] + 0.20), m_dark)
    handle.parent = pack
    handle.matrix_parent_inverse = pack.matrix_world.inverted()
    return pack


def _build_vehicle_at(loc: tuple[float, float, float], name_prefix: str = "Blender_Sedan") -> bpy.types.Object:
    m_body = _mat("Mat_SedanBody", (0.14, 0.18, 0.24, 1.0), roughness=0.28, metallic=0.75)
    m_glass = _mat("Mat_SedanGlass", (0.04, 0.07, 0.11, 1.0), roughness=0.1, metallic=0.2)
    m_tire = _mat("Mat_SedanTire", (0.04, 0.04, 0.04, 1.0), roughness=0.85)
    root = bpy.data.objects.new(name_prefix, None)
    root.location = loc
    bpy.context.scene.collection.objects.link(root)

    chassis = _box(f"{name_prefix}_Chassis", (1.85, 4.1, 0.68), (loc[0], loc[1], loc[2] + 0.52), m_body, bevel=0.06)
    chassis.parent = root
    chassis.matrix_parent_inverse = root.matrix_world.inverted()
    cabin = _box(f"{name_prefix}_Cabin", (1.58, 2.1, 0.54), (loc[0], loc[1] - 0.15, loc[2] + 1.08), m_glass, bevel=0.05)
    cabin.parent = root
    cabin.matrix_parent_inverse = root.matrix_world.inverted()

    for wx, wy in [(-0.88, 1.25), (0.88, 1.25), (-0.88, -1.25), (0.88, -1.25)]:
        bpy.ops.mesh.primitive_cylinder_add(radius=0.33, depth=0.22, location=(loc[0] + wx, loc[1] + wy, loc[2] + 0.33), rotation=(0.0, math.radians(90), 0.0))
        w = bpy.context.active_object
        w.name = f"{name_prefix}_Wheel_{wx}_{wy}"
        w.data.materials.append(m_tire)
        w.parent = root
        w.matrix_parent_inverse = root.matrix_world.inverted()
    return root


def _add_table(name: str, loc: tuple[float, float, float], size: tuple[float, float, float], mat_top, mat_leg) -> None:
    w, d, h = size
    _box(f"{name}_Top", (w, d, 0.06), (loc[0], loc[1], h), mat_top, bevel=0.01)
    for sx in (-1, 1):
        for sy in (-1, 1):
            _box(f"{name}_Leg_{sx}_{sy}", (0.06, 0.06, h - 0.03), (loc[0] + sx * (w / 2 - 0.1), loc[1] + sy * (d / 2 - 0.1), (h - 0.03) / 2), mat_leg)


def _add_door(name: str, loc: tuple[float, float, float], width: float = 1.1, height: float = 2.25) -> None:
    m_door = _mat("Mat_DoorWood", (0.28, 0.17, 0.10, 1.0), roughness=0.42)
    m_frame = _mat("Mat_DoorFrame", (0.12, 0.14, 0.18, 1.0), roughness=0.4, metallic=0.6)
    pivot = bpy.data.objects.new(name, None)
    pivot.location = (loc[0] - width / 2, loc[1], 0.0)
    bpy.context.scene.collection.objects.link(pivot)
    leaf = _box(f"{name}_Leaf", (width, 0.06, height), (loc[0], loc[1], height / 2), m_door)
    leaf.parent = pivot
    leaf.matrix_parent_inverse = pivot.matrix_world.inverted()
    _box(f"{name}_TopFrame", (width + 0.16, 0.16, 0.10), (loc[0], loc[1], height + 0.05), m_frame)


def _add_cctv_housing(name: str, loc: tuple[float, float, float], look_at: tuple[float, float, float]) -> None:
    m_cam = _mat("Mat_CCTVCam", (0.85, 0.88, 0.92, 1.0), roughness=0.3, metallic=0.6)
    cam = _box(name, (0.16, 0.34, 0.14), loc, m_cam, bevel=0.01)
    direction = Vector(look_at) - Vector(loc)
    cam.rotation_euler = direction.to_track_quat("Y", "Z").to_euler()


def _export_glb(filepath: Path) -> None:
    bpy.ops.export_scene.gltf(
        filepath=str(filepath),
        export_format="GLB",
        export_animations=False,
        export_image_format="JPEG",
        export_jpeg_quality=80,
    )
    print(f"[ENV] Exported {filepath.name} ({filepath.stat().st_size / 1024:.1f} KB)")


def build_all_environments() -> None:
    # 1. Room (8x7 / 12x10 schematic mapped cleanly to Blender Z-up: X, Y)
    presets = {
        "env_room.glb": ("Room", 12.0, 10.0),
        "env_office.glb": ("Office", 14.0, 12.0),
        "env_corridor.glb": ("Corridor", 18.0, 5.0),
        "env_building_entrance.glb": ("Building Entrance", 14.0, 12.0),
        "env_parking_area.glb": ("Parking Area", 20.0, 16.0),
        "env_outdoor_area.glb": ("Outdoor Area", 22.0, 18.0),
        "env_custom.glb": ("Custom", 12.0, 10.0),
    }

    for fname, (stype, fw, fd) in presets.items():
        bpy.ops.wm.read_factory_settings(use_empty=True)
        is_outdoor = stype in ("Parking Area", "Outdoor Area")
        m_floor = _mat("Mat_Asphalt" if is_outdoor else "Mat_Floor", (0.11, 0.12, 0.14, 1.0) if is_outdoor else (0.16, 0.13, 0.10, 1.0), roughness=0.75 if is_outdoor else 0.45)
        m_wall = _mat("Mat_Wall", (0.26, 0.29, 0.33, 1.0), roughness=0.82)
        m_wood = _mat("Mat_Wood", (0.24, 0.15, 0.08, 1.0), roughness=0.40)
        m_metal = _mat("Mat_Metal", (0.10, 0.11, 0.14, 1.0), roughness=0.35, metallic=0.8)

        # Floor
        _box("Floor", (fw, fd, 0.1), (0.0, 0.0, -0.05), m_floor)

        if stype == "Corridor":
            _box("Wall_North", (fw, 0.22, 3.0), (0.0, fd / 2, 1.5), m_wall)
            _box("Wall_South", (fw, 0.22, 3.0), (0.0, -fd / 2, 1.5), m_wall)
            _add_door("Door_Pivot", (-fw * 0.45, 0.0, 0.0), width=1.2)
            _add_table("Bench", (-2.0, 1.7, 0.0), (2.0, 0.65, 0.48), m_wood, m_metal)
        elif stype == "Parking Area":
            _box("Wall_Back", (fw, 0.28, 2.6), (0.0, fd / 2, 1.3), m_wall)
            _add_door("Door_Pivot", (6.5, fd / 2 - 0.15, 0.0), width=1.4)
            _build_vehicle_at((-3.5, 2.0, 0.0), "Parked_Sedan")
            _box("Pillar_1", (0.9, 0.9, 3.0), (3.5, -1.5, 1.5), m_wall)
        elif stype == "Outdoor Area":
            _add_door("Door_Pivot", (8.0, fd / 2 - 0.2, 0.0), width=1.8)
            _box("Lamp_Post", (0.28, 0.28, 4.0), (0.0, 0.0, 2.0), m_metal)
            _add_table("Park_Bench", (-4.0, 3.0, 0.0), (2.0, 0.75, 0.52), m_wood, m_metal)
        else:
            # Room, Office, Building Entrance, Custom
            _box("Wall_Back", (fw, 0.22, 3.0), (0.0, fd / 2, 1.5), m_wall)
            _box("Wall_Left", (0.22, fd, 3.0), (-fw / 2, 0.0, 1.5), m_wall)
            _box("Wall_Right", (0.22, fd, 3.0), (fw / 2, 0.0, 1.5), m_wall)
            _add_door("Door_Pivot", (-fw * 0.33, fd / 2 - 0.12, 0.0), width=1.2)
            _add_table("Table", (0.0, 0.0, 0.0), (2.0, 1.1, 0.78), m_wood, m_metal)
            # Chair behind table
            _box("Chair_Seat", (0.48, 0.48, 0.05), (0.0, 0.95, 0.46), m_wood)
            _box("Chair_Back", (0.48, 0.05, 0.50), (0.0, 1.17, 0.72), m_wood)

        _add_cctv_housing("CCTV_CAM_01", (-fw * 0.42, fd * 0.42, 2.7), (0.0, 0.0, 0.8))
        _export_glb(ASSETS_OUT / fname)

    # Standalone Prop GLBs
    bpy.ops.wm.read_factory_settings(use_empty=True)
    _build_backpack_at((0.0, 0.0, 0.0), "Prop_Backpack")
    _export_glb(ASSETS_OUT / "prop_backpack.glb")

    bpy.ops.wm.read_factory_settings(use_empty=True)
    _build_vehicle_at((0.0, 0.0, 0.0), "Prop_Vehicle")
    _export_glb(ASSETS_OUT / "prop_vehicle.glb")


if __name__ == "__main__":
    build_all_environments()
