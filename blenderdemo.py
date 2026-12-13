# TRACE-AI | Hollywood FLPD T-Mobile Burglary
# Blender scene generator for a CCTV-grounded, illustrative 3D reconstruction.
# Run in Blender 4.x/5.x: blender --background --python TMobile_CCTV_Blender_Reconstruction.py
# Geometry, scale, and path are approximate. Do not treat this as surveyed reconstruction.

import bpy, math, os
from mathutils import Vector
from math import radians

# Reset
bpy.ops.object.select_all(action='SELECT')
bpy.ops.object.delete(use_global=False)

# Materials
def mat(name, color, metallic=0.0, roughness=0.7):
    m=bpy.data.materials.new(name); m.diffuse_color=(*color,1); m.metallic=metallic; m.roughness=roughness
    return m
floor_mat=mat("Dark charcoal store floor",(0.055,0.07,0.09))
wall_mat=mat("Store wall",(0.12,0.15,0.19))
counter_mat=mat("White retail counters",(0.72,0.76,0.81))
top_mat=mat("Counter tops",(0.88,0.9,0.93))
device_mat=mat("Display devices",(0.035,0.07,0.11),0.25,0.25)
person_mat=mat("Dark clothing",(0.025,0.035,0.05))
skin_mat=mat("Neutral head",(0.52,0.36,0.25))
route_mat=mat("Observed route accent",(0.95,0.55,0.12),0.1,0.35)

def cube(name, loc, scale, material, bevel=0.04):
    bpy.ops.mesh.primitive_cube_add(size=1, location=loc)
    o=bpy.context.object; o.name=name; o.dimensions=scale
    bpy.ops.object.transform_apply(location=False, rotation=False, scale=True)
    o.data.materials.append(material)
    if bevel:
        mod=o.modifiers.new("Soft retail edges","BEVEL"); mod.width=bevel; mod.segments=2
        o.modifiers.new("Weighted corner normals","WEIGHTED_NORMAL")
    return o

# Store shell/floor (abstracted from both CCTV views)
cube("Floor",(6,4.5,-0.08),(12,9,.16),floor_mat,0)
cube("Rear wall",(6,8.92,1.7),(12,.16,3.4),wall_mat,0)
cube("Left wall",(.08,4.5,1.7),(.16,9,3.4),wall_mat,0)

# Central display island
cube("Central display counter",(5.4,5.22,.53),(4.4,1.25,1.06),counter_mat)
cube("Central counter top",(5.4,5.22,1.08),(4.3,1.18,.08),top_mat,.025)
# Front-left display counter
cube("Front left display counter",(2.7,1.45,.5),(4.5,.72,1.0),counter_mat)
cube("Front left counter top",(2.7,1.45,1.03),(4.42,.68,.07),top_mat,.02)
# Rear display
cube("Rear display counter",(9.25,7.0,.52),(2.7,1.0,1.04),counter_mat)
# Small fixtures
cube("Accessory island A",(9.2,4.25,.42),(1.0,.65,.84),counter_mat)
cube("Accessory island B",(10.55,5.25,.38),(.72,.72,.76),counter_mat)
# Product/display devices
for x in [1.1,2.2,3.25,4.2]:
    cube("Phone display",(x,1.45,1.095),(.38,.24,.045),device_mat,.012)
for x in [4.1,5.3,6.5]:
    cube("Central demo device",(x,5.2,1.15),(.34,.28,.045),device_mat,.012)

# Security mesh partition represented by slim bars
for y in [1.2+i*.35 for i in range(19)]:
    cube("Partition vertical bar",(11.25,y,1.25),(.035,.035,2.5),mat("Mesh metal",(0.35,.42,.5),.7,.35),0)
cube("Partition upper rail",(11.25,4.35,2.5),(.04,6.3,.04),mat("Rail metal",(.35,.42,.5),.7,.35),0)

# Simple mannequin
def uv_sphere(name, loc, scale, material):
    bpy.ops.mesh.primitive_uv_sphere_add(segments=16, ring_count=10, radius=1, location=loc)
    o=bpy.context.object; o.name=name; o.scale=scale; o.data.materials.append(material
    ); return o
def cylinder_between(name, a, b, radius, material):
    mid=(Vector(a)+Vector(b))/2; direction=Vector(b)-Vector(a)
    bpy.ops.mesh.primitive_cylinder_add(vertices=12, radius=radius, depth=direction.length, location=mid)
    o=bpy.context.object; o.name=name; o.rotation_mode='QUATERNION'; o.rotation_quaternion=direction.to_track_quat('Z','Y')
    o.data.materials.append(material); return o

# Parent all character parts to an animated root empty, with simple articulated pose
bpy.ops.object.empty_add(type='PLAIN_AXES', location=(9.7,6.9,0))
root=bpy.context.object; root.name="Person trajectory root"
parts=[]
parts.append(cube("Torso",(9.7,6.9,.98),(.48,.32,.72),person_mat,.12))
parts.append(uv_sphere("Head",(9.7,6.9,1.53),(.19,.19,.22),skin_mat))
parts.append(cylinder_between("Left leg",(9.57,6.9,.7),(9.52,6.9,.12),.085,person_mat))
parts.append(cylinder_between("Right leg",(9.83,6.9,.7),(9.88,6.9,.12),.085,person_mat))
parts.append(cylinder_between("Left arm",(9.48,6.9,1.2),(9.3,6.95,.88),.065,person_mat))
parts.append(cylinder_between("Right arm",(9.92,6.9,1.2),(10.1,6.95,.9),.065,person_mat))
for obj in parts:
    obj.parent=root
    obj.matrix_parent_inverse=root.matrix_world.inverted()

# Keyframes: coarse path reconstructed from visible movement across camera views.
# The short pause near the front-left counter is labelled as an observed interaction,
# not proof of a specific object being taken.
keys=[
 (1,(9.7,6.9,0)), (35,(8.7,6.0,0)), (70,(7.6,5.6,0)),
 (110,(6.7,4.0,0)), (150,(5.2,3.3,0)), (190,(3.8,2.7,0)),
 (220,(2.5,2.2,0)), (235,(2.0,2.0,0)), (250,(2.0,2.0,0)),
 (280,(3.4,2.7,0)), (310,(5.0,3.6,0))