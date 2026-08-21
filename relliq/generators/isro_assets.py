"""
Project Relliq: ISRO Spacecraft CAD Library & Space-Grade Materials
Procedural 3D CAD models for defunct Indian space assets:
- PSLV Fourth Stage (PS4) Rocket Body
- Cartosat-2 Series Earth Observation Satellite
- GSAT Communication Bus (I-2K / I-3K)
Equipped with Gold/Silver Kapton MLI, Photovoltaic Solar Silicon, and Space-Grade Aluminium BRDFs.
"""

import math
import random
from typing import Tuple, Dict, Any, Optional

try:
    import bpy
    from mathutils import Vector, Euler
    IS_BLENDER = True
except ImportError:
    IS_BLENDER = False

def create_gold_kapton_mli_material():
    """Gold Kapton Multi-Layer Insulation (MLI) PBR Shader."""
    mat = bpy.data.materials.new(name="Gold_Kapton_MLI")
    mat.use_nodes = True
    nodes = mat.node_tree.nodes
    links = mat.node_tree.links
    nodes.clear()

    out = nodes.new(type='ShaderNodeOutputMaterial')
    bsdf = nodes.new(type='ShaderNodeBsdfPrincipled')
    links.new(bsdf.outputs['BSDF'], out.inputs['Surface'])

    # Rich specular gold tint (RGB)
    bsdf.inputs['Base Color'].default_value = (0.95, 0.72, 0.15, 1.0)
    bsdf.inputs['Metallic'].default_value = 0.95
    bsdf.inputs['Roughness'].default_value = 0.18
    return mat

def create_silver_mli_material():
    """Silver/Aluminium Kapton MLI Shader."""
    mat = bpy.data.materials.new(name="Silver_MLI")
    mat.use_nodes = True
    nodes = mat.node_tree.nodes
    links = mat.node_tree.links
    nodes.clear()

    out = nodes.new(type='ShaderNodeOutputMaterial')
    bsdf = nodes.new(type='ShaderNodeBsdfPrincipled')
    links.new(bsdf.outputs['BSDF'], out.inputs['Surface'])

    bsdf.inputs['Base Color'].default_value = (0.92, 0.94, 0.96, 1.0)
    bsdf.inputs['Metallic'].default_value = 0.98
    bsdf.inputs['Roughness'].default_value = 0.08
    return mat

def create_solar_panel_silicon_material():
    """Multi-Junction Photovoltaic Silicon Solar Cell Shader."""
    mat = bpy.data.materials.new(name="Solar_Panel_Silicon")
    mat.use_nodes = True
    nodes = mat.node_tree.nodes
    links = mat.node_tree.links
    nodes.clear()

    out = nodes.new(type='ShaderNodeOutputMaterial')
    bsdf = nodes.new(type='ShaderNodeBsdfPrincipled')
    links.new(bsdf.outputs['BSDF'], out.inputs['Surface'])

    # Deep indigo-blue/black photovoltaic silicon with anti-reflective coating
    bsdf.inputs['Base Color'].default_value = (0.02, 0.05, 0.18, 1.0)
    bsdf.inputs['Metallic'].default_value = 0.75
    bsdf.inputs['Roughness'].default_value = 0.12
    return mat

def create_oxidized_aluminium_material():
    """Oxidized Space-Grade Aluminium Alloy (6061-T6 / Al-Li)."""
    mat = bpy.data.materials.new(name="Oxidized_Aluminium")
    mat.use_nodes = True
    nodes = mat.node_tree.nodes
    links = mat.node_tree.links
    nodes.clear()

    out = nodes.new(type='ShaderNodeOutputMaterial')
    bsdf = nodes.new(type='ShaderNodeBsdfPrincipled')
    links.new(bsdf.outputs['BSDF'], out.inputs['Surface'])

    bsdf.inputs['Base Color'].default_value = (0.65, 0.65, 0.67, 1.0)
    bsdf.inputs['Metallic'].default_value = 0.85
    bsdf.inputs['Roughness'].default_value = 0.38
    return mat


def build_pslv_ps4_rocket_body(location=(0, 0, 0), scale_factor=1.0):
    """
    Builds accurate geometric CAD model of the ISRO PSLV Fourth Stage (PS4) rocket body:
    Cylindrical main tank (d=2.8m, l=2.6m), twin reaction engine nozzles, and equipment bay ring.
    """
    # 1. Main Propellant Tank Cylinder
    bpy.ops.mesh.primitive_cylinder_add(
        radius=1.4 * scale_factor,
        depth=2.6 * scale_factor,
        location=location
    )
    ps4_main = bpy.context.active_object
    ps4_main.name = "ISRO_PSLV_PS4_Body"
    ps4_main.data.materials.append(create_silver_mli_material())

    # 2. Equipment Bay Forward Ring
    bpy.ops.mesh.primitive_cylinder_add(
        radius=1.42 * scale_factor,
        depth=0.4 * scale_factor,
        location=(location[0], location[1], location[2] + 1.4 * scale_factor)
    )
    eb_ring = bpy.context.active_object
    eb_ring.name = "PS4_Equipment_Bay"
    eb_ring.data.materials.append(create_gold_kapton_mli_material())

    # 3. Twin Liquid Engine Nozzles
    for offset_x in [-0.55 * scale_factor, 0.55 * scale_factor]:
        bpy.ops.mesh.primitive_cone_add(
            radius1=0.35 * scale_factor,
            radius2=0.15 * scale_factor,
            depth=0.7 * scale_factor,
            location=(location[0] + offset_x, location[1], location[2] - 1.6 * scale_factor)
        )
        nozzle = bpy.context.active_object
        nozzle.data.materials.append(create_oxidized_aluminium_material())

    return ps4_main


def build_cartosat_2_satellite(location=(0, 0, 0), scale_factor=1.0):
    """
    Builds accurate geometric CAD model of the ISRO Cartosat-2 Series Satellite:
    Cuboid main bus (1.5x1.5x2.5m), telescope optical barrel, deployed dual solar panels (4.5m span).
    """
    # 1. Main Satellite Bus Box
    bpy.ops.mesh.primitive_cube_add(
        size=1.0,
        location=location
    )
    bus = bpy.context.active_object
    bus.scale = (1.5 * scale_factor, 1.5 * scale_factor, 2.5 * scale_factor)
    bus.name = "ISRO_Cartosat2_Bus"
    bus.data.materials.append(create_gold_kapton_mli_material())

    # 2. Optical Telescope Barrel (PAN Camera)
    bpy.ops.mesh.primitive_cylinder_add(
        radius=0.55 * scale_factor,
        depth=1.2 * scale_factor,
        location=(location[0], location[1], location[2] + 1.6 * scale_factor)
    )
    barrel = bpy.context.active_object
    barrel.data.materials.append(create_oxidized_aluminium_material())

    # 3. Deployed Solar Array Wings (Left & Right)
    for sign in [-1.0, 1.0]:
        bpy.ops.mesh.primitive_cube_add(
            size=1.0,
            location=(location[0] + sign * 2.6 * scale_factor, location[1], location[2])
        )
        panel = bpy.context.active_object
        panel.scale = (2.2 * scale_factor, 0.04 * scale_factor, 1.2 * scale_factor)
        panel.data.materials.append(create_solar_panel_silicon_material())

    return bus


def build_gsat_bus(location=(0, 0, 0), scale_factor=1.0):
    """
    Builds geometric CAD model of ISRO GSAT / I-2K Communication Satellite Bus:
    Central cuboid bus (2.0x1.8x2.2m), reflector antenna dishes, dual solar wings.
    """
    # 1. Central Bus
    bpy.ops.mesh.primitive_cube_add(
        size=1.0,
        location=location
    )
    bus = bpy.context.active_object
    bus.scale = (2.0 * scale_factor, 1.8 * scale_factor, 2.2 * scale_factor)
    bus.name = "ISRO_GSAT_Bus"
    bus.data.materials.append(create_gold_kapton_mli_material())

    # 2. Reflector Antenna Dish (East & West)
    for sign in [-1.0, 1.0]:
        bpy.ops.mesh.primitive_cylinder_add(
            radius=0.9 * scale_factor,
            depth=0.08 * scale_factor,
            location=(location[0] + sign * 1.3 * scale_factor, location[1] + 1.1 * scale_factor, location[2])
        )
        dish = bpy.context.active_object
        dish.data.materials.append(create_silver_mli_material())

    # 3. Solar Panel Wings
    for sign in [-1.0, 1.0]:
        bpy.ops.mesh.primitive_cube_add(
            size=1.0,
            location=(location[0] + sign * 3.5 * scale_factor, location[1], location[2])
        )
        panel = bpy.context.active_object
        panel.scale = (3.0 * scale_factor, 0.04 * scale_factor, 1.4 * scale_factor)
        panel.data.materials.append(create_solar_panel_silicon_material())

    return bus


def spawn_isro_target(target_type: str = "pslv_ps4", location=(0, 0, 0), scale=1.0):
    """Factory method to spawn target ISRO space debris assets in Blender scene."""
    if target_type == "pslv_ps4":
        return build_pslv_ps4_rocket_body(location, scale)
    elif target_type == "cartosat_2":
        return build_cartosat_2_satellite(location, scale)
    elif target_type == "gsat":
        return build_gsat_bus(location, scale)
    else:
        return build_pslv_ps4_rocket_body(location, scale)
