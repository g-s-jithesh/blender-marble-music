# SPDX-License-Identifier: GPL-3.0-or-later
"""Node materials for keys, marbles, launchers and the stage.

Keys share one material: the base colour comes from each object's
``color`` and the glow from its animated ``mm_glow`` custom property (read
with an Attribute node), so hundreds of keys need just one material.
"""

from __future__ import annotations

import bpy

from .animation import TAG

GLOW_PROP = "mm_glow"
PREV_WORLD = "mm_previous_world"


def _new_material(name: str):
    mat = bpy.data.materials.new(name)
    mat[TAG] = True
    if bpy.app.version < (5, 0, 0) and not mat.use_nodes:  # always on (and deprecated) in 5.x
        mat.use_nodes = True
    return mat


def _principled(mat):
    for node in mat.node_tree.nodes:
        if node.bl_idname == "ShaderNodeBsdfPrincipled":
            return node
    nodes = mat.node_tree.nodes
    node = nodes.new("ShaderNodeBsdfPrincipled")
    out = next((n for n in nodes if n.bl_idname == "ShaderNodeOutputMaterial"), None)
    if out is None:
        out = nodes.new("ShaderNodeOutputMaterial")
    mat.node_tree.links.new(node.outputs[0], out.inputs["Surface"])
    return node


def _socket(node, *names):
    """First input socket that exists under any of *names* (names vary by version)."""
    for name in names:
        socket = node.inputs.get(name)
        if socket is not None:
            return socket
    return None


def _set(node, value, *names):
    socket = _socket(node, *names)
    if socket is not None:
        socket.default_value = value
    return socket


def _glow_strength(mat, scale: float, base: float):
    """Node output: base + mm_glow * scale."""
    nodes, links = mat.node_tree.nodes, mat.node_tree.links
    attr = nodes.new("ShaderNodeAttribute")
    attr.attribute_type = "OBJECT"
    attr.attribute_name = GLOW_PROP
    attr.location = (-700, -300)
    mul = nodes.new("ShaderNodeMath")
    mul.operation = "MULTIPLY_ADD"
    mul.inputs[1].default_value = scale
    mul.inputs[2].default_value = base
    mul.location = (-450, -300)
    links.new(attr.outputs["Fac"], mul.inputs[0])
    return mul.outputs[0]


def _object_color(mat):
    info = mat.node_tree.nodes.new("ShaderNodeObjectInfo")
    info.location = (-700, 100)
    return info.outputs["Color"]


def key_material(glow_strength: float = 12.0, base_glow: float = 0.15):
    mat = _new_material("MM Key")
    bsdf = _principled(mat)
    links = mat.node_tree.links
    color = _object_color(mat)
    links.new(color, _socket(bsdf, "Base Color"))
    emission_color = _socket(bsdf, "Emission Color", "Emission")
    if emission_color is not None:
        links.new(color, emission_color)
    strength = _socket(bsdf, "Emission Strength")
    if strength is not None:
        links.new(_glow_strength(mat, glow_strength, base_glow), strength)
    _set(bsdf, 0.28, "Roughness")
    _set(bsdf, 0.5, "Coat Weight", "Clearcoat")
    _set(bsdf, 0.05, "Coat Roughness", "Clearcoat Roughness")
    return mat


def glass_key_material(glow_strength: float = 9.0):
    """Thin smoked glass that flashes in the key's colour when struck."""
    mat = _new_material("MM Smoked Glass")
    bsdf = _principled(mat)
    _set(bsdf, (0.24, 0.24, 0.25, 1.0), "Base Color")
    _set(bsdf, 1.0, "Transmission Weight", "Transmission")
    _set(bsdf, 0.08, "Roughness")  # lightly frosted: catches the sheen light across the whole plate
    _set(bsdf, 1.5, "IOR")
    _set(bsdf, 1.0, "Coat Weight", "Clearcoat")  # ...under a crisp, glassy top surface
    _set(bsdf, 0.02, "Coat Roughness", "Clearcoat Roughness")
    emission_color = _socket(bsdf, "Emission Color", "Emission")
    if emission_color is not None:
        mat.node_tree.links.new(_object_color(mat), emission_color)
    strength = _socket(bsdf, "Emission Strength")
    if strength is not None:
        mat.node_tree.links.new(_glow_strength(mat, glow_strength, 0.0), strength)
    if hasattr(mat, "use_raytrace_refraction"):
        mat.use_raytrace_refraction = True
    if hasattr(mat, "thickness_mode"):  # EEVEE: refract like a thin flat plate
        mat.thickness_mode = "SLAB"
    mat.diffuse_color = (0.1, 0.1, 0.11, 0.6)
    return mat


def launcher_material(glow_strength: float = 6.0):
    mat = _new_material("MM Launcher")
    bsdf = _principled(mat)
    _set(bsdf, (0.035, 0.037, 0.045, 1.0), "Base Color")
    _set(bsdf, 0.9, "Metallic")
    _set(bsdf, 0.25, "Roughness")
    emission_color = _socket(bsdf, "Emission Color", "Emission")
    if emission_color is not None:
        mat.node_tree.links.new(_object_color(mat), emission_color)
    strength = _socket(bsdf, "Emission Strength")
    if strength is not None:
        mat.node_tree.links.new(_glow_strength(mat, glow_strength, 0.0), strength)
    return mat


def marble_material(style: str):
    mat = _new_material(f"MM Marble {style.title()}")
    bsdf = _principled(mat)
    if style == "GLASS":
        _set(bsdf, (0.92, 0.97, 1.0, 1.0), "Base Color")
        _set(bsdf, 1.0, "Transmission Weight", "Transmission")
        _set(bsdf, 0.0, "Roughness")
        _set(bsdf, 1.48, "IOR")
        if hasattr(mat, "use_raytrace_refraction"):
            mat.use_raytrace_refraction = True
    elif style == "NOTE":
        color = _object_color(mat)
        mat.node_tree.links.new(color, _socket(bsdf, "Base Color"))
        emission_color = _socket(bsdf, "Emission Color", "Emission")
        if emission_color is not None:
            mat.node_tree.links.new(color, emission_color)
        _set(bsdf, 0.6, "Emission Strength")
        _set(bsdf, 0.15, "Roughness")
        _set(bsdf, 1.0, "Coat Weight", "Clearcoat")
    else:  # CHROME: slightly soft steel, so small spheres show a gradient, not a clipped white cap
        _set(bsdf, (0.85, 0.87, 0.90, 1.0), "Base Color")
        _set(bsdf, 1.0, "Metallic")
        _set(bsdf, 0.13, "Roughness")
    return mat


def solid_material(name: str, color, metallic: float = 0.0, roughness: float = 0.4):
    mat = _new_material(name)
    bsdf = _principled(mat)
    _set(bsdf, (*color[:3], 1.0), "Base Color")
    _set(bsdf, metallic, "Metallic")
    _set(bsdf, roughness, "Roughness")
    mat.diffuse_color = (*color[:3], 1.0)  # viewport solid colour
    return mat


def wall_material():
    """Dark satin slate with fine grain (world-space, so it never stretches on the huge wall plane)."""
    mat = _new_material("MM Wall")
    bsdf = _principled(mat)
    _set(bsdf, (0.03, 0.03, 0.033, 1.0), "Base Color")
    _set(bsdf, 0.5, "Roughness")  # satin: shows soft coloured reflections of the glowing plates
    nodes, links = mat.node_tree.nodes, mat.node_tree.links
    position = nodes.new("ShaderNodeNewGeometry")
    position.location = (-900, -400)
    noise = nodes.new("ShaderNodeTexNoise")
    noise.location = (-700, -400)
    noise.inputs["Scale"].default_value = 6.0
    noise.inputs["Detail"].default_value = 4.0
    bump = nodes.new("ShaderNodeBump")
    bump.location = (-450, -400)
    bump.inputs["Strength"].default_value = 0.08
    bump.inputs["Distance"].default_value = 0.01
    links.new(position.outputs["Position"], noise.inputs["Vector"])
    links.new(noise.outputs["Fac"], bump.inputs["Height"])
    links.new(bump.outputs["Normal"], bsdf.inputs["Normal"])
    mat.diffuse_color = (0.03, 0.03, 0.033, 1.0)
    return mat


def dark_world(scene, color=(0.012, 0.014, 0.022), strength: float = 1.0):
    world = scene.world
    if world is None or not world.get(TAG):
        if world is not None and PREV_WORLD not in scene:
            scene[PREV_WORLD] = world  # keeps a user on it; restored by clear_generated
        world = bpy.data.worlds.new("MM World")
        world[TAG] = True
        scene.world = world
    if bpy.app.version < (5, 0, 0) and not world.use_nodes:
        world.use_nodes = True
    nodes, links = world.node_tree.nodes, world.node_tree.links
    background = next((n for n in nodes if n.bl_idname == "ShaderNodeBackground"), None)
    if background is None:
        background = nodes.new("ShaderNodeBackground")
        output = next((n for n in nodes if n.bl_idname == "ShaderNodeOutputWorld"), None) or nodes.new("ShaderNodeOutputWorld")
        links.new(background.outputs["Background"], output.inputs["Surface"])
    background.inputs["Color"].default_value = (*color, 1.0)
    background.inputs["Strength"].default_value = strength
    world.color = color
    return world


__all__ = [
    "GLOW_PROP",
    "dark_world",
    "glass_key_material",
    "key_material",
    "launcher_material",
    "marble_material",
    "solid_material",
    "wall_material",
]
