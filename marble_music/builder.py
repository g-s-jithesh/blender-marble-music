# SPDX-License-Identifier: GPL-3.0-or-later
"""Builds (and clears) the marble-music scene.

Everything generated is tagged with the ``mm_generated`` custom property and
lives in a "Marble Music" collection, so regenerating replaces it without
touching anything the user made.
"""

from __future__ import annotations

import colorsys
import heapq
import math
import os
import tempfile
import time
from collections import defaultdict
from dataclasses import dataclass, field

import bmesh
import bpy
from mathutils import Matrix, Vector

from . import ladder as ladder_mod
from . import layout as layout_mod
from . import materials, physics, styles, synth, vec
from .animation import TAG, TimeMap, arc_keys, ensure_fcurve, impulse_keys, write_keys
from .materials import GLOW_PROP

ROOT_NAME = "Marble Music"
AUDIO_STRIP = "MM Audio"
AUDIO_FILE_PROP = "mm_audio_file"
SAMPLE_RATE = 48000
MAX_SONG_SECONDS = 20 * 60  # longer songs: pick a section with Start / End
MAX_NOTES = 30_000


@dataclass
class BuildResult:
    scene: object
    notes: int
    marbles: int
    marble_objects: int
    keys: int
    frame_start: int
    frame_end: int
    audio_path: str | None
    seconds: float
    warnings: list = field(default_factory=list)


# --------------------------------------------------------------------------
# Settings -> planning parameters
# --------------------------------------------------------------------------


def style_of(s) -> styles.Style:
    return styles.get(getattr(s, "style", None))


def layout_params(s) -> layout_mod.LayoutParams:
    style = style_of(s)
    params = layout_mod.LayoutParams(
        kind=style.layout or s.layout,
        full_range=s.full_range,
        key_width=s.key_width,
        key_gap=s.key_gap,
        key_length=s.key_length,
    )
    for name, value in style.layout_overrides.items():
        setattr(params, name, value)
    return params


def physics_params(s, view=None, lay=None) -> physics.PhysicsParams:
    """Planner settings. *view* (Glass Keys) lets marbles drop in from above the frame."""
    style = style_of(s)
    mode = s.mode if s.mode in style.modes else style.modes[0]
    drop_height, drift = s.drop_height, 0.25
    if style is styles.GLASS_KEYS:
        # Start close enough to the plate's centre line that a marble never touches the wall.
        drift = max(0.0, min(0.25, s.key_length / 2.0 + styles.GLASS_WALL_GAP - s.ball_radius - 0.03))
        if view is not None and lay is not None and getattr(s, "drop_from_frame_top", True):
            top = max(k.center[2] for k in lay.keys.values())
            margin = 0.03 * (view["top_z"] - view["bottom_z"]) + 2.0 * s.ball_radius
            drop_height = max(0.3, view["top_z"] + margin - (top + s.ball_radius))
    extra = {"max_fall_time": styles.GLASS_FALL_TIME} if style is styles.GLASS_KEYS else {}
    return physics.PhysicsParams(**extra,
        mode=mode,
        gravity=s.gravity,
        flight_time=s.flight_time,
        drop_height=drop_height,
        drop_drift=drift,
        ball_radius=s.ball_radius,
        restitution=s.restitution,
        min_gap=s.min_gap,
        max_gap=max(s.max_gap, s.min_gap + 0.05),
    )


def ladder_params(s) -> ladder_mod.LadderParams:
    """Ladder planner settings; platform sizes follow the marble size."""
    r = s.ball_radius
    sizes = {name: factor * r for name, factor in styles.LADDER_PLATFORM.items()}
    return ladder_mod.LadderParams(
        gravity=s.gravity,
        ball_radius=r,
        shape=s.ladder_shape,
        bounciness=max(ladder_mod.MIN_RESTITUTION, s.restitution),
        merge=s.ladder_merge,
        **sizes,
    )


def ladder_marble_plan(lplan) -> physics.Plan:
    """The single marble as a one-life physics.Plan (one hit per bounce, keyed by its top note)."""
    hits = [physics.Hit(b.time, max(b.pitches), b.velocity, 0) for b in lplan.bounces]
    life = physics.Life(arcs=list(lplan.arcs), hits=hits, fade_in=0.12, fade_out=0.4)
    prm = physics.PhysicsParams(gravity=lplan.params.gravity, ball_radius=lplan.params.ball_radius)
    return physics.Plan(lives=[life], hits=hits, launches=[], params=prm, warnings=list(lplan.warnings))


def plan_inputs(scene, s, pitches):
    """Layout, planner settings and (Glass Keys) camera view, exactly as generate() uses them."""
    lay = layout_mod.build_layout(pitches, layout_params(s))
    view = None
    if style_of(s) is styles.GLASS_KEYS:
        # Wall behind the plates' back edges, and far enough back for the marble size.
        backs = [k.center[1] + k.length / 2.0 for k in lay.keys.values()]
        centres = [k.center[1] for k in lay.keys.values()]
        lay.wall_y = max(max(backs) + styles.GLASS_WALL_GAP, max(centres) + s.ball_radius + 0.03)
        view = glass_view(scene, lay, moving=s.camera_mode == "ORBIT")
        lay.floor_z = min(lay.floor_z, view["bottom_z"] - 1.5)  # marbles leave through the bottom of frame
    return lay, physics_params(s, view, lay), view


def scene_fps(scene) -> float:
    return scene.render.fps / scene.render.fps_base


# --------------------------------------------------------------------------
# Colours
# --------------------------------------------------------------------------


def _hsv_linear(h: float, s: float = 0.78, v: float = 1.0) -> tuple:
    r, g, b = colorsys.hsv_to_rgb(h % 1.0, s, v)
    return (r ** 2.2, g ** 2.2, b ** 2.2, 1.0)


def key_colors(pitches, mode: str, single=(0.2, 0.6, 1.0), notes=()) -> dict:
    """RGBA (linear) colour per pitch."""
    pitches = sorted(pitches)
    if not pitches:
        return {}
    lo, hi = pitches[0], pitches[-1]
    span = max(1, hi - lo)
    track_of = {}
    if mode == "TRACK":
        counts = defaultdict(lambda: defaultdict(int))
        for n in notes:
            counts[n.pitch][n.track] += 1
        track_order = sorted({n.track for n in notes})
        rank = {t: i for i, t in enumerate(track_order)}
        for pitch, per_track in counts.items():
            track_of[pitch] = rank[max(per_track, key=per_track.get)]
    colors = {}
    for p in pitches:
        if mode == "PITCH_CLASS":
            colors[p] = _hsv_linear((p % 12) / 12.0)
        elif mode == "TRACK":
            colors[p] = _hsv_linear(0.58 + 0.618 * track_of.get(p, 0))
        elif mode == "SINGLE":
            colors[p] = (*single[:3], 1.0)
        else:  # RAINBOW: low notes red, high notes violet
            colors[p] = _hsv_linear(0.8 * (p - lo) / span)
    return colors


# --------------------------------------------------------------------------
# Meshes and objects
# --------------------------------------------------------------------------


def _mesh_from_bmesh(name: str, bm) -> bpy.types.Mesh:
    mesh = bpy.data.meshes.new(name)
    bm.to_mesh(mesh)
    bm.free()
    mesh[TAG] = True
    return mesh


def bar_mesh(name: str, width: float, length: float, thickness: float, bevel: float = 0.012):
    """Rounded box whose top face is at z = 0."""
    bm = bmesh.new()
    bmesh.ops.create_cube(bm, size=1.0)
    for v in bm.verts:
        v.co.x *= width
        v.co.y *= length
        v.co.z = v.co.z * thickness - thickness / 2.0
    offset = min(bevel, width * 0.3, thickness * 0.4)
    bmesh.ops.bevel(bm, geom=list(bm.edges), offset=offset, segments=2, profile=0.5, affect="EDGES", clamp_overlap=True)
    return _mesh_from_bmesh(name, bm)


def sphere_mesh(name: str, radius: float):
    bm = bmesh.new()
    bmesh.ops.create_uvsphere(bm, u_segments=32, v_segments=16, radius=radius)
    for face in bm.faces:
        face.smooth = True
    return _mesh_from_bmesh(name, bm)


def cylinder_mesh(name: str, segments: int = 24):
    """Radius 1, from z = 0 to z = 1."""
    bm = bmesh.new()
    bmesh.ops.create_cone(
        bm, cap_ends=True, cap_tris=False, segments=segments, radius1=1.0, radius2=1.0, depth=1.0,
        matrix=Matrix.Translation((0.0, 0.0, 0.5)),
    )
    for face in bm.faces:
        face.smooth = abs(face.normal.z) < 0.5
    return _mesh_from_bmesh(name, bm)


def plane_mesh(name: str, size: float):
    bm = bmesh.new()
    bmesh.ops.create_grid(bm, x_segments=1, y_segments=1, size=size / 2.0)
    return _mesh_from_bmesh(name, bm)


def new_object(name: str, data, collection, location=(0.0, 0.0, 0.0)):
    obj = bpy.data.objects.new(name, data)
    obj[TAG] = True
    obj.location = location
    collection.objects.link(obj)
    return obj


def cylinder_between(name, p1, p2, radius, mesh, material, collection):
    a, b = Vector(p1), Vector(p2)
    axis = b - a
    obj = new_object(name, mesh, collection, a)
    obj.rotation_mode = "QUATERNION"
    obj.rotation_quaternion = Vector((0.0, 0.0, 1.0)).rotation_difference(axis.normalized())
    obj.scale = (radius, radius, axis.length)
    if material is not None:
        obj.material_slots[0].link = "OBJECT"
        obj.material_slots[0].material = material
    return obj


def _assign_material(mesh, material):
    mesh.materials.clear()
    mesh.materials.append(material)


# --------------------------------------------------------------------------
# Clearing
# --------------------------------------------------------------------------


def _strips(scene):
    editor = scene.sequence_editor
    if editor is None:
        return None
    strips = getattr(editor, "strips", None)  # Blender 4.4+ (an empty collection is falsy)
    return strips if strips is not None else getattr(editor, "sequences", None)


def _purge_tagged_orphans() -> None:
    order = ("objects", "meshes", "cameras", "lights", "curves", "materials", "actions", "node_groups", "sounds", "worlds")
    for _ in range(2):
        for attr in order:
            coll = getattr(bpy.data, attr, None)
            if coll is None:
                continue
            dead = [id_ for id_ in coll if id_.get(TAG) and id_.users == 0]
            if dead:
                bpy.data.batch_remove(dead)


def clear_generated(scene) -> int:
    """Remove everything this add-on generated in *scene*. Returns objects removed.

    Only tagged data is removed. Anything of the user's that was put inside
    the generated collections is moved to the scene's main collection, and a
    world that generation replaced is put back.
    """
    tagged, stack = set(), [c for c in scene.collection.children if c.get(TAG)]
    while stack:
        coll = stack.pop()
        tagged.add(coll)
        stack.extend(child for child in coll.children if child.get(TAG))
    objects, rescue_objects, rescue_children = set(), set(), []
    for coll in tagged:
        for child in coll.children:
            if not child.get(TAG):
                rescue_children.append(child)
        for obj in coll.objects:
            if obj.get(TAG):
                objects.add(obj)
            elif all(c in tagged for c in obj.users_collection):
                rescue_objects.add(obj)
    for child in rescue_children:
        if scene.collection.children.get(child.name) is None:
            scene.collection.children.link(child)
    for obj in rescue_objects:
        if scene.collection.objects.get(obj.name) is None:
            scene.collection.objects.link(obj)
    count = len(objects)
    if objects:
        bpy.data.batch_remove(list(objects))
    if tagged:
        bpy.data.batch_remove(list(tagged))

    strips = _strips(scene)
    if strips is not None:
        for strip in list(strips):
            if strip.get(TAG):
                strips.remove(strip)

    tree = getattr(scene, "compositing_node_group", None)
    if tree is not None and tree.get(TAG):
        scene.compositing_node_group = None
    elif not hasattr(scene, "compositing_node_group") and getattr(scene, "node_tree", None) is not None:
        _remove_legacy_bloom(scene.node_tree)
    previous = scene.get(materials.PREV_WORLD)
    if scene.world is not None and scene.world.get(TAG):
        scene.world = previous  # the user's own world, or none
    if previous is not None:
        del scene[materials.PREV_WORLD]
    _purge_tagged_orphans()
    return count


# --------------------------------------------------------------------------
# Instrument
# --------------------------------------------------------------------------


def build_keys(lay, colors, key_mat, collection, pivot_back: bool = False) -> dict:
    """One object per key. With *pivot_back* the origin sits on the back edge at mid-thickness
    (the pin line), so a rotation about X flexes the plate like a cantilever."""
    objects = {}
    for pitch, key in sorted(lay.keys.items()):
        name = f"MM Key {layout_mod.note_name(pitch)}"
        mesh = bar_mesh(name, key.width, key.length, key.thickness)
        location = key.center
        if pivot_back:
            mesh.transform(Matrix.Translation((0.0, -key.length / 2.0, key.thickness / 2.0)))
            mesh.update()  # refresh cached bounds (camera fit, culling, bound_box)
            location = (key.center[0], key.center[1] + key.length / 2.0, key.center[2] - key.thickness / 2.0)
        _assign_material(mesh, key_mat)
        obj = new_object(name, mesh, collection, location)
        obj.rotation_euler = (0.0, 0.0, key.yaw)
        obj.color = colors[pitch]
        obj[GLOW_PROP] = 0.0
        obj["mm_pitch"] = pitch
        objects[pitch] = obj
    return objects


def build_resonators(lay, cyl_mesh, brass, collection) -> int:
    pitches = lay.pitches
    lo, hi = pitches[0], pitches[-1]
    count = 0
    for pitch, key in lay.keys.items():
        f = (pitch - lo) / max(1, hi - lo)
        top = key.center[2] - key.thickness - 0.04
        length = min(0.2 + 0.9 * (1.0 - f) ** 1.3, top - (lay.floor_z + 0.25))
        if length < 0.05:
            continue
        radius = min(key.width * 0.4, 0.085)
        x, y = key.center[0], key.center[1]
        cylinder_between(f"MM Resonator {layout_mod.note_name(pitch)}", (x, y, top - length), (x, y, top),
                         radius, cyl_mesh, brass, collection)
        count += 1
    return count


def build_frame(lay, cyl_mesh, frame_mat, collection) -> None:
    """Rails, cross braces and legs for the PIANO and LINE layouts."""
    rail = 0.025
    rows = [[k for k in lay.keys.values() if not k.accidental], [k for k in lay.keys.values() if k.accidental]]
    if lay.kind == "LINE":
        rows = [list(lay.keys.values()), []]
    ends = []
    for row_index, row in enumerate(rows):
        if not row:
            continue
        a = min(row, key=lambda k: k.center[0])
        b = max(row, key=lambda k: k.center[0])
        z = row[0].center[2] - row[0].thickness - rail
        row_ends = []
        for side in (-1.0, 1.0):
            p1 = (a.center[0] - a.width / 2 - 0.1, a.center[1] + side * 0.28 * a.length, z)
            p2 = (b.center[0] + b.width / 2 + 0.1, b.center[1] + side * 0.28 * b.length, z)
            cylinder_between(f"MM Rail {row_index}{'F' if side < 0 else 'B'}", p1, p2, rail, cyl_mesh, frame_mat, collection)
            row_ends.append((p1, p2))
        ends.append(row_ends)
    if not ends:
        return
    front, back = ends[0]
    for corner in (front[0], front[1], back[0], back[1]):
        cylinder_between("MM Leg", (corner[0], corner[1], lay.floor_z), corner, rail * 1.6, cyl_mesh, frame_mat, collection)
    if len(ends) > 1:  # brace the raised accidental row onto the natural row
        acc_front, acc_back = ends[1]
        for i in (0, 1):
            cylinder_between("MM Brace", back[i], acc_front[i], rail, cyl_mesh, frame_mat, collection)
            cylinder_between("MM Brace", acc_front[i], acc_back[i], rail, cyl_mesh, frame_mat, collection)
            cylinder_between("MM Leg", (acc_back[i][0], acc_back[i][1], lay.floor_z), acc_back[i],
                             rail * 1.6, cyl_mesh, frame_mat, collection)


# --------------------------------------------------------------------------
# Launchers
# --------------------------------------------------------------------------


def build_launchers(lay, plan, prm, colors, cyl_mesh, launcher_mat, frame_mat, collection, spacing) -> dict:
    objects = {}
    if prm.mode == "PIPES":
        radius = min(max(prm.ball_radius * 1.25, 0.05), spacing * 0.45)
        launch_velocity = {}
        for life in plan.lives:
            if life.launcher and life.launcher[0] == "pipe":
                launch_velocity.setdefault(life.launcher[1], life.arcs[0].v0)
        for pitch in sorted(launch_velocity):
            key = lay.keys[pitch]
            direction = vec.normalize(launch_velocity[pitch])
            top = key.launcher
            bottom = vec.sub(top, vec.mul(direction, 0.9))
            pipe = cylinder_between(f"MM Pipe {layout_mod.note_name(pitch)}", bottom, top, radius,
                                    cyl_mesh, launcher_mat, collection)
            pipe.color = colors[pitch]
            pipe[GLOW_PROP] = 0.0
            objects[("pipe", pitch)] = pipe
            if bottom[2] > lay.floor_z + 0.05:
                cylinder_between("MM Pipe Stand", (bottom[0], bottom[1], lay.floor_z), bottom, radius * 0.45,
                                 cyl_mesh, frame_mat, collection)
    elif prm.mode == "CANNON":
        muzzle = lay.cannon
        base_top = vec.sub(muzzle, (0.0, 0.0, 0.55))
        cannon = cylinder_between("MM Cannon", base_top, muzzle, max(0.16, prm.ball_radius * 1.6),
                                  cyl_mesh, launcher_mat, collection)
        cannon.color = (0.9, 0.95, 1.0, 1.0)
        cannon[GLOW_PROP] = 0.0
        objects[("cannon", 0)] = cannon
        cylinder_between("MM Cannon Base", (muzzle[0], muzzle[1], lay.floor_z), base_top, 0.32,
                         cyl_mesh, frame_mat, collection)
    return objects


# --------------------------------------------------------------------------
# Marbles
# --------------------------------------------------------------------------


def assign_pool(lives, tmap: TimeMap, gap_frames: float = 2.0):
    """Give each life a marble object; lives that never overlap share one."""
    heap, owners, count = [], [], 0
    for life in lives:
        start = tmap.frame(life.spawn)
        if heap and heap[0][0] + gap_frames <= start:
            _, index = heapq.heappop(heap)
        else:
            index, count = count, count + 1
        owners.append(index)
        heapq.heappush(heap, (tmap.frame(life.despawn), index))
    return owners, count


def _scale_keys(life, tmap: TimeMap):
    """Grow from 0 at spawn, full size through every strike, shrink to 0 at despawn."""
    start, end = tmap.frame(life.spawn), tmap.frame(life.despawn)
    first_hit, last_hit = tmap.frame(life.hits[0].time), tmap.frame(life.hits[-1].time)
    grow = min(max(0.05, life.fade_in * tmap.fps), 0.8 * (first_hit - start))
    shrink = min(max(0.05, life.fade_out * tmap.fps), 0.8 * (end - last_hit))
    grow, shrink = max(grow, 1e-3), max(shrink, 1e-3)
    frames = [start, start + grow, end - shrink, end]
    return frames, [0.0, 1.0, 1.0, 0.0], ["LINEAR", "CONSTANT", "LINEAR", "CONSTANT"]


def build_marbles(plan, colors, sphere, collection, tmap: TimeMap, color_by_note: bool) -> int:
    owners, count = assign_pool(plan.lives, tmap)
    per_object = [defaultdict(list) for _ in range(count)]
    for life, owner in zip(plan.lives, owners):
        keys = per_object[owner]
        for axis in range(3):
            f, v, i, hl, hr = arc_keys(life.arcs, axis, tmap)
            keys[("location", axis)].append((f, v, i, hl, hr))
        f, v, i = _scale_keys(life, tmap)
        keys["scale"].append((f, v, i))
        if color_by_note:
            frames = [tmap.frame(life.spawn)] + [tmap.frame(h.time) for h in life.hits[1:]]
            cols = [colors[life.hits[0].pitch]] + [colors[h.pitch] for h in life.hits[1:]]
            keys["color"].append((frames, cols))

    for index, keys in enumerate(per_object):
        obj = new_object(f"MM Marble {index + 1:03d}", sphere, collection)
        obj["mm_index"] = index
        obj.scale = (0.0, 0.0, 0.0)
        for axis in range(3):
            frames, values, interps, left, right = [], [], [], [], []
            for f, v, i, hl, hr in keys[("location", axis)]:
                if frames:
                    # Hidden between lives (scale 0): jump to the next spawn point halfway
                    # through the gap, so motion blur never streaks across the stage.
                    mid = 0.5 * (frames[-1] + f[0])
                    frames.append(mid)
                    values.append(v[0])
                    interps.append("CONSTANT")
                    left.append((mid - 0.25, v[0]))
                    right.append((mid + 0.25, v[0]))
                frames += f
                values += v
                interps += i
                left += hl
                right += hr
            write_keys(ensure_fcurve(obj, "location", axis, "Location"), frames, values, interps, left, right)
        frames, values, interps = [], [], []
        for f, v, i in keys["scale"]:
            frames += f
            values += v
            interps += i
        for axis in range(3):
            write_keys(ensure_fcurve(obj, "scale", axis, "Scale"), frames, values, interps)
        if color_by_note and keys["color"]:
            frames = [f for fs, _ in keys["color"] for f in fs]
            cols = [c for _, cs in keys["color"] for c in cs]
            for channel in range(4):
                write_keys(ensure_fcurve(obj, "color", channel, "Color"), frames, [c[channel] for c in cols], "CONSTANT")
    return count


# --------------------------------------------------------------------------
# Key and launcher animation
# --------------------------------------------------------------------------


def animate_keys(key_objects: dict, plan, tmap: TimeMap, glow_decay: float, bounce: float,
                 flex_lengths: dict | None = None) -> None:
    """Glow, plus a struck key dipping (or, with *flex_lengths*, flexing about its back edge)."""
    tau = max(0.04, glow_decay)
    events = defaultdict(list)
    for hit in plan.hits:
        events[hit.pitch].append((hit.time, 0.35 + 0.65 * hit.velocity / 127.0))

    def glow(dt):
        return math.exp(-dt / tau)

    def wobble(dt):
        return -bounce * math.exp(-dt / 0.09) * math.sin(2.0 * math.pi * 9.0 * dt)

    for pitch, obj in key_objects.items():
        hits = events.get(pitch)
        if not hits:
            continue
        frames, values = impulse_keys(hits, tmap, glow, 4.6 * tau, "max", growth=1.25)
        write_keys(ensure_fcurve(obj, f'["{GLOW_PROP}"]', 0, "Glow"), frames, values, "LINEAR")
        if bounce > 0.0:
            frames, values = impulse_keys(hits, tmap, wobble, 0.3, "sum")  # < 4% left after 0.3 s
            if flex_lengths is None:
                write_keys(ensure_fcurve(obj, "delta_location", 2, "Wobble"), frames, values, "LINEAR")
            else:
                # Dip at the centre -> angle about the pin line, capped so the pins stay in the glass.
                half = max(1e-3, flex_lengths[pitch] / 2.0)
                limit = styles.GLASS_MAX_FLEX
                angles = [max(-limit, min(limit, -v / half)) for v in values]
                write_keys(ensure_fcurve(obj, "delta_rotation_euler", 0, "Flex"), frames, angles, "LINEAR")


def animate_launchers(launcher_objects: dict, plan, tmap: TimeMap) -> None:
    events = defaultdict(list)
    for t, launcher in plan.launches:
        events[launcher].append((t, 1.0))
    for launcher, obj in launcher_objects.items():
        shots = events.get(launcher)
        if not shots:
            continue
        frames, values = impulse_keys(shots, tmap, lambda dt: math.exp(-dt / 0.12), 0.6, "max", growth=1.25)
        write_keys(ensure_fcurve(obj, f'["{GLOW_PROP}"]', 0, "Glow"), frames, values, "LINEAR")
        frames, values = impulse_keys(shots, tmap, lambda dt: 0.3 * math.exp(-dt / 0.07), 0.35, "max",
                                      base=1.0, growth=1.25)
        for axis in (0, 1):
            write_keys(ensure_fcurve(obj, "delta_scale", axis, "Recoil"), frames, values, "LINEAR")


# --------------------------------------------------------------------------
# Stage, camera, audio and render settings
# --------------------------------------------------------------------------


def _aim(obj, target) -> None:
    direction = Vector(target) - obj.location
    obj.rotation_mode = "QUATERNION"
    obj.rotation_quaternion = direction.to_track_quat("-Z", "Y")


def _area_light(name, collection, location, target, energy, size, size_y, color=(1.0, 1.0, 1.0)):
    light = bpy.data.lights.new(name, "AREA")
    light[TAG] = True
    light.shape = "RECTANGLE"
    light.size, light.size_y = size, size_y
    light.energy = energy
    light.color = color
    obj = new_object(name, light, collection, location)
    _aim(obj, target)
    return obj


def build_stage(scene, lay, collection) -> None:
    cx, cy, _ = lay.center
    floor = new_object("MM Floor", plane_mesh("MM Floor", 400.0), collection, (cx, cy, lay.floor_z))
    _assign_material(floor.data, materials.solid_material("MM Floor", (0.01, 0.01, 0.013), 0.0, 0.32))
    materials.dark_world(scene)
    width = max(4.0, lay.size[0])
    depth = max(3.0, lay.size[1])
    top = lay.bounds_max[2]
    target = (cx, cy, top)
    _area_light("MM Key Light", collection, (cx, cy + 0.5, top + 7.0), target,
                90.0 * width, width * 1.2, depth * 0.8, (1.0, 0.95, 0.9))
    _area_light("MM Rim Light", collection, (cx, cy + depth * 0.5 + 4.0, top + 3.0), target,
                70.0 * width, width * 1.2, 2.0, (0.5, 0.65, 1.0))
    _area_light("MM Fill Light", collection, (cx - width * 0.7, cy - depth, top + 1.5), target,
                12.0 * width, 3.0, 3.0, (1.0, 0.72, 0.5))


def flight_apex(plan, cap: float) -> float:
    """Highest point any marble reaches (capped)."""
    best = -math.inf
    for life in plan.lives:
        for arc in life.arcs:
            z = max(arc.p0[2], arc.p1[2])
            if arc.v0[2] > 0.0:
                peak = arc.v0[2] / arc.g
                if peak < arc.duration:
                    z = max(z, arc.position(arc.t0 + peak)[2])
            best = max(best, z)
    return min(best, cap)


def fit_camera(points, target, elevation: float, swing: float, lens: float, sensor: float,
               aspect: float, margin: float = 0.9, room_v: float = 1.0) -> float:
    """Distance from *target* at which every point stays in frame for all orbit angles."""
    if aspect >= 1.0:  # sensor_fit AUTO: the sensor spans the longer side of the frame
        tan_h = sensor / 2.0 / lens
        tan_v = tan_h / aspect
    else:
        tan_v = sensor / 2.0 / lens
        tan_h = tan_v * aspect
    tan_v *= room_v  # only part of the frame height is available (e.g. a row placed off-centre)
    up = Vector((0.0, 0.0, 1.0))
    need = 1.0
    for azimuth in {-swing, 0.0, swing}:
        out = Vector((math.sin(azimuth) * math.cos(elevation), -math.cos(azimuth) * math.cos(elevation),
                      math.sin(elevation)))
        forward = -out
        right = forward.cross(up).normalized()
        cam_up = right.cross(forward)
        for p in points:
            v = Vector(p) - target
            x, y, z = v.dot(right), v.dot(cam_up), v.dot(forward)
            need = max(need, abs(x) / (tan_h * margin) - z, abs(y) / (tan_v * margin) - z)
    return need


def build_camera(scene, lay, plan, collection, frame_end: int, mode: str):
    points = []
    for key in lay.keys.values():
        for corner in key.footprint():
            points.append(corner)
            points.append((corner[0], corner[1], corner[2] - key.thickness - 0.3))
        points.append(key.launcher)
    if any(life.launcher and life.launcher[0] == "cannon" for life in plan.lives):
        points.append(lay.cannon)
    top = max(k.center[2] for k in lay.keys.values())
    apex = flight_apex(plan, top + 1.8)  # higher spawns may enter from above the frame
    x0, x1 = lay.x_range
    cy = lay.center[1]
    points += [(x0, cy, apex), (x1, cy, apex), (0.5 * (x0 + x1), cy, apex)]
    lo = [min(p[i] for p in points) for i in range(3)]
    hi = [max(p[i] for p in points) for i in range(3)]
    target = Vector([(a + b) / 2.0 for a, b in zip(lo, hi)])

    data = bpy.data.cameras.new("MM Camera")
    data[TAG] = True
    data.lens = 35.0
    data.clip_end = 1000.0
    elevation = math.radians(22.0 if lay.kind in ("PIANO", "LINE") else 30.0)
    swing = math.radians(12.0) if mode == "ORBIT" else 0.0
    render = scene.render
    aspect = (render.resolution_x * render.pixel_aspect_x) / max(1.0, render.resolution_y * render.pixel_aspect_y)
    data.sensor_fit = "AUTO"
    distance = fit_camera(points, target, elevation, swing, data.lens, data.sensor_width, aspect)
    offset = Vector((0.0, -math.cos(elevation), math.sin(elevation))) * distance

    pivot = new_object("MM Camera Pivot", None, collection, target)
    pivot.empty_display_type = "SPHERE"
    pivot.empty_display_size = 0.2
    camera = new_object("MM Camera", data, collection, offset)
    camera.parent = pivot
    track = camera.constraints.new("TRACK_TO")
    track.target = pivot
    track.track_axis = "TRACK_NEGATIVE_Z"
    track.up_axis = "UP_Y"
    if mode == "ORBIT":
        fc = ensure_fcurve(pivot, "rotation_euler", 2, "Orbit")
        write_keys(fc, [1.0, float(frame_end)], [-swing, swing], "LINEAR")
    scene.camera = camera
    return camera


def _render_aspect(scene) -> float:
    render = scene.render
    return (render.resolution_x * render.pixel_aspect_x) / max(1.0, render.resolution_y * render.pixel_aspect_y)


def glass_wall_y(lay) -> float:
    """Wall plane (set by plan_inputs, which also accounts for the marble size)."""
    wall = getattr(lay, "wall_y", None)
    if wall is not None:
        return wall
    return max(k.center[1] + k.length / 2.0 for k in lay.keys.values()) + styles.GLASS_WALL_GAP


def glass_view(scene, lay, moving: bool = False) -> dict:
    """Frontal camera with the row filling the width, sitting in the lower-middle third.

    Returns location, aim target, and the heights where the top and bottom
    edges of the frame cross the plane of the plates.
    """
    lens, sensor = styles.GLASS_LENS, 36.0
    aspect = _render_aspect(scene)
    elevation = math.radians(styles.GLASS_ELEVATION_DEG)
    points = []
    for key in lay.keys.values():
        for corner in key.footprint():
            points.append(corner)
            points.append((corner[0], corner[1], corner[2] - key.thickness))
    lo = [min(p[i] for p in points) for i in range(3)]
    hi = [max(p[i] for p in points) for i in range(3)]
    row = Vector(((lo[0] + hi[0]) / 2.0, (lo[1] + hi[1]) / 2.0, hi[2]))
    # Fill the width; and since the row sits below centre, fit its depth into the smaller room below it.
    distance = fit_camera(points, row, elevation, 0.0, lens, sensor, aspect, margin=0.94,
                          room_v=1.0 + styles.GLASS_ROW_NDC_Y - 0.05)
    if aspect >= 1.0:
        tan_v = sensor / 2.0 / lens / aspect
    else:
        tan_v = sensor / 2.0 / lens
    out = Vector((0.0, -math.cos(elevation), math.sin(elevation)))
    forward = -out
    right = forward.cross(Vector((0.0, 0.0, 1.0))).normalized()
    up = right.cross(forward)
    location = row + out * distance
    # Aim above the row so the row lands at GLASS_ROW_NDC_Y (below the frame centre).
    target = row + up * (distance * -styles.GLASS_ROW_NDC_Y * tan_v)
    # Frame edges where they cross the plates' plane, for the widest view the camera ever has
    # (a moving camera starts farther back), so drops start and falls end out of shot.
    widest = location + out * (styles.GLASS_PUSH_IN[0] * distance if moving else 0.0)
    aim = (target - widest).normalized()
    aim_up = right.cross(aim)
    edges = {}
    for name, sign in (("top_z", 1.0), ("bottom_z", -1.0)):
        ray = aim + aim_up * (sign * tan_v)
        t = (row.y - widest.y) / ray.y
        edges[name] = widest.z + ray.z * t
    half_width = tan_v * aspect * ((lo[1] + hi[1]) / 2.0 - widest.y)  # at the plates, for sizing the wall
    return dict(location=location, target=target, distance=distance, lens=lens, out=out,
                half_width=half_width, **edges)


def _cylinder_into(bm, p1, p2, radius, segments=12):
    a, b = Vector(p1), Vector(p2)
    axis = b - a
    rot = Vector((0.0, 0.0, 1.0)).rotation_difference(axis.normalized()).to_matrix().to_4x4()
    matrix = Matrix.Translation((a + b) / 2.0) @ rot
    bmesh.ops.create_cone(bm, cap_ends=True, cap_tris=False, segments=segments, radius1=radius,
                          radius2=radius, depth=axis.length, matrix=matrix)


def build_glass_scenery(lay, view, collection) -> None:
    """The wall the plates hang from, and two dark metal pins (with wall rosettes) per plate."""
    wall_y = glass_wall_y(lay)
    x0, x1 = lay.x_range
    if view is not None:  # comfortably larger than the widest frame
        span = view["top_z"] - view["bottom_z"]
        z_lo, z_hi = view["bottom_z"] - span - 10.0, view["top_z"] + span + 10.0
        width = max(x1 - x0, 2.0 * view["half_width"]) * 3.0 + 40.0
    else:
        top = max(k.center[2] for k in lay.keys.values())
        z_lo, z_hi, width = top - 40.0, top + 40.0, x1 - x0 + 80.0
    wall = new_object("MM Wall", plane_mesh("MM Wall", 1.0), collection,
                      ((x0 + x1) / 2.0, wall_y, (z_lo + z_hi) / 2.0))
    wall.rotation_euler = (math.radians(90.0), 0.0, 0.0)  # face the camera (-Y)
    wall.scale = (width, z_hi - z_lo, 1.0)
    _assign_material(wall.data, materials.wall_material())

    bm = bmesh.new()
    for key in lay.keys.values():
        back = key.center[1] + key.length / 2.0
        z = key.center[2] - key.thickness / 2.0
        for side in (-1.0, 1.0):
            x = key.center[0] + side * 0.3 * key.width
            _cylinder_into(bm, (x, wall_y, z), (x, back - styles.GLASS_PIN_INSET, z), styles.GLASS_PIN_RADIUS)
            _cylinder_into(bm, (x, wall_y, z), (x, wall_y - 0.008, z), styles.GLASS_PIN_RADIUS * 2.4, 16)
    for face in bm.faces:
        face.smooth = abs(face.normal.y) < 0.5
    pins = new_object("MM Mounting Pins", _mesh_from_bmesh("MM Mounting Pins", bm), collection)
    _assign_material(pins.data, materials.solid_material("MM Pin Metal", (0.02, 0.02, 0.022), 1.0, 0.32))


def build_glass_stage(scene, lay, view, collection) -> None:
    """Soft wash on the wall from above the frame, a key light on the plates, and a sheen light whose
    reflection makes unlit glass visible. Lights never render, and none lights the wall with a hard edge."""
    materials.dark_world(scene)
    wall_y = glass_wall_y(lay)
    x0, x1 = lay.x_range
    cx, width = (x0 + x1) / 2.0, max(3.0, x1 - x0)
    top = max(k.center[2] for k in lay.keys.values())
    above = (view["top_z"] if view else top + 4.0) + 2.5
    row_y = 0.5 * (wall_y + min(k.center[1] - k.length / 2.0 for k in lay.keys.values()))
    wash = _area_light("MM Wall Wash", collection, (cx, wall_y - 1.6, above), (cx, wall_y, top - 0.5),
                       45.0 * width, width * 0.8, 0.6, (0.82, 0.88, 1.0))
    if hasattr(wash.data, "spread"):  # a narrower beam falls off towards the top and the corners
        wash.data.spread = math.radians(70.0)
    _area_light("MM Key Light", collection, (cx, wall_y - 6.0, above + 2.0), (cx, row_y, top),
                30.0 * width, width, 2.5, (1.0, 0.95, 0.88))
    # Lights the band of wall just above the row: the plates mirror it, so even unlit glass shows a sheen.
    _area_light("MM Sheen Light", collection, (cx, wall_y - 3.0, top + 1.6), (cx, wall_y, top + 0.35),
                26.0 * width, width * 1.1, 1.0, (0.9, 0.93, 1.0))
    # Low on the camera side: soft light on the underside of the marbles, so steel never goes black.
    _area_light("MM Fill Light", collection, (cx, wall_y - 9.0, top - 2.0), (cx, row_y, top + 1.0),
                6.0 * width, width * 0.9, 2.0, (0.8, 0.85, 1.0))
    # Narrow strip just in front of and below the row: a thin highlight on every plate's front lip.
    front_y = min(k.center[1] - k.length / 2.0 for k in lay.keys.values())
    _area_light("MM Edge Light", collection, (cx, front_y - 1.2, top - 0.7), (cx, front_y, top),
                4.0 * width, width * 1.05, 0.15, (1.0, 0.97, 0.92))


def build_glass_camera(scene, view, collection, frame_end: int, mode: str):
    data = bpy.data.cameras.new("MM Camera")
    data[TAG] = True
    data.lens = view["lens"]
    data.sensor_fit = "AUTO"
    data.clip_end = 1000.0
    camera = new_object("MM Camera", data, collection, view["location"])
    target = new_object("MM Camera Target", None, collection, view["target"])
    target.empty_display_size = 0.2
    track = camera.constraints.new("TRACK_TO")
    track.target = target
    track.track_axis = "TRACK_NEGATIVE_Z"
    track.up_axis = "UP_Y"
    if mode == "ORBIT":  # a straight row stays straight: a slow push-in instead of an orbit
        start = view["location"] + view["out"] * (styles.GLASS_PUSH_IN[0] * view["distance"])
        end = view["location"] + view["out"] * (styles.GLASS_PUSH_IN[1] * view["distance"])
        for axis in range(3):
            write_keys(ensure_fcurve(camera, "location", axis, "Push In"), [1.0, float(frame_end)],
                       [start[axis], end[axis]], "LINEAR")
    scene.camera = camera
    return camera


# --------------------------------------------------------------------------
# The Ladder
# --------------------------------------------------------------------------


def ladder_view(scene, r: float) -> dict:
    """Camera distance and frame size at the ladder: the shorter side spans LADDER_VIEW_SIZE radii."""
    lens, sensor = styles.LADDER_LENS, 36.0
    aspect = _render_aspect(scene)
    half_short = styles.LADDER_VIEW_SIZE * r / 2.0
    if aspect >= 1.0:  # landscape (sensor_fit AUTO: the sensor spans the longer side)
        half_h, half_w = half_short, half_short * aspect
        tan_v = sensor / 2.0 / lens / aspect
    else:  # portrait: the full ladder width, and more of it above and below
        half_h, half_w = half_short / aspect, half_short
        tan_v = sensor / 2.0 / lens
    return dict(lens=lens, distance=half_h / tan_v, half_h=half_h, half_w=half_w)


def build_ladder_platforms(lplan, colors, material, collection) -> list:
    """One slab per bounce, its top face touching the marble at the strike. Origin: the contact point."""
    p = lplan.params
    meshes = {}
    objects = []
    for index, bounce in enumerate(lplan.bounces):
        # Widths snap down to 5 mm so platforms share a few meshes; narrower never collides.
        width = max(p.platform_min_width, math.floor(bounce.width / 0.005 + 1e-9) * 0.005)
        key = round(width, 6)
        mesh = meshes.get(key)
        if mesh is None:
            mesh = bar_mesh(f"MM Platform {width * 1000:.0f} mm", width, p.platform_depth,
                            p.platform_thickness, bevel=0.3 * p.platform_thickness)
            _assign_material(mesh, material)
            meshes[key] = mesh
        nx, nz = bounce.normal
        contact = (bounce.position[0] - p.ball_radius * nx, 0.0, bounce.position[1] - p.ball_radius * nz)
        obj = new_object(f"MM Platform {index + 1:05d}", mesh, collection, contact)
        obj.rotation_euler = (0.0, bounce.angle, 0.0)
        pitch = max(bounce.pitches)
        obj.color = colors[pitch]
        obj[GLOW_PROP] = 0.0
        obj["mm_pitch"] = pitch
        obj["mm_bounce"] = index
        objects.append(obj)
    return objects


def build_ladder_scenery(lplan, view, collection) -> None:
    """A dark wall behind the ladder and a thin rod from every platform's back edge into it."""
    p = lplan.params
    r = p.ball_radius
    wall_y = p.platform_depth / 2.0 + styles.LADDER_WALL_GAP * r
    (x0, z0), (x1, z1) = lplan.bounds()
    margin_x, margin_z = 3.0 * view["half_w"] + 2.0, 3.0 * view["half_h"] + 2.0
    wall = new_object("MM Wall", plane_mesh("MM Wall", 1.0), collection,
                      ((x0 + x1) / 2.0, wall_y, (z0 + z1) / 2.0))
    wall.rotation_euler = (math.radians(90.0), 0.0, 0.0)  # face the camera (-Y)
    wall.scale = (x1 - x0 + 2.0 * margin_x, z1 - z0 + 2.0 * margin_z, 1.0)
    _assign_material(wall.data, materials.wall_material())

    k = r + p.platform_thickness / 2.0  # mid-thickness of the slab, under the contact point
    centres = [(b.position[0] - k * b.normal[0], b.position[1] - k * b.normal[1]) for b in lplan.bounces]
    rod = styles.LADDER_ROD_RADIUS * r
    mesh = _y_cylinders_mesh("MM Platform Rods", centres, [
        (0.2 * p.platform_depth, wall_y, rod, 8),  # from inside the slab's back half to the wall
        (wall_y - 0.15 * r, wall_y, rod * 2.6, 12),  # a rosette on the wall
    ])
    rods = new_object("MM Platform Rods", mesh, collection)
    _assign_material(rods.data, materials.solid_material("MM Rod Metal", (0.03, 0.03, 0.033), 1.0, 0.3))


def _y_cylinders_mesh(name: str, centres, kinds):
    """One mesh holding, at every (x, z) in *centres*, a capped cylinder along Y for each
    (y0, y1, radius, segments) in *kinds*. Built from a template, so it stays fast for thousands."""
    import numpy as np

    verts, faces, smooth = [], [], []
    count = 0
    xz = np.asarray(centres, dtype=np.float64).reshape(-1, 2)
    for y0, y1, radius, segments in kinds:
        angles = np.linspace(0.0, 2.0 * math.pi, segments, endpoint=False)
        ring = np.stack([radius * np.cos(angles), radius * np.sin(angles)], axis=1)  # (segments, 2) in x, z
        local = np.concatenate([np.column_stack([ring[:, 0], np.full(segments, y0), ring[:, 1]]),
                                np.column_stack([ring[:, 0], np.full(segments, y1), ring[:, 1]])])
        offsets = np.column_stack([xz[:, 0], np.zeros(len(xz)), xz[:, 1]])
        block = (local[None, :, :] + offsets[:, None, :]).reshape(-1, 3)
        verts.append(block)
        per = 2 * segments
        # Outward sides; the y0 cap faces -Y and the y1 cap +Y.
        template = [(i, segments + i, segments + (i + 1) % segments, (i + 1) % segments) for i in range(segments)]
        caps = [tuple(range(segments)), tuple(range(per - 1, segments - 1, -1))]
        for c in range(len(xz)):
            base = count + c * per
            faces.extend(tuple(base + v for v in quad) for quad in template)
            faces.extend(tuple(base + v for v in cap) for cap in caps)
            smooth.extend([True] * segments + [False, False])
        count += len(xz) * per
    mesh = bpy.data.meshes.new(name)
    mesh.from_pydata(np.concatenate(verts).tolist() if verts else [], [], faces)
    mesh.polygons.foreach_set("use_smooth", smooth)
    mesh.update()
    mesh[TAG] = True
    return mesh


def animate_platforms(platforms, lplan, tmap: TimeMap, glow_decay: float, bounce: float) -> None:
    """Each platform flashes when struck and gives a little along its normal.

    The give only ever moves away from the marble (a critically damped dip and
    recovery), so a platform never reaches into the marble it just launched.
    """
    tau = max(0.04, glow_decay)
    depth = min(bounce, 0.5 * lplan.params.platform_thickness)
    give_tau = 0.035

    def glow(dt):
        return math.exp(-dt / tau)

    def wobble(dt):
        return -depth * (dt / give_tau) * math.exp(1.0 - dt / give_tau)

    for obj, hit in zip(platforms, lplan.bounces):
        strength = 0.35 + 0.65 * hit.velocity / 127.0
        frames, values = impulse_keys([(hit.time, strength)], tmap, glow, 4.6 * tau, "max", growth=1.25)
        write_keys(ensure_fcurve(obj, f'["{GLOW_PROP}"]', 0, "Glow"), frames, values, "LINEAR")
        if depth > 0.0:
            frames, values = impulse_keys([(hit.time, strength)], tmap, wobble, 12.0 * give_tau, "sum")
            for axis, component in ((0, hit.normal[0]), (2, hit.normal[1])):
                write_keys(ensure_fcurve(obj, "delta_location", axis, "Give"), frames,
                           [v * component for v in values], "LINEAR")


def ladder_camera_path(lplan, tmap: TimeMap, frame_end: int, view) -> tuple:
    """Frames and the camera aim (x, z) for each, following the marble."""
    frames = list(range(1, frame_end + 1))
    t0, t1 = lplan.start, lplan.end
    points = []
    for frame in frames:
        x, _, z = lplan.position(min(max(tmap.time(frame), t0), t1))
        points.append((x, z))
    reach = (styles.LADDER_REACH[0] * view["half_w"], styles.LADDER_REACH[1] * view["half_h"])
    return frames, ladder_mod.camera_track(points, tmap.fps, reach)


def build_ladder_rig(scene, lplan, tmap: TimeMap, frame_end: int, view, collection, camera_mode: str,
                     stage: bool):
    """An empty that follows the marble, carrying the camera and the lights."""
    r = lplan.params.ball_radius
    frames, aim = ladder_camera_path(lplan, tmap, frame_end, view)
    rig = new_object("MM Camera Rig", None, collection, (aim[0][0], 0.0, aim[0][1]))
    rig.empty_display_type = "SPHERE"
    rig.empty_display_size = 2.0 * r
    write_keys(ensure_fcurve(rig, "location", 0, "Follow"), frames, [a[0] for a in aim], "LINEAR")
    write_keys(ensure_fcurve(rig, "location", 2, "Follow"), frames, [a[1] for a in aim], "LINEAR")
    if camera_mode == "ORBIT":  # slow swing around the marble
        sway = math.radians(styles.LADDER_SWAY_DEG)
        period = styles.LADDER_SWAY_PERIOD * tmap.fps
        step_frames = max(1, int(tmap.fps / 4))
        sway_frames = list(range(1, frame_end + 1, step_frames))
        write_keys(ensure_fcurve(rig, "rotation_euler", 2, "Sway"), sway_frames,
                   [sway * math.sin(2.0 * math.pi * f / period) for f in sway_frames], "LINEAR")

    h = view["half_h"] * 2.0
    if stage:
        wall_y = lplan.params.platform_depth / 2.0 + styles.LADDER_WALL_GAP * r
        lights = [
            # Soft key from the upper left, in front: shapes the marble and the platform tops.
            _area_light("MM Key Light", collection, (-0.9 * h, -1.6 * h, 1.3 * h), (0.0, 0.0, 0.0),
                        60.0 * h * h, 0.9 * h, 0.9 * h, (1.0, 0.95, 0.88)),
            # From above, in the ladder's plane: bright rims on the platform edges and the marble's crown.
            _area_light("MM Top Light", collection, (0.4 * h, -0.2 * h, 1.4 * h), (0.0, 0.0, 0.0),
                        30.0 * h * h, 0.8 * h, 0.25 * h, (0.85, 0.9, 1.0)),
            # Wash on the wall behind, falling off towards the frame edges.
            _area_light("MM Wall Wash", collection, (0.0, -0.5 * h, 1.2 * h), (0.0, wall_y, -0.1 * h),
                        18.0 * h * h, 1.2 * h, 0.4 * h, (0.8, 0.86, 1.0)),
            # Low fill on the camera side so the steel never goes black underneath.
            _area_light("MM Fill Light", collection, (0.5 * h, -1.8 * h, -0.7 * h), (0.0, 0.0, 0.1 * h),
                        10.0 * h * h, 1.0 * h, 1.0 * h, (0.8, 0.85, 1.0)),
        ]
        wash = lights[2]
        if hasattr(wash.data, "spread"):
            wash.data.spread = math.radians(80.0)
        for light in lights:
            light.parent = rig

    camera = None
    if camera_mode != "NONE":
        data = bpy.data.cameras.new("MM Camera")
        data[TAG] = True
        data.lens = view["lens"]
        data.sensor_fit = "AUTO"
        data.clip_start = max(0.01, 0.05 * view["distance"])
        data.clip_end = 500.0
        data.dof.use_dof = True
        data.dof.focus_object = rig
        data.dof.aperture_fstop = 5.6
        az, el = math.radians(styles.LADDER_AZIMUTH_DEG), math.radians(styles.LADDER_ELEVATION_DEG)
        out = Vector((math.sin(az) * math.cos(el), -math.cos(az) * math.cos(el), math.sin(el)))
        camera = new_object("MM Camera", data, collection, out * view["distance"])
        camera.parent = rig
        track = camera.constraints.new("TRACK_TO")
        track.target = rig
        track.track_axis = "TRACK_NEGATIVE_Z"
        track.up_axis = "UP_Y"
        scene.camera = camera
    return rig, camera


def audio_output_path(scene, stem: str, pack: bool) -> str:
    """Where to write the synthesized WAV.

    Packed audio goes to a fresh, uniquely named temporary file (deleted after
    packing). Otherwise the file sits next to the .blend (or in Blender's temp
    folder when unsaved); a file of that name that this scene did not write
    itself is never overwritten.
    """
    safe = ("".join(ch if ch.isalnum() or ch in "-_" else "_" for ch in stem) or "marble_music")[:80]
    if pack or not bpy.data.is_saved:
        folder = bpy.app.tempdir or tempfile.gettempdir()
    else:
        folder = bpy.path.abspath("//")
    if pack:
        handle, path = tempfile.mkstemp(prefix=f"{safe}_", suffix=".wav", dir=folder)
        os.close(handle)
        return path
    path = os.path.join(folder, f"{safe}_marbles.wav")
    counter = 2
    while os.path.lexists(path) and os.path.realpath(path) != scene.get(AUDIO_FILE_PROP):
        path = os.path.join(folder, f"{safe}_marbles_{counter}.wav")
        counter += 1
    return path


def add_audio_strip(scene, path: str, frame_start: int, pack: bool):
    if scene.sequence_editor is None:
        scene.sequence_editor_create()
    strips = _strips(scene)
    used = {s.channel for s in strips}
    channel = 1
    while channel in used:
        channel += 1
    strip = strips.new_sound(AUDIO_STRIP, path, channel, int(frame_start))
    strip[TAG] = True
    if strip.sound is not None:
        strip.sound[TAG] = True
        if pack:
            strip.sound.pack()
    return strip


def synthesize_audio(scene, s, notes, lay, stem: str, progress=None) -> str:
    """Render the mallet track to a WAV file and return its path."""
    if lay is not None:
        x_min, x_max = lay.x_range
        pans = [synth.pan_for_x(lay.keys[n.pitch].center[0], x_min, x_max) for n in notes]
    else:  # no keyboard to place the notes on: low notes a little left, high notes a little right
        lo, hi = min(n.pitch for n in notes), max(n.pitch for n in notes)
        pans = [synth.pan_for_x(n.pitch, lo, hi, width=0.45) for n in notes]
    samples = synth.render(notes, pans=pans, sample_rate=SAMPLE_RATE, timbre=s.timbre, reverb=s.reverb,
                           volume=s.volume, progress=progress)
    path = audio_output_path(scene, stem, s.pack_audio)
    synth.write_wav(path, samples, SAMPLE_RATE)
    return path


def setup_audio(scene, s, tmap: TimeMap, wav_path, warnings: list):
    """Add the sound strip so that song time 0 plays at frame0."""
    if s.audio_mode == "NONE":
        return None
    if s.audio_mode == "FILE":
        path = bpy.path.abspath(s.audio_file)
        if not s.audio_file or not os.path.isfile(path):
            warnings.append("Audio file not found; no sound added")
            return None
        # The recording starts at song time 0, so with a later Start it begins before frame0.
        start = tmap.frame0 + round((s.audio_offset - s.time_start) * tmap.fps)
        if abs(s.speed - 1.0) > 1e-6:
            warnings.append("Audio File plays at its own tempo: with Speed other than 1 it drifts out of sync")
        try:
            strip = add_audio_strip(scene, path, start, pack=False)
        except RuntimeError as exc:
            warnings.append(f"Could not load the audio file ({exc})")
            return None
        length = strip.duration if "duration" in strip.bl_rna.properties else strip.frame_final_duration
        if strip.sound is None or length <= 1:
            warnings.append("The audio file has no readable sound")
        return path
    add_audio_strip(scene, wav_path, tmap.frame0, pack=s.pack_audio)
    if s.pack_audio:
        try:
            os.remove(wav_path)  # the sound now lives inside the .blend
        except OSError:
            pass
        return None
    scene[AUDIO_FILE_PROP] = os.path.realpath(wav_path)
    if not bpy.data.is_saved:
        warnings.append("Audio written to a temporary folder; save the .blend or enable Pack Audio to keep it")
    return wav_path


def _set_glare(node) -> None:
    """Configure a Glare node as bloom across 4.2 (properties), 4.4/4.5 (mixed) and 5.x (sockets)."""
    by_id = {sock.identifier: sock for sock in node.inputs}
    if "Type" in by_id:  # 5.x: everything is a socket
        by_id["Type"].default_value = "Bloom"
        if "Quality" in by_id:
            by_id["Quality"].default_value = "Medium"
    else:
        items = {e.identifier for e in node.bl_rna.properties["glare_type"].enum_items}
        node.glare_type = "BLOOM" if "BLOOM" in items else "FOG_GLOW"
        node.quality = "MEDIUM"
    if "Highlights Threshold" in by_id:
        by_id["Highlights Threshold"].default_value = 1.0
    elif "threshold" in node.bl_rna.properties:
        node.threshold = 1.0
    if "Strength" in by_id:
        by_id["Strength"].default_value = 0.7


def _remove_legacy_bloom(tree) -> None:
    for node in [n for n in tree.nodes if n.get(TAG)]:
        inputs = [link.from_socket for link in node.inputs[0].links] if node.inputs else []
        outputs = [link.to_socket for link in node.outputs[0].links] if node.outputs else []
        tree.nodes.remove(node)
        for a in inputs:
            for b in outputs:
                tree.links.new(a, b)


def setup_bloom(scene, warnings: list) -> None:
    try:
        if hasattr(scene, "compositing_node_group"):  # Blender 5.x
            existing = scene.compositing_node_group
            if existing is not None and not existing.get(TAG):
                warnings.append(f"Bloom skipped: the scene already uses the compositor \"{existing.name}\"")
                return
            tree = bpy.data.node_groups.new("MM Compositor", "CompositorNodeTree")
            tree[TAG] = True
            tree.interface.new_socket("Image", in_out="OUTPUT", socket_type="NodeSocketColor")
            layers = tree.nodes.new("CompositorNodeRLayers")
            layers.scene = scene  # otherwise it shows whichever scene the context points at
            layers.location = (-300, 0)
            glare = tree.nodes.new("CompositorNodeGlare")
            glare.name = "MM Bloom"
            glare[TAG] = True
            _set_glare(glare)
            out = tree.nodes.new("NodeGroupOutput")
            out.location = (300, 0)
            tree.links.new(layers.outputs["Image"], glare.inputs["Image"])
            tree.links.new(glare.outputs["Image"], out.inputs[0])
            scene.compositing_node_group = tree
        else:  # Blender 4.x: insert the glare in front of the Composite output
            scene.use_nodes = True
            tree = scene.node_tree
            _remove_legacy_bloom(tree)
            comp = next((n for n in tree.nodes if n.bl_idname == "CompositorNodeComposite"), None)
            if comp is None:
                comp = tree.nodes.new("CompositorNodeComposite")
            feed = comp.inputs["Image"].links[0].from_socket if comp.inputs["Image"].links else None
            if feed is None:
                layers = next((n for n in tree.nodes if n.bl_idname == "CompositorNodeRLayers"), None)
                if layers is None:
                    layers = tree.nodes.new("CompositorNodeRLayers")
                    layers.scene = scene
                feed = layers.outputs["Image"]
            glare = tree.nodes.new("CompositorNodeGlare")
            glare.name = "MM Bloom"
            glare[TAG] = True
            glare.location = (comp.location.x - 220, comp.location.y)
            _set_glare(glare)
            tree.links.new(feed, glare.inputs["Image"])
            tree.links.new(glare.outputs["Image"], comp.inputs["Image"])
        if hasattr(scene.render, "use_compositing"):
            scene.render.use_compositing = True
    except Exception as exc:  # compositor APIs differ a lot between versions
        warnings.append(f"Bloom not added ({exc})")


def configure_scene(scene, s, frame_end: int, warnings: list) -> None:
    scene.frame_start = 1
    scene.frame_end = max(2, frame_end)
    scene.frame_current = 1
    for engine in ("BLENDER_EEVEE_NEXT", "BLENDER_EEVEE"):
        try:
            scene.render.engine = engine
            break
        except TypeError:
            continue
    eevee = scene.eevee
    if hasattr(eevee, "use_raytracing"):
        eevee.use_raytracing = True
    if hasattr(eevee, "taa_render_samples"):
        eevee.taa_render_samples = 64
    scene.render.use_motion_blur = True
    scene.render.motion_blur_shutter = 0.5
    try:
        scene.view_settings.view_transform = "AgX"
    except TypeError:
        pass
    try:
        scene.sync_mode = "AUDIO_SYNC"
        scene.use_audio_scrub = True
    except (AttributeError, TypeError):
        pass
    if s.bloom:  # 4.2's leftover eevee.use_bloom does nothing in EEVEE Next: always use the compositor
        setup_bloom(scene, warnings)


# --------------------------------------------------------------------------
# Entry point
# --------------------------------------------------------------------------


def _build(scene, s, notes, lay, prm, plan, tmap, frame_end, wav_path, warnings, step, view=None):
    root = bpy.data.collections.new(ROOT_NAME)
    root[TAG] = True
    scene.collection.children.link(root)
    colls = {}
    for name in ("Instrument", "Launchers", "Marbles", "Stage"):
        coll = bpy.data.collections.new(f"MM {name}")
        coll[TAG] = True
        root.children.link(coll)
        colls[name] = coll

    style = style_of(s)
    colors = key_colors(lay.keys, s.color_mode, tuple(s.key_color), notes)
    if style is styles.GLASS_KEYS:
        key_objects = build_keys(lay, colors, materials.glass_key_material(s.glow_strength), colls["Instrument"],
                                 pivot_back=True)
        build_glass_scenery(lay, view, colls["Instrument"])
        launchers = {}
    else:
        key_mat = materials.key_material(s.glow_strength, base_glow=0.04)
        cyl = cylinder_mesh("MM Cylinder")
        frame_mat = materials.solid_material("MM Frame", (0.03, 0.03, 0.035), 0.6, 0.35)
        brass = materials.solid_material("MM Brass", (0.85, 0.6, 0.3), 0.75, 0.3)
        cyl.materials.append(frame_mat)  # default for cylinders; objects override per slot
        key_objects = build_keys(lay, colors, key_mat, colls["Instrument"])
        if s.resonators:
            build_resonators(lay, cyl, brass, colls["Instrument"])
        if s.show_frame and lay.kind in ("PIANO", "LINE"):
            build_frame(lay, cyl, frame_mat, colls["Instrument"])
        launcher_mat = materials.launcher_material()
        launchers = build_launchers(lay, plan, prm, colors, cyl, launcher_mat, frame_mat, colls["Launchers"],
                                    s.key_width + s.key_gap)
    step(0.6)

    sphere = sphere_mesh("MM Marble", prm.ball_radius)
    _assign_material(sphere, materials.marble_material(s.ball_style))
    marble_objects = build_marbles(plan, colors, sphere, colls["Marbles"], tmap, s.ball_style == "NOTE")
    flex = {p: k.length for p, k in lay.keys.items()} if style is styles.GLASS_KEYS else None
    animate_keys(key_objects, plan, tmap, s.glow_decay, s.key_bounce, flex)
    animate_launchers(launchers, plan, tmap)
    step(0.85)

    if s.stage:
        if style is styles.GLASS_KEYS:
            build_glass_stage(scene, lay, view, colls["Stage"])
        else:
            build_stage(scene, lay, colls["Stage"])
    if s.camera_mode != "NONE":
        if view is not None:
            build_glass_camera(scene, view, colls["Stage"], frame_end, s.camera_mode)
        else:
            build_camera(scene, lay, plan, colls["Stage"], frame_end, s.camera_mode)
    audio_path = setup_audio(scene, s, tmap, wav_path, warnings)
    configure_scene(scene, s, frame_end, warnings)
    return key_objects, marble_objects, audio_path


def generate(scene, s, notes, *, stem: str = "marble_music", progress=None) -> BuildResult:
    """Build the whole marble-music scene for *notes* into *scene*."""
    began = time.time()
    notes = sorted(notes, key=lambda n: (n.start, n.pitch))
    if not notes:
        raise ValueError("No notes to animate (check the selected tracks and time range)")
    if len(notes) > MAX_NOTES:
        raise ValueError(f"{len(notes):,} notes is too many (limit {MAX_NOTES:,}); "
                         "pick a section with Start / End or fewer tracks")
    length = max(n.end for n in notes)
    if not math.isfinite(length) or notes[-1].start > MAX_SONG_SECONDS:
        raise ValueError(f"The song runs {notes[-1].start / 60:.0f} minutes (limit {MAX_SONG_SECONDS // 60}); "
                         "pick a section with Start / End")
    warnings = []

    def step(fraction):
        if progress:
            progress(fraction)

    if s.fps != "KEEP":
        scene.render.fps = int(s.fps)
        scene.render.fps_base = 1.0

    if style_of(s) is styles.LADDER:
        return _generate_ladder(scene, s, notes, stem, step, began, warnings)

    lay, prm, view = plan_inputs(scene, s, {n.pitch for n in notes})
    style = style_of(s)
    if s.mode not in style.modes:
        warnings.append(f"{style.label} has no room for {styles.MODE_LABELS[s.mode]}; "
                        f"built with {styles.MODE_LABELS[prm.mode]}")
    plan = physics.plan_marbles(notes, lay, prm)
    step(0.1)

    fps = scene_fps(scene)
    lead = max(0.5, -plan.start + 0.5)
    tmap = TimeMap(1 + math.ceil(lead * fps), fps)
    frame_end = math.ceil(tmap.frame(plan.end + 1.0))
    warnings.extend(plan.warnings)

    # Render the audio first: if it fails, nothing in the scene has changed yet.
    wav_path = None
    if s.audio_mode == "SYNTH":
        wav_path = synthesize_audio(scene, s, notes, lay, stem, progress=lambda f: step(0.1 + 0.4 * f))
    step(0.5)

    clear_generated(scene)
    try:
        key_objects, marble_objects, audio_path = _build(scene, s, notes, lay, prm, plan, tmap, frame_end,
                                                         wav_path, warnings, step, view)
    except Exception:
        clear_generated(scene)  # never leave a half-built scene behind
        raise
    step(1.0)
    return BuildResult(
        scene=scene,
        notes=len(notes),
        marbles=len(plan.lives),
        marble_objects=marble_objects,
        keys=len(key_objects),
        frame_start=scene.frame_start,
        frame_end=scene.frame_end,
        audio_path=audio_path,
        seconds=time.time() - began,
        warnings=warnings,
    )


def _generate_ladder(scene, s, notes, stem, step, began, warnings) -> BuildResult:
    """The Ladder: one marble, a platform per bounce, a camera that follows it down."""
    lplan = ladder_mod.plan_ladder(notes, ladder_params(s), progress=lambda f: step(0.2 * f))
    warnings.extend(lplan.warnings)
    plan = ladder_marble_plan(lplan)
    step(0.2)

    fps = scene_fps(scene)
    lead = max(0.5, -lplan.start + 0.5)
    tmap = TimeMap(1 + math.ceil(lead * fps), fps)
    frame_end = math.ceil(tmap.frame(lplan.end + 0.5))

    wav_path = None
    if s.audio_mode == "SYNTH":
        wav_path = synthesize_audio(scene, s, notes, None, stem, progress=lambda f: step(0.2 + 0.3 * f))
    step(0.5)

    clear_generated(scene)
    try:
        root = bpy.data.collections.new(ROOT_NAME)
        root[TAG] = True
        scene.collection.children.link(root)
        colls = {}
        for name in ("Instrument", "Marbles", "Stage"):
            coll = bpy.data.collections.new(f"MM {name}")
            coll[TAG] = True
            root.children.link(coll)
            colls[name] = coll

        pitches = {n.pitch for n in notes}
        colors = key_colors(pitches, s.color_mode, tuple(s.key_color), notes)
        view = ladder_view(scene, s.ball_radius)
        platforms = build_ladder_platforms(lplan, colors, materials.key_material(s.glow_strength, base_glow=0.0),
                                           colls["Instrument"])
        if s.stage:
            build_ladder_scenery(lplan, view, colls["Instrument"])
        step(0.65)

        sphere = sphere_mesh("MM Marble", s.ball_radius)
        _assign_material(sphere, materials.marble_material(s.ball_style))
        marble_objects = build_marbles(plan, colors, sphere, colls["Marbles"], tmap, s.ball_style == "NOTE")
        animate_platforms(platforms, lplan, tmap, s.glow_decay, s.key_bounce)
        step(0.85)

        if s.stage:
            materials.dark_world(scene)
        if s.stage or s.camera_mode != "NONE":
            build_ladder_rig(scene, lplan, tmap, frame_end, view, colls["Stage"], s.camera_mode, s.stage)
        audio_path = setup_audio(scene, s, tmap, wav_path, warnings)
        configure_scene(scene, s, frame_end, warnings)
        scene.render.motion_blur_shutter = styles.LADDER_SHUTTER
    except Exception:
        clear_generated(scene)  # never leave a half-built scene behind
        raise
    step(1.0)
    return BuildResult(
        scene=scene,
        notes=len(notes),
        marbles=1,
        marble_objects=marble_objects,
        keys=len(platforms),
        frame_start=scene.frame_start,
        frame_end=scene.frame_end,
        audio_path=audio_path,
        seconds=time.time() - began,
        warnings=warnings,
    )


__all__ = ["AUDIO_STRIP", "BuildResult", "ROOT_NAME", "clear_generated", "generate", "key_colors"]
