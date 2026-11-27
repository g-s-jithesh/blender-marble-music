"""QA stress tests: randomized ``generate()`` runs in headless Blender.

Every random case draws its settings from the ranges declared in props.py
(read from the property definitions, biased towards the extremes, fixed seed)
and a small random song (chords, runs faster than the frame rate, one-note
songs, notes at t = 0). It is built with audio off and checked against the
plan it was built from (the replan approach of tests/test_blender.py).

The deterministic tests further down reproduce bugs found in review (all fixed);
they stay as regression tests. The BUG_* reasons below document each one.
"""

from __future__ import annotations

import math
import random
import types
from collections import defaultdict

import pytest

bpy = pytest.importorskip("bpy")

import numpy as np  # noqa: E402
from bpy_extras.object_utils import world_to_camera_view  # noqa: E402
from mathutils import Vector  # noqa: E402

import marble_music  # noqa: E402
from marble_music import animation, builder, demo, layout, midi, operators, physics, props, synth  # noqa: E402
from marble_music.animation import TAG, TimeMap  # noqa: E402

SEED = 20261127
CASES = 25
NOTES = demo.bach_prelude(bars=2)
DATA = ("objects", "meshes", "materials", "actions", "collections", "lights", "cameras", "node_groups",
        "worlds", "sounds", "curves", "images")

# Facts about this Blender build, for the version-specific marks.
_ENSURE = bpy.types.Action.bl_rna.functions.get("fcurve_ensure_for_datablock")
LAYERED_WITHOUT_GROUP = _ENSURE is not None and "group_name" not in {p.identifier for p in _ENSURE.parameters}
INERT_EEVEE_BLOOM = "use_bloom" in bpy.types.SceneEEVEE.bl_rna.properties.keys()
HAS_AUDASPACE = bool(getattr(bpy.app.build_options, "audaspace", True))
LEGACY_COMPOSITOR = "compositing_node_group" not in bpy.types.Scene.bl_rna.properties.keys()  # 4.x: scene.node_tree

BUG_LAYERED = pytest.mark.xfail(
    LAYERED_WITHOUT_GROUP, strict=True,
    reason="Blender 4.4/4.5: animation.ensure_fcurve passes group_name= to Action.fcurve_ensure_for_datablock, "
           "which only takes (datablock, data_path, index) before 5.0 -> TypeError, generate() always fails")
BUG_FADE = pytest.mark.xfail(
    strict=True,
    reason="builder._scale_keys: the 0.15 s drop fade-in can be longer than the fall sqrt(2*drop_height/gravity) "
           "(drop_height 0.3, gravity > 26.7), so the marble is still growing when it strikes")
BUG_FROM_BELOW = pytest.mark.xfail(
    strict=True,
    reason="physics._plan_single: approach arcs are never validated; with gravity*flight_time**2 < 2*rise "
           "(pipes 0.4 m below the keys: flight_time < 0.31 s at 9.81, or gravity < 1.2 at 0.9 s) the marble is "
           "still rising at the strike and comes up through the key")
BUG_APPROACH_OTHER_KEYS = pytest.mark.xfail(
    strict=True,
    reason="physics._plan_single: CANNON approach arcs are not checked with path_is_clear; at low gravity the flat "
           "arc to a natural key cuts through the raised accidental row")
BUG_CLEAR_UNTAGGED = pytest.mark.xfail(
    strict=True,
    reason="builder.clear_generated removes every collection under the root, tagged or not, and leaves user "
           "objects linked there with 0 users (lost on save)")
BUG_USER_WORLD = pytest.mark.xfail(
    strict=True,
    reason="materials.dark_world replaces an untagged scene.world without keeping a user on it, and "
           "clear_generated never restores it, so the user's world is lost on save")
BUG_USER_COMPOSITOR = pytest.mark.xfail(
    strict=True,
    reason="builder.setup_bloom replaces the user's compositor (5.x node group orphaned / 4.x Composite input "
           "re-linked) and clear_generated does not restore it")
BUG_PORTRAIT = pytest.mark.xfail(
    strict=True,
    reason="builder.build_camera clamps the aspect to >= 1 and fit_camera assumes the sensor width is horizontal; "
           "with sensor_fit AUTO a portrait frame fits the sensor vertically, so the instrument is cropped")
BUG_DRUMS = pytest.mark.xfail(
    strict=True,
    reason="operators.gather_notes: 'Drum Channel' only affects channel-10 notes inside mixed tracks; a separate "
           "drum track (unticked by default) stays silent when it is enabled")
BUG_FILE_AUDIO = pytest.mark.xfail(
    strict=True,
    reason="builder.setup_audio (FILE): the strip ignores the song Start (and Speed), so the recording plays from "
           "its beginning at the new t = 0 with no warning")


@pytest.fixture(scope="module", autouse=True)
def addon():
    marble_music.register()
    yield
    marble_music.unregister()


# --------------------------------------------------------------------------
# Helpers
# --------------------------------------------------------------------------


def new_scene(name, **settings):
    scene = bpy.data.scenes.new(name)
    s = scene.marble_music
    s.audio_mode = "NONE"
    s.bloom = False
    for key, value in settings.items():
        setattr(s, key, value)
    return scene, s


def replan(scene, s, notes):
    """Recompute the plan and time map exactly as the builder did."""
    lay = layout.build_layout({n.pitch for n in notes}, builder.layout_params(s))
    plan = physics.plan_marbles(sorted(notes, key=lambda n: (n.start, n.pitch)), lay, builder.physics_params(s))
    fps = builder.scene_fps(scene)
    tmap = TimeMap(1 + math.ceil(max(0.5, -plan.start + 0.5) * fps), fps)
    return lay, plan, tmap


def scene_objects(scene, prop):
    root = next(c for c in scene.collection.children if c.get(TAG))
    return {o[prop]: o for o in root.all_objects if prop in o}


def evaluate(obj, path, index, frame):
    return animation.find_fcurve(obj, path, index).evaluate(frame)


def tagged_counts():
    return {attr: sum(1 for i in getattr(bpy.data, attr) if i.get(TAG)) for attr in DATA}


def tagged_orphans():
    return [i.name for attr in DATA for i in getattr(bpy.data, attr) if i.get(TAG) and i.users == 0]


def plan_only(notes, **settings):
    """Pure-Python plan for settings given as in props.py (no scene needed)."""
    s = types.SimpleNamespace(**{**DEFAULTS, **settings})
    lay = layout.build_layout({n.pitch for n in notes}, builder.layout_params(s))
    return lay, physics.plan_marbles(notes, lay, builder.physics_params(s))


def inside_key(lay, r, point, key):
    x, y, z = point
    top = key.center[2]
    return top - key.thickness - r < z < top + r - 1e-6 and key.contains_xy(x, y)


# --------------------------------------------------------------------------
# Random cases drawn from the property definitions in props.py
# --------------------------------------------------------------------------


def _spec(name):
    spec = props.MM_Settings.__annotations__[name]
    if isinstance(spec, str):  # props.py uses postponed annotations
        spec = eval(spec, vars(props))  # noqa: S307 - our own add-on source
    return spec.keywords


FLOATS = ("key_width", "key_gap", "key_length", "flight_time", "drop_height", "gravity", "ball_radius",
          "restitution", "min_gap", "max_gap", "glow_strength", "glow_decay", "key_bounce")
ENUMS = {"layout": props.LAYOUTS, "mode": props.MODES, "color_mode": props.COLORS, "ball_style": props.BALLS,
         "camera_mode": props.CAMERAS, "fps": props.FPS}
BOOLS = ("full_range", "resonators", "show_frame", "stage", "bloom")
DEFAULTS = {name: _spec(name)["default"] for name in FLOATS + tuple(ENUMS) + BOOLS}
FPS_OF = {"60": 60.0, "30": 30.0, "24": 24.0, "KEEP": 24.0}  # the stress scenes are set to 24 fps first


def draw_settings(rng):
    cfg = {}
    for name in FLOATS:
        spec = _spec(name)
        lo, hi = spec["min"], spec["max"]
        u = rng.random()
        cfg[name] = lo if u < 0.25 else hi if u < 0.5 else rng.uniform(lo, hi)
    for name, items in ENUMS.items():
        cfg[name] = rng.choice(items)[0]
    for name in BOOLS:
        cfg[name] = rng.random() < 0.5
    return cfg


def draw_song(rng):
    style = rng.choice(("one", "chords", "fast", "mixed"))
    if style == "one":
        return [midi.Note(0.0, 0.5, rng.randint(21, 108), rng.randint(1, 127))]
    notes, t = [], 0.0
    for _ in range(rng.randint(4, 18)):
        if style == "chords" or (style == "mixed" and rng.random() < 0.35):
            for pitch in rng.sample(range(36, 97), rng.randint(2, 6)):
                notes.append(midi.Note(t, t + 0.4, pitch, rng.randint(1, 127), 0, rng.randint(0, 2)))
            t += rng.choice((0.0, 0.1, 0.25, 0.6))  # 0.0 stacks two chords on the same instant
        else:
            notes.append(midi.Note(t, t + 0.05, rng.randint(48, 84), rng.randint(1, 127), 0, rng.randint(0, 2)))
            t += rng.choice((0.008, 0.015, 0.03, 0.05)) if style == "fast" else rng.choice((0.05, 0.12, 0.4, 1.5))
    return midi.select_notes(notes)  # merges same-pitch duplicates like the operator does


def predicted_bugs(cfg, notes):
    """Known-bug marks this case triggers, from root-cause predicates on the current planner."""
    lay, plan = plan_only(notes, **cfg)
    fps = FPS_OF[cfg["fps"]]
    tmap = TimeMap(1 + math.ceil(max(0.5, -plan.start + 0.5) * fps), fps)
    marks = [BUG_LAYERED] if LAYERED_WITHOUT_GROUP else []
    if any(arc.v1[2] >= 0.0 for life in plan.lives for arc in life.arcs[:-1]):
        marks.append(BUG_FROM_BELOW)
    for life in plan.lives:
        frames, _values, _interps = builder._scale_keys(life, tmap)
        if any(not frames[1] - 1e-9 <= tmap.frame(h.time) <= frames[2] + 1e-9 for h in life.hits):
            marks.append(BUG_FADE)
            break
    return marks


def _cases():
    rng = random.Random(SEED)
    out = []
    for index in range(CASES):
        cfg, notes = draw_settings(rng), draw_song(rng)
        case_id = f"{index:02d}-{cfg['mode']}-{cfg['layout']}-{len(notes)}n"
        out.append(pytest.param(index, cfg, notes, id=case_id))
    return out


@pytest.mark.parametrize("index, cfg, notes", _cases())
def test_random_settings_build_an_exact_scene(index, cfg, notes):
    scene = bpy.data.scenes.new(f"stress {index}")
    scene.render.fps, scene.render.fps_base = 24, 1.0
    s = scene.marble_music
    s.audio_mode = "NONE"
    for key, value in cfg.items():
        setattr(s, key, value)
        assert getattr(s, key) == pytest.approx(value), f"{key}={value} is outside the property range"

    result = builder.generate(scene, s, notes)  # no exception
    lay, plan, tmap = replan(scene, s, notes)
    owners, count = builder.assign_pool(plan.lives, tmap)
    marbles = scene_objects(scene, "mm_index")
    assert result.marbles == len(plan.lives) and result.marble_objects == count == len(marbles)
    assert result.notes == len(notes) == len(plan.hits)

    # Pooled lives never overlap on one object, and a marble is invisible outside its lives.
    lives_of = defaultdict(list)
    for life, owner in zip(plan.lives, owners):
        lives_of[owner].append(life)
    for owner, lives in lives_of.items():
        obj = marbles[owner]
        assert evaluate(obj, "scale", 0, 1.0) == pytest.approx(0.0, abs=1e-6)
        for a, b in zip(lives, lives[1:]):
            end_a, start_b = tmap.frame(a.despawn), tmap.frame(b.spawn)
            assert end_a + 1.0 <= start_b + 1e-9
            for frame in {math.floor(end_a) + 1, math.ceil(start_b) - 1}:
                if end_a < frame < start_b:
                    assert evaluate(obj, "scale", 0, frame) == pytest.approx(0.0, abs=1e-6)

    # Every strike: on the strike point (2 mm), coming down onto the key, full size.
    r = s.ball_radius
    for hit in plan.hits:
        obj = marbles[owners[hit.life]]
        frame = tmap.frame(hit.time)
        target = physics.strike_point(lay.keys[hit.pitch], r)
        got = [evaluate(obj, "location", axis, frame) for axis in range(3)]
        assert max(abs(a - b) for a, b in zip(got, target)) < 2e-3, (hit, got, target)
        assert evaluate(obj, "location", 2, frame - 0.05) > got[2], f"marble rises into the key at {hit}"
        for axis in range(3):
            assert evaluate(obj, "scale", axis, frame) == pytest.approx(1.0, abs=1e-6), f"scale at {hit}"

    # Keys are dark until their first strike and lit on the first frame after it.
    keys = scene_objects(scene, "mm_pitch")
    assert set(keys) == set(lay.keys)
    first_strike = {}
    for hit in plan.hits:
        first_strike.setdefault(hit.pitch, hit.time)
    for pitch, t in first_strike.items():
        before = math.ceil(tmap.frame(t) - 1e-6) - 1
        assert evaluate(keys[pitch], '["mm_glow"]', 0, before) == pytest.approx(0.0, abs=1e-6)
        assert evaluate(keys[pitch], '["mm_glow"]', 0, before + 1) > 0.0

    # Regenerating twice leaves the same tagged data; clearing leaves nothing tagged behind.
    first = tagged_counts()
    builder.generate(scene, s, notes)
    builder.generate(scene, s, notes)
    assert tagged_counts() == first
    builder.clear_generated(scene)
    assert not [o.name for o in scene.objects if o.get(TAG)]
    assert not [c for c in scene.collection.children if c.get(TAG)]
    assert tagged_orphans() == []


# --------------------------------------------------------------------------
# Deterministic reproducers for the bugs found in review
# --------------------------------------------------------------------------


def test_generate_runs_on_this_blender_build():
    scene, s = new_scene("smoke")
    builder.generate(scene, s, NOTES)
    assert scene_objects(scene, "mm_index")


@pytest.mark.parametrize("mode", ["DROP", "BOUNCE"])
def test_scale_is_one_at_strikes_after_a_short_drop(mode):
    scene, s = new_scene(f"short drop {mode}", mode=mode, gravity=50.0, drop_height=0.3)
    notes = [midi.Note(0.0, 0.2, 60, 100), midi.Note(0.6, 0.8, 64, 100)]
    builder.generate(scene, s, notes)
    _lay, plan, tmap = replan(scene, s, notes)
    owners, _count = builder.assign_pool(plan.lives, tmap)
    marbles = scene_objects(scene, "mm_index")
    scales = [evaluate(marbles[owners[h.life]], "scale", 0, tmap.frame(h.time)) for h in plan.hits]
    assert scales == pytest.approx([1.0] * len(scales))  # currently ~0.73: sqrt(2 * 0.3 / 50) / 0.15


@pytest.mark.parametrize("kind", layout.KINDS)
@pytest.mark.parametrize("settings", [dict(flight_time=0.25), dict(gravity=1.0)], ids=["flight 0.25s", "gravity 1"])
def test_pipe_marbles_come_down_onto_their_key(kind, settings):
    lay, plan = plan_only(NOTES, mode="PIPES", layout=kind, **settings)
    r = plan.params.ball_radius
    for life in plan.lives:
        approach, key = life.arcs[0], lay.keys[life.hits[0].pitch]
        assert approach.v1[2] < 0.0, f"pitch {key.pitch} is struck from below"
        samples = [approach.position(approach.t0 + i * approach.duration / 200.0) for i in range(196)]
        assert not any(inside_key(lay, r, p, key) for p in samples), f"marble passes through key {key.pitch}"


def test_low_gravity_cannon_marbles_do_not_cut_through_other_keys():
    lay, plan = plan_only(NOTES, mode="CANNON", layout="PIANO", gravity=0.5)
    r = plan.params.ball_radius
    hits = []
    for life in plan.lives:
        approach, target = life.arcs[0], life.hits[0].pitch
        for i in range(400):
            p = approach.position(approach.t0 + i * approach.duration / 400.0)
            hits += [(target, k.pitch) for k in lay.keys.values() if k.pitch != target and inside_key(lay, r, p, k)]
    assert not hits, sorted(set(hits))[:5]


def test_clear_keeps_user_collections_and_objects_inside_the_root():
    scene, s = new_scene("user data in root")
    builder.generate(scene, s, NOTES)
    root = next(c for c in scene.collection.children if c.get(TAG))
    stage = next(c for c in root.children if c.name.startswith("MM Stage"))
    mine = bpy.data.collections.new("Review Props")
    root.children.link(mine)
    cube = bpy.data.objects.new("Review Cube", bpy.data.meshes.new("Review Cube"))
    mine.objects.link(cube)
    lamp = bpy.data.objects.new("Review Lamp", bpy.data.lights.new("Review Lamp", "POINT"))
    stage.objects.link(lamp)
    builder.clear_generated(scene)
    assert "Review Props" in bpy.data.collections
    assert cube.users > 0 and lamp.users > 0  # 0 users: discarded when the .blend is saved


def test_generate_and_clear_keep_the_users_world():
    scene, s = new_scene("user world", stage=True)
    world = bpy.data.worlds.new("Review World")
    scene.world = world
    builder.generate(scene, s, NOTES)
    assert world.users > 0
    builder.clear_generated(scene)
    assert scene.world == world


def test_generate_and_clear_keep_the_users_compositor():
    scene, s = new_scene("user compositor", bloom=True)
    if not LEGACY_COMPOSITOR:
        group = bpy.data.node_groups.new("Review Compositing", "CompositorNodeTree")
        scene.compositing_node_group = group
        builder.generate(scene, s, NOTES)
        assert group.users > 0
        builder.clear_generated(scene)
        assert scene.compositing_node_group == group
        return
    scene.use_nodes = True
    tree = scene.node_tree
    layers = next(n for n in tree.nodes if n.bl_idname == "CompositorNodeRLayers")
    comp = next(n for n in tree.nodes if n.bl_idname == "CompositorNodeComposite")
    blur = tree.nodes.new("CompositorNodeBlur")
    tree.links.new(layers.outputs["Image"], blur.inputs["Image"])
    tree.links.new(blur.outputs["Image"], comp.inputs["Image"])
    builder.generate(scene, s, NOTES)
    builder.clear_generated(scene)
    assert comp.inputs["Image"].links[0].from_node == blur


def test_bloom_adds_a_glare_node():
    scene, s = new_scene("bloom", bloom=True)
    result = builder.generate(scene, s, NOTES)
    tree = scene.node_tree if LEGACY_COMPOSITOR else scene.compositing_node_group
    assert tree is not None and "MM Bloom" in tree.nodes
    assert not result.warnings


def _key_corners_ndc(scene):
    scene.frame_set(1)
    view_layer = scene.view_layers[0]
    view_layer.update()
    camera = scene.camera.evaluated_get(view_layer.depsgraph)
    worst = 0.0
    for obj in (o for o in scene.objects if "mm_pitch" in o):
        for corner in obj.bound_box:
            co = world_to_camera_view(scene, camera, obj.matrix_world @ Vector(corner))
            worst = max(worst, abs(co.x - 0.5) * 2.0, abs(co.y - 0.5) * 2.0)
    return worst


@pytest.mark.parametrize("kind", ["PIANO", "ARC"])
def test_camera_frames_the_instrument_in_landscape(kind):
    scene, s = new_scene(f"landscape {kind}", layout=kind, camera_mode="STATIC")
    scene.render.resolution_x, scene.render.resolution_y = 1920, 1080
    builder.generate(scene, s, NOTES)
    assert _key_corners_ndc(scene) <= 1.0


@pytest.mark.parametrize("kind", ["PIANO", "ARC"])
def test_camera_frames_the_instrument_in_portrait(kind):
    scene, s = new_scene(f"portrait {kind}", layout=kind, camera_mode="STATIC")
    scene.render.resolution_x, scene.render.resolution_y = 1080, 1920  # vertical video
    builder.generate(scene, s, NOTES)
    assert _key_corners_ndc(scene) <= 1.0  # currently ~1.6: keys run off the left and right edges


def test_drum_channel_option_animates_a_drum_track(tmp_path):
    path = tmp_path / "drums.mid"
    kit = [midi.Note(0.5 * i, 0.5 * i + 0.1, 38, 100, midi.DRUM_CHANNEL, 1) for i in range(4)]
    path.write_bytes(midi.write_midi(NOTES + kit, track_names={0: "Melody", 1: "Kit"}))
    scene = bpy.data.scenes.new("drums")
    s = scene.marble_music
    s.source, s.midi_path, s.include_drums = "MIDI", str(path), True
    notes, _stem = operators.gather_notes(s)
    assert any(n.channel == midi.DRUM_CHANNEL for n in notes)


@pytest.mark.skipif(not HAS_AUDASPACE, reason="this Blender build has no audio support")
def test_audio_file_follows_the_song_start(tmp_path):
    wav = tmp_path / "recording.wav"
    synth.write_wav(str(wav), np.zeros((48000 * 6, 2), dtype=np.float32), 48000)
    scene, s = new_scene("file audio", source="DEMO", audio_mode="FILE", audio_file=str(wav), time_start=2.0)
    notes, stem = operators.gather_notes(s)
    result = builder.generate(scene, s, notes, stem=stem)
    _lay, _plan, tmap = replan(scene, s, notes)
    strip = next(st for st in builder._strips(scene) if st.name.startswith(builder.AUDIO_STRIP))
    # Timeline frame where the recording begins (frame_start is deprecated in 5.x).
    source_start = strip.content_start if "content_start" in strip.bl_rna.properties.keys() else strip.frame_start
    aligned = abs(source_start - (tmap.frame0 - 2.0 * tmap.fps)) < 1.0
    warned = any("audio" in w.lower() for w in result.warnings)
    assert aligned or warned
