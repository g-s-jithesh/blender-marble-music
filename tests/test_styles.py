"""Styles: presets, and The Track (Glass Keys) geometry, physics and framing."""

import math

import pytest

from marble_music import demo, physics, styles

bpy = pytest.importorskip("bpy")

from bpy_extras.object_utils import world_to_camera_view  # noqa: E402
from mathutils import Vector  # noqa: E402

import marble_music  # noqa: E402
from marble_music import animation, builder, props  # noqa: E402
from marble_music.animation import TAG, TimeMap  # noqa: E402

NOTES = demo.bach_prelude(bars=3)


@pytest.fixture(scope="module", autouse=True)
def addon():
    marble_music.register()
    yield
    marble_music.unregister()


def glass_scene(name, resolution=(1920, 1080), **settings):
    scene = bpy.data.scenes.new(name)
    scene.render.resolution_x, scene.render.resolution_y = resolution
    s = scene.marble_music
    s.style = "GLASS_KEYS"
    s.audio_mode, s.bloom = "NONE", False
    for key, value in settings.items():
        setattr(s, key, value)
    return scene, s


def objects(scene, prefix):
    root = next(c for c in scene.collection.children if c.get(TAG))
    return [o for o in root.all_objects if o.name.startswith(prefix)]


def plates(scene):
    root = next(c for c in scene.collection.children if c.get(TAG))
    return [o for o in root.all_objects if "mm_pitch" in o]


def replan(scene, s, notes=NOTES):
    lay, prm, view = builder.plan_inputs(scene, s, {n.pitch for n in notes})
    plan = physics.plan_marbles(sorted(notes, key=lambda n: (n.start, n.pitch)), lay, prm)
    fps = builder.scene_fps(scene)
    return lay, plan, TimeMap(1 + math.ceil(max(0.5, -plan.start + 0.5) * fps), fps), view


def world(scene, obj):
    """Evaluated world matrix (originals of static objects in a non-active scene are not refreshed)."""
    view_layer = scene.view_layers[0]
    view_layer.update()
    return obj.evaluated_get(view_layer.depsgraph).matrix_world


def ndc(scene, point):
    """Normalised frame position (-1..1) at the scene's current frame, constraints evaluated."""
    view_layer = scene.view_layers[0]
    view_layer.update()
    camera = scene.camera.evaluated_get(view_layer.depsgraph)
    co = world_to_camera_view(scene, camera, Vector(point))
    return 2.0 * co.x - 1.0, 2.0 * co.y - 1.0


def test_picking_a_style_applies_its_preset_and_copy_keeps_tweaks():
    s = bpy.data.scenes.new("preset").marble_music
    s.style = "GLASS_KEYS"
    for key, value in styles.GLASS_KEYS.preset.items():
        assert getattr(s, key) == pytest.approx(value) if isinstance(value, float) else getattr(s, key) == value
    s.key_width = 0.5  # a tweak after picking the style
    other = bpy.data.scenes.new("copy").marble_music
    props.copy_settings(s, other)
    assert other.style == "GLASS_KEYS" and other.key_width == pytest.approx(0.5)
    s.style = "CLASSIC"
    assert s.mode == "PIPES" and s.key_length == pytest.approx(1.0)


def test_glass_keys_geometry():
    scene, s = glass_scene("glass geometry")
    builder.generate(scene, s, NOTES)
    keys = plates(scene)
    pitches = [n.pitch for n in NOTES]
    assert len(keys) == max(pitches) - min(pitches) + 1
    dims = {tuple(round(d, 4) for d in p.dimensions) for p in keys}
    assert dims == {(round(s.key_width, 4), round(s.key_length, 4), 0.024)}  # identical thin plates
    zs = {round(p.location.z, 9) for p in keys}
    ys = {round(p.location.y, 9) for p in keys}
    assert len(zs) == 1 and len(ys) == 1  # one straight horizontal row
    xs = sorted(p.location.x for p in keys)
    gaps = {round(b - a - s.key_width, 6) for a, b in zip(xs, xs[1:])}
    assert gaps == {round(s.key_gap, 6)}
    for prefix in ("MM Resonator", "MM Rail", "MM Leg", "MM Pipe", "MM Cannon", "MM Floor"):
        assert objects(scene, prefix) == [], prefix
    wall = objects(scene, "MM Wall")[0]
    wall_y = wall.location.y
    back = keys[0].location.y  # plates pivot on their back edge (the pin line)
    assert keys[0].location.z == pytest.approx(-0.012)  # mid-thickness of a plate whose top is at z = 0
    assert wall_y - back == pytest.approx(styles.GLASS_WALL_GAP)
    pins = objects(scene, "MM Mounting Pins")[0]
    ys = [v.co.y for v in pins.data.vertices]
    assert max(ys) == pytest.approx(wall_y, abs=1e-4)  # pins come out of the wall...
    assert min(ys) == pytest.approx(back - styles.GLASS_PIN_INSET, abs=1e-4)  # ...and reach into the plates
    assert len(pins.data.vertices) == len(keys) * 2 * (12 + 16) * 2


@pytest.mark.parametrize("mode", ["DROP", "BOUNCE"])
def test_glass_marbles_are_exact_and_never_touch_the_wall(mode):
    scene, s = glass_scene(f"glass {mode}", mode=mode)
    builder.generate(scene, s, NOTES)
    lay, plan, tmap, view = replan(scene, s)
    wall_y = builder.glass_wall_y(lay)
    r = s.ball_radius
    owners, count = builder.assign_pool(plan.lives, tmap)
    marbles = {o["mm_index"]: o for o in objects(scene, "MM Marble") if "mm_index" in o}
    assert len(marbles) == count
    for hit in plan.hits:
        obj = marbles[owners[hit.life]]
        frame = tmap.frame(hit.time)
        target = physics.strike_point(lay.keys[hit.pitch], r)
        got = [animation.find_fcurve(obj, "location", i).evaluate(frame) for i in range(3)]
        assert max(abs(a - b) for a, b in zip(got, target)) < 2e-3
    for life in plan.lives:
        steps = 400
        for i in range(steps + 1):
            t = life.spawn + (life.despawn - life.spawn) * i / steps
            assert life.position(t)[1] + r <= wall_y - 0.01


def test_pipes_and_cannon_fall_back_to_marble_rain():
    scene, s = glass_scene("glass pipes", mode="PIPES")
    result = builder.generate(scene, s, NOTES)
    assert any("Marble Rain" in w or "Drop" in w for w in result.warnings)
    assert objects(scene, "MM Pipe") == []


@pytest.mark.parametrize("resolution", [(1920, 1080), (1080, 1920), (1080, 1080)])
def test_row_spans_the_width_in_the_lower_middle_third(resolution):
    scene, s = glass_scene(f"frame {resolution}", resolution=resolution, camera_mode="STATIC")
    builder.generate(scene, s, NOTES)
    scene.frame_set(1)
    scene.view_layers[0].update()
    xs, ys = [], []
    for plate in plates(scene):
        matrix = world(scene, plate)
        for corner in plate.bound_box:
            x, y = ndc(scene, matrix @ Vector(corner))
            xs.append(x)
            ys.append(y)
    assert max(abs(x) for x in xs) <= 1.0  # whole row in frame
    assert max(xs) - min(xs) >= 1.7  # and filling the width
    assert -1.0 / 3.0 - 0.1 <= sum(ys) / len(ys) <= 0.0  # lower-middle third
    _lay, plan, _tmap, _view = replan(scene, s)
    assert all(ndc(scene, life.arcs[0].p0)[1] > 1.0 for life in plan.lives)  # drop in from above the frame
    assert all(ndc(scene, life.arcs[-1].p1)[1] < -1.0 for life in plan.lives)  # and leave below it


def test_moving_camera_is_a_push_in_that_keeps_the_row_straight():
    scene, s = glass_scene("push in", camera_mode="ORBIT")
    result = builder.generate(scene, s, NOTES)
    cam = scene.camera
    for frame in (1, result.frame_end):
        scene.frame_set(frame)
        scene.view_layers[0].update()  # world matrices are only current after evaluation
        left = [ndc(scene, world(scene, p) @ Vector(p.bound_box[0])) for p in plates(scene)]
        assert max(y for _, y in left) - min(y for _, y in left) < 0.02  # horizontal on screen
    assert animation.find_fcurve(cam, "location", 1) is not None
