"""Review of The Track (Glass Keys): spec fidelity, physics at extreme settings, framing.

Tests that exposed bugs found in review (all fixed) stay as regressions; the others pin
down behaviour that was checked and is correct.
"""

import math

import pytest

from marble_music import demo, physics, styles
from marble_music.midi import Note

bpy = pytest.importorskip("bpy")

from bpy_extras.object_utils import world_to_camera_view  # noqa: E402
from mathutils import Vector  # noqa: E402

import marble_music  # noqa: E402
from marble_music import animation, builder, props  # noqa: E402
from marble_music.animation import TAG, TimeMap  # noqa: E402

NOTES = demo.bach_prelude(bars=3)
PIANO_88 = [Note(0.25 * i, 0.25 * i + 0.2, 21 + i, 100) for i in range(88)]


@pytest.fixture(scope="module", autouse=True)
def addon():
    marble_music.register()
    yield
    marble_music.unregister()


def glass(name, notes=NOTES, resolution=(1920, 1080), **settings):
    scene = bpy.data.scenes.new(name)
    scene.render.resolution_x, scene.render.resolution_y = resolution
    s = scene.marble_music
    s.style = "GLASS_KEYS"
    s.audio_mode, s.bloom = "NONE", False
    for key, value in settings.items():
        setattr(s, key, value)
    result = builder.generate(scene, s, notes)
    lay, prm, view = builder.plan_inputs(scene, s, {n.pitch for n in notes})
    plan = physics.plan_marbles(notes, lay, prm)
    fps = builder.scene_fps(scene)
    tmap = TimeMap(1 + math.ceil(max(0.5, -plan.start + 0.5) * fps), fps)
    return scene, s, result, lay, prm, view, plan, tmap


def root_objects(scene):
    root = next(c for c in scene.collection.children if c.get(TAG))
    return list(root.all_objects)


def set_frame(scene, frame):
    whole = math.floor(frame)
    scene.frame_set(int(whole), subframe=frame - whole)


def ndc(scene, point):
    view_layer = scene.view_layers[0]
    view_layer.update()
    camera = scene.camera.evaluated_get(view_layer.depsgraph)
    co = world_to_camera_view(scene, camera, Vector(point))
    return 2.0 * co.x - 1.0, 2.0 * co.y - 1.0, co.z


def wall_penetration(lay, plan, r):
    wall_y = builder.glass_wall_y(lay)
    worst = -math.inf
    for life in plan.lives:
        for i in range(201):
            t = life.spawn + (life.despawn - life.spawn) * i / 200
            worst = max(worst, life.position(t)[1] + r - wall_y)
    return worst


# --------------------------------------------------------------------------
# Correct behaviour (checked in review)
# --------------------------------------------------------------------------


@pytest.mark.parametrize("settings", [
    dict(gravity=50.0, ball_radius=0.01, key_length=4.0),
    dict(gravity=0.5, ball_radius=0.2, key_length=0.6, key_gap=0.0),
    dict(mode="BOUNCE", min_gap=0.05, max_gap=8.0, gravity=0.5),
    dict(mode="BOUNCE", min_gap=2.0, max_gap=0.2),
    dict(drop_from_frame_top=False, drop_height=0.3),
    dict(drop_from_frame_top=False, drop_height=30.0, gravity=50.0),
])
def test_extreme_settings_strike_exactly_and_stay_off_the_wall(settings):
    scene, s, _result, lay, prm, _view, plan, tmap = glass("extreme", **settings)
    owners, count = builder.assign_pool(plan.lives, tmap)
    marbles = {o["mm_index"]: o for o in root_objects(scene) if "mm_index" in o}
    assert len(marbles) == count
    for hit in plan.hits[:60]:
        obj = marbles[owners[hit.life]]
        frame = tmap.frame(hit.time)
        target = physics.strike_point(lay.keys[hit.pitch], prm.ball_radius)
        got = [animation.find_fcurve(obj, "location", i).evaluate(frame) for i in range(3)]
        assert max(abs(a - b) for a, b in zip(got, target)) < 2e-3
    assert wall_penetration(lay, plan, prm.ball_radius) < 0.0


def test_switching_style_and_clear_remove_every_glass_datablock():
    attrs = ("objects", "meshes", "cameras", "lights", "materials", "worlds", "collections")

    def tagged():  # other tests' scenes keep their own generated data
        return {attr: {i.name for i in getattr(bpy.data, attr) if i.get(TAG)} for attr in attrs}

    before = tagged()
    scene = bpy.data.scenes.new("switch")
    user_world = bpy.data.worlds.new("User World")
    scene.world = user_world
    s = scene.marble_music
    s.audio_mode, s.bloom = "NONE", False
    s.style = "GLASS_KEYS"
    builder.generate(scene, s, NOTES)
    s.style = "CLASSIC"
    builder.generate(scene, s, NOTES)
    names = [o.name for o in scene.objects]
    assert not [n for n in names if n.startswith(("MM Wall", "MM Mounting Pins", "MM Sheen"))]
    used = {slot.material.name for o in scene.objects for slot in o.material_slots if slot.material}
    assert not [m for m in used if m.startswith(("MM Smoked Glass", "MM Pin Metal", "MM Wall"))]
    s.style = "GLASS_KEYS"
    builder.generate(scene, s, NOTES)
    builder.clear_generated(scene)
    assert tagged() == before
    assert scene.world == user_world


@pytest.mark.parametrize("pixel_aspect", [(1.0, 1.0), (2.0, 1.0), (1.0, 2.0)])
def test_non_square_pixels_keep_the_row_framed(pixel_aspect):
    scene = bpy.data.scenes.new("pixel aspect")
    scene.render.resolution_x, scene.render.resolution_y = 1920 // int(pixel_aspect[0]), 1080 // int(pixel_aspect[1])
    scene.render.pixel_aspect_x, scene.render.pixel_aspect_y = pixel_aspect
    s = scene.marble_music
    s.style = "GLASS_KEYS"
    s.audio_mode, s.bloom, s.camera_mode = "NONE", False, "STATIC"
    builder.generate(scene, s, NOTES)
    scene.frame_set(1)
    xs = [ndc(scene, p.matrix_world @ Vector(c))[0] for p in root_objects(scene) if "mm_pitch" in p
          for c in p.bound_box]
    assert 0.9 < max(abs(x) for x in xs) <= 1.0


# --------------------------------------------------------------------------
# Bugs
# --------------------------------------------------------------------------


@pytest.mark.parametrize("radius, length", [(0.3, 0.5), (0.5, 0.2)])
def test_big_marble_on_short_plates_never_enters_the_wall(radius, length):
    scene, s, _r, lay, prm, _v, plan, _t = glass("big marble", ball_radius=radius, key_length=length)
    assert wall_penetration(lay, plan, prm.ball_radius) < 0.0


def test_push_in_camera_marbles_still_enter_from_above_the_frame():
    scene, s, _r, lay, prm, view, plan, tmap = glass("push portrait", resolution=(1080, 1920), camera_mode="ORBIT")
    inside = 0
    for life in plan.lives:
        set_frame(scene, tmap.frame(life.spawn))
        _x, y, z = ndc(scene, life.arcs[0].p0)
        inside += y <= 1.0
    assert inside == 0, f"{inside}/{len(plan.lives)} marbles appear inside the frame"


def test_wide_portrait_row_marbles_enter_from_above_the_frame():
    scene, s, _r, lay, prm, view, plan, tmap = glass("88 portrait", PIANO_88, (1080, 1920), camera_mode="STATIC")
    scene.frame_set(1)
    assert all(ndc(scene, life.arcs[0].p0)[1] > 1.0 for life in plan.lives)


def test_low_gravity_marbles_leave_below_the_frame():
    scene, s, _r, lay, prm, view, plan, tmap = glass("88 low g", PIANO_88, camera_mode="STATIC", gravity=0.5)
    scene.frame_set(1)
    assert all(ndc(scene, life.arcs[-1].p1)[1] < -1.0 for life in plan.lives)


@pytest.mark.parametrize("count", [1, 2])
def test_few_plates_stay_fully_in_frame(count):
    notes = [Note(0.5 + 0.5 * i, 0.7 + 0.5 * i, 60 + i, 100) for i in range(count)]
    scene, *_ = glass(f"{count} plates", notes, camera_mode="STATIC")
    scene.frame_set(1)
    scene.view_layers[0].update()  # world matrices are only current after evaluation
    depsgraph = scene.view_layers[0].depsgraph
    ys = [ndc(scene, p.evaluated_get(depsgraph).matrix_world @ Vector(c))[1]
          for p in root_objects(scene) if "mm_pitch" in p for c in p.bound_box]
    assert -1.0 <= min(ys) and max(ys) <= 1.0


def test_wall_fills_the_frame_for_a_wide_row():
    scene, *_ = glass("wide wall", PIANO_88, camera_mode="STATIC", key_width=1.0, key_gap=0.5)
    scene.frame_set(1)
    wall = next(o for o in root_objects(scene) if o.name.startswith("MM Wall") and o.type == "MESH")
    view_layer = scene.view_layers[0]
    view_layer.update()
    cam = scene.camera.evaluated_get(view_layer.depsgraph)
    origin = cam.matrix_world.translation
    zs = []
    for corner in cam.data.view_frame(scene=scene):
        d = cam.matrix_world @ corner - origin
        zs.append((origin + d * ((wall.location.y - origin.y) / d.y)).z)
    assert wall.location.z - wall.scale.y / 2 <= min(zs) and max(zs) <= wall.location.z + wall.scale.y / 2


def test_wobbling_plate_stays_on_its_pins():
    """Plates flex about their pin line (back edge), capped so the pin ends stay inside the glass."""
    scene, s, *_ = glass("wobble", key_bounce=0.2)
    plate = next(o for o in root_objects(scene)
                 if "mm_pitch" in o and animation.find_fcurve(o, "delta_rotation_euler", 0))
    assert animation.find_fcurve(plate, "delta_location", 2) is None  # no sliding along the pins
    fc = animation.find_fcurve(plate, "delta_rotation_euler", 0)
    lo, hi = fc.range()
    angle = max(abs(fc.evaluate(lo + (hi - lo) * i / 400)) for i in range(401))
    assert angle > 0.0
    # the pin end, GLASS_PIN_INSET into the plate, moves by inset * angle
    assert styles.GLASS_PIN_INSET * angle <= 0.024 / 2.0 - styles.GLASS_PIN_RADIUS


def test_reselecting_the_current_style_keeps_tweaks():
    s = bpy.data.scenes.new("repick").marble_music
    s.style = "GLASS_KEYS"
    s.key_width = 0.6
    s.style = "GLASS_KEYS"  # picking the style already shown changes nothing
    assert s.key_width == pytest.approx(0.6)
    other = bpy.data.scenes.new("repick copy").marble_music
    props.copy_settings(s, other)
    assert other.key_width == pytest.approx(0.6) and other.style == "GLASS_KEYS"
    s.style = "CLASSIC"
    s.style = "GLASS_KEYS"  # switching away and back applies the preset again
    assert s.key_width == pytest.approx(styles.GLASS_KEYS.preset["key_width"])