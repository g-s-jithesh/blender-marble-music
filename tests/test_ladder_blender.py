"""The Ladder style in Blender: one marble, platforms where it lands, a camera that follows it."""

import math

import pytest

from marble_music import demo, ladder, styles

bpy = pytest.importorskip("bpy")

from bpy_extras.object_utils import world_to_camera_view  # noqa: E402
from mathutils import Vector  # noqa: E402

import marble_music  # noqa: E402
from marble_music import builder  # noqa: E402
from marble_music.animation import TAG, TimeMap, find_fcurve  # noqa: E402

NOTES = demo.bach_prelude(bars=3)
needs_audio = pytest.mark.skipif(not getattr(bpy.app.build_options, "audaspace", True),
                                 reason="this Blender build has no audio support")


@pytest.fixture(scope="module", autouse=True)
def addon():
    marble_music.register()
    yield
    marble_music.unregister()


def ladder_scene(name, resolution=(1920, 1080), **settings):
    scene = bpy.data.scenes.new(name)
    scene.render.resolution_x, scene.render.resolution_y = resolution
    s = scene.marble_music
    s.style = "LADDER"
    s.audio_mode, s.bloom = "NONE", False
    for key, value in settings.items():
        setattr(s, key, value)
    return scene, s


def generated(scene):
    root = next(c for c in scene.collection.children if c.get(TAG))
    return list(root.all_objects)


def world(scene, obj):
    view_layer = scene.view_layers[0]
    view_layer.update()
    return obj.evaluated_get(view_layer.depsgraph).matrix_world


def replan(scene, s, notes=NOTES):
    lplan = ladder.plan_ladder(notes, builder.ladder_params(s))
    fps = builder.scene_fps(scene)
    return lplan, TimeMap(1 + math.ceil(max(0.5, -lplan.start + 0.5) * fps), fps)


@pytest.fixture(scope="module")
def built():
    scene, s = ladder_scene("ladder built")
    result = builder.generate(scene, s, NOTES)
    lplan, tmap = replan(scene, s)
    return scene, s, result, lplan, tmap


def test_picking_the_ladder_applies_its_preset():
    scene, s = ladder_scene("ladder preset")
    for key, value in styles.LADDER.preset.items():
        assert getattr(s, key) == pytest.approx(value) if isinstance(value, float) else getattr(s, key) == value


def test_one_marble_and_a_platform_per_bounce(built):
    scene, s, result, lplan, _ = built
    objs = generated(scene)
    marbles = [o for o in objs if o.name.startswith("MM Marble")]
    platforms = [o for o in objs if "mm_bounce" in o]
    assert len(marbles) == 1 and result.marbles == 1 and result.marble_objects == 1
    assert len(platforms) == len(lplan.bounces) == result.keys
    assert result.warnings == []


def test_platforms_touch_the_marble_exactly_at_each_strike(built):
    scene, s, _, lplan, tmap = built
    marble = next(o for o in generated(scene) if o.name.startswith("MM Marble"))
    fcurves = {i: find_fcurve(marble, "location", i) for i in range(3)}
    platforms = sorted((o for o in generated(scene) if "mm_bounce" in o), key=lambda o: o["mm_bounce"])
    r = lplan.params.ball_radius
    for obj, bounce in zip(platforms, lplan.bounces):
        frame = tmap.frame(bounce.time)
        ball = Vector([fcurves[i].evaluate(frame) for i in range(3)])
        assert (ball.x, ball.z) == pytest.approx(bounce.position, abs=1e-4)
        assert ball.y == pytest.approx(0.0, abs=1e-9)
        m = world(scene, obj)
        top_normal = (m.to_3x3() @ Vector((0.0, 0.0, 1.0))).normalized()
        assert (top_normal.x, top_normal.z) == pytest.approx(bounce.normal, abs=1e-6)
        assert abs(top_normal.y) < 1e-9
        # The marble's surface touches the platform's top face at the strike.
        assert (ball - m.translation).dot(top_normal) == pytest.approx(r, abs=1e-4)
        assert (ball - m.translation - top_normal * r).length < 1e-4  # ...at the platform's centre


def test_platforms_glow_on_their_own_note(built):
    scene, s, _, lplan, tmap = built
    from marble_music.materials import GLOW_PROP
    for obj in [o for o in generated(scene) if "mm_bounce" in o][:40]:
        bounce = lplan.bounces[obj["mm_bounce"]]
        glow = find_fcurve(obj, f'["{GLOW_PROP}"]')
        frame = tmap.frame(bounce.time)
        assert glow.evaluate(math.ceil(frame - 1e-6) - 1) == pytest.approx(0.0, abs=1e-9)
        assert glow.evaluate(math.ceil(frame - 1e-6)) > 0.2


def test_camera_follows_the_marble(built):
    scene, s, result, lplan, tmap = built
    camera = scene.camera
    assert camera is not None and camera.get(TAG)
    marble = next(o for o in generated(scene) if o.name.startswith("MM Marble"))
    for frame in range(result.frame_start, result.frame_end + 1, 7):
        scene.frame_set(frame)
        view_layer = scene.view_layers[0]
        depsgraph = view_layer.depsgraph
        cam = camera.evaluated_get(depsgraph)
        ball = marble.evaluated_get(depsgraph).matrix_world.translation
        u, v, depth = world_to_camera_view(scene, cam, ball)
        assert depth > 0.0
        assert 0.15 < u < 0.85 and 0.15 < v < 0.85, (frame, u, v)


def test_every_light_and_the_camera_ride_on_the_rig(built):
    scene, *_ = built
    objs = generated(scene)
    rig = next(o for o in objs if o.name == "MM Camera Rig")
    lights = [o for o in objs if o.type == "LIGHT"]
    assert lights and all(o.parent is rig for o in lights)
    assert scene.camera.parent is rig


def test_wall_and_rods_sit_behind_the_marble(built):
    scene, s, _, lplan, _ = built
    p = lplan.params
    objs = {o.name: o for o in generated(scene)}
    wall_y = world(scene, objs["MM Wall"]).translation.y
    assert wall_y == pytest.approx(p.platform_depth / 2 + styles.LADDER_WALL_GAP * p.ball_radius)
    rods = objs["MM Platform Rods"]
    ys = [v.co.y for v in rods.data.vertices]
    # Each rod is sunk into the back of its slab (fully inside it) and runs to the wall; outside the
    # slab it is further back than the marble (|y| <= r) ever reaches.
    assert min(ys) == pytest.approx(0.2 * p.platform_depth, abs=1e-6)
    assert styles.LADDER_ROD_RADIUS * p.ball_radius < p.platform_thickness / 2.0
    assert p.platform_depth / 2.0 > p.ball_radius
    assert max(ys) <= wall_y + 1e-6


@pytest.mark.parametrize("shape", ["ZIGZAG", "STAIRS", "ONE_WAY_STAIRS"])
@pytest.mark.parametrize("resolution", [(1920, 1080), (1080, 1920)])
def test_shapes_and_portrait(shape, resolution):
    scene, s = ladder_scene(f"ladder {shape} {resolution}", resolution, ladder_shape=shape,
                            camera_mode="STATIC", fps="30")
    result = builder.generate(scene, s, demo.bach_prelude(bars=2))
    assert result.marbles == 1 and result.warnings == []
    assert scene.camera.data.sensor_fit == "AUTO"


@needs_audio
def test_audio_and_clear():
    scene, s = ladder_scene("ladder audio", audio_mode="SYNTH", pack_audio=True, bloom=True)
    result = builder.generate(scene, s, demo.bach_prelude(bars=1))
    strips = builder._strips(scene)
    assert any(strip.get(TAG) for strip in strips)
    assert result.audio_path is None  # packed
    removed = builder.clear_generated(scene)
    assert removed > 0
    assert not any(c.get(TAG) for c in scene.collection.children)
    assert not any(o.get(TAG) for o in scene.objects)
    assert not any(strip.get(TAG) for strip in builder._strips(scene))


def test_clear_removes_every_ladder_datablock():
    def tagged():
        kinds = ("objects", "meshes", "cameras", "lights", "materials", "actions", "collections", "worlds")
        return {kind: sum(1 for d in getattr(bpy.data, kind) if d.get(TAG)) for kind in kinds}

    scene, s = ladder_scene("ladder clear")
    before = tagged()
    builder.generate(scene, s, NOTES)
    assert tagged()["objects"] > before["objects"]
    builder.clear_generated(scene)
    assert tagged() == before
    assert not any(c.get(TAG) for c in scene.collection.children)


def test_switching_styles_rebuilds_cleanly():
    scene, s = ladder_scene("ladder switch")
    builder.generate(scene, s, NOTES)
    s.style = "CLASSIC"
    s.audio_mode = "NONE"
    result = builder.generate(scene, s, NOTES)
    assert not any("mm_bounce" in o for o in scene.objects)
    assert result.keys > 0
    s.style = "LADDER"
    result = builder.generate(scene, s, NOTES)
    assert sum(1 for o in scene.objects if "mm_bounce" in o) == result.keys
    assert not any(o.name.startswith("MM Key ") and "mm_pitch" in o and "mm_bounce" not in o
                   for o in scene.objects)


def test_no_camera_and_no_stage():
    scene, s = ladder_scene("ladder bare", camera_mode="NONE", stage=False)
    builder.generate(scene, s, demo.bach_prelude(bars=1))
    names = {o.name for o in scene.objects}
    assert "MM Camera" not in names and "MM Wall" not in names and "MM Camera Rig" not in names


def test_a_struck_platform_only_gives_away_from_the_marble(built):
    scene, s, _, lplan, tmap = built
    p = lplan.params
    for obj in [o for o in generated(scene) if "mm_bounce" in o][:60]:
        bounce = lplan.bounces[obj["mm_bounce"]]
        dx, dz = find_fcurve(obj, "delta_location", 0), find_fcurve(obj, "delta_location", 2)
        frame = tmap.frame(bounce.time)
        assert dx.evaluate(frame) == pytest.approx(0.0, abs=1e-9)  # still in place at the strike
        deepest = 0.0
        for step in range(0, 60):
            f = frame + step * 0.25
            along = dx.evaluate(f) * bounce.normal[0] + dz.evaluate(f) * bounce.normal[1]
            assert along <= 1e-9  # never towards the marble
            deepest = min(deepest, along)
        assert -0.5 * p.platform_thickness - 1e-9 <= deepest < 0.0
