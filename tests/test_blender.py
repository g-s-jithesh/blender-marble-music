"""Integration tests that run the add-on inside Blender (``pip install bpy``)."""

import math
import os
import random
import wave

import pytest

bpy = pytest.importorskip("bpy")

import marble_music  # noqa: E402
from marble_music import animation, builder, demo, layout, midi, physics  # noqa: E402
from marble_music.animation import TAG, TimeMap  # noqa: E402

NOTES = demo.bach_prelude(bars=4)


@pytest.fixture(scope="module", autouse=True)
def addon():
    marble_music.register()
    yield
    marble_music.unregister()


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


@pytest.mark.parametrize("mode", physics.MODES)
@pytest.mark.parametrize("kind", layout.KINDS)
def test_marbles_follow_exact_physics(mode, kind):
    scene, s = new_scene(f"exact {mode} {kind}", mode=mode, layout=kind, ball_style="NOTE")
    result = builder.generate(scene, s, NOTES)
    lay, plan, tmap = replan(scene, s, NOTES)
    owners, count = builder.assign_pool(plan.lives, tmap)
    assert result.marble_objects == count and result.marbles == len(plan.lives)
    marbles = scene_objects(scene, "mm_index")
    assert len(marbles) == count

    r = s.ball_radius
    for hit in plan.hits:
        obj = marbles[owners[hit.life]]
        frame = tmap.frame(hit.time)
        target = physics.strike_point(lay.keys[hit.pitch], r)
        got = [evaluate(obj, "location", axis, frame) for axis in range(3)]
        assert max(abs(a - b) for a, b in zip(got, target)) < 1e-3, (hit, got, target)
        assert evaluate(obj, "scale", 0, frame) == pytest.approx(1.0)

    rng = random.Random(4)
    for life_index in rng.sample(range(len(plan.lives)), min(25, len(plan.lives))):
        life = plan.lives[life_index]
        obj = marbles[owners[life_index]]
        for _ in range(8):
            t = rng.uniform(life.spawn, life.despawn)
            expect = life.position(t)
            got = [evaluate(obj, "location", axis, tmap.frame(t)) for axis in range(3)]
            assert max(abs(a - b) for a, b in zip(got, expect)) < 2e-3

    keys = scene_objects(scene, "mm_pitch")
    assert set(keys) == set(lay.keys)
    by_pitch = {}
    for hit in plan.hits:
        by_pitch.setdefault(hit.pitch, []).append(hit.time)
    for pitch, times in by_pitch.items():
        obj = keys[pitch]
        first = times[0]
        before = math.ceil(tmap.frame(first) - 1e-6) - 1  # last frame before the first strike
        assert evaluate(obj, '["mm_glow"]', 0, before) == pytest.approx(0.0, abs=1e-6)
        assert evaluate(obj, '["mm_glow"]', 0, 1) == pytest.approx(0.0, abs=1e-6)  # dark at the start
        assert evaluate(obj, '["mm_glow"]', 0, before + 1) > 0.3


def test_regenerate_and_clear_do_not_leak():
    scene, s = new_scene("leak", mode="PIPES")
    builder.generate(scene, s, NOTES)

    def counts():
        return {
            attr: sum(1 for i in getattr(bpy.data, attr) if i.get(TAG))
            for attr in ("objects", "meshes", "materials", "actions", "collections", "lights", "cameras", "node_groups")
        }

    first = counts()
    builder.generate(scene, s, NOTES)
    builder.generate(scene, s, NOTES)
    assert counts() == first
    builder.clear_generated(scene)
    assert not [c for c in scene.collection.children if c.get(TAG)]
    assert not [o for o in scene.objects if o.get(TAG)]


def test_user_objects_survive_regeneration():
    scene, s = new_scene("keep")
    mine = bpy.data.objects.new("My Cube", bpy.data.meshes.new("My Cube"))
    scene.collection.objects.link(mine)
    builder.generate(scene, s, NOTES)
    builder.clear_generated(scene)
    assert scene.objects.get("My Cube") is mine


@pytest.mark.skipif(not getattr(bpy.app.build_options, "audaspace", True), reason="no audio in this build")
def test_audio_strip_is_aligned_and_packed():
    scene, s = new_scene("audio", audio_mode="SYNTH", pack_audio=True)
    result = builder.generate(scene, s, NOTES, stem="test")
    _, plan, tmap = replan(scene, s, NOTES)
    strips = [st for st in builder._strips(scene) if st.name.startswith(builder.AUDIO_STRIP)]
    assert len(strips) == 1
    strip = strips[0]
    start = strip.left_handle if "left_handle" in strip.bl_rna.properties else strip.frame_final_start
    assert start == tmap.frame0
    assert strip.sound.packed_file is not None and strip.sound.packed_file.size > 48000 * 4 * NOTES[-1].start
    assert result.audio_path is None  # the temporary WAV is deleted once packed
    assert scene.sync_mode == "AUDIO_SYNC"
    builder.generate(scene, s, NOTES, stem="test")
    assert len([st for st in builder._strips(scene) if st.name.startswith(builder.AUDIO_STRIP)]) == 1


def test_bloom_compositor_and_render_settings():
    scene, s = new_scene("look", bloom=True, fps="30")
    result = builder.generate(scene, s, NOTES)
    assert not result.warnings
    assert scene.render.fps == 30 and scene.render.engine in ("BLENDER_EEVEE", "BLENDER_EEVEE_NEXT")
    if hasattr(scene, "compositing_node_group"):  # 5.x
        tree = scene.compositing_node_group
        assert tree is not None and tree.get(TAG)
        assert tree.nodes["MM Bloom"].inputs["Type"].default_value == "Bloom"
    else:  # 4.x
        assert "MM Bloom" in scene.node_tree.nodes
    assert scene.camera is not None and scene.camera.get(TAG)


def test_operators_with_a_midi_file(tmp_path):
    path = tmp_path / "song.mid"
    path.write_bytes(midi.write_midi(NOTES + [midi.Note(1.0, 1.2, 38, 100, 9, 1)], track_names={0: "Melody", 1: "Kit"}))
    scene = bpy.context.scene
    s = scene.marble_music
    s.source = "MIDI"
    s.midi_path = str(path)
    s.audio_mode = "NONE"
    s.new_scene = True
    assert bpy.ops.marble_music.load_midi() == {"FINISHED"}
    labels = [t.label for t in s.tracks]
    assert len(labels) == 2 and "Melody" in labels[0]
    assert [t.use for t in s.tracks] == [True, False]  # drum track starts unticked
    before = len(bpy.data.scenes)
    assert bpy.ops.marble_music.generate() == {"FINISHED"}
    assert len(bpy.data.scenes) == before + 1
    made = [sc for sc in bpy.data.scenes if sc.get("mm_scene")][-1]
    assert made.marble_music.midi_path == str(path)
    assert len(scene_objects(made, "mm_pitch")) > 0
    assert 38 not in scene_objects(made, "mm_pitch")  # drums excluded
    assert bpy.ops.marble_music.video_output() == {"FINISHED"}
    current = bpy.context.scene  # the window switches to the new scene when there is one
    assert current in (scene, made)
    current.marble_music.midi_path = str(tmp_path / "missing.mid")
    with pytest.raises(RuntimeError):
        bpy.ops.marble_music.generate()


def test_impulse_keys_hold_jump_and_decay():
    tmap = TimeMap(10, 60.0)
    events = [(1.0, 1.0), (1.2, 0.5), (3.0, 1.0)]
    tau = 0.3

    def glow(dt):
        return math.exp(-dt / tau)

    for growth in (1.0, 1.25):
        frames, values = animation.impulse_keys(events, tmap, glow, 4.6 * tau, "max", growth=growth)
        assert frames == sorted(frames) and len(set(frames)) == len(frames)
        exact = {}
        for f, v in zip(frames, values):
            t = tmap.time(f)
            expect = max([w * glow(t - te) for te, w in events if 0 <= t - te <= 4.6 * tau] or [0.0])
            assert v == pytest.approx(expect, abs=1e-12)
            exact[f] = v
        assert exact[tmap.frame(1.0) - 1] == 0.0 and exact[tmap.frame(1.0)] == pytest.approx(1.0)
        assert values[-1] == 0.0
    dense, _ = animation.impulse_keys(events, tmap, glow, 4.6 * tau, "max", growth=1.0)
    sparse, _ = animation.impulse_keys(events, tmap, glow, 4.6 * tau, "max", growth=1.25)
    assert len(sparse) < len(dense) / 2.5
    summed = animation.impulse_keys([(1.0, 1.0), (1.0 + 1 / 60, 1.0)], tmap, glow, 1.0, "sum")[1]
    assert max(summed) == pytest.approx(1.0 + math.exp(-1 / 60 / tau))
