"""Regression tests for the GitHub issues (#1 - #11)."""

import math
import os
import struct

import pytest

from marble_music import demo, midi, physics, synth
from marble_music.layout import LayoutParams, build_layout
from marble_music.midi import MidiError, Note

bpy = pytest.importorskip("bpy")

import marble_music  # noqa: E402
from marble_music import animation, builder, materials, operators  # noqa: E402
from marble_music.animation import TAG, TimeMap  # noqa: E402

NOTES = demo.bach_prelude(bars=2)
needs_audio = pytest.mark.skipif(not getattr(bpy.app.build_options, "audaspace", True),
                                 reason="this Blender build has no audio support")


@pytest.fixture(scope="module", autouse=True)
def addon():
    marble_music.register()
    yield
    marble_music.unregister()


def new_scene(name, **settings):
    scene = bpy.data.scenes.new(name)
    s = scene.marble_music
    s.audio_mode, s.bloom = "NONE", False
    for key, value in settings.items():
        setattr(s, key, value)
    return scene, s


# #1 resource exhaustion ------------------------------------------------------


def test_1_oversized_midi_is_rejected(monkeypatch):
    monkeypatch.setattr(midi, "MAX_FILE_BYTES", 1000)
    data = midi.write_midi([Note(i * 0.01, i * 0.01 + 0.01, 60) for i in range(400)])
    assert len(data) > 1000
    with pytest.raises(MidiError):
        midi.parse_midi(data)


def test_1_crafted_huge_timestamp_is_refused_before_any_allocation():
    # 1 tick per beat, slowest tempo, maximal delta: a note billions of seconds in.
    body = (b"\x00\xff\x51\x03\xff\xff\xff" + midi._vlq(0x0FFFFFFF) + b"\x90\x3c\x64"
            + b"\x01\x80\x3c\x00\x00\xff\x2f\x00")
    blob = b"MThd" + struct.pack(">IHHH", 6, 0, 1, 1) + b"MTrk" + struct.pack(">I", len(body)) + body
    notes = midi.select_notes(midi.parse_midi(blob).all_notes())
    assert notes[0].start > 1e9
    scene, s = new_scene("bomb", audio_mode="SYNTH")
    with pytest.raises(ValueError, match="minutes"):
        builder.generate(scene, s, notes)
    assert not [c for c in scene.collection.children if c.get(TAG)]


def test_1_too_many_notes_is_refused(monkeypatch):
    monkeypatch.setattr(builder, "MAX_NOTES", 10)
    scene, s = new_scene("many")
    with pytest.raises(ValueError, match="too many"):
        builder.generate(scene, s, NOTES)


def test_1_midi_cache_is_bounded(tmp_path):
    for i in range(7):
        path = tmp_path / f"s{i}.mid"
        path.write_bytes(midi.write_midi([Note(0, 0.5, 60 + i)]))
        operators.load_midi(str(path))
    assert len(operators._MIDI_CACHE) <= operators._MIDI_CACHE_SIZE


# #2 WAV paths ------------------------------------------------------------------


@needs_audio
def test_2_packed_audio_leaves_no_file_behind():
    folder = bpy.app.tempdir
    before = set(os.listdir(folder))
    scene, s = new_scene("packed", audio_mode="SYNTH", pack_audio=True)
    result = builder.generate(scene, s, NOTES, stem="packed_song")
    assert result.audio_path is None
    assert set(os.listdir(folder)) == before
    strip = next(st for st in builder._strips(scene) if st.get(TAG))
    assert strip.sound.packed_file is not None


@needs_audio
def test_2_symlink_and_foreign_file_are_never_written_through(tmp_path):
    victim = tmp_path / "victim.txt"
    victim.write_text("keep me")
    target = os.path.join(bpy.app.tempdir, "linked_marbles.wav")
    if os.path.lexists(target):
        os.remove(target)
    os.symlink(victim, target)
    try:
        scene, s = new_scene("symlink", audio_mode="SYNTH", pack_audio=False)
        result = builder.generate(scene, s, NOTES, stem="linked")
        assert victim.read_text() == "keep me" and os.path.islink(target)
        assert result.audio_path != target and os.path.isfile(result.audio_path)
        again = builder.generate(scene, s, NOTES, stem="linked")  # its own file is reused
        assert again.audio_path == result.audio_path
    finally:
        os.remove(target)


def test_2_write_wav_replaces_a_symlink_instead_of_following_it(tmp_path):
    victim = tmp_path / "victim.bin"
    victim.write_bytes(b"x" * 10)
    link = tmp_path / "out.wav"
    os.symlink(victim, link)
    synth.write_wav(str(link), synth.render([Note(0, 0.1, 60)], reverb=0.0), 48000)
    assert victim.read_bytes() == b"x" * 10 and not os.path.islink(link)


def test_2_long_names_are_truncated():
    scene, _s = new_scene("long name")
    path = builder.audio_output_path(scene, "x" * 400, pack=True)
    try:
        assert len(os.path.basename(path)) < 120
    finally:
        os.remove(path)


# #3 unsaved video output ------------------------------------------------------


def test_3_unsaved_video_output_is_an_absolute_writable_folder():
    assert not bpy.data.is_saved
    path = operators.video_output_path()
    assert not path.startswith("//") and os.path.isdir(os.path.dirname(path))


# #4 tunnelling ------------------------------------------------------------------


@pytest.mark.parametrize("kind", ["SPIRAL", "PIANO", "ARC", "LINE"])
def test_4_bounce_hops_always_leave_upward(kind):
    descending = [Note(i * 0.15, i * 0.15 + 0.1, 96 - 3 * i, 90) for i in range(20)]
    lay = build_layout({n.pitch for n in descending}, LayoutParams(kind=kind))
    plan = physics.plan_marbles(descending, lay, physics.PhysicsParams(mode="BOUNCE"))
    for life in plan.lives:
        for arc in life.arcs[1:]:  # every arc that starts on a key
            assert arc.v0[2] >= 0.3 - 1e-9


# #6 clearing ----------------------------------------------------------------------


def test_6_clear_removes_the_stage_world_when_there_was_none():
    scene, s = new_scene("no world", stage=True)
    scene.world = None
    builder.generate(scene, s, NOTES)
    assert scene.world is not None and scene.world.get(TAG)
    builder.clear_generated(scene)
    assert scene.world is None


@needs_audio
def test_6_user_strips_with_similar_names_survive(tmp_path):
    wav = tmp_path / "mine.wav"
    synth.write_wav(str(wav), synth.render([Note(0, 0.1, 60)], reverb=0.0), 48000)
    scene, s = new_scene("strips", audio_mode="SYNTH")
    scene.sequence_editor_create()
    builder._strips(scene).new_sound("MM Audio (my own)", str(wav), 5, 1)
    builder.generate(scene, s, NOTES)
    builder.clear_generated(scene)
    assert [st.name for st in builder._strips(scene)] == ["MM Audio (my own)"]


# #7 failed generation ----------------------------------------------------------


def test_7_failed_generation_removes_the_new_scene(monkeypatch):
    s = bpy.context.scene.marble_music
    s.source, s.new_scene, s.audio_mode = "DEMO", True, "NONE"
    origin = bpy.context.scene
    scenes = len(bpy.data.scenes)

    def boom(*args, **kwargs):
        raise RuntimeError("simulated failure")

    monkeypatch.setattr(builder, "generate", boom)
    with pytest.raises(RuntimeError):
        bpy.ops.marble_music.generate()
    assert len(bpy.data.scenes) == scenes and bpy.context.scene == origin


# #8 motion blur on pooled marbles ---------------------------------------------


def test_8_pooled_marbles_move_to_the_next_spawn_while_hidden():
    scene, s = new_scene("pool", mode="PIPES")
    builder.generate(scene, s, NOTES)
    lay = build_layout({n.pitch for n in NOTES}, builder.layout_params(s))
    plan = physics.plan_marbles(NOTES, lay, builder.physics_params(s))
    tmap = TimeMap(1 + math.ceil(max(0.5, -plan.start + 0.5) * 60), 60.0)
    owners, _ = builder.assign_pool(plan.lives, tmap)
    root = next(c for c in scene.collection.children if c.get(TAG))
    marbles = {o["mm_index"]: o for o in root.all_objects if "mm_index" in o}
    seen, checked = set(), 0
    for life, owner in zip(plan.lives, owners):
        if owner in seen:  # a later life of a pooled marble
            obj = marbles[owner]
            frame = tmap.frame(life.spawn) - 0.5  # inside a centred half-frame shutter
            for axis in range(3):
                fc = animation.find_fcurve(obj, "location", axis)
                assert fc.evaluate(frame) == pytest.approx(life.arcs[0].p0[axis], abs=1e-5)
            assert animation.find_fcurve(obj, "scale", 0).evaluate(frame) == 0.0
            checked += 1
        seen.add(owner)
    assert checked > 10


# #10 edge cases ------------------------------------------------------------------


def test_10_guards():
    assert builder.key_colors([], "RAINBOW") == {}
    assert animation.arc_keys([], 0, TimeMap(1, 60.0)) == ([], [], [], [], [])
    with pytest.raises(ValueError):
        synth.render([Note(0, 1, 60)], sample_rate=0)
    with pytest.raises(ValueError):
        synth.render([Note(0, 1, 60)], tail=-1)
    lay = build_layout([60])
    prm = physics.PhysicsParams(restitution=0.0, min_bounce_speed=0.0)
    arc = physics.exit_arc((0, 0, 0.1), 0.0, (0, 0, 0.0), lay.keys[60], lay, prm)
    assert arc.duration > 0 and math.isfinite(arc.v0[1])
    mat = bpy.data.materials.new("no output")
    if bpy.app.version < (5, 0, 0):
        mat.use_nodes = True
    for node in list(mat.node_tree.nodes):
        mat.node_tree.nodes.remove(node)
    assert materials._principled(mat).bl_idname == "ShaderNodeBsdfPrincipled"
