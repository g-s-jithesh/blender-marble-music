# SPDX-License-Identifier: GPL-3.0-or-later
"""Operators: load a MIDI file, generate the scene, clear it, set up video output."""

from __future__ import annotations

import os
import traceback
from collections import OrderedDict

import bpy

from . import builder, demo, midi, props

SCENE_TAG = "mm_scene"
_MIDI_CACHE = OrderedDict()  # absolute path -> ((mtime_ns, size), MidiData), least recently used first
_MIDI_CACHE_SIZE = 4


def load_midi(path: str) -> midi.MidiData:
    stat = os.stat(path)
    stamp = (stat.st_mtime_ns, stat.st_size)
    cached = _MIDI_CACHE.get(path)
    if cached and cached[0] == stamp:
        _MIDI_CACHE.move_to_end(path)
        return cached[1]
    data = midi.read_midi(path)
    _MIDI_CACHE[path] = (stamp, data)
    _MIDI_CACHE.move_to_end(path)
    while len(_MIDI_CACHE) > _MIDI_CACHE_SIZE:
        _MIDI_CACHE.popitem(last=False)
    return data


def refresh_tracks(settings, data: midi.MidiData, path: str) -> None:
    settings.tracks.clear()
    for track in data.tracks:
        if not track.notes:
            continue
        item = settings.tracks.add()
        item.index = track.index
        item.label = track.label() + ("  [drums]" if track.is_drum else "")
        item.notes = len(track.notes)
        item.drums = track.is_drum
        item.use = (not track.is_drum) or settings.include_drums
    settings.track_index = 0
    settings.loaded_path = path
    settings.midi_duration = data.duration


def gather_notes(settings):
    """Notes to animate for the current settings, and a name stem for files."""
    if settings.source == "DEMO":
        base, tracks, drum_tracks, stem = demo.bach_prelude(), None, set(), "bach_prelude"
    else:
        if not settings.midi_path:
            raise ValueError("Choose a MIDI file first, or switch the source to Demo Song")
        path = bpy.path.abspath(settings.midi_path)
        if not os.path.isfile(path):
            raise ValueError(f"MIDI file not found: {path}")
        data = load_midi(path)
        if settings.loaded_path != path or not len(settings.tracks):
            refresh_tracks(settings, data, path)
        tracks = {item.index for item in settings.tracks if item.use}
        if not tracks:
            raise ValueError("No tracks are ticked in the track list")
        drum_tracks = {item.index for item in settings.tracks if item.use and item.drums}
        base = data.all_notes()
        stem = os.path.splitext(os.path.basename(path))[0]
    keep = [n for n in base if n.channel != midi.DRUM_CHANNEL or settings.include_drums or n.track in drum_tracks]
    end = settings.time_end if settings.time_end > settings.time_start else None
    notes = midi.select_notes(
        keep,
        tracks=tracks,
        include_drums=True,
        start=settings.time_start,
        end=end,
        transpose=settings.transpose,
        speed=settings.speed,
    )
    return notes, stem


def preview_in_viewport(context, scene) -> None:
    screen = getattr(context, "screen", None)
    if screen is None:
        return
    for area in screen.areas:
        if area.type != "VIEW_3D":
            continue
        space = area.spaces.active
        space.shading.type = "RENDERED"  # real stage lights and glow (Material Preview uses a studio HDRI)
        if hasattr(space.shading, "use_compositor"):
            space.shading.use_compositor = "CAMERA"
        if scene.camera is not None and space.region_3d is not None:
            space.region_3d.view_perspective = "CAMERA"
        area.tag_redraw()


class MM_OT_load_midi(bpy.types.Operator):
    bl_idname = "marble_music.load_midi"
    bl_label = "Load MIDI"
    bl_description = "Read the MIDI file and list its tracks"
    bl_options = {"REGISTER", "UNDO"}

    def execute(self, context):
        settings = context.scene.marble_music
        path = bpy.path.abspath(settings.midi_path)
        if not settings.midi_path or not os.path.isfile(path):
            self.report({"ERROR"}, "Choose an existing MIDI file first")
            return {"CANCELLED"}
        try:
            data = load_midi(path)
        except (OSError, midi.MidiError) as exc:
            self.report({"ERROR"}, f"Could not read {os.path.basename(path)}: {exc}")
            return {"CANCELLED"}
        refresh_tracks(settings, data, path)
        self.report({"INFO"}, f"{len(settings.tracks)} tracks, {data.note_count} notes, {data.duration:.1f} s")
        return {"FINISHED"}


class MM_OT_generate(bpy.types.Operator):
    bl_idname = "marble_music.generate"
    bl_label = "Generate Marble Music"
    bl_description = "Build the instrument, marbles, camera and sound from the notes"
    bl_options = {"REGISTER", "UNDO"}

    def execute(self, context):
        source = context.scene
        settings = source.marble_music
        try:
            notes, stem = gather_notes(settings)
        except (ValueError, OSError, midi.MidiError) as exc:
            self.report({"ERROR"}, str(exc))
            return {"CANCELLED"}
        if not notes:
            self.report({"ERROR"}, "No notes in the selected tracks and time range")
            return {"CANCELLED"}

        scene = source
        if settings.new_scene and not source.get(SCENE_TAG):
            scene = bpy.data.scenes.new(f"Marble Music - {stem}")
            scene[SCENE_TAG] = True
            props.copy_settings(settings, scene.marble_music)
            if context.window is not None:
                context.window.scene = scene

        wm = context.window_manager
        wm.progress_begin(0, 100)
        try:
            result = builder.generate(scene, scene.marble_music, notes, stem=stem,
                                      progress=lambda f: wm.progress_update(int(100 * f)))
        except Exception as exc:  # report instead of leaving a half-built scene unexplained
            traceback.print_exc()
            if scene is not source:  # drop the scene this run created
                if context.window is not None:
                    context.window.scene = source
                bpy.data.scenes.remove(scene)
            self.report({"ERROR"}, f"Generation failed: {exc}")
            return {"CANCELLED"}
        finally:
            wm.progress_end()

        if scene.marble_music.viewport_preview:
            preview_in_viewport(context, scene)
        for warning in result.warnings:
            self.report({"WARNING"}, warning)
        marbles = ("1 marble" if result.marbles == 1 else
                   f"{result.marbles} marbles ({result.marble_objects} objects)")
        self.report(
            {"INFO"},
            f"{result.notes} notes, {marbles}, frames {result.frame_start}-{result.frame_end}, "
            f"built in {result.seconds:.1f} s",
        )
        return {"FINISHED"}


class MM_OT_clear(bpy.types.Operator):
    bl_idname = "marble_music.clear"
    bl_label = "Clear"
    bl_description = "Remove everything Marble Music generated in this scene"
    bl_options = {"REGISTER", "UNDO"}

    def execute(self, context):
        removed = builder.clear_generated(context.scene)
        self.report({"INFO"}, f"Removed {removed} generated objects")
        return {"FINISHED"}


class MM_OT_video_output(bpy.types.Operator):
    bl_idname = "marble_music.video_output"
    bl_label = "Set Up MP4 Output"
    bl_description = "Render the animation to an H.264 MP4 file with AAC audio, next to the .blend file"
    bl_options = {"REGISTER", "UNDO"}

    def execute(self, context):
        scene = context.scene
        render = scene.render
        try:
            settings = render.image_settings
            if hasattr(settings, "media_type"):
                settings.media_type = "VIDEO"
            settings.file_format = "FFMPEG"
            ffmpeg = render.ffmpeg
            ffmpeg.format = "MPEG4"
            ffmpeg.codec = "H264"
            ffmpeg.constant_rate_factor = "HIGH"
            ffmpeg.audio_codec = "AAC"
            ffmpeg.audio_bitrate = 192
            render.filepath = video_output_path()
        except (AttributeError, TypeError) as exc:
            self.report({"ERROR"}, f"Could not set video output: {exc}")
            return {"CANCELLED"}
        where = "next to the .blend file" if bpy.data.is_saved else f"to {os.path.dirname(render.filepath)}"
        self.report({"INFO"}, f"Output set to MP4 (H.264 + AAC) {where}. Render > Render Animation to export")
        return {"FINISHED"}


def video_output_path() -> str:
    """Next to the .blend file; for an unsaved file, the user's Videos folder (or home)."""
    if bpy.data.is_saved:
        return "//marble_music_"
    home = os.path.expanduser("~")
    videos = os.path.join(home, "Videos")
    return os.path.join(videos if os.path.isdir(videos) else home, "marble_music_")


CLASSES = (MM_OT_load_midi, MM_OT_generate, MM_OT_clear, MM_OT_video_output)


def register():
    for cls in CLASSES:
        bpy.utils.register_class(cls)


def unregister():
    _MIDI_CACHE.clear()
    for cls in reversed(CLASSES):
        bpy.utils.unregister_class(cls)
