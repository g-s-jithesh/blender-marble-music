# SPDX-License-Identifier: GPL-3.0-or-later
"""Sidebar panel: 3D Viewport > N > Marble Music."""

from __future__ import annotations

import bpy

from . import demo

CATEGORY = "Marble Music"


class MM_UL_tracks(bpy.types.UIList):
    bl_idname = "MM_UL_tracks"

    def draw_item(self, context, layout, data, item, icon, active_data, active_propname, index=0):
        row = layout.row(align=True)
        row.prop(item, "use", text="")
        row.label(text=item.label, icon="SOUND")


class _Panel:
    bl_space_type = "VIEW_3D"
    bl_region_type = "UI"
    bl_category = CATEGORY


class MM_PT_main(_Panel, bpy.types.Panel):
    bl_idname = "MM_PT_main"
    bl_label = "Marble Music"

    def draw(self, context):
        s = context.scene.marble_music
        layout = self.layout
        layout.prop(s, "style")
        layout.row().prop(s, "source", expand=True)
        if s.source == "MIDI":
            layout.prop(s, "midi_path", text="")
            layout.operator("marble_music.load_midi", icon="FILE_REFRESH")
            if len(s.tracks):
                layout.template_list("MM_UL_tracks", "", s, "tracks", s, "track_index", rows=3)
                layout.label(text=f"Length {s.midi_duration:.1f} s", icon="TIME")
        else:
            layout.label(text=demo.TITLE, icon="SOUND")

        col = layout.column()
        col.scale_y = 1.6
        col.operator("marble_music.generate", icon="PLAY")
        row = layout.row(align=True)
        row.operator("marble_music.clear", icon="TRASH")
        row.operator("marble_music.video_output", text="MP4 Output", icon="RENDER_ANIMATION")
        if not context.scene.get("mm_scene"):
            layout.prop(s, "new_scene")


class _SubPanel(_Panel):
    bl_parent_id = "MM_PT_main"

    def setup(self, context):
        layout = self.layout
        layout.use_property_split = True
        layout.use_property_decorate = False
        return layout, context.scene.marble_music


class MM_PT_song(_SubPanel, bpy.types.Panel):
    bl_idname = "MM_PT_song"
    bl_label = "Song"
    bl_options = {"DEFAULT_CLOSED"}

    def draw(self, context):
        layout, s = self.setup(context)
        col = layout.column(align=True)
        col.prop(s, "time_start")
        col.prop(s, "time_end")
        layout.prop(s, "speed")
        layout.prop(s, "transpose")
        if s.source == "MIDI":
            layout.prop(s, "include_drums")


class MM_PT_instrument(_SubPanel, bpy.types.Panel):
    bl_idname = "MM_PT_instrument"
    bl_label = "Instrument"

    def draw(self, context):
        layout, s = self.setup(context)
        glass = s.style == "GLASS_KEYS"
        if s.style == "LADDER":
            layout.label(text="A platform wherever the marble lands", icon="INFO")
            layout.prop(s, "ladder_shape")
            layout.prop(s, "color_mode")
            if s.color_mode == "SINGLE":
                layout.prop(s, "key_color")
            return
        if glass:
            layout.label(text="Smoked-glass plates on a wall", icon="INFO")
        else:
            layout.prop(s, "layout")
        layout.prop(s, "color_mode")
        if s.color_mode == "SINGLE":
            layout.prop(s, "key_color")
        col = layout.column(align=True)
        col.prop(s, "key_width")
        col.prop(s, "key_gap")
        col.prop(s, "key_length")
        layout.prop(s, "full_range")
        if not glass:
            layout.prop(s, "resonators")
            if s.layout in ("PIANO", "LINE"):
                layout.prop(s, "show_frame")


class MM_PT_marbles(_SubPanel, bpy.types.Panel):
    bl_idname = "MM_PT_marbles"
    bl_label = "Marbles"

    def draw(self, context):
        layout, s = self.setup(context)
        glass = s.style == "GLASS_KEYS"
        if s.style == "LADDER":
            layout.label(text="One marble plays every note", icon="INFO")
            layout.prop(s, "ball_style")
            layout.prop(s, "ball_radius")
            layout.prop(s, "restitution")
            layout.prop(s, "gravity")
            layout.prop(s, "ladder_merge")
            return
        layout.prop(s, "mode")
        if glass and s.mode in ("PIPES", "CANNON"):
            layout.label(text="The wall leaves no room: uses Marble Rain", icon="ERROR")
        if s.mode in ("PIPES", "CANNON") and not glass:
            layout.prop(s, "flight_time")
        else:
            if glass:
                layout.prop(s, "drop_from_frame_top")
            if not (glass and s.drop_from_frame_top):
                layout.prop(s, "drop_height")
        if s.mode == "BOUNCE":
            col = layout.column(align=True)
            col.prop(s, "min_gap")
            col.prop(s, "max_gap")
        layout.prop(s, "ball_style")
        layout.prop(s, "ball_radius")
        layout.prop(s, "restitution")
        layout.prop(s, "gravity")


class MM_PT_look(_SubPanel, bpy.types.Panel):
    bl_idname = "MM_PT_look"
    bl_label = "Look"
    bl_options = {"DEFAULT_CLOSED"}

    def draw(self, context):
        layout, s = self.setup(context)
        layout.prop(s, "glow_strength")
        layout.prop(s, "glow_decay")
        layout.prop(s, "key_bounce")
        layout.prop(s, "camera_mode")
        if s.style == "LADDER" and s.camera_mode != "NONE":
            layout.label(text="The camera follows the marble", icon="INFO")
        layout.prop(s, "fps")
        layout.prop(s, "stage")
        layout.prop(s, "bloom")
        layout.prop(s, "viewport_preview")


class MM_PT_sound(_SubPanel, bpy.types.Panel):
    bl_idname = "MM_PT_sound"
    bl_label = "Sound"
    bl_options = {"DEFAULT_CLOSED"}

    def draw(self, context):
        layout, s = self.setup(context)
        layout.prop(s, "audio_mode")
        if s.audio_mode == "SYNTH":
            layout.prop(s, "timbre")
            layout.prop(s, "reverb")
            layout.prop(s, "volume")
            layout.prop(s, "pack_audio")
        elif s.audio_mode == "FILE":
            layout.prop(s, "audio_file")
            layout.prop(s, "audio_offset")


CLASSES = (MM_UL_tracks, MM_PT_main, MM_PT_song, MM_PT_instrument, MM_PT_marbles, MM_PT_look, MM_PT_sound)


def register():
    for cls in CLASSES:
        bpy.utils.register_class(cls)


def unregister():
    for cls in reversed(CLASSES):
        bpy.utils.unregister_class(cls)
