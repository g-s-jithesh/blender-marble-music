# SPDX-License-Identifier: GPL-3.0-or-later
"""Add-on settings, stored per scene as ``scene.marble_music``."""

from __future__ import annotations

import bpy
from bpy.props import (
    BoolProperty,
    CollectionProperty,
    EnumProperty,
    FloatProperty,
    FloatVectorProperty,
    IntProperty,
    PointerProperty,
    StringProperty,
)

from . import styles, synth

LAYOUTS = [
    ("PIANO", "Marimba", "Two rows like a real marimba: naturals in front, raised sharps and flats behind"),
    ("LINE", "Xylophone Row", "Every note in one straight row, low to high"),
    ("ARC", "Arc", "Keys on an arc around the launcher, open towards the camera"),
    ("SPIRAL", "Spiral", "Keys climbing a spiral staircase, higher notes higher up"),
]
MODES = [
    ("PIPES", "Pipe Launchers", "Every key has its own pipe that fires a marble onto it"),
    ("CANNON", "Central Cannon", "One launcher fires every marble"),
    ("DROP", "Marble Rain", "Marbles fall from above onto the keys"),
    ("BOUNCE", "Bounce Chain", "Marbles hop from key to key, playing note after note"),
]
COLORS = [
    ("RAINBOW", "Rainbow", "Low notes red through to high notes violet"),
    ("PITCH_CLASS", "Note Name", "Every C shares a colour, every D another, and so on"),
    ("TRACK", "Track", "Colour by the MIDI track that plays the key most"),
    ("SINGLE", "Single Colour", "One colour for every key"),
]
BALLS = [
    ("CHROME", "Chrome", "Mirror-polished steel marbles"),
    ("GLASS", "Glass", "Clear glass marbles"),
    ("NOTE", "Note Colour", "Marbles take the colour of the key they strike"),
]
CAMERAS = [
    ("ORBIT", "Moving", "Camera swings gently around the instrument (Glass Keys: slow push-in; "
                        "Ladder: follows the marble with a slow swing)"),
    ("STATIC", "Static", "Fixed camera (Ladder: follows the marble without swinging)"),
    ("NONE", "None", "Do not create a camera"),
]
LADDER_SHAPES = [
    ("ZIGZAG", "Zigzag Ladder", "Platforms alternate left and right, so the marble zigzags straight down "
                                "(fast runs skip sideways instead: turning needs time)"),
    ("STAIRS", "Switchback Stairs", "The marble skips down a staircase and turns back at the sides"),
    ("ONE_WAY_STAIRS", "One-Way Stairs", "The marble bounces continuously down a one-way left-to-right "
                                         "staircase without turning back, leaving open space above"),
]
FPS = [
    ("60", "60 fps", "Smooth fast marbles"),
    ("30", "30 fps", "Half the render time"),
    ("24", "24 fps", "Film rate"),
    ("KEEP", "Scene Rate", "Keep the scene's frame rate"),
]
AUDIO = [
    ("SYNTH", "Synthesize", "Render a mallet-instrument audio track from the notes"),
    ("FILE", "Audio File", "Use your own recording of the song"),
    ("NONE", "None", "No sound"),
]
SOURCES = [
    ("MIDI", "MIDI File", "Animate a .mid file"),
    ("DEMO", "Demo Song", "Bach: Prelude in C major, BWV 846 (opening)"),
]
TIMBRE_ITEMS = [(key, t.label, f"{t.label} timbre") for key, t in synth.TIMBRES.items()]
STYLE_ITEMS = [(st.id, st.label, st.description) for st in styles.STYLES.values()]


def _style_changed(self, context):
    """Picking a different style applies its preset (sizes, marble mode, camera...)."""
    if self.style_applied == self.style:  # re-picking the current style keeps the user's tweaks
        return
    self.style_applied = self.style
    for name, value in styles.get(self.style).preset.items():
        setattr(self, name, value)


class MM_TrackItem(bpy.types.PropertyGroup):
    index: IntProperty()
    label: StringProperty()
    notes: IntProperty()
    drums: BoolProperty()
    use: BoolProperty(name="Use", default=True, description="Animate this track")


def _drums_changed(self, context):
    for item in self.tracks:
        if item.drums:
            item.use = self.include_drums


class MM_Settings(bpy.types.PropertyGroup):
    style: EnumProperty(name="Style", items=STYLE_ITEMS, default="CLASSIC", update=_style_changed,
                        description="Look of the whole scene; picking one applies its recommended settings")
    style_applied: StringProperty(default="CLASSIC", options={"HIDDEN"},
                                  description="Style whose preset was last applied")

    # Source -------------------------------------------------------------
    source: EnumProperty(name="Source", items=SOURCES, default="MIDI")
    midi_path: StringProperty(name="MIDI File", subtype="FILE_PATH", description="Standard MIDI file (.mid)")
    tracks: CollectionProperty(type=MM_TrackItem)
    track_index: IntProperty()
    loaded_path: StringProperty(description="File the track list was read from")
    midi_duration: FloatProperty()
    include_drums: BoolProperty(
        name="Drum Channel", default=False, update=_drums_changed,
        description="Animate General MIDI percussion (channel 10): ticks drum tracks and keeps drum notes "
                    "inside mixed tracks",
    )
    time_start: FloatProperty(name="Start", default=0.0, min=0.0, unit="TIME_ABSOLUTE",
                              description="Song time to start from")
    time_end: FloatProperty(name="End", default=0.0, min=0.0, unit="TIME_ABSOLUTE",
                            description="Song time to stop at (0 = until the end)")
    speed: FloatProperty(name="Speed", default=1.0, min=0.1, max=4.0, description="Tempo multiplier")
    transpose: IntProperty(name="Transpose", default=0, min=-48, max=48, description="Shift every note by semitones")

    # Instrument ---------------------------------------------------------
    layout: EnumProperty(name="Layout", items=LAYOUTS, default="PIANO")
    full_range: BoolProperty(name="Full Range", default=True,
                             description="Also build keys for unplayed notes inside the song's range")
    key_width: FloatProperty(name="Key Width", default=0.22, min=0.05, max=1.0, unit="LENGTH")
    key_gap: FloatProperty(name="Key Gap", default=0.05, min=0.0, max=0.5, unit="LENGTH")
    key_length: FloatProperty(name="Key Length", default=1.0, min=0.2, max=4.0, unit="LENGTH",
                              description="Length of the lowest key; higher keys get shorter "
                                          "(Glass Keys: every plate)")
    resonators: BoolProperty(name="Resonator Tubes", default=True)
    show_frame: BoolProperty(name="Frame", default=True, description="Rails and legs (Marimba and Row layouts)")
    color_mode: EnumProperty(name="Colours", items=COLORS, default="RAINBOW")
    key_color: FloatVectorProperty(name="Colour", subtype="COLOR", size=3, min=0.0, max=1.0,
                                   default=(0.15, 0.55, 1.0))

    # Marbles ------------------------------------------------------------
    mode: EnumProperty(name="Marbles", items=MODES, default="PIPES")
    flight_time: FloatProperty(name="Flight Time", default=0.9, min=0.2, max=4.0, unit="TIME_ABSOLUTE",
                               description="Seconds from launch to strike")
    drop_height: FloatProperty(name="Drop Height", default=2.6, min=0.3, max=30.0, unit="LENGTH")
    drop_from_frame_top: BoolProperty(name="Drop From Above Frame", default=True,
                                      description="Glass Keys: marbles start just above the top of the camera "
                                                  "frame (otherwise Drop Height is used)")
    gravity: FloatProperty(name="Gravity", default=9.81, min=0.5, max=50.0, unit="ACCELERATION")
    ball_radius: FloatProperty(name="Marble Size", default=0.085, min=0.01, max=0.5, unit="LENGTH")
    restitution: FloatProperty(name="Bounciness", default=0.6, min=0.0, max=1.0,
                               description="How high a marble bounces off its last key before falling away "
                                           "(Ladder: the preferred bounciness of the platforms)")
    ladder_shape: EnumProperty(name="Shape", items=LADDER_SHAPES, default="ZIGZAG",
                               description="Ladder: how the platforms are arranged")
    ladder_merge: FloatProperty(name="Chord Window", default=0.06, min=0.02, max=0.12, unit="TIME_ABSOLUTE",
                                description="Ladder: notes this close together share one bounce (they still "
                                            "sound at their own times)")
    min_gap: FloatProperty(name="Shortest Hop", default=0.12, min=0.05, max=2.0, unit="TIME_ABSOLUTE",
                           description="Bounce Chain: notes closer than this go to another marble")
    max_gap: FloatProperty(name="Longest Hop", default=1.5, min=0.2, max=8.0, unit="TIME_ABSOLUTE",
                           description="Bounce Chain: after a longer pause the marble leaves")
    ball_style: EnumProperty(name="Material", items=BALLS, default="CHROME")

    # Look ---------------------------------------------------------------
    glow_strength: FloatProperty(name="Glow", default=12.0, min=0.0, max=200.0,
                                 description="Brightness of a key when struck")
    glow_decay: FloatProperty(name="Glow Fade", default=0.35, min=0.04, max=3.0, unit="TIME_ABSOLUTE")
    key_bounce: FloatProperty(name="Key Wobble", default=0.02, min=0.0, max=0.2, unit="LENGTH",
                              description="How far a key dips when struck")
    stage: BoolProperty(name="Stage and Lights", default=True)
    camera_mode: EnumProperty(name="Camera", items=CAMERAS, default="ORBIT")
    bloom: BoolProperty(name="Bloom", default=True, description="Glare around glowing keys (compositor)")
    fps: EnumProperty(name="Frame Rate", items=FPS, default="60")
    new_scene: BoolProperty(name="Build in New Scene", default=True,
                            description="Create a separate scene instead of adding to the current one")
    viewport_preview: BoolProperty(name="Preview in Viewport", default=True,
                                   description="Switch the 3D view to the camera in rendered shading")

    # Sound --------------------------------------------------------------
    audio_mode: EnumProperty(name="Sound", items=AUDIO, default="SYNTH")
    timbre: EnumProperty(name="Instrument", items=TIMBRE_ITEMS, default="MARIMBA")
    reverb: FloatProperty(name="Reverb", default=0.25, min=0.0, max=1.0, subtype="FACTOR")
    volume: FloatProperty(name="Volume", default=0.9, min=0.0, max=1.0, subtype="FACTOR")
    pack_audio: BoolProperty(name="Pack Audio", default=True, description="Store the audio inside the .blend file")
    audio_file: StringProperty(name="Audio File", subtype="FILE_PATH")
    audio_offset: FloatProperty(name="Offset", default=0.0, unit="TIME_ABSOLUTE",
                                description="Shift the audio file (seconds, positive = later)")


def copy_settings(src, dst) -> None:
    """Copy every setting (including the track list) from one scene to another."""
    dst.style = src.style  # first: its update applies a preset the copies below then override
    dst.style_applied = src.style_applied
    for prop in src.bl_rna.properties:
        name = prop.identifier
        if name in ("rna_type", "name", "tracks", "style", "style_applied") or prop.is_readonly:
            continue
        setattr(dst, name, getattr(src, name))
    dst.tracks.clear()
    for item in src.tracks:
        new = dst.tracks.add()
        for name in ("index", "label", "notes", "drums", "use"):
            setattr(new, name, getattr(item, name))


CLASSES = (MM_TrackItem, MM_Settings)


def register():
    for cls in CLASSES:
        bpy.utils.register_class(cls)
    bpy.types.Scene.marble_music = PointerProperty(type=MM_Settings)


def unregister():
    del bpy.types.Scene.marble_music
    for cls in reversed(CLASSES):
        bpy.utils.unregister_class(cls)
