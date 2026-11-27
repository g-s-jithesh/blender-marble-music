# SPDX-License-Identifier: GPL-3.0-or-later
"""Visual styles ("tracks") for Marble Music.

A style decides the instrument, the scenery around it, how the camera frames
it and which marble modes make sense, and carries a preset of settings that
is applied when the style is picked in the panel. Physics, keyframing and
audio are shared by every style.

Adding a style: add a ``Style`` here, then (if it needs new scenery) a
``build_<id>_scenery`` branch in ``builder.py``.

Pure Python (no ``bpy``).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional

ALL_MODES = ("PIPES", "CANNON", "DROP", "BOUNCE")
MODE_LABELS = {"PIPES": "Pipe Launchers", "CANNON": "Central Cannon", "DROP": "Marble Rain", "BOUNCE": "Bounce Chain"}


@dataclass(frozen=True)
class Style:
    id: str
    label: str
    description: str
    layout: Optional[str] = None  # forced layout kind; None = the user's choice
    layout_overrides: dict = field(default_factory=dict)  # LayoutParams fields
    modes: tuple = ALL_MODES  # marble modes this style supports; the first is the fallback
    preset: dict = field(default_factory=dict)  # settings applied when the style is picked


CLASSIC = Style(
    id="CLASSIC",
    label="Classic Marimba",
    description="Rainbow marimba, xylophone, arc or spiral, with pipes, a cannon, marble rain or bounce chains",
    preset=dict(
        layout="PIANO", key_width=0.22, key_gap=0.05, key_length=1.0, mode="PIPES",
        camera_mode="ORBIT", key_bounce=0.02, ball_style="CHROME", glow_strength=12.0, ball_radius=0.085,
    ),
)

GLASS_KEYS = Style(
    id="GLASS_KEYS",
    label="The Track (Glass Keys)",
    description="A straight row of thin smoked-glass plates cantilevered from a wall on dark metal pins; "
                "marbles drop from above",
    layout="LINE",
    layout_overrides=dict(min_length_ratio=1.0, thickness=0.024, floor_depth=6.0),
    modes=("DROP", "BOUNCE"),
    preset=dict(
        key_width=0.34, key_gap=0.035, key_length=0.9, mode="DROP", camera_mode="STATIC",
        key_bounce=0.006, ball_style="CHROME", glow_strength=9.0, full_range=True, ball_radius=0.115,
    ),
)

LADDER = Style(
    id="LADDER",
    label="The Ladder (One Marble)",
    description="One marble plays the whole song, bouncing down a ladder of platforms placed where it lands, "
                "with true bounce physics; the camera follows it down",
    modes=("DROP",),  # no marble modes: a single marble does everything
    preset=dict(
        camera_mode="ORBIT", key_bounce=0.004, ball_style="CHROME", glow_strength=6.0, ball_radius=0.03,
        restitution=0.6, gravity=9.81,
    ),
)

STYLES = {style.id: style for style in (CLASSIC, GLASS_KEYS, LADDER)}


def get(style_id: Optional[str]) -> Style:
    return STYLES.get(style_id or "CLASSIC", CLASSIC)


# Glass Keys geometry (metres)
GLASS_WALL_GAP = 0.04  # gap between the wall and a plate's back edge, spanned by the pins
GLASS_PIN_RADIUS = 0.009
GLASS_PIN_INSET = 0.05  # how far the pins reach into a plate
GLASS_ROW_NDC_Y = -0.25  # where the row sits in frame (-1 bottom, +1 top): the lower-middle third
GLASS_ELEVATION_DEG = 26.0  # camera looks down enough to see the plates as tiles
GLASS_LENS = 50.0
GLASS_PUSH_IN = (0.06, -0.02)  # "Moving" camera: start 6% farther back, end 2% closer
GLASS_MAX_FLEX = 0.05  # radians: plates flex about their pins; keeps the pin ends inside the glass
GLASS_FALL_TIME = 60.0  # seconds a struck marble may fall: long enough to leave the frame at low gravity

# Ladder geometry, in marble radii (a 3 cm marble: platforms 16 x 10 x 1.6 cm, a 72 cm wide view)
LADDER_PLATFORM = dict(platform_width=16 / 3, platform_min_width=2.0, platform_thickness=1.6 / 3,
                       platform_depth=10 / 3, step=14 / 3, column=80 / 3)
LADDER_WALL_GAP = 1.2  # wall this far behind the platforms' back edges, spanned by a rod each
LADDER_ROD_RADIUS = 0.1
LADDER_VIEW_SIZE = 24.0  # the frame's shorter side, at the ladder
LADDER_REACH = (0.55, 0.45)  # the marble never strays further from the frame centre (fraction of half size)
LADDER_LENS = 50.0
LADDER_ELEVATION_DEG = 8.0  # a little from above and from the side, so platforms read as slabs
LADDER_AZIMUTH_DEG = 14.0
LADDER_SWAY_DEG = 7.0  # "Moving" camera: slow swing around the marble
LADDER_SWAY_PERIOD = 24.0  # seconds
LADDER_SHUTTER = 0.25  # motion blur: the camera tracks the marble, so a full shutter would smear the set


__all__ = ["ALL_MODES", "CLASSIC", "GLASS_KEYS", "LADDER", "MODE_LABELS", "STYLES", "Style", "get"]
