# SPDX-License-Identifier: GPL-3.0-or-later
"""Where each instrument key (bar) sits in the scene.

Pure Python (no ``bpy``). Conventions: Z is up, the camera looks from -Y,
low notes are on the left (-X). Every key's ``center`` is the middle of its
top surface, which is exactly where marbles strike it.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

KINDS = ("PIANO", "LINE", "ARC", "SPIRAL")

# Index of each pitch class among the seven naturals (None for accidentals).
_NATURAL_STEP = (0, None, 1, None, 2, 3, None, 4, None, 5, None, 6)
NOTE_NAMES = ("C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B")


def is_accidental(pitch: int) -> bool:
    return _NATURAL_STEP[pitch % 12] is None


def natural_index(pitch: int) -> int:
    """Position of a natural note counted in white keys from MIDI note 0."""
    octave, pc = divmod(pitch, 12)
    step = _NATURAL_STEP[pc]
    if step is None:
        raise ValueError(f"pitch {pitch} is not a natural")
    return octave * 7 + step


def note_name(pitch: int) -> str:
    return f"{NOTE_NAMES[pitch % 12]}{pitch // 12 - 1}"


@dataclass
class LayoutParams:
    kind: str = "PIANO"
    full_range: bool = True  # also build keys for unplayed notes inside the range
    key_width: float = 0.22
    key_gap: float = 0.05
    key_length: float = 1.0  # length of the lowest key
    min_length_ratio: float = 0.55  # highest key length / lowest key length
    thickness: float = 0.07
    accidental_raise: float = 0.06  # PIANO: accidentals sit higher, like a marimba
    row_gap: float = 0.06  # PIANO: gap between the natural and accidental rows
    launcher_distance: float = 2.6  # how far behind the keys the pipes stand
    launcher_height: float = -0.4  # pipe muzzle height relative to the keys
    cannon_height: float = 0.5
    arc_span: float = math.radians(200.0)
    spiral_turns: float = 0.85  # capped below one turn so no key sits above another
    spiral_rise: float = 0.07  # height gained per key on the spiral
    floor_depth: float = 1.3  # floor distance below the lowest key


@dataclass
class Key:
    pitch: int
    center: tuple  # middle of the top surface: the strike point
    width: float
    length: float  # along the key's local +Y axis
    thickness: float
    yaw: float  # rotation about Z
    exit_dir: tuple  # unit horizontal direction struck marbles leave in
    edge_dist: float  # distance from center to the instrument's outer edge along exit_dir
    accidental: bool
    launcher: tuple  # pipe muzzle that serves this key (PIPES mode)

    def footprint(self) -> list:
        """Corners of the key's top face (counter-clockwise)."""
        c, s = math.cos(self.yaw), math.sin(self.yaw)
        hw, hl = self.width / 2.0, self.length / 2.0
        out = []
        for lx, ly in ((-hw, -hl), (hw, -hl), (hw, hl), (-hw, hl)):
            out.append((self.center[0] + lx * c - ly * s, self.center[1] + lx * s + ly * c, self.center[2]))
        return out

    def contains_xy(self, x: float, y: float, margin: float = 0.0) -> bool:
        """Is the point (x, y) over the key's top face (grown by *margin*)?"""
        dx, dy = x - self.center[0], y - self.center[1]
        c, s = math.cos(self.yaw), math.sin(self.yaw)
        lx = dx * c + dy * s
        ly = -dx * s + dy * c
        return abs(lx) <= self.width / 2.0 + margin and abs(ly) <= self.length / 2.0 + margin


@dataclass
class Layout:
    kind: str
    keys: dict  # pitch -> Key
    cannon: tuple  # muzzle of the central launcher (CANNON mode)
    floor_z: float
    bounds_min: tuple
    bounds_max: tuple
    params: LayoutParams = field(default_factory=LayoutParams)

    @property
    def pitches(self) -> list:
        return sorted(self.keys)

    @property
    def center(self) -> tuple:
        return tuple((a + b) / 2.0 for a, b in zip(self.bounds_min, self.bounds_max))

    @property
    def size(self) -> tuple:
        return tuple(b - a for a, b in zip(self.bounds_min, self.bounds_max))

    @property
    def x_range(self) -> tuple:
        xs = [k.center[0] for k in self.keys.values()]
        return min(xs), max(xs)


def _length_fn(lo: int, hi: int, p: LayoutParams):
    span = max(1, hi - lo)

    def length(pitch: int) -> float:
        f = min(1.0, max(0.0, (pitch - lo) / span))
        return p.key_length * (1.0 - (1.0 - p.min_length_ratio) * f)

    return length


def build_layout(pitches, params: LayoutParams | None = None) -> Layout:
    """Place one key per pitch (or per pitch in the played range)."""
    p = params or LayoutParams()
    used = sorted({int(x) for x in pitches})
    if not used:
        raise ValueError("no pitches to lay out")
    kind = p.kind.upper()
    if kind not in KINDS:
        raise ValueError(f"unknown layout {p.kind!r}")
    lo, hi = used[0], used[-1]
    key_pitches = list(range(lo, hi + 1)) if p.full_range else used
    length = _length_fn(lo, hi, p)
    spacing = p.key_width + p.key_gap

    if kind == "PIANO":
        keys, cannon = _piano(key_pitches, p, length, spacing)
    elif kind == "LINE":
        keys, cannon = _line(key_pitches, p, length, spacing)
    elif kind == "ARC":
        keys, cannon = _ring(key_pitches, p, length, spacing, spiral=False)
    else:
        keys, cannon = _ring(key_pitches, p, length, spacing, spiral=True)

    floor_z = min(k.center[2] for k in keys.values()) - p.thickness - p.floor_depth
    pts = []
    for k in keys.values():
        for corner in k.footprint():
            pts.append(corner)
            pts.append((corner[0], corner[1], corner[2] - k.thickness))
        pts.append(k.launcher)
    pts.append(cannon)
    bmin = tuple(min(pt[i] for pt in pts) for i in range(3))
    bmax = tuple(max(pt[i] for pt in pts) for i in range(3))
    return Layout(kind, keys, cannon, floor_z, bmin, bmax, p)


def _piano(key_pitches, p: LayoutParams, length, spacing):
    """Two rows like a marimba: naturals in front, raised accidentals behind."""

    def x_of(pitch: int) -> float:
        if not is_accidental(pitch):
            return natural_index(pitch) * spacing
        return 0.5 * (x_of(pitch - 1) + x_of(pitch + 1))

    xs = {pitch: x_of(pitch) for pitch in key_pitches}
    x_mid = 0.5 * (min(xs.values()) + max(xs.values()))
    naturals = [q for q in key_pitches if not is_accidental(q)] or key_pitches
    front = -max(length(q) for q in naturals) / 2.0  # y of the front edge

    raw = []
    for pitch in key_pitches:
        acc = is_accidental(pitch)
        ln = length(pitch)
        if acc:
            # Just behind the longer of the two neighbouring naturals.
            neighbour = max(length(pitch - 1), length(pitch + 1))
            y = 0.5 * neighbour + p.row_gap + 0.5 * ln
            z = p.accidental_raise
        else:
            y, z = 0.0, 0.0
        raw.append((pitch, xs[pitch] - x_mid, y, z, ln, acc))
    back = max(y + ln / 2.0 for _, _, y, _, ln, _ in raw)

    keys = {}
    for pitch, x, y, z, ln, acc in raw:
        pipe_y = back + p.launcher_distance + (0.35 if acc else 0.0)
        pipe_z = p.launcher_height + (0.25 if acc else 0.0)
        keys[pitch] = Key(
            pitch=pitch,
            center=(x, y, z),
            width=p.key_width,
            length=ln,
            thickness=p.thickness,
            yaw=0.0,
            exit_dir=(0.0, -1.0, 0.0),
            edge_dist=y - front,
            accidental=acc,
            launcher=(x, pipe_y, pipe_z),
        )
    cannon = (0.0, back + p.launcher_distance + 0.6, p.cannon_height)
    return keys, cannon


def _line(key_pitches, p: LayoutParams, length, spacing):
    """A single chromatic row, like a xylophone laid out note by note."""
    n = len(key_pitches)
    x0 = -(n - 1) * spacing / 2.0
    front = -max(length(q) for q in key_pitches) / 2.0
    back = max(length(q) for q in key_pitches) / 2.0
    keys = {}
    for i, pitch in enumerate(key_pitches):
        x = x0 + i * spacing
        keys[pitch] = Key(
            pitch=pitch,
            center=(x, 0.0, 0.0),
            width=p.key_width,
            length=length(pitch),
            thickness=p.thickness,
            yaw=0.0,
            exit_dir=(0.0, -1.0, 0.0),
            edge_dist=-front,
            accidental=is_accidental(pitch),
            launcher=(x, back + p.launcher_distance, p.launcher_height),
        )
    cannon = (0.0, back + p.launcher_distance + 0.6, p.cannon_height)
    return keys, cannon


def _ring(key_pitches, p: LayoutParams, length, spacing, spiral: bool):
    """Keys on an arc (open towards the camera) or on a rising spiral."""
    n = len(key_pitches)
    max_len = max(length(q) for q in key_pitches)
    if spiral:
        total = 2.0 * math.pi * min(0.92, max(0.1, p.spiral_turns))
    else:
        total = max(math.radians(20.0), min(p.arc_span, math.radians(340.0)))
    dphi = total / (n - 1) if n > 1 else total
    # Radius: keys `spacing` apart at their centres, and not touching at their inner ends.
    radius = max(1.6, spacing / dphi, p.key_width * 1.08 / dphi + max_len / 2.0)

    keys = {}
    zs = []
    for i, pitch in enumerate(key_pitches):
        if spiral:
            phi = -math.pi / 2.0 + i * dphi
            z = i * p.spiral_rise
        else:
            phi = math.pi / 2.0 + total / 2.0 - (i * dphi if n > 1 else total / 2.0)
            z = 0.0
        zs.append(z)
        ln = length(pitch)
        radial = (math.cos(phi), math.sin(phi), 0.0)
        inner = radius - ln / 2.0
        muzzle_r = max(0.45, inner - min(p.launcher_distance, 0.55 * inner))
        keys[pitch] = Key(
            pitch=pitch,
            center=(radius * radial[0], radius * radial[1], z),
            width=p.key_width,
            length=ln,
            thickness=p.thickness,
            yaw=phi - math.pi / 2.0,
            exit_dir=radial,
            edge_dist=ln / 2.0,
            accidental=is_accidental(pitch),
            launcher=(muzzle_r * radial[0], muzzle_r * radial[1], z + p.launcher_height),
        )
    z_mid = 0.5 * (min(zs) + max(zs))
    cannon = (0.0, 0.0, z_mid + p.cannon_height)
    return keys, cannon


__all__ = [
    "KINDS",
    "Key",
    "Layout",
    "LayoutParams",
    "build_layout",
    "is_accidental",
    "natural_index",
    "note_name",
]
