# SPDX-License-Identifier: GPL-3.0-or-later
"""Marble trajectories that strike each key exactly on its note.

Pure Python (no ``bpy``). Every marble moves on ballistic arcs under
constant gravity::

    position(t) = p0 + v0 * (t - t0) + 0.5 * (0, 0, -g) * (t - t0)**2

Because the launch velocity is solved from where the marble starts, where it
must land and how long the flight lasts, the strike time is exact (not
simulated). Animation code turns each arc into two Bezier keyframes whose
handles reproduce the parabola exactly.

Modes
-----
PIPES   every key has its own pipe that fires a marble onto it (Animusic style)
CANNON  one central launcher fires all marbles
DROP    marbles fall from above onto the keys
BOUNCE  marbles hop from key to key, playing consecutive notes
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Optional

from . import vec
from .layout import Key, Layout

MODES = ("PIPES", "CANNON", "DROP", "BOUNCE")


@dataclass
class PhysicsParams:
    mode: str = "PIPES"
    gravity: float = 9.81
    flight_time: float = 0.9  # PIPES / CANNON: seconds from launch to strike
    drop_height: float = 2.6  # DROP / BOUNCE start: height above the key
    drop_drift: float = 0.25  # DROP: sideways drift so marbles fall in on a curve
    ball_radius: float = 0.085
    restitution: float = 0.6  # fraction of vertical speed kept when bouncing off
    min_bounce_speed: float = 1.2  # m/s up after the last strike (scaled with gravity)
    exit_margin: float = 0.12  # extra clearance when leaving the instrument
    min_gap: float = 0.12  # BOUNCE: shortest hop between two notes (s)
    max_gap: float = 1.5  # BOUNCE: longest hop before the marble leaves (s)
    max_hop_speed: float = 12.0  # BOUNCE: horizontal speed limit for a hop (m/s)
    fade_in_launch: float = 0.05  # seconds to grow from nothing at a launcher
    fade_in_drop: float = 0.15  # seconds to grow when appearing in mid-air
    fade_out: float = 0.2  # seconds to shrink before disappearing at the floor
    max_fall_time: float = 10.0  # cap on how long a struck marble keeps falling
    descent_speed: float = 0.5  # m/s: launched marbles must be coming down at least this fast


@dataclass
class Arc:
    """Ballistic flight from (t0, p0) with velocity v0 until t1."""

    t0: float
    t1: float
    p0: tuple
    v0: tuple
    g: float

    @property
    def duration(self) -> float:
        return self.t1 - self.t0

    def position(self, t: float) -> tuple:
        s = t - self.t0
        return (
            self.p0[0] + self.v0[0] * s,
            self.p0[1] + self.v0[1] * s,
            self.p0[2] + self.v0[2] * s - 0.5 * self.g * s * s,
        )

    def velocity(self, t: float) -> tuple:
        s = t - self.t0
        return (self.v0[0], self.v0[1], self.v0[2] - self.g * s)

    @property
    def p1(self) -> tuple:
        return self.position(self.t1)

    @property
    def v1(self) -> tuple:
        return self.velocity(self.t1)


@dataclass
class Hit:
    time: float
    pitch: int
    velocity: int
    life: int = -1  # index into Plan.lives


@dataclass
class Life:
    """One marble from appearing to disappearing: a chain of arcs."""

    arcs: list
    hits: list
    fade_in: float
    fade_out: float
    launcher: Optional[tuple] = None  # ("pipe", pitch) | ("cannon", 0) | None

    @property
    def spawn(self) -> float:
        return self.arcs[0].t0

    @property
    def despawn(self) -> float:
        return self.arcs[-1].t1

    def arc_at(self, t: float) -> Arc:
        for arc in self.arcs:
            if t <= arc.t1:
                return arc
        return self.arcs[-1]

    def position(self, t: float) -> tuple:
        return self.arc_at(t).position(t)


@dataclass
class Plan:
    lives: list
    hits: list
    launches: list  # [(time, launcher)] for launcher recoil / flash animation
    params: PhysicsParams = field(default_factory=PhysicsParams)
    warnings: list = field(default_factory=list)

    @property
    def start(self) -> float:
        return min((life.spawn for life in self.lives), default=0.0)

    @property
    def end(self) -> float:
        return max((life.despawn for life in self.lives), default=0.0)


# --------------------------------------------------------------------------
# Building blocks
# --------------------------------------------------------------------------


def launch_velocity(src: tuple, dst: tuple, flight_time: float, g: float) -> tuple:
    """Velocity that carries a marble from *src* to *dst* in exactly *flight_time*."""
    t = flight_time
    return (
        (dst[0] - src[0]) / t,
        (dst[1] - src[1]) / t,
        (dst[2] - src[2]) / t + 0.5 * g * t,
    )


def strike_point(key: Key, radius: float) -> tuple:
    """Where the marble's centre is when it touches the key."""
    return (key.center[0], key.center[1], key.center[2] + radius)


def min_descent_time(src: tuple, dst: tuple, g: float, speed: float) -> float:
    """Shortest flight time after which a marble arrives at *dst* falling at *speed* or faster.

    Arrival vertical speed is rise/T - g*T/2; requiring it to be <= -speed gives
    g*T^2/2 - speed*T - rise >= 0.
    """
    rise = dst[2] - src[2]
    disc = speed * speed + 2.0 * g * rise
    if disc <= 0.0:
        return 0.0
    return (speed + math.sqrt(disc)) / g


def approach(src: tuple, key: Key, layout: Layout, prm: PhysicsParams, base_time: float):
    """Flight time and launch velocity from *src* onto *key*.

    Uses *base_time* when that arc comes down onto the key without cutting
    through any key; otherwise lengthens the flight (a higher arc) until it
    does. Returns (flight_time, velocity, clear).
    """
    g = prm.gravity
    target = strike_point(key, prm.ball_radius)
    t = max(base_time, min_descent_time(src, target, g, prm.descent_speed))
    for _ in range(16):
        v0 = launch_velocity(src, target, t, g)
        if path_is_clear(Arc(0.0, t, src, v0, g), layout, prm.ball_radius):
            return t, v0, True
        t *= 1.2
    return t, v0, False


def pipe_velocity(key: Key, prm: PhysicsParams, layout: Layout) -> tuple:
    """Launch velocity of the pipe that serves *key* (constant per key)."""
    return approach(key.launcher, key, layout, prm, prm.flight_time)[1]


def drop_start(key: Key, prm: PhysicsParams) -> tuple:
    """Spawn point and fall time for a marble dropped onto *key*."""
    g = prm.gravity
    fall = math.sqrt(2.0 * prm.drop_height / g)
    target = strike_point(key, prm.ball_radius)
    start = vec.sub(vec.add(target, (0.0, 0.0, prm.drop_height)), vec.mul(key.exit_dir, prm.drop_drift))
    return start, fall


def exit_arc(point: tuple, t: float, v_in: tuple, key: Key, layout: Layout, prm: PhysicsParams) -> Arc:
    """Bounce off a key and fall to the floor without landing on another key.

    The vertical speed is reflected (with restitution, but at least a minimum
    bounce). The horizontal velocity is kept, plus whatever is needed along the
    key's exit direction to clear the instrument's edge before the marble drops
    back to the height it was struck at.
    """
    g = prm.gravity
    vz = max(prm.restitution * abs(v_in[2]), prm.min_bounce_speed * math.sqrt(g / 9.81), 0.2)
    time_back = 2.0 * vz / g
    needed = (key.edge_dist + prm.ball_radius + prm.exit_margin) / time_back
    horizontal = (v_in[0], v_in[1], 0.0)
    along = vec.dot(horizontal, key.exit_dir)
    if along < needed:
        horizontal = vec.add(horizontal, vec.mul(key.exit_dir, needed - along))
    v_out = (horizontal[0], horizontal[1], vz)
    drop = max(0.0, point[2] - (layout.floor_z + prm.ball_radius))
    fall = (vz + math.sqrt(vz * vz + 2.0 * g * drop)) / g
    return Arc(t, t + min(fall, prm.max_fall_time), point, v_out, g)


def path_is_clear(arc: Arc, layout: Layout, radius: float, skip: float = 0.02, step: float = 1.0 / 120.0) -> bool:
    """True if a marble on *arc* never cuts through a key (ends excluded)."""
    keys = list(layout.keys.values())
    highest = max(k.center[2] for k in keys) + radius
    lowest = min(k.center[2] - k.thickness for k in keys) - radius
    t, end = arc.t0 + skip, arc.t1 - skip
    while t < end:
        x, y, z = arc.position(t)
        if z >= highest or z <= lowest:  # above or below every key
            t += step
            continue
        for key in keys:
            top = key.center[2]
            if top - key.thickness - radius < z < top + radius and key.contains_xy(x, y, 0.5 * radius):
                return False
        t += step
    return True


# --------------------------------------------------------------------------
# Planning
# --------------------------------------------------------------------------


def plan_marbles(notes, layout: Layout, prm: Optional[PhysicsParams] = None) -> Plan:
    """Plan every marble for *notes* (sorted or not) on *layout*."""
    prm = prm or PhysicsParams()
    mode = prm.mode.upper()
    if mode not in MODES:
        raise ValueError(f"unknown marble mode {prm.mode!r}")
    if prm.gravity <= 0 or prm.flight_time <= 0 or prm.drop_height <= 0:
        raise ValueError("gravity, flight time and drop height must be positive")
    ordered = sorted(notes, key=lambda n: (n.start, n.pitch))
    missing = {n.pitch for n in ordered} - set(layout.keys)
    if missing:
        raise ValueError(f"layout has no key for pitches {sorted(missing)}")

    warnings = []
    if mode == "BOUNCE":
        lives = _plan_bounce(ordered, layout, prm)
    else:
        lives = _plan_single(ordered, layout, prm, mode, warnings)

    lives.sort(key=lambda life: (life.spawn, life.hits[0].pitch))
    hits, launches = [], []
    for index, life in enumerate(lives):
        for hit in life.hits:
            hit.life = index
            hits.append(hit)
        if life.launcher is not None:
            launches.append((life.spawn, life.launcher))
    hits.sort(key=lambda h: (h.time, h.pitch))
    launches.sort(key=lambda item: item[0])
    return Plan(lives, hits, launches, prm, sorted(set(warnings)))


def _plan_single(notes, layout: Layout, prm: PhysicsParams, mode: str, warnings: list) -> list:
    """PIPES, CANNON and DROP: one marble per note."""
    g, r = prm.gravity, prm.ball_radius
    flights = {}  # pitch -> (src, flight time, launch velocity): constant per key
    lives = []
    for note in notes:
        key = layout.keys[note.pitch]
        target = strike_point(key, r)
        if note.pitch not in flights:
            if mode == "DROP":
                src, flight = drop_start(key, prm)
                v0 = launch_velocity(src, target, flight, g)
            else:
                src = key.launcher if mode == "PIPES" else layout.cannon
                flight, v0, clear = approach(src, key, layout, prm, prm.flight_time)
                if not clear:
                    warnings.append(f"Marbles to {key.pitch} may graze other keys; try a longer flight time")
            flights[note.pitch] = (src, flight, v0)
        src, flight, v0 = flights[note.pitch]
        if mode == "PIPES":
            launcher, fade = ("pipe", note.pitch), prm.fade_in_launch
        elif mode == "CANNON":
            launcher, fade = ("cannon", 0), prm.fade_in_launch
        else:
            launcher, fade = None, prm.fade_in_drop
        arc_in = Arc(note.start - flight, note.start, src, v0, g)
        leave = exit_arc(target, note.start, arc_in.v1, key, layout, prm)
        hit = Hit(note.start, note.pitch, note.velocity)
        lives.append(Life([arc_in, leave], [hit], fade, prm.fade_out, launcher))
    return lives


def _plan_bounce(notes, layout: Layout, prm: PhysicsParams) -> list:
    """BOUNCE: marbles hop from key to key; chords spread over several marbles."""
    g, r = prm.gravity, prm.ball_radius
    lives = []
    active = []  # chains: dict(arcs, hits, key, point, time)

    def finish(chain):
        last = chain["arcs"][-1]
        chain["arcs"].append(exit_arc(chain["point"], chain["time"], last.v1, chain["key"], layout, prm))
        lives.append(Life(chain["arcs"], chain["hits"], prm.fade_in_drop, prm.fade_out, None))

    for note in notes:
        key = layout.keys[note.pitch]
        target = strike_point(key, r)
        keep = []
        for chain in active:
            if note.start - chain["time"] > prm.max_gap:
                finish(chain)
            else:
                keep.append(chain)
        active = keep

        candidates = []
        for chain in active:
            gap = note.start - chain["time"]
            if gap < prm.min_gap:
                continue
            hop = vec.sub(target, chain["point"])
            reach = math.hypot(hop[0], hop[1])
            if reach / gap > prm.max_hop_speed:
                continue
            arrive_vz = hop[2] / gap - 0.5 * g * gap
            if arrive_vz > -0.3:  # must come down onto the key, not up through it
                continue
            leave_vz = hop[2] / gap + 0.5 * g * gap
            if leave_vz < 0.3:  # must bounce up off the last key, not dive through it
                continue
            candidates.append((reach + 0.25 * gap, len(candidates), chain))
        candidates.sort(key=lambda c: (c[0], c[1]))

        best, best_arc = None, None
        for _score, _i, chain in candidates:
            v0 = launch_velocity(chain["point"], target, note.start - chain["time"], g)
            arc = Arc(chain["time"], note.start, chain["point"], v0, g)
            if path_is_clear(arc, layout, r):
                best, best_arc = chain, arc
                break

        hit = Hit(note.start, note.pitch, note.velocity)
        if best is not None:
            best["arcs"].append(best_arc)
            best["hits"].append(hit)
            best.update(key=key, point=target, time=note.start)
        else:
            src, fall = drop_start(key, prm)
            v0 = launch_velocity(src, target, fall, g)
            arc = Arc(note.start - fall, note.start, src, v0, g)
            active.append(dict(arcs=[arc], hits=[hit], key=key, point=target, time=note.start))

    for chain in active:
        finish(chain)
    return lives


__all__ = [
    "MODES",
    "Arc",
    "approach",
    "Hit",
    "Life",
    "PhysicsParams",
    "Plan",
    "drop_start",
    "exit_arc",
    "launch_velocity",
    "min_descent_time",
    "path_is_clear",
    "pipe_velocity",
    "plan_marbles",
    "strike_point",
]
