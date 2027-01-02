# SPDX-License-Identifier: GPL-3.0-or-later
"""Ladder: one ball plays the whole song, bouncing down a ladder of platforms.

Pure Python (no ``bpy``). The ball is the only moving object. Between notes
it flies on a ballistic arc; on every note (chords share one bounce) it hits
a platform that the planner places exactly where the ball is at that moment.
Each bounce is a true collision with a fixed, frictionless platform:

    v_out = v_in - (1 + e) (v_in . n) n,   0 < e <= 1

where ``n`` is the platform's unit normal and ``e`` its coefficient of
restitution: the velocity along the platform is kept, the velocity into it
is reversed and scaled by ``e``, so no bounce ever adds energy. The planner
picks the outgoing direction and ``e`` for every note; the normal follows
from ``n = (v_out - v_in) / |v_out - v_in|``.

Physics sets the limits. A ball that bounces every ``dt`` seconds on flat
platforms can only step down about ``g dt^2 (1 - e) / (2 (1 + e))`` per note,
and it can only turn around when it falls about as fast as it moves sideways
(otherwise the "platform" would have to be a wall). So fast runs skip down
gentle stairs, long notes give big arcs, and the ladder switches direction
when the rhythm allows it.

The ladder is drawn in the x-z plane (y = 0). The scale is real-world: a
marble a few centimetres across, because gravity sets how far a ball travels
in the time between two notes.
"""

from __future__ import annotations

import math
from collections import defaultdict
from dataclasses import dataclass, field
from typing import Optional

from .physics import Arc

SHAPES = ("ZIGZAG", "STAIRS", "ONE_WAY_STAIRS")
TILT_LIMIT = 70.0  # degrees: anything steeper would be a wall, not a platform
REFERENCE_RADIUS = 0.03  # speeds and distances in LadderParams are given for a marble this size
FALL_WARNING = 1000.0  # warn when one fall between two notes is longer than this many marble radii
MIN_RESTITUTION = 0.1
_RESTITUTIONS = (0.95, 0.85, 0.75, 0.65, 0.55, 0.45, 0.35, 0.25, 0.15, 0.1)
_DEAD = (0.05, 0.02)  # only when nothing livelier can make the next note
_ANGLE_STEP = 2  # degrees between candidate outgoing directions
_SAMPLE = 0.004  # metres between collision samples along the ball's path (3 cm marble)
_CONTACT_TOL = 1e-5  # metres: a flight may touch its own platform only at the contact itself


@dataclass
class LadderParams:
    gravity: float = 9.81
    ball_radius: float = 0.03
    platform_width: float = 0.16
    platform_min_width: float = 0.06
    platform_thickness: float = 0.016
    platform_depth: float = 0.1  # along y, for the 3D slab (the planner works in x-z)
    shape: str = "ZIGZAG"
    step: float = 0.14  # sideways distance between rungs the ladder aims for (m)
    # The next three are for a REFERENCE_RADIUS marble; the planner scales them with ball_radius.
    speed: float = 1.0  # sideways speed the staircase aims for (m/s)
    max_drop: float = 0.8  # never aim to fall further than this between two notes (m)
    max_speed: float = 3.5  # speeds above this are avoided where the rhythm allows (m/s)
    drop: float = 0.3  # step-down per note the ladder aims for, as a fraction of g * dt^2
    bounciness: float = 0.6  # preferred coefficient of restitution
    max_tilt: float = 58.0  # steepest platform the ladder turns on, and preferred limit (degrees)
    column: float = 0.8  # the ladder turns back towards x = 0 beyond this (m; 0: never)
    entry_height: float = 0.0  # opening drop onto the first platform (0: automatic)
    merge: float = 0.06  # notes closer than this share one bounce (chords)
    tail: float = 1.5  # seconds the ball keeps falling after the last note


@dataclass
class Bounce:
    time: float
    position: tuple  # (x, z) of the ball's centre at contact
    normal: tuple  # (nx, nz) unit normal of the platform
    restitution: float
    width: float
    pitches: tuple
    velocity: int  # loudest MIDI velocity among the notes of this bounce
    v_in: tuple
    v_out: tuple

    @property
    def tilt(self) -> float:
        return math.degrees(math.acos(max(-1.0, min(1.0, self.normal[1]))))

    @property
    def angle(self) -> float:
        """Rotation of the platform about +Y (radians) that turns +Z into its normal."""
        return math.atan2(self.normal[0], self.normal[1])

    def center(self, p: "LadderParams") -> tuple:
        """Centre of the platform slab (its top face touches the ball)."""
        k = p.ball_radius + p.platform_thickness / 2.0
        return (self.position[0] - k * self.normal[0], self.position[1] - k * self.normal[1])


@dataclass
class LadderPlan:
    bounces: list
    arcs: list  # physics.Arc (3D, y = 0), contiguous from the opening drop to the final fall
    params: LadderParams
    warnings: list = field(default_factory=list)

    @property
    def start(self) -> float:
        return self.arcs[0].t0

    @property
    def end(self) -> float:
        return self.arcs[-1].t1

    def position(self, t: float) -> tuple:
        for arc in self.arcs:
            if t <= arc.t1:
                return arc.position(max(t, arc.t0))
        return self.arcs[-1].p1

    def bounds(self) -> tuple:
        """((x_min, z_min), (x_max, z_max)) of every platform and the ball's path."""
        xs, zs = [], []
        for b in self.bounces:
            xs.append(b.position[0])
            zs.append(b.position[1])
        for arc in self.arcs:
            xs += [arc.p0[0], arc.p1[0]]
            zs += [arc.p0[2], arc.p1[2]]
            if arc.v0[2] > 0.0 and arc.v0[2] / arc.g < arc.duration:
                zs.append(arc.position(arc.t0 + arc.v0[2] / arc.g)[2])
        return (min(xs), min(zs)), (max(xs), max(zs))


def group_notes(notes, merge: float) -> list:
    """[(time, pitches, loudest velocity)]: notes within *merge* seconds of a group's first note join it."""
    groups = []
    for note in sorted(notes, key=lambda n: (n.start, n.pitch)):
        if groups and note.start - groups[-1][0] <= merge:
            t, pitches, vel = groups[-1]
            groups[-1] = (t, pitches + (note.pitch,), max(vel, note.velocity))
        else:
            groups.append((note.start, (note.pitch,), note.velocity))
    return groups


def restitution_speed(v_in: tuple, u: tuple, e: float) -> float:
    """Speed along unit direction *u* that a bounce with restitution *e* produces from *v_in*.

    Writing dv = v_out - v_in (which lies along the normal), the law
    v_out . n = -e v_in . n is the same as v_in . dv = -|dv|^2 / (1 + e).
    For v_out = s u that reads k s^2 + (1 - 2k)(v_in . u) s + (k - 1)|v_in|^2 = 0
    with k = 1 / (1 + e); its larger root is the speed (always >= 0 for e <= 1).
    """
    k = 1.0 / (1.0 + e)
    vu = v_in[0] * u[0] + v_in[1] * u[1]
    vv = v_in[0] * v_in[0] + v_in[1] * v_in[1]
    b = (1.0 - 2.0 * k) * vu
    c = (k - 1.0) * vv
    return (-b + math.sqrt(max(0.0, b * b - 4.0 * k * c))) / (2.0 * k)


def reflect(v_in: tuple, n: tuple, e: float) -> tuple:
    """Velocity after bouncing off a fixed frictionless surface with normal *n* and restitution *e*."""
    vn = v_in[0] * n[0] + v_in[1] * n[1]
    return (v_in[0] - (1.0 + e) * vn * n[0], v_in[1] - (1.0 + e) * vn * n[1])


def _seg_dist(p, a, b) -> float:
    dx, dz = b[0] - a[0], b[1] - a[1]
    length2 = dx * dx + dz * dz
    t = 0.0 if length2 == 0.0 else max(0.0, min(1.0, ((p[0] - a[0]) * dx + (p[1] - a[1]) * dz) / length2))
    return math.hypot(p[0] - (a[0] + t * dx), p[1] - (a[1] + t * dz))


def _cross(o, a, b) -> float:
    return (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0])


def _seg_seg(a, b, c, d) -> float:
    d1, d2, d3, d4 = _cross(c, d, a), _cross(c, d, b), _cross(a, b, c), _cross(a, b, d)
    if ((d1 > 0) != (d2 > 0)) and ((d3 > 0) != (d4 > 0)):
        return 0.0  # they cross
    return min(_seg_dist(a, c, d), _seg_dist(b, c, d), _seg_dist(c, a, b), _seg_dist(d, a, b))


def platform_segment(position, normal, width, p: LadderParams):
    """End points of a platform's mid-plane line, for a ball touching it at *position*."""
    k = p.ball_radius + p.platform_thickness / 2.0
    cx, cz = position[0] - k * normal[0], position[1] - k * normal[1]
    tx, tz = normal[1], -normal[0]
    return (cx - tx * width / 2.0, cz - tz * width / 2.0), (cx + tx * width / 2.0, cz + tz * width / 2.0)


def sample_arc(p0, v0, duration, g, spacing=_SAMPLE) -> list:
    """Points of a 2D ballistic arc, at most *spacing* apart (up to 20 000 points)."""
    speed = max(math.hypot(*v0), math.hypot(v0[0], v0[1] - g * duration))
    n = max(2, min(20000, int(math.ceil(speed * duration / spacing))))
    pts = []
    for i in range(n + 1):
        t = duration * i / n
        pts.append((p0[0] + v0[0] * t, p0[1] + v0[1] * t - 0.5 * g * t * t))
    return pts


class _World:
    """Platforms and the ball's path so far, in a spatial hash for collision tests (with undo).

    A platform is its mid-plane segment; the marble's centre must stay at least
    ``clear`` (radius + half the thickness) from it, which keeps the marble out
    of the slab and its corners. Only the flights arriving at and leaving a
    platform may touch it, and only at the contact point.
    """

    def __init__(self, p: LadderParams, scale: float):
        self.p = p
        self.k = scale
        self.cell = 0.15 * scale
        self.clear = p.ball_radius + p.platform_thickness / 2.0
        self.margin = 1e-4 * scale  # extra room from platforms a flight does not touch
        self.platforms = []  # (a, b, cells, centre x, centre z, reach^2)
        self.paths = []  # cells touched, per path
        self.plat_cells = defaultdict(list)
        self.point_cells = defaultdict(list)  # cell -> [(x, z, path index)]

    def _cells(self, lo_x, lo_z, hi_x, hi_z):
        c = self.cell
        for i in range(math.floor(lo_x / c), math.floor(hi_x / c) + 1):
            for j in range(math.floor(lo_z / c), math.floor(hi_z / c) + 1):
                yield (i, j)

    @staticmethod
    def _box(a, b, pad):
        return (min(a[0], b[0]) - pad, min(a[1], b[1]) - pad, max(a[0], b[0]) + pad, max(a[1], b[1]) + pad)

    def _reach(self, a, b):
        """Centre of segment a-b and the squared radius beyond which nothing can be within clear of it."""
        cx, cz = (a[0] + b[0]) / 2.0, (a[1] + b[1]) / 2.0
        reach = math.dist(a, b) / 2.0 + self.clear + self.margin
        return cx, cz, reach * reach

    def push(self, a, b, pts):
        """Add a platform and the path that leaves it."""
        index = len(self.platforms)
        cells = list(self._cells(*self._box(a, b, self.clear + self.margin)))
        for cell in cells:
            self.plat_cells[cell].append(index)
        self.platforms.append((a, b, cells, *self._reach(a, b)))
        self.push_path(pts)

    def push_path(self, pts):
        index = len(self.paths)
        c = self.cell
        cells = []
        for q in pts:
            cell = (math.floor(q[0] / c), math.floor(q[1] / c))
            self.point_cells[cell].append((q[0], q[1], index))
            cells.append(cell)
        self.paths.append(cells)

    def pop(self):
        """Undo the last push()."""
        for cell in self.paths.pop():
            self.point_cells[cell].pop()
        cells = self.platforms.pop()[2]
        for cell in cells:
            self.plat_cells[cell].pop()

    def _crossed(self, cx, cz, radius) -> bool:
        """Does an earlier flight (not the one arriving now) pass within *radius* of (cx, cz)?"""
        arriving = len(self.paths) - 1
        for cell in self._cells(cx - radius, cz - radius, cx + radius, cz + radius):
            for x, z, path in self.point_cells.get(cell, ()):
                if path != arriving and (x - cx) ** 2 + (z - cz) ** 2 < radius * radius:
                    return True
        return False

    def taken(self, contact) -> bool:
        """Is the spot under *contact* (where the next platform must go) crossed by an earlier path?"""
        return self._crossed(contact[0], contact[1] - self.clear, self.p.platform_min_width / 2.0 + self.clear)

    def free_run(self, start, direction, length) -> float:
        """How far a low run from *start* towards *direction* (+1/-1) gets before an earlier flight."""
        step = 0.06 * self.k
        radius = self.p.platform_min_width / 2.0 + self.clear + 0.01 * self.k
        travelled = 0.0
        while travelled < length:
            travelled += step
            if self._crossed(start[0] + direction * travelled, start[1] - self.clear - 0.05 * travelled, radius):
                return travelled
        return length

    def blocked(self, a, b, pts) -> bool:
        """Would platform a-b, touched at pts[0] and left along pts, hit anything?"""
        gap = self.p.platform_thickness + 0.008 * self.k
        near = set()
        for cell in self._cells(*self._box(a, b, max(gap, self.clear))):
            near.update(self.plat_cells.get(cell, ()))
        for index in near:
            pa, pb = self.platforms[index][:2]
            if _seg_seg(a, b, pa, pb) < gap:
                return True
        # Earlier flights must miss the new platform; the arriving one touches it only at the contact.
        cx, cz, reach2 = self._reach(a, b)
        arriving = len(self.paths) - 1
        for cell in self._cells(*self._box(a, b, self.clear + self.margin)):
            for x, z, path in self.point_cells.get(cell, ()):
                if (x - cx) ** 2 + (z - cz) ** 2 >= reach2:
                    continue
                need = self.clear - _CONTACT_TOL if path == arriving else self.clear + self.margin
                if _seg_dist((x, z), a, b) < need:
                    return True
        # The departing flight leaves the new platform and must miss every other one.
        c = self.cell
        own = self.clear - _CONTACT_TOL
        for q in pts[1:]:
            if (q[0] - cx) ** 2 + (q[1] - cz) ** 2 < reach2 and _seg_dist(q, a, b) < own:
                return True
            for index in self.plat_cells.get((math.floor(q[0] / c), math.floor(q[1] / c)), ()):
                pa, pb, _, px, pz, preach2 = self.platforms[index]
                if (q[0] - px) ** 2 + (q[1] - pz) ** 2 < preach2 and \
                        _seg_dist(q, pa, pb) < self.clear + self.margin:
                    return True
        return False


def _entry(groups, p: LadderParams, min_step: float, scale: float):
    """Height of the opening drop: enough speed for the first notes (no bounce adds energy)."""
    if p.entry_height > 0.0:
        return p.entry_height
    gaps = [b[0] - a[0] for a, b in zip(groups[:9], groups[1:9])]
    first_gap = gaps[0] if gaps else 0.4
    pace = max(p.speed * scale, 1.25 * min_step / max(0.02, min(gaps, default=first_gap)))
    need = (1.3 * pace) ** 2 / (2.0 * p.gravity)
    return min(1.5 * scale, max(0.12 * scale, need, 0.5 * p.gravity * min(first_gap, 0.35) ** 2))


class _Planner:
    MAX_TRIES = 30  # best candidates tested per bounce ...
    PER_SIDE = 12  # ... plus the best few heading each way
    MAX_BACK = 12  # how far back a dead end may undo earlier bounces

    def __init__(self, p: LadderParams, groups, progress=None):
        self.p = p
        self.groups = groups
        self.progress = progress
        self.g = p.gravity
        self.k = p.ball_radius / REFERENCE_RADIUS  # lengths and speeds below scale with the marble
        self.speed, self.max_drop, self.max_speed = p.speed * self.k, p.max_drop * self.k, p.max_speed * self.k
        self.soft_tilt = math.cos(math.radians(p.max_tilt))
        self.hard_tilt = math.cos(math.radians(TILT_LIMIT))
        self.tan_tilt = math.tan(math.radians(min(p.max_tilt, TILT_LIMIT)))
        self.e_pref = max(MIN_RESTITUTION, min(1.0, p.bounciness))
        self.restitutions = tuple(sorted({*_RESTITUTIONS, round(self.e_pref, 3)}, reverse=True))
        self.directions = [math.radians(d) for d in range(-84, 89, _ANGLE_STEP)]
        self.min_step = p.platform_min_width + p.platform_thickness + 0.02 * self.k  # neighbours never touch
        self.spacing = min(_SAMPLE * self.k, (p.ball_radius + p.platform_thickness / 2.0) / 6.0)

    def _run_time(self, i) -> float:
        """Seconds from note *i* until the next gap long enough to turn around in (at most 3)."""
        g, t0 = self.g, self.groups[i][0]
        for j in range(i, len(self.groups) - 1):
            dt = self.groups[j + 1][0] - self.groups[j][0]
            if self.tan_tilt * g * dt * dt / 2.0 >= self.min_step or self.groups[j][0] - t0 >= 3.0:
                return min(3.0, self.groups[j][0] - t0)
        return min(3.0, self.groups[-1][0] - t0)

    def candidates(self, i, pos, v_in, side, world=None):
        """Physically possible bounces at note *i*, best first."""
        p, g, k = self.p, self.g, self.k
        last = i + 1 == len(self.groups)
        dt = p.tail if last else self.groups[i + 1][0] - self.groups[i][0]
        # A turn needs the ball to fall about as fast as it moves sideways: only on slower notes.
        turn_reach = self.tan_tilt * g * dt * dt / 2.0
        can_turn = turn_reach >= self.min_step
        # Sideways speed barely changes on flat platforms, so a run is paced by its fastest notes.
        upcoming = [self.groups[j + 1][0] - self.groups[j][0] for j in range(i, min(i + 8, len(self.groups) - 1))]
        fastest = max(0.02, min(upcoming, default=dt))
        pace = max(self.speed, 1.25 * self.min_step / fastest)
        need = 1.1 * self.min_step / fastest  # any slower and the next fast notes' platforms collide
        run = max(1.2 * self.min_step, min(1.5 * k, pace * dt))
        # Steady bouncing on flat platforms loses exactly the energy of this drop per note; aiming
        # lower would make a run speed up note after note (and it can barely brake again).
        natural = g * dt * dt * (1.0 - self.e_pref) / (2.0 * (1.0 + self.e_pref))
        if p.shape == "ZIGZAG" and can_turn:
            want, dx_target = -side, max(self.min_step, min(p.step, turn_reach))
            drop_target = p.drop * g * dt * dt
        elif p.shape == "ONE_WAY_STAIRS":
            want, dx_target, drop_target = 1.0, run, natural
        else:
            want, dx_target, drop_target = side, run, natural
            if can_turn and p.column > 0.0 and abs(pos[0]) > p.column:
                want = -math.copysign(1.0, pos[0])  # head back towards the middle
                dx_target = max(self.min_step, min(run, turn_reach))
                drop_target = p.drop * g * dt * dt
        drop_target = max(0.004 * k, min(self.max_drop, drop_target))
        # Do not head into the curtain left by an earlier long fall: a run that cannot turn would
        # be trapped, and even one that can needs a few notes to do it.
        blocked_way = {1.0: 0.0, -1.0: 0.0}
        if world is not None and not last:
            ahead = self.groups[min(i + 6, len(self.groups) - 1)][0] - self.groups[i][0]  # the next few notes
            horizon = min(3.0, max(self._run_time(i + 1), ahead))
            length = 1.2 * max(self.min_step, max(pace, abs(v_in[0])) * horizon) + 0.1 * k
            for sd in blocked_way:
                if world.free_run(pos, sd, length) < length:
                    blocked_way[sd] = 8.0
        descend = min(0.6 * k, 0.15 * g * dt)  # the ball must come down onto the next platform
        out = self._score(pos, v_in, dt, last, want, dx_target, drop_target, need, can_turn,
                          blocked_way, descend, self.restitutions)
        if not out:  # e.g. far too fast after a very long rest: allow deader platforms and any approach
            out = self._score(pos, v_in, dt, last, want, dx_target, drop_target, need, can_turn,
                              blocked_way, -math.inf, self.restitutions + _DEAD)
        # Worth trying: the best overall, plus the best few heading each way (so a blocked
        # direction cannot hide the other one behind dozens of near-identical options).
        keep = out[:self.MAX_TRIES]
        for sd in (want, -want):
            keep += [c for c in out if c[1] == sd][:self.PER_SIDE]
        seen, tries = set(), []
        for c in sorted(keep, key=lambda c: c[0]):
            if id(c) not in seen:
                seen.add(id(c))
                tries.append(c)
        return dt, tries

    def _score(self, pos, v_in, dt, last, want, dx_target, drop_target, need, can_turn,
               blocked_way, descend, restitutions):
        p, g = self.p, self.g
        out = []
        for sd in (want, -want):
            for rad in self.directions:
                u = (sd * math.cos(rad), math.sin(rad))
                for e in restitutions:
                    s = restitution_speed(v_in, u, e)
                    v_out = (s * u[0], s * u[1])
                    dv = (v_out[0] - v_in[0], v_out[1] - v_in[1])
                    m = math.hypot(dv[0], dv[1])
                    if m < 1e-9:
                        continue
                    n = (dv[0] / m, dv[1] / m)
                    if n[1] < self.hard_tilt or v_in[0] * n[0] + v_in[1] * n[1] >= 0.0:
                        continue
                    nxt = (pos[0] + v_out[0] * dt, pos[1] + v_out[1] * dt - 0.5 * g * dt * dt)
                    flat = 1.0 - n[1]
                    if last:
                        score = 2.0 * (e - self.e_pref) ** 2 + 2.0 * flat + (0.0 if sd == want else 0.3)
                    else:
                        arrive = (v_out[0], v_out[1] - g * dt)
                        if arrive[1] > -descend:
                            continue
                        dx, drop = abs(nxt[0] - pos[0]), pos[1] - nxt[1]
                        speed = math.hypot(*arrive)
                        score = (3.0 * ((dx - dx_target) / dx_target) ** 2
                                 + 2.0 * ((drop - drop_target) / max(drop_target, 0.03 * self.k)) ** 2
                                 + 4.0 * (e - self.e_pref) ** 2 + 2.0 * flat
                                 + (0.0 if n[1] >= self.soft_tilt else 2.0 + 6.0 * (self.soft_tilt - n[1]))
                                 + (0.0 if sd == want else (4.0 if p.shape == "ONE_WAY_STAIRS" else 1.0))
                                 + 0.5 * (max(0.0, speed - self.max_speed) / self.k) ** 2
                                 + 6.0 * max(0.0, (need - abs(v_out[0])) / need) ** 2
                                 + blocked_way[sd])
                        if p.shape != "ONE_WAY_STAIRS" and p.column > 0.0 and can_turn:  # runs that cannot turn must run on
                            score += min(4.0, max(0.0, abs(nxt[0]) - p.column) / p.column)
                    out.append((score, sd, v_out, n, e, nxt))
        out.sort(key=lambda c: c[0])
        return out

    def _widths(self, pos, prev, nxt):
        """Platform widths to try, widest first, leaving room for the neighbours on both sides."""
        p = self.p
        room = min((math.dist(pos, q) for q in (prev, nxt) if q is not None), default=math.inf)
        widest = min(p.platform_width,
                     2.0 * (room - p.platform_thickness - 0.014 * self.k) - p.platform_min_width)
        widest = max(p.platform_min_width, widest)
        return sorted({widest, 0.5 * (widest + p.platform_min_width), p.platform_min_width}, reverse=True)

    def plan(self):
        p, g, groups = self.p, self.g, self.groups
        world = _World(p, self.k)
        height = _entry(groups, p, self.min_step, self.k)
        fall = math.sqrt(2.0 * height / g)
        world.push_path(sample_arc((0.0, height), (0.0, 0.0), fall, g, self.spacing))
        initial_side = 1.0 if p.shape == "ONE_WAY_STAIRS" else -1.0
        start = ((0.0, 0.0), (0.0, -g * fall), initial_side)  # position, arriving velocity, last sideways direction
        levels = []  # per bounce: [state, dt, candidates, next index, (choice, next state), forced]
        budget = 20 * len(groups) + 200  # backtracking steps
        frontier = 0
        i = 0
        while i < len(groups):
            if i == len(levels):
                state = start if i == 0 else levels[i - 1][4][-1]
                dt, cands = self.candidates(i, *state, world)
                if not cands:
                    raise ValueError(f"no physical bounce reaches note {i + 1}")
                levels.append([state, dt, cands, 0, None, False])
            level = levels[i]
            state, dt, cands, k = level[:4]
            pos = state[0]
            prev = levels[i - 1][0][0] if i else None
            choice = None
            while k < len(cands):
                score, sd, v_out, n, e, nxt = cands[k]
                k += 1
                if i + 1 < len(groups) and world.taken(nxt):
                    continue  # the next platform would sit in the way of an earlier flight
                pts = sample_arc(pos, v_out, dt, g, self.spacing)
                for width in self._widths(pos, prev, None if i + 1 == len(groups) else nxt):
                    a, b = platform_segment(pos, n, width, p)
                    if not world.blocked(a, b, pts):
                        choice = (sd, v_out, n, e, width, a, b, pts)
                        break
                if choice:
                    break
            level[3] = k
            if choice is None and budget > 0 and i > 0 and frontier - i < self.MAX_BACK:
                levels.pop()  # dead end: undo the previous bounce and try its next option
                budget -= 1
                i -= 1
                world.pop()
                continue
            if choice is None:  # out of options: take the best bounce and accept a near miss
                score, sd, v_out, n, e, nxt = cands[0]
                pts = sample_arc(pos, v_out, dt, g, self.spacing)
                a, b = platform_segment(pos, n, p.platform_min_width, p)
                choice = (sd, v_out, n, e, p.platform_min_width, a, b, pts)
                level[3] = len(cands)
                level[5] = True
            sd, v_out, n, e, width, a, b, pts = choice
            world.push(a, b, pts)
            nxt = pts[-1]
            new_side = math.copysign(1.0, v_out[0]) if abs(v_out[0]) > 1e-6 else state[2]
            level[4] = (choice, (nxt, (v_out[0], v_out[1] - g * dt), new_side))
            i += 1
            if i > frontier:
                frontier = i
                if self.progress is not None and (i % 25 == 0 or i == len(groups)):
                    self.progress(i / len(groups))

        bounces = []
        t0 = groups[0][0]
        arcs = [Arc(t0 - fall, t0, (0.0, 0.0, height), (0.0, 0.0, 0.0), g)]
        for (t, pitches, velocity), level in zip(groups, levels):
            state, dt, (choice, _) = level[0], level[1], level[4]
            sd, v_out, n, e, width, a, b, pts = choice
            pos, v_in, _ = state
            bounces.append(Bounce(t, pos, n, e, width, tuple(sorted(pitches)), velocity, v_in, v_out))
            arcs.append(Arc(t, t + dt, (pos[0], 0.0, pos[1]), (v_out[0], 0.0, v_out[1]), g))
        return bounces, arcs, sum(1 for level in levels if level[5])


def plan_ladder(notes, params: Optional[LadderParams] = None, progress=None) -> LadderPlan:
    """Plan one ball bouncing on a platform at every note (chords share a bounce).

    *progress*, if given, is called with the fraction of notes placed so far.
    """
    p = params or LadderParams()
    if p.gravity <= 0.0 or p.ball_radius <= 0.0:
        raise ValueError("gravity and ball radius must be positive")
    if p.shape not in SHAPES:
        raise ValueError(f"unknown ladder shape {p.shape!r}")
    groups = group_notes(notes, max(0.0, p.merge))
    if not groups:
        raise ValueError("no notes to play")
    bounces, arcs, forced = _Planner(p, groups, progress).plan()
    warnings = []
    if forced:
        warnings.append(f"{forced} of {len(bounces)} platforms could not be placed clear of the others and "
                        "may overlap or be cut by the marble: try a smaller Marble Size or a slower Speed")
    longest = max((a.position(a.t0)[2] - a.p1[2] for a in arcs[1:-1]), default=0.0)
    if longest > FALL_WARNING * p.ball_radius:
        warnings.append(f"Long rests make the marble fall a long way (up to {longest:.0f} m between two notes): "
                        "trim them with Start / End or a faster Speed")
    xs = [b.position[0] for b in bounces]
    if p.shape != "ONE_WAY_STAIRS" and p.column > 0.0 and max(xs) - min(xs) > 20.0 * p.column:
        warnings.append(f"Fast passages make the marble skip {max(xs) - min(xs):.0f} m sideways (it needs "
                        "slower notes to turn around): a slower Speed keeps it a ladder")
    return LadderPlan(bounces, arcs, p, warnings)


def _smooth(values, fps: float, tau: float) -> list:
    """Zero-lag exponential smoothing (forward then backward) with time constant *tau*."""
    if not values or tau <= 0.0:
        return list(values)
    alpha = 1.0 - math.exp(-1.0 / (tau * fps))
    out = list(values)
    for i in range(1, len(out)):
        out[i] = out[i - 1] + alpha * (out[i] - out[i - 1])
    for i in range(len(out) - 2, -1, -1):
        out[i] = out[i + 1] + alpha * (out[i] - out[i + 1])
    return out


def camera_track(points, fps: float, reach: tuple, tau: float = 0.35) -> list:
    """Smoothed camera aim for a ball at *points* (one (x, z) per frame).

    The aim glides along behind and ahead of the ball, but never lets it stray
    more than *reach* (dx, dz) from the centre of the frame.
    """
    xs = [q[0] for q in points]
    zs = [q[1] for q in points]
    out = []
    for values, limit in ((xs, reach[0]), (zs, reach[1])):
        aim = _smooth(values, fps, tau)
        aim = [min(max(a, v - limit), v + limit) for a, v in zip(aim, values)]
        aim = _smooth(aim, fps, tau / 4.0)
        out.append([min(max(a, v - limit), v + limit) for a, v in zip(aim, values)])
    return list(zip(out[0], out[1]))


__all__ = [
    "Bounce",
    "camera_track",
    "LadderParams",
    "LadderPlan",
    "SHAPES",
    "group_notes",
    "plan_ladder",
    "platform_segment",
    "reflect",
    "restitution_speed",
    "sample_arc",
]
