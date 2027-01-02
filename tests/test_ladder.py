"""The Ladder planner: one marble, a platform per note, true bounce physics, no collisions."""

import math
import random
import time

import numpy as np
import pytest

from marble_music import demo, ladder, midi, styles
from marble_music.ladder import LadderParams, plan_ladder

BACH = demo.bach_prelude()


def notes_at(times, chord_every=0):
    out = []
    for i, t in enumerate(times):
        out.append(midi.Note(t, t + 0.1, 60 + (i * 5) % 24, 40 + (i * 13) % 87))
        if chord_every and i % chord_every == 0:
            out.append(midi.Note(t + 0.012, t + 0.1, 76, 70))
    return out


def random_song(seed):
    rng = random.Random(seed)
    style = rng.choice(["even", "mixed", "accel", "rests", "chords", "swing"])
    base = rng.choice([0.07, 0.1, 0.13, 0.18, 0.25, 0.4])
    t, times = 0.0, []
    for i in range(rng.randint(20, 140)):
        if style == "mixed":
            dt = rng.choice([base, base * 2, max(0.065, base / 2)])
        elif style == "accel":
            dt = base * (1.5 - i / 200)
        elif style == "rests":
            dt = base if rng.random() < 0.85 else rng.uniform(0.8, 2.5)
        elif style == "swing":
            dt = base * (1.4 if i % 2 else 0.6)
        else:
            dt = base
        t += max(0.062, dt)
        times.append(t)
    return notes_at(times, chord_every=3 if style == "chords" else 0)


FAST = notes_at([i * 0.08 for i in range(120)])
TRILL = notes_at([sum((0.065, 0.07, 0.12)[k % 3] for k in range(i)) for i in range(150)])
RESTS = notes_at([0, 0.2, 0.4, 2.0, 2.1, 2.2, 4.5, 4.6, 6.0, 6.11, 6.3])
SONGS = {"bach": BACH, "fast": FAST, "trill": TRILL, "rests": RESTS, "one": notes_at([0.0])}


def params(radius=0.03, gravity=9.81, **kw):
    sizes = {k: v * radius for k, v in styles.LADDER_PLATFORM.items()}
    return LadderParams(ball_radius=radius, gravity=gravity, **{**sizes, **kw})


def seg_dist(px, pz, a, b):
    dx, dz = b[0] - a[0], b[1] - a[1]
    t = np.clip(((px - a[0]) * dx + (pz - a[1]) * dz) / (dx * dx + dz * dz), 0.0, 1.0)
    return np.hypot(px - a[0] - t * dx, pz - a[1] - t * dz)


def collisions(plan, spacing=None, tol=None):
    """Independent brute-force check (numpy, every half millimetre for a 3 cm marble): the marble's
    centre never comes closer than radius + half thickness to a platform's mid-plane (so the marble
    stays out of every slab, corners included), and platforms never overlap."""
    p = plan.params
    k = p.ball_radius / ladder.REFERENCE_RADIUS
    spacing = spacing or 0.0005 * k
    tol = tol or 1e-4 * k
    clear = p.ball_radius + p.platform_thickness / 2.0
    segs = [ladder.platform_segment(b.position, b.normal, b.width, p) for b in plan.bounces]
    lo = np.array([[min(a[0], b[0]), min(a[1], b[1])] for a, b in segs]) - clear
    hi = np.array([[max(a[0], b[0]), max(a[1], b[1])] for a, b in segs]) + clear
    found = []
    for i, (a, b) in enumerate(segs):
        for j in np.nonzero((lo[:i, 0] <= hi[i, 0]) & (hi[:i, 0] >= lo[i, 0]) &
                            (lo[:i, 1] <= hi[i, 1]) & (hi[:i, 1] >= lo[i, 1]))[0]:
            c, d = segs[j]
            gap = min(float(seg_dist(*a, c, d)), float(seg_dist(*b, c, d)),
                      float(seg_dist(*c, a, b)), float(seg_dist(*d, a, b)))
            if gap < p.platform_thickness:
                found.append(f"platforms {j} and {i} overlap")
    for n_arc, arc in enumerate(plan.arcs):
        speed = max(math.hypot(arc.v0[0], arc.v0[2]), math.hypot(arc.v1[0], arc.v1[2]))
        n = min(400000, max(8, int(speed * arc.duration / spacing)))
        t = np.linspace(0.0, arc.duration, n + 1)
        x = arc.p0[0] + arc.v0[0] * t
        z = arc.p0[2] + arc.v0[2] * t - 0.5 * arc.g * t * t
        near = np.nonzero((lo[:, 0] <= x.max()) & (hi[:, 0] >= x.min()) & (lo[:, 1] <= z.max()) & (hi[:, 1] >= z.min()))[0]
        for j in near:
            depth = clear - float(seg_dist(x, z, *segs[j]).min())
            if depth > tol:
                found.append(f"arc {n_arc} cuts platform {j} by {depth * 1000:.2f} mm")
    return found


@pytest.fixture(scope="module")
def plans():
    return {(name, shape): plan_ladder(notes, LadderParams(shape=shape))
            for name, notes in SONGS.items() for shape in ladder.SHAPES}


@pytest.mark.parametrize("shape", ladder.SHAPES)
@pytest.mark.parametrize("name", SONGS)
def test_every_bounce_obeys_the_reflection_law(plans, name, shape):
    plan = plans[name, shape]
    for b in plan.bounces:
        assert math.hypot(*b.normal) == pytest.approx(1.0, abs=1e-12)
        assert ladder.MIN_RESTITUTION <= b.restitution <= 1.0 or b.restitution in ladder._DEAD
        assert b.v_in[0] * b.normal[0] + b.v_in[1] * b.normal[1] < 0.0  # moving into the platform
        expect = ladder.reflect(b.v_in, b.normal, b.restitution)
        assert expect == pytest.approx(b.v_out, abs=1e-9)
        # Tangential velocity kept, normal velocity reversed and scaled by e: never adds energy.
        t = (b.normal[1], -b.normal[0])
        assert b.v_out[0] * t[0] + b.v_out[1] * t[1] == pytest.approx(b.v_in[0] * t[0] + b.v_in[1] * t[1], abs=1e-9)
        assert math.hypot(*b.v_out) <= math.hypot(*b.v_in) + 1e-9
        assert b.tilt <= ladder.TILT_LIMIT + 1e-9


@pytest.mark.parametrize("shape", ladder.SHAPES)
@pytest.mark.parametrize("name", SONGS)
def test_one_marble_strikes_every_note_on_time(plans, name, shape):
    plan, notes = plans[name, shape], SONGS[name]
    groups = ladder.group_notes(notes, plan.params.merge)
    assert [b.time for b in plan.bounces] == [g[0] for g in groups]
    assert sorted(p for b in plan.bounces for p in b.pitches) == sorted(n.pitch for n in notes)
    assert len(plan.arcs) == len(plan.bounces) + 1  # opening drop, then one flight per bounce
    for k, b in enumerate(plan.bounces):
        arriving, leaving = plan.arcs[k], plan.arcs[k + 1]
        assert arriving.t1 == pytest.approx(b.time, abs=1e-12) and leaving.t0 == b.time
        assert (arriving.p1[0], arriving.p1[2]) == pytest.approx(b.position, abs=1e-9)
        assert (arriving.v1[0], arriving.v1[2]) == pytest.approx(b.v_in, abs=1e-9)
        assert (leaving.v0[0], leaving.v0[2]) == pytest.approx(b.v_out, abs=1e-12)
        assert arriving.p1[1] == leaving.p0[1] == 0.0
    for arc in plan.arcs:
        assert arc.g == plan.params.gravity


@pytest.mark.parametrize("shape", ladder.SHAPES)
@pytest.mark.parametrize("name", SONGS)
def test_the_marble_never_passes_through_a_platform(plans, name, shape):
    plan = plans[name, shape]
    assert collisions(plan) == []
    assert not any("could not be placed" in w for w in plan.warnings)


def test_zigzag_is_a_ladder_on_steady_notes(plans):
    plan = plans["bach", "ZIGZAG"]
    b = plan.bounces[:-1]
    turns = sum(1 for x, y in zip(b, b[1:]) if x.v_out[0] * y.v_out[0] < 0)
    assert turns >= 0.95 * (len(b) - 1)
    xs = [x.position[0] for x in b]
    assert max(xs) - min(xs) < 0.5  # two columns of rungs, straight down
    assert b[-1].position[1] < -10.0  # and it really goes down


def test_stairs_turn_back_inside_their_column(plans):
    plan = plans["bach", "STAIRS"]
    xs = [b.position[0] for b in plan.bounces]
    assert max(map(abs, xs)) < plan.params.column + 0.5
    turns = sum(1 for x, y in zip(plan.bounces, plan.bounces[1:]) if x.v_out[0] * y.v_out[0] < 0)
    assert 10 <= turns <= 60


def test_one_way_stairs_descend_left_to_right_without_turning_back(plans):
    plan = plans["bach", "ONE_WAY_STAIRS"]
    xs = [b.position[0] for b in plan.bounces]
    zs = [b.position[1] for b in plan.bounces]
    assert all(b > a for a, b in zip(xs, xs[1:]))  # strictly left-to-right (+X)
    assert xs[-1] > plan.params.column * 5.0  # never turns back at the column edge
    assert zs[-1] < -5.0  # genuinely descends
    assert plan.warnings == []


def test_fast_runs_skip_sideways_at_a_steady_pace(plans):
    for shape in ladder.SHAPES:
        plan = plans["trill", shape]
        speeds = [abs(b.v_out[0]) for b in plan.bounces[5:-1]]
        assert min(speeds) > 1.1 * 0.096 / 0.12  # fast enough that the next platforms fit
        assert max(speeds) < 4.0  # and it does not run away


def test_chords_share_one_bounce():
    notes = [midi.Note(1.0, 1.5, p, 80 + i) for i, p in enumerate((60, 64, 67))]
    notes += [midi.Note(1.04, 1.5, 72, 90), midi.Note(1.5, 2.0, 62, 70)]
    groups = ladder.group_notes(notes, 0.06)
    assert groups == [(1.0, (60, 64, 67, 72), 90), (1.5, (62,), 70)]
    plan = plan_ladder(notes)
    assert [b.pitches for b in plan.bounces] == [(60, 64, 67, 72), (62,)]


@pytest.mark.parametrize("seed", range(16))
def test_random_songs_plan_cleanly(seed):
    notes = random_song(seed)
    for shape in ladder.SHAPES:
        plan = plan_ladder(notes, params(shape=shape))
        assert collisions(plan) == []
        assert not any("could not be placed" in w for w in plan.warnings)


@pytest.mark.parametrize("radius", [0.01, 0.03, 0.08, 0.2, 0.5])
@pytest.mark.parametrize("gravity", [3.0, 9.81, 25.0])
def test_other_sizes_and_gravity(radius, gravity):
    began = time.time()
    plan = plan_ladder(demo.bach_prelude(bars=3), params(radius, gravity))
    assert time.time() - began < 8.0
    assert collisions(plan) == []
    assert not any("could not be placed" in w for w in plan.warnings)


def test_long_rests_fall_far_and_warn():
    plan = plan_ladder(notes_at([0.0, 0.2, 4.2, 4.4]))
    before, landing = plan.bounces[1], plan.bounces[2]
    # No bounce adds energy, so a slow marble cannot lob itself through a 4 s rest: it falls.
    assert before.position[1] - landing.position[1] > ladder.FALL_WARNING * plan.params.ball_radius
    assert any("Long rests" in w for w in plan.warnings)
    assert collisions(plan) == []


def test_faster_tempos_stay_a_ladder_until_physics_forbids_turning():
    for speed, spread in ((1.25, 1.0), (1.5, 2.5)):
        notes = [midi.Note(n.start / speed, n.end / speed, n.pitch, n.velocity) for n in BACH]
        plan = plan_ladder(notes)
        xs = [b.position[0] for b in plan.bounces]
        assert max(xs) - min(xs) < spread and plan.warnings == []
    # Ten notes a second: turning would need near-vertical walls, so it skips sideways and says so.
    notes = [midi.Note(n.start / 2.0, n.end / 2.0, n.pitch, n.velocity) for n in BACH]
    plan = plan_ladder(notes)
    assert any("sideways" in w for w in plan.warnings)
    assert collisions(plan) == []


def test_progress_is_reported():
    seen = []
    plan_ladder(BACH, progress=seen.append)
    assert seen and seen[-1] == 1.0 and seen == sorted(seen)


def test_restitution_speed_solves_the_bounce_law():
    rng = random.Random(3)
    for _ in range(500):
        v_in = (rng.uniform(-4, 4), rng.uniform(-6, -0.1))
        a = rng.uniform(0, 2 * math.pi)
        u = (math.cos(a), math.sin(a))
        e = rng.uniform(0.02, 1.0)
        s = ladder.restitution_speed(v_in, u, e)
        v_out = (s * u[0], s * u[1])
        dv = (v_out[0] - v_in[0], v_out[1] - v_in[1])
        m = math.hypot(*dv)
        if m < 1e-6:
            continue
        n = (dv[0] / m, dv[1] / m)
        assert ladder.reflect(v_in, n, e) == pytest.approx(v_out, abs=1e-9)
        assert math.hypot(*v_out) <= math.hypot(*v_in) + 1e-9


def test_planning_is_deterministic_and_quick():
    began = time.time()
    a = plan_ladder(BACH)
    assert time.time() - began < 10.0
    b = plan_ladder(BACH)
    assert [(x.position, x.normal, x.restitution, x.width) for x in a.bounces] == \
        [(x.position, x.normal, x.restitution, x.width) for x in b.bounces]


def test_bad_input():
    with pytest.raises(ValueError):
        plan_ladder([])
    with pytest.raises(ValueError):
        plan_ladder(BACH, LadderParams(shape="SPIRAL"))
    with pytest.raises(ValueError):
        plan_ladder(BACH, LadderParams(gravity=0.0))


def test_camera_track_keeps_the_marble_in_reach():
    plan = plan_ladder(notes_at([0, 0.2, 0.4, 2.4, 2.5, 2.6]))
    fps = 60
    points = []
    t = plan.start
    while t <= plan.end:
        x, _, z = plan.position(t)
        points.append((x, z))
        t += 1 / fps
    aim = ladder.camera_track(points, fps, (0.3, 0.2))
    assert len(aim) == len(points)
    for (ax, az), (x, z) in zip(aim, points):
        assert abs(ax - x) <= 0.3 + 1e-9 and abs(az - z) <= 0.2 + 1e-9
    # Smooth where the marble is not pushing the limits: no frame-to-frame jumps.
    steps = [math.hypot(b[0] - a[0], b[1] - a[1]) for a, b in zip(aim, aim[1:])]
    fastest = max(math.hypot(*b.v_in) for b in plan.bounces) / fps
    assert max(steps) <= fastest * 1.05
