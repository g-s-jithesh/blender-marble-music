import math

import pytest

from marble_music import demo, midi
from marble_music.layout import KINDS, LayoutParams, build_layout
from marble_music.physics import MODES, PhysicsParams, pipe_velocity, plan_marbles, strike_point

NOTES = demo.bach_prelude()
FAST = [midi.Note(i * 0.07, i * 0.07 + 0.05, 60 + (i * 5) % 24, 90) for i in range(120)]
CHORDS = [midi.Note(t, t + 0.4, p, 80) for t in (0.0, 0.5, 1.0, 3.5) for p in (48, 55, 64, 72, 79)]


def plan_for(kind, mode, notes=NOTES, **kw):
    lay = build_layout({n.pitch for n in notes}, LayoutParams(kind=kind))
    prm = PhysicsParams(mode=mode, **kw)
    return lay, plan_marbles(notes, lay, prm)


def close(a, b, tol=1e-9):
    return all(abs(x - y) <= tol for x, y in zip(a, b))


@pytest.mark.parametrize("kind", KINDS)
@pytest.mark.parametrize("mode", MODES)
@pytest.mark.parametrize("notes", [NOTES, FAST, CHORDS], ids=["bach", "fast", "chords"])
def test_every_note_is_struck_exactly(kind, mode, notes):
    lay, plan = plan_for(kind, mode, notes)
    r = plan.params.ball_radius
    assert len(plan.hits) == len(notes)
    assert sorted((round(h.time, 9), h.pitch) for h in plan.hits) == sorted((round(n.start, 9), n.pitch) for n in notes)
    for hit in plan.hits:
        life = plan.lives[hit.life]
        assert hit in life.hits
        target = strike_point(lay.keys[hit.pitch], r)
        # Exactly on the key at the note time, arriving from above.
        arc_in = next(a for a in life.arcs if abs(a.t1 - hit.time) < 1e-12)
        assert close(arc_in.p1, target, 1e-9)
        assert arc_in.v1[2] < 0.0
    for life in plan.lives:
        for a, b in zip(life.arcs, life.arcs[1:]):
            assert a.t1 == b.t0 and close(a.p1, b.p0, 1e-9)
            assert a.duration > 0
        assert life.despawn > life.spawn


def _penetrations(lay, plan, dt=1.0 / 480.0):
    """Times a marble is inside a key's solid (other than touching it at a strike)."""
    r = plan.params.ball_radius
    bad = []
    keys = list(lay.keys.values())
    for li, life in enumerate(plan.lives):
        strikes = [h.time for h in life.hits]
        t = life.spawn
        while t <= life.despawn:
            if all(abs(t - s) > 0.02 for s in strikes):
                x, y, z = life.position(t)
                for key in keys:
                    top = key.center[2]
                    if top - key.thickness - r < z < top + r - 1e-6 and key.contains_xy(x, y, margin=0.0):
                        bad.append((li, round(t, 4), key.pitch, round(z - top, 4)))
            t += dt
    return bad


@pytest.mark.parametrize("kind", KINDS)
@pytest.mark.parametrize("mode", ["PIPES", "CANNON", "DROP"])
def test_marbles_never_pass_through_keys(kind, mode):
    lay, plan = plan_for(kind, mode)
    assert _penetrations(lay, plan) == []


@pytest.mark.parametrize("kind", KINDS)
@pytest.mark.parametrize("notes", [NOTES, FAST, CHORDS], ids=["bach", "fast", "chords"])
def test_bounce_chain_never_passes_through_keys(kind, notes):
    lay, plan = plan_for(kind, "BOUNCE", notes)
    assert _penetrations(lay, plan) == []


def test_struck_marbles_leave_the_instrument_and_reach_the_floor():
    for kind in KINDS:
        lay, plan = plan_for(kind, "PIPES")
        r = plan.params.ball_radius
        for life in plan.lives:
            end = life.arcs[-1].p1
            assert end[2] == pytest.approx(lay.floor_z + r, abs=1e-6) or life.arcs[-1].duration == pytest.approx(10.0)
            assert not any(k.contains_xy(end[0], end[1]) for k in lay.keys.values())


def test_pipes_fire_constant_velocity_per_key():
    lay, plan = plan_for("PIANO", "PIPES")
    by_key = {}
    for life in plan.lives:
        by_key.setdefault(life.launcher, set()).add(tuple(round(v, 9) for v in life.arcs[0].v0))
    assert all(len(v) == 1 for v in by_key.values())
    key = lay.keys[60]
    assert close(next(iter(by_key[("pipe", 60)])), pipe_velocity(key, plan.params, lay), 1e-9)
    assert len(plan.launches) == len(NOTES)


def test_bounce_chains_reuse_marbles_and_respect_gaps():
    lay, plan = plan_for("LINE", "BOUNCE")
    prm = plan.params
    assert len(plan.lives) < len(NOTES) / 3
    for life in plan.lives:
        times = [h.time for h in life.hits]
        assert all(b - a >= prm.min_gap - 1e-12 for a, b in zip(times, times[1:]))
        assert all(b - a <= prm.max_gap + 1e-12 for a, b in zip(times, times[1:]))
    assert plan.launches == []


def test_drop_marbles_start_still_and_above():
    lay, plan = plan_for("PIANO", "DROP")
    prm = plan.params
    for life in plan.lives:
        first = life.arcs[0]
        assert first.v0[2] == pytest.approx(0.0, abs=1e-9)
        assert first.p0[2] == pytest.approx(lay.keys[life.hits[0].pitch].center[2] + prm.ball_radius + prm.drop_height)
        assert first.duration == pytest.approx(math.sqrt(2 * prm.drop_height / prm.gravity))


def test_bad_parameters_raise():
    lay = build_layout([60], LayoutParams())
    with pytest.raises(ValueError):
        plan_marbles(NOTES, lay)  # pitches missing from the layout
    with pytest.raises(ValueError):
        plan_marbles([midi.Note(0, 1, 60)], lay, PhysicsParams(mode="NOPE"))
    with pytest.raises(ValueError):
        plan_marbles([midi.Note(0, 1, 60)], lay, PhysicsParams(gravity=0))
    assert plan_marbles([], lay).lives == []


@pytest.mark.parametrize("kind", KINDS)
@pytest.mark.parametrize("mode", ["PIPES", "CANNON"])
@pytest.mark.parametrize("extreme", [dict(flight_time=0.2), dict(gravity=0.5), dict(gravity=50.0, flight_time=4.0)],
                         ids=["short flight", "low gravity", "high gravity"])
def test_launched_marbles_come_down_and_miss_other_keys(kind, mode, extreme):
    lay, plan = plan_for(kind, mode, **extreme)
    for life in plan.lives:
        assert life.arcs[0].v1[2] <= -plan.params.descent_speed + 1e-9
    assert _penetrations(lay, plan) == []
    assert plan.warnings == []
