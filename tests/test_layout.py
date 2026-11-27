import math
import itertools

import pytest

from marble_music import demo
from marble_music.layout import KINDS, LayoutParams, build_layout, is_accidental, natural_index, note_name

DEMO_PITCHES = sorted({n.pitch for n in demo.bach_prelude()})


def _project(poly, axis):
    values = [p[0] * axis[0] + p[1] * axis[1] for p in poly]
    return min(values), max(values)


def footprints_overlap(a, b, tol=1e-9):
    """Separating-axis test for two convex quads given as lists of (x, y, z)."""
    for poly in (a, b):
        for i in range(len(poly)):
            p, q = poly[i], poly[(i + 1) % len(poly)]
            axis = (-(q[1] - p[1]), q[0] - p[0])
            amin, amax = _project(a, axis)
            bmin, bmax = _project(b, axis)
            if amax <= bmin + tol or bmax <= amin + tol:
                return False
    return True


def solid_overlap(k1, k2):
    z1 = (k1.center[2] - k1.thickness, k1.center[2])
    z2 = (k2.center[2] - k2.thickness, k2.center[2])
    if z1[1] <= z2[0] + 1e-9 or z2[1] <= z1[0] + 1e-9:
        return False
    return footprints_overlap(k1.footprint(), k2.footprint())


def test_note_helpers():
    assert note_name(60) == "C4" and note_name(61) == "C#4" and note_name(21) == "A0"
    assert natural_index(62) - natural_index(60) == 1
    assert natural_index(72) - natural_index(60) == 7
    assert is_accidental(61) and not is_accidental(64)
    with pytest.raises(ValueError):
        natural_index(61)


@pytest.mark.parametrize("kind", KINDS)
@pytest.mark.parametrize("full_range", [True, False])
@pytest.mark.parametrize("pitches", [DEMO_PITCHES, [60], [60, 61], [36, 48, 60, 61, 62, 96], list(range(21, 109))])
def test_layout_is_valid(kind, full_range, pitches):
    lay = build_layout(pitches, LayoutParams(kind=kind, full_range=full_range))
    expected = set(range(min(pitches), max(pitches) + 1)) if full_range else set(pitches)
    assert set(lay.keys) == expected
    for key in lay.keys.values():
        assert abs(math.hypot(key.exit_dir[0], key.exit_dir[1]) - 1.0) < 1e-12
        assert key.exit_dir[2] == 0.0
        assert key.edge_dist >= key.length / 2.0 - 1e-9
        assert key.center[2] - key.thickness > lay.floor_z
        for i in range(3):
            assert lay.bounds_min[i] - 1e-9 <= key.center[i] <= lay.bounds_max[i] + 1e-9
    for k1, k2 in itertools.combinations(lay.keys.values(), 2):
        assert not solid_overlap(k1, k2), (kind, k1.pitch, k2.pitch)


def test_piano_rows():
    lay = build_layout(range(60, 73), LayoutParams(kind="PIANO"))
    c, cs, d = lay.keys[60], lay.keys[61], lay.keys[62]
    assert c.center[1] == 0.0 and cs.center[1] > c.length / 2.0
    assert cs.center[2] > c.center[2]
    assert abs(cs.center[0] - (c.center[0] + d.center[0]) / 2.0) < 1e-12
    assert d.center[0] - c.center[0] == pytest.approx(0.27)
    assert c.length > lay.keys[72].length  # low keys are longer
    # The accidental's marble must clear the whole natural row in front of it.
    assert cs.edge_dist == pytest.approx(cs.center[1] + max(k.length for k in lay.keys.values() if not k.accidental) / 2)


def test_contains_xy_respects_rotation():
    lay = build_layout(range(60, 72), LayoutParams(kind="ARC"))
    key = lay.keys[66]
    inward = (-key.exit_dir[0], -key.exit_dir[1])
    x, y = key.center[0], key.center[1]
    assert key.contains_xy(x, y)
    assert key.contains_xy(x + inward[0] * key.length * 0.45, y + inward[1] * key.length * 0.45)
    assert not key.contains_xy(x + inward[0] * key.length * 0.55, y + inward[1] * key.length * 0.55)


def test_unknown_layout_and_empty_input():
    with pytest.raises(ValueError):
        build_layout([60], LayoutParams(kind="ZIGZAG"))
    with pytest.raises(ValueError):
        build_layout([], LayoutParams())
