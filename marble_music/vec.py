# SPDX-License-Identifier: GPL-3.0-or-later
"""Tiny 3D vector helpers on plain tuples.

The planning modules (layout, physics) avoid ``mathutils`` so they can be
unit-tested with a normal Python interpreter, outside Blender.
"""

from __future__ import annotations

import math

Vec = tuple  # (x, y, z)


def add(a: Vec, b: Vec) -> Vec:
    return (a[0] + b[0], a[1] + b[1], a[2] + b[2])


def sub(a: Vec, b: Vec) -> Vec:
    return (a[0] - b[0], a[1] - b[1], a[2] - b[2])


def mul(a: Vec, s: float) -> Vec:
    return (a[0] * s, a[1] * s, a[2] * s)


def dot(a: Vec, b: Vec) -> float:
    return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]


def length(a: Vec) -> float:
    return math.sqrt(dot(a, a))


def normalize(a: Vec, fallback: Vec = (0.0, 0.0, 1.0)) -> Vec:
    n = length(a)
    if n < 1e-12:
        return fallback
    return (a[0] / n, a[1] / n, a[2] / n)


def horizontal(a: Vec) -> Vec:
    return (a[0], a[1], 0.0)


def distance(a: Vec, b: Vec) -> float:
    return length(sub(a, b))
