# SPDX-License-Identifier: GPL-3.0-or-later
"""Keyframe helpers that work across Blender 4.2 - 5.x.

* ``ensure_fcurve`` handles both the layered Action API (4.4+, required in
  5.x) and the legacy ``Action.fcurves`` API.
* ``write_keys`` bulk-writes keyframes with ``foreach_set`` (fast for tens of
  thousands of keys) including FREE Bezier handles.
* ``arc_keys`` turns ballistic arcs into Bezier keys whose handles reproduce
  each parabola exactly: a cubic Bezier with control points at 1/3 and 2/3 of
  the segment (in time) is a degree-elevated quadratic, so evaluating the
  F-Curve gives the true position at every frame and sub-frame.
* ``impulse_keys`` samples decaying responses (key glow, key wobble,
  launcher recoil) once per frame.
"""

from __future__ import annotations

import math
from typing import Callable, Iterable, Sequence

import bpy

TAG = "mm_generated"


def _enum_values(prop: str) -> dict:
    return {item.identifier: item.value for item in bpy.types.Keyframe.bl_rna.properties[prop].enum_items}


_INTERP = None
_HANDLE = None


def _tables():
    global _INTERP, _HANDLE
    if _INTERP is None:
        _INTERP = _enum_values("interpolation")
        _HANDLE = _enum_values("handle_left_type")
    return _INTERP, _HANDLE


def ensure_action(id_data, name: str):
    anim = id_data.animation_data or id_data.animation_data_create()
    if anim.action is None:
        action = bpy.data.actions.new(name)
        action[TAG] = True
        anim.action = action
    return anim.action


_ENSURE_TAKES_GROUP = None


def _ensure_takes_group(action) -> bool:
    """``group_name`` was added to fcurve_ensure_for_datablock in Blender 5.0 (absent in 4.4/4.5)."""
    global _ENSURE_TAKES_GROUP
    if _ENSURE_TAKES_GROUP is None:
        func = type(action).bl_rna.functions.get("fcurve_ensure_for_datablock")
        _ENSURE_TAKES_GROUP = func is not None and "group_name" in {p.identifier for p in func.parameters}
    return _ENSURE_TAKES_GROUP


def ensure_fcurve(id_data, data_path: str, index: int = 0, group: str = ""):
    """F-Curve for ``id_data.<data_path>[index]``, created if needed."""
    action = ensure_action(id_data, f"MM {id_data.name}")
    ensure = getattr(action, "fcurve_ensure_for_datablock", None)
    if ensure is not None:  # Blender 4.4+ layered actions
        if _ensure_takes_group(action):
            return ensure(id_data, data_path, index=index, group_name=group)
        return ensure(id_data, data_path, index=index)
    fcurves = action.fcurves  # Blender 4.2 / 4.3
    fcurve = fcurves.find(data_path, index=index)
    if fcurve is None:
        fcurve = fcurves.new(data_path, index=index, action_group=group)
    return fcurve


def iter_fcurves(action) -> Iterable:
    """Every F-Curve of an action, for layered and legacy actions alike."""
    layers = getattr(action, "layers", None)
    if layers is not None and len(layers):
        for layer in layers:
            for strip in layer.strips:
                for bag in getattr(strip, "channelbags", ()):
                    yield from bag.fcurves
    elif hasattr(action, "fcurves"):
        yield from action.fcurves


def find_fcurve(id_data, data_path: str, index: int = 0):
    anim = id_data.animation_data
    if anim is None or anim.action is None:
        return None
    for fcurve in iter_fcurves(anim.action):
        if fcurve.data_path == data_path and fcurve.array_index == index:
            return fcurve
    return None


def write_keys(
    fcurve,
    frames: Sequence[float],
    values: Sequence[float],
    interpolations: Sequence[str] | str = "LINEAR",
    handles_left: Sequence[tuple] | None = None,
    handles_right: Sequence[tuple] | None = None,
) -> None:
    """Replace all keys of *fcurve*. Handles, when given, are made FREE."""
    interp_ids, handle_ids = _tables()
    n = len(frames)
    points = fcurve.keyframe_points
    points.clear()
    if n == 0:
        return
    points.add(n)
    co = [0.0] * (2 * n)
    co[0::2] = frames
    co[1::2] = values
    points.foreach_set("co", co)
    if isinstance(interpolations, str):
        interp = [interp_ids[interpolations]] * n
    else:
        interp = [interp_ids[name] for name in interpolations]
    try:
        points.foreach_set("interpolation", interp)
    except (TypeError, AttributeError):  # very old builds: no foreach on enums
        names = {v: k for k, v in interp_ids.items()}
        for point, value in zip(points, interp):
            point.interpolation = names[value]
    if handles_left is not None and handles_right is not None:
        free = [handle_ids["FREE"]] * n
        try:
            points.foreach_set("handle_left_type", free)
            points.foreach_set("handle_right_type", free)
        except (TypeError, AttributeError):
            for point in points:
                point.handle_left_type = point.handle_right_type = "FREE"
        points.foreach_set("handle_left", [c for h in handles_left for c in h])
        points.foreach_set("handle_right", [c for h in handles_right for c in h])
    fcurve.update()


class TimeMap:
    """Seconds of song time to scene frames: frame = frame0 + t * fps."""

    def __init__(self, frame0: int, fps: float):
        self.frame0 = frame0
        self.fps = fps

    def frame(self, t: float) -> float:
        return self.frame0 + t * self.fps

    def time(self, frame: float) -> float:
        return (frame - self.frame0) / self.fps


def arc_keys(arcs: Sequence, axis: int, tmap: TimeMap):
    """Keys for one axis of a chain of contiguous arcs (one marble life).

    Returns (frames, values, interpolations, handles_left, handles_right).
    The last key is CONSTANT so a pooled marble holds still until its next life.
    """
    frames, values, interps, left, right = [], [], [], [], []
    if not arcs:
        return frames, values, interps, left, right
    for i, arc in enumerate(arcs):
        f0, f1 = tmap.frame(arc.t0), tmap.frame(arc.t1)
        third_f = (f1 - f0) / 3.0
        third_t = (arc.t1 - arc.t0) / 3.0
        p0, v0 = arc.p0[axis], arc.v0[axis]
        if i == 0:
            frames.append(f0)
            values.append(p0)
            interps.append("BEZIER")
            left.append((f0 - 1.0, p0))
        right.append((f0 + third_f, p0 + v0 * third_t))
        p1, v1 = arc.p1[axis], arc.v1[axis]
        frames.append(f1)
        values.append(p1)
        interps.append("BEZIER")
        left.append((f1 - third_f, p1 - v1 * third_t))
    right.append((frames[-1] + 1.0, values[-1]))
    interps[-1] = "CONSTANT"
    return frames, values, interps, left, right


def impulse_keys(
    events: Iterable[tuple],
    tmap: TimeMap,
    response: Callable[[float], float],
    window: float,
    combine: str = "max",
    base: float = 0.0,
    growth: float = 1.0,
):
    """Sample ``base + combine(weight * response(t - t_event))`` at frames near events.

    *events* are (time_s, weight); *response* is 0 before an event and is cut
    off after *window* seconds. Each event gets a key on the last frame before
    it (holding the previous value), then keys that are 1 frame apart and grow
    by *growth* per key (use 1.0 for oscillations, >1 for smooth decays to
    save keys), then a key where it has ended. Every key sums or maxes all
    events active at that frame. Returns (frames, values) for LINEAR keys.
    """
    eps = 1e-9  # an event exactly on a frame shows on that frame despite float rounding
    events = sorted(events)
    if not events:
        return [], []
    frames = set()
    for t_event, _weight in events:
        first = math.ceil(tmap.frame(t_event) - 1e-6) - 1  # last frame strictly before the event
        last = math.ceil(tmap.frame(t_event + window)) + 1
        frames.add(first)
        offset, step = 1.0, 1.0
        while first + round(offset) < last:
            frames.add(first + round(offset))
            step *= growth
            offset += max(1.0, step)
        frames.add(last)

    out_frames, out_values = [], []
    oldest = 0
    for frame in sorted(frames):
        t = tmap.time(frame)
        while oldest < len(events) and events[oldest][0] < t - window - eps:
            oldest += 1
        acc = 0.0
        j = oldest
        while j < len(events) and events[j][0] <= t + eps:
            t_event, weight = events[j]
            dt = t - t_event
            if dt <= window:
                value = weight * response(max(0.0, dt))
                acc = max(acc, value) if combine == "max" else acc + value
            j += 1
        out_frames.append(float(frame))
        out_values.append(base + acc)
    return out_frames, out_values


__all__ = [
    "TAG",
    "TimeMap",
    "arc_keys",
    "ensure_action",
    "ensure_fcurve",
    "find_fcurve",
    "impulse_keys",
    "iter_fcurves",
    "write_keys",
]
