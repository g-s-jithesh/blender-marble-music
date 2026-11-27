# SPDX-License-Identifier: GPL-3.0-or-later
"""Marble Music: turn MIDI files into marble-music animations in Blender.

Marbles fly on exact ballistic arcs and strike glowing xylophone keys on
every note (or, in The Ladder, one marble bounces down a ladder of platforms);
a built-in mallet synthesizer renders a matching audio track.
"""

bl_info = {
    "name": "Marble Music",
    "author": "Gopalan Srinivasan Jithesh",
    "version": (1, 2, 0),
    "blender": (4, 2, 0),
    "location": "3D Viewport > Sidebar (N) > Marble Music",
    "description": "Turn MIDI files into marble-music animations with synced audio",
    "doc_url": "https://github.com/g-s-jithesh/blender-marble-music",
    "category": "Animation",
}

if "_MODULES" in globals():
    # Blender's "Reload Scripts" re-runs this file in the same namespace:
    # refresh the submodules too, in dependency order.
    import importlib

    _MODULES = [importlib.reload(module) for module in _MODULES]
else:
    from . import vec, midi, layout, physics, ladder, styles, synth, demo

    _MODULES = [vec, midi, layout, physics, ladder, styles, synth, demo]
    try:
        import bpy  # noqa: F401
    except ImportError:  # imported outside Blender, e.g. by the unit tests
        bpy = None
    if bpy is not None:
        from . import animation, materials, builder, props, operators, ui

        _MODULES += [animation, materials, builder, props, operators, ui]


def _registrable():
    return [m for m in _MODULES if hasattr(m, "register")]


def register():
    for module in _registrable():
        module.register()


def unregister():
    for module in reversed(_registrable()):
        module.unregister()
