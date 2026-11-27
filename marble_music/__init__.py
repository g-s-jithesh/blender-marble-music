# SPDX-License-Identifier: GPL-3.0-or-later
"""Marble Music: turn MIDI files into marble-music animations in Blender.

Marbles fly on exact ballistic arcs and strike glowing xylophone keys on
every note; a built-in mallet synthesizer renders a matching audio track.
"""

bl_info = {
    "name": "Marble Music",
    "author": "Gopalan Srinivasan Jithesh",
    "version": (1, 0, 0),
    "blender": (4, 2, 0),
    "location": "3D Viewport > Sidebar (N) > Marble Music",
    "description": "Turn MIDI files into marble-music animations with synced audio",
    "doc_url": "https://github.com/g-s-jithesh/blender-marble-music",
    "category": "Animation",
}

import importlib
import sys

try:
    import bpy  # noqa: F401
except ImportError:  # imported outside Blender, e.g. by the unit tests
    bpy = None

# Pure-Python modules first, then the ones that need Blender.
_MODULE_NAMES = (
    "vec", "midi", "layout", "physics", "synth", "demo",
    "animation", "materials", "builder", "props", "operators", "ui",
)
_loaded = []


def _load_modules():
    """Import (or re-import, for Blender's Reload Scripts) every submodule."""
    modules = []
    for name in _MODULE_NAMES:
        full_name = f"{__name__}.{name}"
        module = sys.modules.get(full_name)
        modules.append(importlib.reload(module) if module else importlib.import_module(full_name))
    return modules


def register():
    _loaded[:] = _load_modules()
    for module in _loaded:
        if hasattr(module, "register"):
            module.register()


def unregister():
    for module in reversed(_loaded):
        if hasattr(module, "unregister"):
            module.unregister()
    _loaded.clear()
