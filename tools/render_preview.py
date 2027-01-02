"""Render preview stills of the demo song with headless Blender (``pip install bpy``).

Usage:
    python tools/render_preview.py OUT_DIR [--style CLASSIC|GLASS_KEYS|LADDER] [--mode PIPES] [--layout PIANO]
        [--shape ZIGZAG|STAIRS|ONE_WAY_STAIRS] [--ball CHROME] [--times 6 9.5] [--res 960 540] [--samples 16]
        [--engine EEVEE|CYCLES] [--bars 6]

``--times`` are seconds of song time.
"""

import argparse
import math
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import bpy  # noqa: E402

import marble_music  # noqa: E402
from marble_music import builder, demo, ladder, physics, styles  # noqa: E402


def song_frame0(scene, notes, settings):
    """Frame where song time 0 sits (same rule as the builder)."""
    if builder.style_of(settings) is styles.LADDER:
        start = ladder.plan_ladder(notes, builder.ladder_params(settings)).start
    else:
        lay, prm, _view = builder.plan_inputs(scene, settings, {n.pitch for n in notes})
        start = physics.plan_marbles(notes, lay, prm).start
    return 1 + math.ceil(max(0.5, -start + 0.5) * builder.scene_fps(scene))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    ap.add_argument("--style", default="CLASSIC")
    ap.add_argument("--mode", default=None)
    ap.add_argument("--layout", default="PIANO")
    ap.add_argument("--ball", default="CHROME")
    ap.add_argument("--shape", default="ZIGZAG", help="Ladder shape")
    ap.add_argument("--times", type=float, nargs="+", default=[6.0])
    ap.add_argument("--res", type=int, nargs=2, default=[960, 540])
    ap.add_argument("--samples", type=int, default=16)
    ap.add_argument("--engine", default="EEVEE")
    ap.add_argument("--bars", type=int, default=6)
    args = ap.parse_args()

    marble_music.register()
    scene = bpy.data.scenes.new("Preview")
    if bpy.context.window is not None:
        bpy.context.window.scene = scene
    s = scene.marble_music
    s.style = args.style  # applies the style's preset
    s.layout, s.ball_style = args.layout, args.ball
    if args.mode:
        s.mode = args.mode
    s.ladder_shape = args.shape
    s.audio_mode = "NONE"
    notes = demo.bach_prelude(bars=args.bars)
    scene.render.resolution_x, scene.render.resolution_y = args.res  # before generate: the camera
    scene.render.resolution_percentage = 100                          # is framed for this aspect
    builder.generate(scene, s, notes)
    if args.engine == "CYCLES":
        scene.render.engine = "CYCLES"
        scene.cycles.samples = args.samples
        scene.cycles.device = "CPU"
    else:
        scene.eevee.taa_render_samples = args.samples
    os.makedirs(args.out, exist_ok=True)
    frame0 = song_frame0(scene, notes, s)
    for t in args.times:
        frame = int(round(frame0 + t * builder.scene_fps(scene)))
        scene.frame_set(frame)
        if builder.style_of(s) is styles.LADDER:
            kind, mode = "ladder", s.ladder_shape
        else:
            kind, mode = builder.layout_params(s).kind, s.mode
        name = f"{args.style.lower()}_{kind.lower()}_{mode.lower()}_{args.ball.lower()}_{t:05.2f}s.png"
        scene.render.filepath = os.path.join(args.out, name)
        bpy.ops.render.render(write_still=True, scene=scene.name)
        print("RENDERED", scene.render.filepath, "frame", frame)


if __name__ == "__main__":
    main()
