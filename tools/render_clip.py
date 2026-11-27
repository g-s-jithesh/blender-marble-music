"""Render a short preview clip of the demo song, with its synthesized sound, as an MP4.

Headless Blender (``pip install bpy``) plus ffmpeg on PATH.

Usage:
    python tools/render_clip.py OUT.mp4 [--style LADDER] [--shape ZIGZAG] [--start 1.0] [--seconds 6]
        [--res 540 960] [--fps 30] [--samples 8] [--bars 4] [--keep-frames DIR]

``--start`` is song time in seconds; the clip covers ``--seconds`` from there.
"""

import argparse
import math
import os
import shutil
import subprocess
import sys
import tempfile

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import bpy  # noqa: E402

import marble_music  # noqa: E402
from marble_music import builder, demo  # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from render_preview import song_frame0  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    ap.add_argument("--style", default="LADDER")
    ap.add_argument("--shape", default="ZIGZAG")
    ap.add_argument("--mode", default=None)
    ap.add_argument("--start", type=float, default=1.0)
    ap.add_argument("--seconds", type=float, default=6.0)
    ap.add_argument("--res", type=int, nargs=2, default=[540, 960])
    ap.add_argument("--fps", default="30")
    ap.add_argument("--samples", type=int, default=8)
    ap.add_argument("--bars", type=int, default=4)
    ap.add_argument("--keep-frames", default=None)
    args = ap.parse_args()
    if shutil.which("ffmpeg") is None:
        sys.exit("ffmpeg not found on PATH")

    marble_music.register()
    scene = bpy.data.scenes.new("Clip")
    if bpy.context.window is not None:
        bpy.context.window.scene = scene
    s = scene.marble_music
    s.style = args.style
    s.ladder_shape = args.shape
    if args.mode:
        s.mode = args.mode
    s.fps = args.fps
    s.audio_mode, s.pack_audio = "SYNTH", False
    notes = demo.bach_prelude(bars=args.bars)
    scene.render.resolution_x, scene.render.resolution_y = args.res
    scene.render.resolution_percentage = 100
    result = builder.generate(scene, s, notes, stem="clip")
    scene.eevee.taa_render_samples = args.samples
    fps = builder.scene_fps(scene)
    frame0 = song_frame0(scene, notes, s)
    first = int(round(frame0 + args.start * fps))
    last = min(result.frame_end, first + int(round(args.seconds * fps)) - 1)

    frames_dir = args.keep_frames or tempfile.mkdtemp(prefix="mm_clip_")
    os.makedirs(frames_dir, exist_ok=True)
    scene.frame_start, scene.frame_end = first, last
    scene.render.image_settings.file_format = "PNG"
    scene.render.filepath = os.path.join(frames_dir, "frame_")
    bpy.ops.render.render(animation=True, scene=scene.name)

    audio_start = (first - frame0) / fps  # song time of the first frame (the WAV starts at song time 0)
    cmd = ["ffmpeg", "-y", "-loglevel", "error", "-framerate", f"{fps:g}", "-start_number", str(first),
           "-i", os.path.join(frames_dir, "frame_%04d.png")]
    if result.audio_path and os.path.isfile(result.audio_path):
        cmd += ["-ss", f"{max(0.0, audio_start):.4f}", "-i", result.audio_path, "-c:a", "aac", "-b:a", "192k",
                "-shortest"]
    cmd += ["-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "18", "-preset", "veryfast", args.out]
    subprocess.run(cmd, check=True)
    if not args.keep_frames:
        shutil.rmtree(frames_dir, ignore_errors=True)
    print("CLIP", args.out, "frames", first, last, "audio from", f"{audio_start:.3f}s")


if __name__ == "__main__":
    main()
