# Marble Music for Blender

[![Blender 4.2 - 5.2](https://img.shields.io/badge/Blender-4.2%20--%205.2-orange?logo=blender&logoColor=white)](https://github.com/g-s-jithesh/blender-marble-music/releases/latest)
[![Latest Release](https://img.shields.io/github/v/release/g-s-jithesh/blender-marble-music?color=blue)](https://github.com/g-s-jithesh/blender-marble-music/releases/latest)
[![License: GPL-3.0](https://img.shields.io/badge/License-GPL--3.0-green.svg)](LICENSE)
[![YouTube Demos](https://img.shields.io/badge/YouTube-60fps%20Demos-red?logo=youtube&logoColor=white)](https://www.youtube.com/@MenaceCreator)

Turn any MIDI file into a marble-music animation. Marbles fly on exact
ballistic arcs and strike glowing xylophone keys at the precise moment of
every note (or a single marble bounces all the way down a ladder of
platforms), and a built-in mallet synthesizer renders a matching audio track,
so you can render a finished video straight away.

**[Download v1.3.0 (.zip)](https://github.com/g-s-jithesh/blender-marble-music/releases/latest)** · **[10-Second Tutorial & 60fps Demos](https://www.youtube.com/@MenaceCreator)** · **[Have an MP3? Free Audio-to-MIDI Colab](https://github.com/g-s-jithesh/marble-music-audio2midi)**

![Marble Music live demo: The Ladder and The Track (Glass Keys)](docs/demo_preview.gif)

> **Free & open-source (zero external dependencies).** If Marble Music saved you hours of keyframing, dropping a **Star** at the top right helps other Blender artists find it!

## Features

- **MIDI import** with no external dependencies: formats 0/1/2, tempo
  changes, SMPTE timing, per-track selection, drum filtering, time range,
  speed and transpose.
- **Four instruments:** a two-row marimba (raised sharps and flats, brass
  resonators, frame), a xylophone row, an arc, and a spiral staircase.
- **Four marble modes:** pipe launchers (one pipe per key, Animusic-style),
  a central cannon, marble rain, and bounce chains where marbles hop from key
  to key playing consecutive notes.
- **Exact timing.** Every marble is on its key at the note time, in every
  layout and mode (verified by tests from the F-Curves themselves). Struck
  marbles always clear the instrument instead of falling through keys.
- **Synced sound:** marimba, xylophone, vibraphone, glockenspiel, music box
  or sine voices, panned by key position, with reverb. The audio strip starts
  on the song's first frame and is packed into the `.blend`. You can also use
  your own recording.
- **Ready to render:** glowing keys, recoiling launchers, auto-framed orbit
  camera, stage lights, EEVEE with bloom, and one-click MP4 output.
- **Non-destructive:** everything generated is tagged and kept in a
  "Marble Music" collection (by default in its own scene). Regenerating
  replaces it and never touches your own objects.

## Styles

Pick a **Style** at the top of the panel; it applies sensible settings for that
look, which you can then tweak.

![Four layouts and marble modes](docs/preview_grid.png)

| Style | Look |
| --- | --- |
| **Classic Marimba** | Rainbow marimba (or xylophone row, arc, spiral) with brass resonators; pipes, cannon, marble rain or bounce chains |
| **The Track (Glass Keys)** | A straight row of thin smoked-glass plates cantilevered from a wall on dark metal pins, across the lower-middle third of a frontal frame. Marbles drop in from above the frame (or hop along the row) and bounce away from the wall |
| **The Ladder (One Marble)** | One marble plays the whole song. It bounces down a ladder of glowing platforms, one per note, each placed exactly where the marble lands, and the camera follows it down. **Zigzag Ladder** alternates left and right rungs; **Switchback Stairs** skips down a staircase and turns back at the sides; **One-Way Stairs** descends continuously left-to-right without turning back (great for leaving open upper canvas space) |

![The Track (Glass Keys)](docs/preview_glass_keys.png)

![The Ladder: one marble, a platform per note](docs/preview_ladder.png)

### The Ladder: real bounces

Every bounce is a true collision with a fixed, frictionless platform:
`v_out = v_in - (1 + e)(v_in . n) n`. The velocity along the platform is kept,
the velocity into it is reversed and scaled by the platform's bounciness `e`
(never above 1), so no bounce adds energy and the marble only speeds up by
falling. For each note the planner picks where the marble should go next,
solves the platform's tilt `n` (along `v_out - v_in`) and bounciness from that,
and keeps it only if neither the platform nor the flight touches anything
else (backing up a few notes when it paints itself into a corner; if a song
is too fast for the marble size, Generate says how many platforms it could
not place cleanly). Notes closer than the **Chord Window** share one bounce.

Physics sets the shape. A marble that bounces every `dt` seconds on flat
platforms can only step down about `g dt^2 (1 - e) / (2 (1 + e))` per note, and
it can only turn around when it falls about as fast as it moves sideways. So
steady notes make a zigzag ladder (up to about 7 notes a second for a 3 cm
marble), faster runs skip sideways down gentle stairs, and long rests become
long falls (a slow marble has no energy to lob itself up; trim very long
rests with Start / End). The scale is real: a 3 cm marble on 16 cm platforms;
a bigger marble needs slower notes to zigzag.

## Install

Requires Blender 4.2 or newer (tested on 4.2 LTS, 4.3, 4.4, 4.5 LTS and 5.2 LTS).

1. Download `marble_music-1.3.0.zip` from the
   [latest release](https://github.com/g-s-jithesh/blender-marble-music/releases/latest)
   (also in [`release/`](release/marble_music-1.3.0.zip), or build it with
   `python tools/build_extension.py`).
2. In Blender: **Edit > Preferences > Get Extensions**, open the **v** menu
   (top right), choose **Install from Disk...** and pick the zip.

## Use

1. In the 3D Viewport press **N** and open the **Marble Music** tab.
2. Pick a `.mid` file and press **Load MIDI**, then tick the tracks you want.
   Or set the source to **Demo Song** (Bach's Prelude in C).
3. Pick a **Style**, then fine-tune the **Instrument** and **Marbles** panels.
4. Press **Generate Marble Music**. A new scene is built and the viewport
   switches to the camera.
5. Press **Space** to play: audio is synced to the animation.
6. Press **MP4 Output**, then **Render > Render Animation**.

No MIDI for your song? Convert a recording (a solo piano cover works best) with
[audio2midi for Marble Music](https://github.com/g-s-jithesh/marble-music-audio2midi):
`audio2midi song.mp3` writes `song.mid` (add `--melody` for The Ladder).

| Panel | Settings |
| --- | --- |
| Song | start/end time, speed, transpose, drum channel |
| Instrument | layout, colours (rainbow, note name, track, single), key size, full range, resonators, frame; Ladder: shape |
| Marbles | mode, flight time or drop height, hop limits (bounce chain), material (chrome, glass, note colour), size, bounciness, gravity; Ladder: chord window |
| Look | glow strength and fade, key wobble, camera (moving, static, none; the Ladder's camera always follows the marble), frame rate, stage, bloom |
| Sound | synthesize (instrument, reverb, volume, pack) or your own audio file with offset |

## How it works

- **Physics.** For each strike the launch velocity is solved from start
  point, strike point and flight time: `v0 = (target - start) / T + (0, 0, gT/2)`.
  A strike is never simulated, so it can never drift off the beat.
- **Exact keyframes.** A cubic Bezier whose control points sit at 1/3 and 2/3
  of a segment (in time) is a degree-elevated quadratic. Each arc therefore
  becomes two keyframes with FREE handles at
  `p0 + v0*T/3` and `p1 - v1*T/3`, and Blender evaluates the true parabola at
  every frame and sub-frame (motion blur stays correct too).
- **Leaving the instrument.** After a strike the marble bounces with
  restitution plus whatever speed it needs along the key's exit direction to
  clear the instrument before it comes back down. Bounce-chain hops are
  checked against every key and handed to another marble if they would clip.
- **Pooling.** Marble flights that never overlap share an object (the
  309-note demo uses 13 marbles), with scale keys for appear and disappear.
- **Audio.** Additive synthesis (decaying partials tuned per instrument plus
  a mallet click), panned by key position, FFT reverb. Song time 0 is sample
  0 of the WAV and frame `frame0` of the strip.

## Development

```bash
pip install bpy==5.2.2 numpy pytest mido   # bpy 5.2 needs Python 3.13
python -m pytest tests -q                  # ~1,300 unit, fuzz and headless Blender tests
python tools/render_preview.py renders --layout ARC --mode CANNON --times 6
python tools/render_clip.py ladder.mp4 --style LADDER --seconds 6   # short MP4 with sound (needs ffmpeg)
python tools/build_extension.py            # -> dist/marble_music-1.3.0.zip
```

The planning code (`midi`, `layout`, `physics`, `ladder`, `styles`, `synth`, `demo`) is pure
Python and does not import `bpy`. `builder`, `animation`, `materials`,
`props`, `operators` and `ui` are the Blender side.

## Licence

GPL-3.0-or-later (see `LICENSE`), as required for Blender add-ons. The demo
song is J. S. Bach's Prelude in C major, BWV 846 (public domain).
