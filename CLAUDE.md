# Marble Music (Blender extension)

MIDI -> marble-music animation for Blender 4.2+ (tests pass on 4.2, 4.3, 4.4, 4.5 and 5.2).

## Layout
- `marble_music/` is the extension package (manifest: `blender_manifest.toml`).
  - Pure Python, never import `bpy`: `vec`, `midi` (SMF reader/writer), `layout` (key placement),
    `physics` (ballistic planner, modes PIPES/CANNON/DROP/BOUNCE), `synth` (numpy audio), `demo`.
  - `styles` (pure): style registry (CLASSIC, GLASS_KEYS, LADDER): forced layout, layout overrides, allowed
    marble modes, preset applied when picked. New look = new `Style` + scenery/camera branch in `builder`.
  - `ladder` (pure): The Ladder's single-marble planner. Per note it searches outgoing direction and
    restitution, derives the platform normal from `v_out - v_in` (exact reflection, e <= 1), places the
    platform at the contact and rejects anything that collides (spatial hash, backtracking).
    `builder._generate_ladder()` builds it; `ladder_params(s)` scales platform sizes by the marble radius.
  - Blender side: `animation` (F-Curve helpers, exact-parabola Bezier keys), `materials`,
    `builder` (`generate()` / `clear_generated()`), `props` (`scene.marble_music`), `operators`, `ui`.
- `tests/`: pytest. `test_blender.py` runs headless with `pip install bpy==5.2.2` (Python 3.13).
- `tools/`: `build_extension.py` (zip to `dist/`; copy to `release/` when bumping the version),
  `render_preview.py` (headless EEVEE stills), `render_clip.py` (short MP4 with sound, needs ffmpeg).
- Older Blender: `uv venv -p 3.11 /tmp/v45 && uv pip install --python /tmp/v45/bin/python "bpy==4.5.*" pytest numpy`.

## Commands
- `python -m pytest tests -q` (all tests; add `-W error::DeprecationWarning` to catch API deprecations)
- `python tools/build_extension.py`
- `python tools/render_preview.py /tmp/renders --layout PIANO --mode PIPES --times 6`

## Rules
- Everything generated gets the `mm_generated` custom property; clearing only removes tagged data.
- Song time t maps to frame `frame0 + t * fps`; strikes must stay exact (tests check F-Curves).
- Replan in tests with `builder.plan_inputs(scene, s, pitches)` (Glass Keys drop height and floor
  depend on the camera view); for the Ladder use `ladder.plan_ladder(notes, builder.ladder_params(s))`.
- Ladder physics must stay exact: `reflect(v_in, n, e) == v_out` for every bounce and no flight may cut a
  platform (`tests/test_ladder.py` has an independent brute-force collision check).
- Keep version-specific API behind feature checks (layered actions 4.4+, `strips` vs `sequences`,
  `scene.compositing_node_group` 5.x vs `scene.node_tree` 4.x, EEVEE engine id).
- `__init__.py` reloads submodules only when Blender reloads the package; do not reload in `register()`.
