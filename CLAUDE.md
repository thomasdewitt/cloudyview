# CLAUDE.md - CloudyView Project Instructions

`docs/architecture.md` says how the project is put together. Read it first.

## Python environment

This project uses **uv**. A `.venv` and `uv.lock` are present.

```bash
uv run witness cloud.nc
uv run --extra dev python -m pytest tests/ -n 6 --dist loadfile
```

The `dev` extra carries pytest and what the tile bakers under `tools/` need
(scaleinvariance).

## What is here

- `peek <file.nc>`: quick 2D visual-albedo top view (matplotlib).
- `glimpse <file.nc>`: witness's march in a light made without photons
  (`soar/quicklight.py`), over the sea by day or, with `--surface city`, over the
  night city (`soar/nightcity.py`), which it alone draws.
- `witness <file.nc>`: bakes the light with photons from the sun
  (`soar/lightbake.py`), then marches each view through it
  (`soar/lightmarch.py`). One bake serves any number of views
  (`--save-light`, `--light`).
- `behold <file.nc> [--spp N] [--radiance]`: path-traced render on the GPU
  (`soar/pathtracer.py`), with air, haze, ice and sea, in colour.
- `develop view.npz`: another picture from a saved radiance image.
- `soar <track.json>`: re-render a flight recorded in the browser app into an
  mp4 (`cloudyview/track.py`; frames piped to ffmpeg).
- Soar itself, the real-time fly-through, is a browser app under `web/soar/`:
  WebGPU, no build step, no Python at run time.

Every renderer but peek is WGSL under `cloudyview/soar/shader/`
(`web/soar/shader` is a symlink to it), run by a Python host
(`cloudyview/soar/*.py`) and by its JavaScript twin of the same name
(`web/soar/*.js`). A change to a shader's parameters is a change to both.

Library API: `cv.load()` gives a `CloudField`; `cv.Camera`;
`cv.peek` and `cv.glimpse` return arrays; `cv.witness` (with a light from
`cv.bake`) and `cv.behold` return a `RadianceImage`, which `cv.to_image` makes
pictures of. Examples in the README.

## Geometry is exact; lighting is tuned

In glimpse and soar, where things are and what occludes what comes straight
from the field, the camera and the sun. Do not trade that for speed or looks.
Brightness and colour are approximations tuned by eye, and are fair game.

One exception, by Thomas's ruling (2026-12-23: "that's exactly the rule to be
bending in this situation"): in soar by day, glimpse's Low and Minimal in flight
read far cloud from coarse copies of the field (`web/soar/farcopy.js`). Witness,
behold, stills, videos and glimpse's higher tiers do not.

## Running soar locally

```bash
python3 tools/dev_server.py        # http://localhost:8765/soar/
```

The demo set (`web/soar/demos`) is not in this repository: it is git-ignored,
a folder of its own on the Fedora box and elsewhere a symlink into the
website's working tree. Without it the app still opens a file you drop on it.
`docs/deploy.md` says what a demo holds and how its lighting is made.

## Checking a change

```bash
uv run --extra dev python -m pytest tests/ -n 6 --dist loadfile
```

That runs six files at once: a minute and a half on the Fedora box, where one
at a time takes four and a half. It wants some 10 GB of graphics memory; with
less, or on a laptop, use a lower `-n` or leave it out. When reading the result,
look at every `FAILED` line, not the tail.

That leaves out `tests/ui`, the interface in a real Chrome under Playwright,
some nine minutes. Thomas does not want it run often: run the one file of it
that covers what you changed in the interface, and all of it before a release.

```bash
uv run --extra dev --with playwright==1.61.0 python -m pytest tests/ui/test_menu.py
```

For a change to the shader or a host that should not move pixels:

- `tools/soar_shader_ab.py --save DIR` before, `--against DIR` after: a fixed
  set of views in raw float, compared exactly.
- `node tools/tint_check.mjs`: compiles every shader variant in Chrome, whose
  WGSL compiler is stricter than wgpu's. Needs a Chrome started with
  `--remote-debugging-port=9333`.
- `node tools/pinned_still.mjs`: stills from the browser with every input
  pinned, for a before/after hash.

`tests/reference_images/soar_witness` holds golden images for glimpse/soar
(eight views; the folder keeps glimpse's old name). They must be baked on real GPU hardware; the generator,
`tests/generate_references.py`, refuses a software rasterizer. Re-bake only
when the look is meant to have changed. behold has no golden images: it is
held to exact solutions (`tests/renderer/test_slab.py`).

## Deploying

`tools/stage_deploy.py --clean` writes `dist/soar/`; `docs/deploy.md` has the
rest. The site itself is deployed by Thomas from the website repository.

## Data

`data/` holds test fields (`TWPICE_subvolume_*.nc`, real cloud from the
TWP-ICE campaign) and the ice scattering models behold uses. The demo
sources, when present, are in `data/demos/`.
