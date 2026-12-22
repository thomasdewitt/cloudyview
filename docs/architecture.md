# How cloudyview is put together

cloudyview turns a 3D field of cloud water into pictures. There are four
renderers and one app:

- **peek**: a 2D view from above, the two-stream albedo of each column.
  matplotlib, no GPU.
- **glimpse**: a volumetric ray marcher on the GPU. Fast enough to fly
  through, with lighting tuned by eye against photographs.
- **witness**: a Monte Carlo light bake on the GPU (`soar/lightbake.py`),
  then a ray march through it (`soar/lightmarch.py`): radiance, as behold's,
  for any number of views of one bake. No sea yet.
- **behold**: a Monte Carlo path tracer on the GPU, with droplets, ice, air,
  haze and sea, in colour. It returns radiance (`radiance.py`), and
  `image.py` makes the picture.
- **soar**: the browser app (`web/soar/`). It flies through a field with the
  glimpse renderer, and takes stills and videos. Its stills can also be
  path traced by behold, in the browser (`web/soar/viewer/beholding.js`).

glimpse and soar are one renderer. The rest of this page is about that
renderer. peek is one file. behold is `behold.py` over
`soar/pathtracer.py`, whose shader, `soar/shader/pathtrace.wgsl`, says how it
works. witness is `witness.py` over `soar/lightbake.py` and
`soar/lightmarch.py`, whose shaders say how they work; witness and behold
take the field, camera, sun and air the same way (`scene.py`).

## Where things are

```
cloudyview/               the Python package
  field.py, io.py         load a NetCDF file into a CloudField
  optical_depth.py        cloud water -> extinction
  camera.py               the Camera and its angle conventions
  peek.py glimpse.py witness.py behold.py   the four renderers, each with its CLI
  scene.py                what witness and behold share: the cloud, the air's
                          defaults, the view, metadata, CLI arguments
  track.py                `soar TRACK.json`: a recorded flight, to video
  scattering.py           phase functions and albedos of droplets and ice
  atmosphere.py           the molecules and haze behold traces
  levels.py               model levels: the table that reads each at its
                          own height (web/soar/levels.js is its twin)
  radiance.py             RadianceImage: what a renderer measured
  image.py                radiance -> picture; saving; a soar still's metadata
  develop.py              `develop view.npz`: a picture from saved radiance
  soar/                   the renderer glimpse and the browser share
    shader/               the WGSL shader, in files (see below)
    ocean/, city/         the surface tiles (binary, pre-baked)
    shader.py             joins the shader files into a module
    uniforms.py           the uniform block: SceneState, ViewState, pack_uniforms
    surfaces.py           the surface tiles
    passgraph.py          the passes the city is drawn in (web/soar/passgraph.js
                          is its twin), as the shader's manifest lists them
    blocktable.py         the city's blocks, worked out once from its tile
                          (web/soar/blocktable.js)
    tiers.py              the quality tiers' tables
    look.py               haze curves and the low-sun colour model
    renderer.py           SoarRenderer: the wgpu host
web/soar/                 the browser app (ES modules, no build step)
  main.js, index.html     the start page
  viewer.js, viewer/      a flight: the Viewer, one concern a file (loading,
                          the frame loop, input, captures, witness's lighting…)
  ui.js, panels/          the menu: the UI, a file a panel, and widgets.js,
                          what the panels are made of
  ingest/                 a dropped NetCDF file, in a worker
  renderer.js             the WebGPU host of the shader
tools/                    tile and demo bakers, deploy staging, and checks
tests/                    library/ (the package and CLIs), app/ (web/soar under
                          node), renderer/ (the shader on a GPU, the sea),
                          city/, lint/ (source checks), tooling/ (tools/)
docs/
```

`web/soar/shader`, `web/soar/ocean` and `web/soar/city` are symlinks into
`cloudyview/soar/`, so there is one copy of the shader and the tiles.

## One shader, two hosts

The renderer is the WGSL under `cloudyview/soar/shader/`. A *host* compiles
it, fills its uniform block, binds its textures and draws. There are two:
JavaScript in the browser (`web/soar/renderer.js`, its methods a file a
concern under `web/soar/renderer/`) and Python through wgpu
(`cloudyview/soar/renderer.py`, which `glimpse` and `soar TRACK.json` use).
Because the shader is shared, a host can only differ from the other in what
it hands the shader, and that is what the tests pin.

### The module a host compiles

`shader/manifest.json` lists the files:

- ten shared ones: `uniforms` (what the host hands over), `math` (hashes,
  stratified sequences, phase function), `volume` (reading the field),
  `clouds` (the lighting model's constants and marches), `sky`, `ice` (the
  ice-detection view), `tonemap`, `camera`, `passes` (the small entry
  points) and `march` (`fs_main`, the cloud march);
- for each *surface* the world can stand on, the files that draw it and an
  `absent` file of stand-ins. Today the surfaces are `ocean` (`ocean.wgsl`)
  and `city` (`city/`, the night city).

A module is the shared files, one surface's files, and every other
surface's `absent` file, joined in that order. So a module holds the code of
exactly one surface. A new surface is a set of files, an `absent` file with
neutral bodies for whatever shared code calls, and an entry in the manifest.

The host puts a header of compile-time switches in front:
`PERIODIC_DOMAIN`, `NESTED`, `TONE_MAP`, `LIGHT_CACHE`, `MOTION_GUIDE`. They are
constants so that the branch not taken costs nothing. `shader.py` and
`web/soar/shader.js` build the module the same way, and
`tests/app/test_uniform_parity.py` checks they produce the same string.

### The uniform block

One block of 21 rows of four floats, declared as the `Uniforms` struct in
`shader/uniforms.wgsl`, which says what every slot is. `pack_uniforms` in
`soar/uniforms.py` and `packUniforms` in `web/soar/uniforms.js` fill it. The
same test diffs the two packers byte for byte over about forty scenes, and
checks the struct's layout against both.

The block carries the scene and the view: camera, sun, the field's box and
step sizes, the lighting colours for this sun elevation, the haze, the
surface tile's description, the tone map. It does not carry the look's fixed
strengths; those are constants in the shader, next to the terms they scale.

## What a frame is

1. **The surface** (the city only): the opaque city under each ray is
   traced and shaded first, into its own target, by a small deferred renderer:
   one pass finds what each ray meets, and each kind of thing it can meet is
   shaded by a pipeline of its own. The passes, and the textures between them,
   are a list in `shader/manifest.json` that both hosts run; `city/passes.wgsl`
   says what each does. The rays are walked over a table of the city's blocks
   and a pyramid of their heights (`city/blocks.wgsl`), which the host has the
   GPU work out once when the scene opens. The sea needs none of this; it is a
   plane, shaded at the end of the march.
2. **The march** (`fs_main`): one ray per pixel through the volume. At each
   cloud sample it needs the optical depth toward the sun, and combines the
   lighting terms described at the top of `clouds.wgsl`. The result is one
   noisy, tone-mapped sample of the image.
3. **Accumulation**: samples of a still view are averaged. Each frame
   jitters the ray within its pixel and the march's sampling phases, using
   sequences stratified over the accumulation (`math.wgsl`), so the average
   converges to an antialiased image.
4. **Present**: the average, with lens water and the overlays (minimap,
   the bird or paper plane), goes to the screen.

Step 3 has two forms. A view that is not moving is averaged in place, on
the grid it was marched on: a still, a video frame, everything Python
renders, and a view held in the browser. A view that is moving in the
browser is shown from a **reprojected history** (`web/soar/reproject.js`;
`?reproject=0` goes back to a blend at fixed screen positions): an image at its own, finer size that follows the rays from
one frame's camera to the next, so a moving view is an average too. For
that, the march is compiled with `MOTION_GUIDE` and also returns, per pixel,
the first two moments of inverse distance over what the pixel shows. The
mean says where the pixel's content was a frame ago. The variance says how
badly one motion fits a pixel made of cloud at several depths, and the
history is kept only as long as that misfit stays small: indefinitely under
a turn, a few frames beside a near cloud edge at speed. Each march sample is
blended in where its jittered ray landed, which is how a march at 0.3 of the
output's size fills a grid at 0.6 over a few frames. When the camera stops,
the in-place average starts again from nothing, and for its first eight
samples the view is shown as a mix of that average and the history it
stopped on, so the picture is carried over and not restarted.

The optical depth toward the sun is the expensive part. It is either marched
per sample (`light_march_tau`) or read from the **light cache**: a 3D
texture at half the field's resolution, baked for the current sun by
`fs_bake_light` one slice at a time. Every tier flown reads the cache for the
sun; `glimpse --quality max` marches to it. The cache's second channel is the optical depth of the cloud
overhead, which every tier reads for how much sky a shadowed sample sees.

While the camera moves the browser renders at the tier's *flight* settings.
When it stops, it climbs a ladder of finer settings as long as each step
stays affordable (the *hold* ladder), and accumulates. A still or a video
frame is the top of that ladder, accumulated for the tier's sample count,
and `glimpse --quality` renders the same thing from Python.

### The tiers

Glimpse's:

| | render scale in flight | history scale | view step (voxels) | light step (voxels) | haze e-folding |
|---|---|---|---|---|---|
| High | 1.0 | 1.0 | 2 | 2 | 70 km |
| Medium | 0.7 | 1.0 | 2.5 | 4 | 25 km |
| Low | 0.3 | 0.6 | 3 | 8 | 15 km |
| Minimal | 0.125 | 0.375 | 4 | 12 | 8 km |

The history scale is the reprojected history's size as a fraction of the
output's.

Witness's (`QUALITY_PRESETS[tier].witness`). Each tier is flown at half the
scale of the one above it, a quarter of the rays, so that a frame's cost falls
about evenly, some four times a tier. What is lost is sharpness, which the
history gives part of back. The last columns are a frame in flight at 1920 x
1080, ms, over several views of four fields
(`benchmarking/2026-12-21-overnight/sea-and-tiers.md`):

| | render scale in flight | history scale | step no shorter than, at a distance | air's cells, optical depth | grid toward the sun | Radeon 610M | RTX 5080 |
|---|---|---|---|---|---|---|---|
| High | 1.0 | 1.0 | 0.3° | 0.05 | full where it fits | 219 to 1136 | 3 to 12 |
| Medium | 0.5 | 1.0 | 0.3° | 0.1 | half | 62 to 301 | 1 to 3.7 |
| Low | 0.25 | 0.6 | 0.6° | 0.2 | half | 14 to 76 | 0.3 to 1.4 |
| Minimal | 0.125 | 0.375 | 1.2° | 0.2 | half, or a quarter | 5 to 23 | 0.2 to 0.6 |

Held, every tier climbs to its hold scale (1, 1, 0.5 and 0.25), then drops the
distance step for High's, and last takes the sea's reflection from real facets
instead of the table a flight reads it from. A still (`WITNESS_STILL`) and a
video march without the distance step and with real facets from the start.

Over the night city the history is the whole output (half of it at
Minimal), and the tiers fly at their own render scales: High 0.7, Medium
0.5, Low 0.2, Minimal 0.125. The city's frame is its surface passes,
whose cost goes with the pixels marched, and its picture is the kind a
history resolves best, so it marches fewer pixels than the day scene for a
picture that is closer to the converged one than a full-size march without
the history was. Where the steam is drawn after the accumulation (Medium
and above) it is drawn over the history, on the history's grid.

Thicker haze at the lower tiers is a performance setting as much as a look:
in a periodic domain a ray ends where the air has absorbed it, so thicker
air is a shorter march. The tables are in `web/soar/constants.js`, with the
part Python needs repeated in `soar/tiers.py`.

## Geometry is exact; lighting is tuned

This is the rule the renderer is built on. Where a cloud is, how big it
looks, what is in front of what, where its shadow falls: these come straight
from the field, the camera and the sun, with no approximation that would
make the picture say something untrue about the model output. Sampling
choices coarsen with distance at a fixed *angle*, never by cutting anything
off.

How bright and what colour each point is, on the other hand, is a stack of
approximations to multiple scattering, tuned against photographs. They are
described where they are implemented, in `clouds.wgsl` and `march.wgsl`.

## Fields in

`cv.load` (and the browser's `ingest/`) resolve which variables are liquid
and ice, which dimensions are x, y and z, and what the units are, without
guessing. They read a file the same way and are tested on the same cases.
Where a file leaves a question open they differ on purpose: the browser asks
it, and the library stops and names the option that answers it. What the
browser was told comes back out as flags in the `glimpse` and `behold`
commands it prints.

- Cloud water becomes extinction (`optical_depth.py`, `web/soar/optical.js`):
  liquid as geometric optics at a 10 um effective radius, ice by Ebert and
  Curry (1992) at 30 um.
- Empty levels above and below the cloud are cropped at load, which is where
  the sparseness of cloud fields is used.
- The volume is uploaded as a half-float 3D texture with width = z, height =
  y, depth = x, so a C-order `(nx, ny, nz)` array uploads as it lies.
- Levels may be **uneven** in z, as LES grids often are. Each is read at
  its own height and nothing is resampled: the host hands the shader a table
  from height to level (`levels.py`, `levels.js`), and one function in
  `volume.wgsl`, `level_coord_z`, reads it. The table is compiled in only
  under `UNEVEN_LEVELS`, so an even field runs the code it ran before. x and
  y stay even.
- A field can be **periodic** in x and y (LES output usually is): the
  texture wraps in hardware and rays never leave sideways.
- One finer field can be **nested** inside a coarser one. The finer one wins
  where it covers, and tapers to zero at its edge.

## Checking a change

- `uv run --extra dev python -m pytest tests/` runs everything but the
  browser suite in `tests/ui`. GPU tests skip without a real adapter;
  node-driven tests run the browser's own modules under node. The tests that
  hold the browser's renderers to Python's need a Chrome started with
  `--remote-debugging-port=9333` (the command is at the head of
  `tools/tint_check.mjs`); without one they skip, and the run's last lines say
  how many did. `CLOUDYVIEW_REQUIRE_BROWSER=1` makes that a failure.
- `tools/soar_shader_ab.py` renders a fixed set of views to raw float and
  holds them against a saved set or a second shader directory. It is how a
  change that should not move pixels shows that it did not.
- In a browser (a Chrome started with `--remote-debugging-port`):
  `tools/tint_check.mjs` compiles every module with Chrome's WGSL compiler,
  which is stricter than the one Python uses; `tools/pinned_still.mjs`
  renders stills with every input pinned and hashes them.
- `tools/flight_quality.mjs` flies a scripted path through the browser's
  renderer and scores frames against the picture the same tier converges to
  at each pose. It is how a change to what a moving view looks like is
  measured.
- `tests/reference_images/` holds eight reference views of the glimpse
  renderer. They guard the look; they are re-baked deliberately when the
  look is meant to change (`tests/generate_references.py`).

## Deploying soar

`docs/deploy.md`.
