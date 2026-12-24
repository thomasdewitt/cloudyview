# How cloudyview is put together

cloudyview turns a 3D field of cloud water into pictures. There are four
renderers and one app:

- **peek**: a 2D view from above, the two-stream albedo of each column.
  matplotlib, no GPU.
- **glimpse**: a picture in a second or two, with nothing to prepare. It is
  witness's march in a light made without photons, over the sea by day or over
  the night city.
- **witness**: photons from the sun fill the cloud and the air with light once
  (the *bake*), and any number of views are ray-marched through it (the
  *march*).
- **behold**: a Monte Carlo path tracer, with droplets, ice, rain, air, haze and
  sea, in colour. Slow, and the reference the others are held to.
- **soar**: the browser app (`web/soar/`). It flies through a field drawn by
  glimpse or witness (the night city by glimpse alone), and takes stills (also
  behold's) and videos.

witness and behold return radiance (`radiance.py`), and `image.py` makes the
picture.

There is **one camera**, whichever renderer drew (`shader/tonemap.wgsl`,
`image.py`). Light above 30 times that of a sunlit white wall saturates it, in
each colour; what is left goes by exposure, white point, gamma and contrast.
The automatic exposure (`autoexposure.js`, `image.py`) goes by the same
saturated light in each: a constant over the square root of the picture's
log-average luminance, so a low sun is seen well and still looks lower than
noon, and the sun's disc in the picture does not darken the rest of it. The
night city is not metered; its exposure is the 4 its lights were made for.

## The rule

**Geometry is exact; lighting may be approximate.** Where a cloud is, how big
it looks, what is in front of what, where its shadow falls: these come from the
field, the camera and the sun. Lower tiers may take longer steps with distance,
at a fixed *angle*, and draw fewer rays; High and every still do not. No tier
invents detail the field does not have, and none fills in a picture from
guesses.

One exception: by day glimpse's Low and Minimal, in flight, read far cloud from
coarse copies of the field, so that a slow machine flies faster or sharper ("The
tiers", below). A thin gap in cloud on the horizon may close. A view held at them
begins so and ends on the field itself. Witness and behold have the truth of it,
and stills and videos are drawn from the field.

What is approximate is the light, and each renderer says by how much against
behold, in `benchmarking/`.

## The three stages

glimpse and witness are one pipeline with two first stages:

```
field ── light, by photons  (lightbake)  ─┐
      └─ light, by diffusion (quicklight) ─┴─ BakedLight ── march ── picture
```

**The light** (`BakedLight`, `soar/lightbake.py`) is what either makes and the
march reads: per cell of 4 x 4 x 4 voxels near cloud the flux of scattered
light; the clear air's light by height and direction (the *profile*); the
flux in the air on a coarse grid; and what it was made for, the sun, the air,
the phase functions and the sea. It is saved as `.npz` by Python, and as one
binary file for a demo (`lightfile.py`, `lightfile.js`).

- *By photons*, `shader/lightbake.wgsl`: a random walk from the sun through the
  field, the air and the sea, tallied as integers, so a bake is the same photons
  whatever the card or the size of its jobs. Its noise falls with their number.
- *By diffusion*, `shader/quicklight/`: the clear sky by orders of scattering in
  height and direction, the cloud's inside by a diffusion equation on a coarse
  volume, and each cell by what it sees from there. No noise, and an error that
  more time does not take away.

**The march** (`soar/lightmarch.py`, `shader/lightmarch/`) follows a ray through
cloud and air. At each point it adds the sun's light scattered once, exactly,
from a grid of the optical depth toward the sun, and the light scattered more
often from the light above. Where the ray meets the sea it goes on from a facet
of the waves. It draws random numbers where that saves work (which steps of air
to light, when to end a dim ray), always so that the mean is not moved.

That grid is made for each sun, before the first frame. Its columns do not stand
upright: each lies along one straight line to the sun, so that one march down the
line fills it, and a shadow is read along its own edge (`lm_tau_lines`,
`sample_sun_lines` in `volume.wgsl`). Where such a grid would not fit a texture
the columns stand upright and every texel is marched by itself (`lm_tau`).

**behold** (`soar/pathtracer.py`, `shader/pathtrace.wgsl`) has no stages: every
sample is a path from the camera. It shares `shader/transport.wgsl` with the bake
and the march: phase functions, the air, the sea's facets.

**Over the night city** the light is the quick one, made for the moon, the night
sky and the glow of the streets (`shader/city/nightsky.wgsl`), and the march
draws the clouds alone, over a picture of the city (*A frame of soar*, below).

A field may have a finer one **nested** in it. Every one of these reads the finer
one inside its box (`volume.wgsl` `sample_sigma`), and scatters its cloud with the
outer field's shares of ice and rain. The grid of majorants is of both (`bricks.wgsl`
`br_nest_max`), and the light is kept in cells of the outer field's voxels. The
outer field is cropped to its own cloud and to all of the nest
(`glimpse.field_pair`, `zcrop.js` `coverBand`).

**Ice detection's** false colour is a switch of the march, so glimpse and
witness both have it.

## Two hosts, one set of shaders

All of the above is WGSL under `cloudyview/soar/shader/`. A *host* compiles it,
fills its parameters, binds its textures and runs it. There are two: Python
through wgpu (`cloudyview/soar/*.py`) and JavaScript in the browser
(`web/soar/*.js`). `web/soar/shader`, `ocean` and `city` are symlinks into
`cloudyview/soar/`, so there is one copy of the shaders and the tiles. A host's
file and its twin have the same name in both:

| | Python | JavaScript |
|---|---|---|
| light by photons | `lightbake.py` | `lightbake.js` |
| light by diffusion | `quicklight.py` | `quicklight.js` |
| march | `lightmarch.py`, `seasky.py` | `lightmarch.js`, `seasky.js` |
| night city | `nightcity.py` | `renderer/nightcity.js`, `renderer/programs.js` |
| water on the lens | `lens.py` | `renderer/lens.js` |
| path tracer | `pathtracer.py` | `pathtracer.js` |
| the view, the field and the camera, as every program has them | `uniforms.py` | `uniforms.js` |
| the field's bricks; empty space | `fieldbricks.py`; `bricks.py` | `fieldbricks.js`; `bricks.js` |
| uneven levels | `levels.py` | `levels.js` |
| tiers | `tiers.py` | `constants.js` |
| the city's passes and blocks | `passgraph.py`, `blocktable.py` | `passgraph.js`, `blocktable.js` |
| sizes of GPU jobs | `batches.py` | `batches.js` |

Since the shader is shared, the hosts can differ only in what they hand it, and
that is what the parity tests pin, byte for byte where they can
(`tests/app/test_*_parity.py`, `test_witness_js.py`, `test_quicklight_js.py`),
and otherwise side by side on a GPU (`tests/renderer/test_*_browser.py`). **A
change to a shader's parameters is a change to both hosts.**

`shader/manifest.json` lists the files each *program* is joined from, after the
ones all share, and `shader.py` and `shader.js` join them: the bake, the quick
light, the march, the path tracer, the grid of empty cells, the night city, the
march through the clouds over it, and the water on the lens.

What does not change while a program is in use is a constant at the head of its
module, so that the branch not taken costs nothing.

**A program takes as long to compile as all the code it can reach**, every call
written out in place, and a visitor waits for it. So the city has a program for each
class of thing it shades, holding no other's code; the browser hands each program
only the source it reaches, compiles it once for the settings it cannot tell apart
(`shader.js`: `only`, `switchesRead`), and keeps it for the graphics device
(`renderer/programs.js`). `tests/lint/test_programs_own_source.py` holds this.

**No job on the GPU may be long.** A driver resets the device under a job of
about 2 s, and a page's own frames wait behind it. Everything that takes longer
is cut into jobs by a time budget, from the measured rate of the jobs before
(`batches`), and no result depends on where the cuts fall.

## The field

`cv.load` (and the browser's `ingest/`, in a worker) resolve which variables are
cloud water, ice and rain, which dimensions are x, y and z, and what the units
are, without guessing. They read a file the same way and are tested on the same
cases. Where a file leaves a question open they differ on purpose: the browser
asks it, and the library stops and names the option that answers it.

- Cloud water becomes extinction (`optical_depth.py`, `optical.js`): liquid as
  geometric optics at a 10 um effective radius, ice by Ebert and Curry (1992) at
  30 um. **Rain** is Marshall and Palmer's (1948) drops, so its extinction goes as
  the 3/4 power of its water. Snow and graupel are not drawn.
- What a point of it is made of is a texture of shares of the extinction, the
  ice's and the rain's, by blocks (`ice_share`, `kinds_at` in `ice.wgsl`). Each of
  the three kinds, droplets, ice and rain, has its own phase function and albedo,
  one for all sizes of rain. A field of droplets alone has no such texture, and
  one without rain has one channel in it, as before there was rain.
- Empty levels above and below the cloud are cropped at load.
- On the card it is half floats, as one 3D texture or, where little of it holds
  cloud, as the *bricks* of 16 voxels a side that do (`fieldbricks`), read
  through an index. Trilinear interpolation is the same in both.
- Marches and walks cross empty space by a grid of the largest extinction in
  each cell, with how far it is to the next cloud (`bricks`).
- Levels may be **uneven** in z, as LES grids often are. Each is read at its own
  height and nothing is resampled (`levels`; `level_coord_z` in `volume.wgsl`).
- A field can be **periodic** in x and y: it wraps, and rays never leave
  sideways.

## A frame of soar

1. **The surface** (the night city only): the opaque city under each ray, by a
   small deferred renderer into a target of its own. One pass finds what each ray
   meets, and each kind of thing is shaded by a program of its own; the passes and
   the textures between them are a list in the manifest that both hosts run.
2. **The march**: one ray a pixel, jittered within it, at the tier's scale. Over
   the city it ends at what the first step found, and in flight goes through
   the cloud at one pixel in four or nine of the city's, taken up between them
   by distance (`city/cloudlayer.wgsl`). A second output, the *motion guide*,
   holds the mean and variance of inverse distance over what the pixel shows.
3. **The average.** A view held still is averaged in place, frame after frame. A
   moving one is a *reprojected history* (`reproject.js`): a picture at a finer
   size of its own, that follows the rays from one camera to the next and takes
   in each sample where its ray went. It is believed for as long as the guide
   says one motion fits the pixel. That is how a march of a sixteenth of the pixels
   fills a finer grid within a few frames; every sample in it is a real ray
   through the field.
4. **Present**: the average, then the bird or paper plane, then the water on the
   lens, then the minimap.

**The water on the lens** (`shader/lens/`) is some two thousand drops, each with
a place, a size, a speed and a trail. In cloud they land and grow by what the
air there holds (`lens/air.wgsl`); two that touch become one with the water of
both; one too heavy for the glass to hold runs, takes up what it meets and leaves
beads behind it; out of cloud they dry, the small ones first. They move in steps of
1/60 s whatever the frame rate, so a flight drawn again has the same drops
(`lens/water.wgsl`). Each is drawn as a cap of water that bends the picture behind
it (`lens/view.wgsl`), over the finished frame, so water never enters the
average.

When the camera stops, the average begins again and takes the place of the
history over its first samples, while the march climbs to finer settings one
step at a time as long as each stays affordable (`renderer/holding.js`). A still
or a video frame is the top of that climb with a set number of rays a pixel, drawn
off screen (`renderer/offline.js`). A still's light is kept on the card
(`negative.js`), as behold's is, and its picture made from that at the camera's
settings on the render panel, again whenever one moves (`viewer/developing.js`).

Auto quality (`viewer/autotier.js`) picks the tier by timing real frames.

Light is made, and grids are filled, behind the frames, so a field may be let go in
the middle of it. Whatever goes on reading a scene's textures is noted on the scene
(`Scene.readBy`). A field that is replaced waits for the frame in hand, tells that
work to stop, which it does at its next job, and gives the textures back after the
last of it (`Scene.release`).

Glimpse's light follows the view: a sun, a haze or a kind of ice crystal that
changes has its quick light made beside the frames, which go on in the old one
until it is whole (`quickscreen.js`). Witness's own light belongs to one sun and
one kind of crystal, so another is computed on the sun screen, or comes ready-made
with a demo. The page has a file of phase tables for the droplets, one for the
rain, and one for each of the 27 kinds of crystal (`web/soar/phase`, made by
`tools/phase_package.py`), and fetches those it draws with (`crystals.js` has the
choice).

### The tiers

Four are flown: High, Medium, Low and Minimal (`QUALITY_PRESETS` in
`constants.js`, with what Python needs of them in `tiers.py`). `glimpse
--quality max` is a fifth, for stills from Python.

By day **glimpse and witness** have the same (`QUALITY_PRESETS[tier].witness`).
Each is flown at half the scale of the one above it, a quarter of the rays, so
that a frame's cost falls about evenly. What is lost is sharpness, which the
history gives part of back. The last columns are a frame in flight at 1920 x
1080, ms, over three views of four fields
(`benchmarking/2026-12-22-lighter-flight/`):

| | march's scale | history's scale | step no shorter than, at a distance | one light for the air per optical depth of | grid toward the sun | Radeon 610M | RTX 5080 |
|---|---|---|---|---|---|---|---|
| High | 1.0 | 1.0 | 0.3° | 0.05 | full where it fits | 175 to 641 | 2.9 to 12 |
| Medium | 0.5 | 1.0 | 0.6° | 0.2 | half | 38 to 140 | 0.7 to 2.7 |
| Low | 0.25 | 0.6 | 1.2° | 0.5 | half | 10 to 33 | 0.3 to 0.9 |
| Minimal | 0.125 | 0.375 | 1.8° | 0.5 | half, or a quarter | 4 to 11 | 0.2 to 0.5 |

(The Radeon 610M is a very small integrated card, two compute units.) In
flight the sea's reflection is read from a table of the light that comes down on
it; held, a tier climbs to its hold scale (1, 1, 0.5 and 0.25), then drops the
distance step for High's, and last takes the reflection from real facets. A still
(`WITNESS_STILL`) and a video march without the distance step and with real
facets from the start.

**The night city** has scales of its own, 1, 0.5, 0.4 and 0.25, over a history
the size of the output (0.75 of it at Minimal), and in flight its clouds are
marched at every second or third pixel; a held view marches them all. A frame of
it in flight takes the Radeon 194 to 232, 61 to 70, 34 to 40 and 16 to 21 ms, High
to Minimal, and the 5080 4 to 5 ms at High
(`benchmarking/2026-12-23-one-march/results.md`).

**Glimpse's far copies.** By day glimpse's Low and Minimal differ from witness's
(`farCopied` in `QUALITY_PRESETS`): steps no shorter than 2.4° far off, read from
averages of the extinction over 2 voxels a side (4 where that would pass 96 MB) and
coarser (`farcopy.js`), whichever has texels no wider than 0.4° (Low) or 0.6°
(Minimal). What is saved is spent at Low on pixels: a march at 0.3 and a history at
0.65. The copies are made behind the frames the first time a tier that reads them is
kept, and let go when one that does not is; until they are ready the field itself
is read. Auto quality asks for them before its last word on a slow machine, so a
fast one never makes them. A field with a nest in it, or whose sides do not divide
into whole coarse texels, has none, nor has the night city: there the table's
settings are flown. `benchmarking/2026-12-23-mac/results.md` has what they cost and
save.

The haze is the same at every tier.

## Where things are

```
cloudyview/               the Python package
  field.py, io.py         load a NetCDF file into a CloudField
  optical_depth.py        cloud water -> extinction
  camera.py               the Camera and its angle conventions
  peek.py glimpse.py witness.py behold.py   the four renderers, each with its CLI
  scene.py                what witness and behold share: the cloud, the air's
                          defaults, the view, metadata, CLI arguments
  held.py                 a field held on the GPU for several renders
  scattering.py           phase functions and albedos of droplets, ice, rain
  atmosphere.py           the molecules and haze
  radiance.py             RadianceImage: what a renderer measured
  image.py                radiance -> picture; saving; a soar still's metadata
  develop.py              `develop view.npz`: a picture from saved radiance
  track.py                `soar TRACK.json`: a recorded flight, to video
  soar/                   the GPU hosts (table above)
    shader/               the WGSL
    ocean/, city/         the surface tiles (binary, pre-baked)
web/soar/                 the browser app (ES modules, no build step)
  main.js, index.html     the start page
  viewer.js, viewer/      a flight: loading, the frame loop, input (keys and
                          mouse, or touch), captures, witness's lighting, a file
                          a concern
  renderer.js, renderer/  a frame on the GPU, a file a concern
  witnessscreen.js, quickscreen.js   the march on screen, in witness's light or
                          the quick one
  ui.js, panels/          the menu
  ingest/                 a dropped NetCDF file, in a worker
tools/                    tile and demo bakers, deploy staging, and checks
tests/                    library/ (the package and CLIs), app/ (web/soar under
                          node), renderer/ (the shaders on a GPU), city/, lint/
                          (source checks), tooling/ (tools/), ui/ (the app in a
                          browser)
benchmarking/             a folder a study: the script, and what it measured
docs/
```

## Checking a change

- `uv run --extra dev python -m pytest tests/` runs everything but `tests/ui`,
  whose command it prints. With `-n 6 --dist loadfile` it runs six files at once
  (about 10 GB of graphics memory). GPU tests skip without a real adapter. The tests that
  hold the browser's renderers to Python's need a Chrome started with
  `--remote-debugging-port=9333` (the command is at the head of
  `tools/tint_check.mjs`); without one they skip, and the run's last lines say how
  many did. `CLOUDYVIEW_REQUIRE_BROWSER=1` makes that a failure.
- `tools/tint_check.mjs` compiles every module with Chrome's WGSL compiler, which
  is stricter than the one Python uses. Run it after any change to a shader.
- `tools/soar_shader_ab.py` renders a fixed set of views to raw float and holds
  them against a set saved before. It is how a change that should not move pixels
  shows that it did not.
- `tools/pinned_still.mjs` does the same in the browser, with every input pinned.
- `tools/flight_quality.mjs` flies a scripted path and scores its frames against
  the picture the same tier converges to at each pose. It is how a change to what a
  moving view looks like is measured.
- Light is held to exact solutions (`tests/renderer/test_slab.py`) and to the path
  tracer.
- `tests/reference_images/` holds eight reference views of glimpse. They guard the
  look, and are re-baked on purpose when it is meant to change
  (`tests/generate_references.py`).

## Deploying soar

`docs/deploy.md`.
