# witness on a weak card: where a frame's time goes, and what each change buys (2026-12-18)

Pika, branch mc-perf. The aim is Thomas's: "hardcore performance
optimization, especially to get at least some lower witness tiers flyable on
bad machines like my mac, similar to say glimpse low/med", and later "we are
not only shooting for the mac, we are designing for like the general public
here."

## The weak card, and how a frame is timed

The box's integrated Radeon 610M (RADV RAPHAEL_MENDOCINO, two RDNA2 compute
units, shared memory) stands in for a weak machine: `VK_LOADER_DRIVERS_SELECT
='radeon*' WGPU_BACKEND_TYPE=Vulkan` for Python, and a headless Chrome
started with the same variable for the browser. Nothing else uses it and no
display hangs off it. **Every number here is from that card unless it says
otherwise, and a conclusion drawn on it alone is a conclusion about RADV on
RDNA2**, not about a Mac's Metal or Windows' D3D12.

- `tier_profile.py` times witness and glimpse in the Python host at each
  tier's own render size (a 1920 x 1080 window times the tier's renderScale,
  fov 100, as the app flies), on the three views of
  `benchmarking/2026-12-17-browser-lighting/tier_views.json` (opening, under,
  down30). `ms` is one dispatch of the whole picture, frames back to back,
  waited for once; `host_ms` is `LightMarcher.render`'s own median. They
  agree within 2 %.
- `tier_error.py` says what a setting or a shader change does to the picture
  (its head has the columns). Pictures are compared at a tier's own render
  size against the tier's own sampling grain.
- `chrome_sample.mjs` times the same views in the app in a real Chrome, the
  live loop held: `screen` (lm_screen with the motion guide, as a flying
  frame samples), `plain` (without the guide), `compute` (lm_pixel through
  the JavaScript marcher).
- The card's times drift by 8 to 15 % from run to run with what else the
  machine is doing (its memory is the system's; other sessions' Python and
  Chrome were running throughout), and more in Chrome. Before and after are
  therefore run back to back and the ratio is what is quoted; a difference
  under a tenth is not a finding unless it was interleaved and repeated.
- Lightings are baked here at 10,000,000 photons (the demos ship 100
  million; the march's cost does not depend on the count). Congestus loses
  the device on this card with the bake's default 2^20 lanes (one dispatch
  runs past the driver's limit, below); `--lanes 65536` bakes it. TWP-ICE in
  the draft's demo set does not load (its ice block is the old format), so
  it is not here.
- A job that runs longer than the driver allows (a full 1920 x 1080 witness
  frame in one draw is one) resets the card's ring and takes every other
  context on it down too, the Chromes included. Time at a tier's render
  size. The limit is 2 s, not the 10 s this file first said: see "A job
  over two seconds loses the device".
- A Python that loses the device aborts and leaves a core dump of some
  630 MB with systemd; `ulimit -c 0` before it keeps none.

## Where Minimal's frame goes (DYCOMS, before any change)

DYCOMS, 640 x 640 x 140 voxels of 5 x 5 x 2.5 m, not bricked. Python host,
core at 76297a7.

| tier | size | witness ms (opening / under / down30) | glimpse ms |
|---|---|---|---|
| Minimal | 384 x 216 (witness), 240 x 135 (glimpse) | 210 / 210 / 173 | 8.5 / 6.1 / 1.7 |
| Low | 672 x 378, 576 x 324 | 889 / 897 / 810 | 40.8 / 30.7 / 12.2 |
| Medium | 1152 x 648 | about 2400 | |

witness's Minimal frame is some 25 to 100 times glimpse's. 2.56 times of
that is pixels (render scale 0.2 against 0.125). The rest is steps a ray and
reads a step:

- Steps a ray at Minimal, mean over the picture, the camera's leg: in cloud
  152 / 144 / 47, in a cell with cloud where the sample is clear 16.5 / 16.5
  / 9.3, jumps past empty cells 8.6 / 8.6 / 5.2, clear air 19 / 18 / 13. The
  ray on from the sea: in cloud 18 / 23 / 34, air 6.8 / 9.3 / 15.3.
- A step in cloud reads the field, the grid of the depth toward the sun and
  the cells' light, and worked out the air's light (two more reads and a
  profile, since removed below). With one of them replaced by a constant the
  frame takes: the cells' light 0.79 of the whole, the depth toward the sun
  0.79 to 0.81, the air's light 0.69 to 0.74; all three 0.33 to 0.36. Without
  the ray on from the sea, 0.79 / 0.74 / 0.55.
- The step is the lever glimpse pulls and witness does not: glimpse's step
  is at least its distance from the camera times the tangent of 0.6 degrees
  times the tier's lodStrength (3.0 at Minimal: 31 m at a kilometre), and
  witness's is 1.5 voxels (3.75 m here) at every distance. At 240 x 135 with
  one step for the whole ray: 1.5 voxels 93 / 91 / 80 ms, 3 voxels 50 / 51 /
  46, 4 voxels 40 / 40 / 37, 6 voxels 29 / 29 / 28.

## How a ray ended, before

When both the similarity-scaled and the thinned transmittance are under
lm.cutoff (3e-3) the march set `going = false` and `carry.scaled = 0`:
the ray was dropped, and nothing was added for the cloud behind.

## Minimal's sampling grain (DYCOMS)

One ray a pixel, 1,000,000-photon lighting, 16 seeds, 8-bit display levels:
a parked picture (the mean of Minimal's 8 frames) against another is 3.7 to
5.0 rms in the three views, one flying frame against another 10 to 16. The
march step moves the converged picture (against 0.5 voxels) by: 1.5 voxels
(the tier) 0.03 to 0.05 rms; 3 voxels 0.06 to 0.12; 4 voxels 0.09 to 0.17,
largest pixel 2.8; 6 voxels 0.14 to 0.27, largest 5.1; the cloud pixels'
luminance within 0.5 % at the 99th percentile throughout. The grain there is
the sea's glitter and the pixel's jitter, not the step.

All three DYCOMS views look at a smooth deck from beneath: the kindest case
for a long step. It says nothing about an edge, a tall cloud or a thin side.

## 1f83e76: each thing read once along a ray (the picture unchanged)

A ray works out its azimuth and the air's two phase functions once; J and
the air's profile are kept at the two levels the ray is between and mixed
(both are linear in height there, and a level is 250 m), so they are read
again only when the ray crosses a level; a step in cloud reads the cells'
light once, not twice; with no march toward the sun before the grid,
lm_tau_sun reads the grid without first finding where the sun's ray leaves
the box.

- Python host, Minimal: 226.5 / 231.4 / 182.1 -> 185.3 / 193.0 / 155.4 ms;
  Low: 838.7 / 874.9 / 795.0 -> 774.0 / 721.1 / 650.2. One run each, the
  runs a few minutes apart.
- Chrome, lm_screen with the guide, Minimal, opening: 382, 383 -> 346, 335.
- Picture: the mean of 16 frames, same seeds, three views: rms 8e-5 of an
  8-bit level, largest pixel 0.001. Not equal to the bit: the mix between
  two levels is the same arithmetic in another order.
- `lm_tau_sun` with near 0 used to return 0 for a point whose ray toward the
  sun leaves the box at once (a point on the box's sunward faces or outside
  it), and now reads the grid there. The march asks only at points inside
  the box, where the two differ on a set of measure zero, which is what the
  0.001 says. A caller that asks from outside the box with near 0 gets the
  grid's edge value now, not 0.
- `tint_check.mjs`: 633 modules, 0 failed. test_lightmarch, test_lightmarch_
  air, test_witness_browser, test_uniform_parity: 83 passed on this card.
  Marigold: 553 passed on the 5080 before merging (core 0f66de6).

## Chrome takes 1.7 to 2 times the Python host's time for the same march (this card)

Minimal, 384 x 216, the shader after 1f83e76:

| view | Python (lm_pixel) | Chrome screen | Chrome plain | Chrome compute (lm_pixel) |
|---|---|---|---|---|
| opening | 185 | 383 | 396 | 406 |
| under | 193 | 349 | 322 | (568, a noisy run) |
| down30 | 155 | (365, noisy) | 250 | 259 |

- The compute entry costs in Chrome what the fragment pass does, so it is
  not the fragment pass, the motion guide or the tone map.
- The two hosts write the same words (the step is 3.75 m in both; cutoff,
  air steps, grids, levels all equal) and bind textures of the same formats
  (the field r16float, the grid of the depth r16float 70 x 320 x 320, the
  cells' light rgba16float 35 x 160 x 160).
- The card is at 100 % and at its full clock (2200 MHz) for the whole of a
  Chrome sample.
- So it is the code each compiler hands the driver: Tint's SPIR-V (Chrome)
  against naga's (wgpu). Dawn's `disable_robustness` toggle: two interleaved
  pairs, the first favouring the toggle and the second showing nothing;
  inconclusive under the machine's noise.
- On the 5080 the record of the 17th
  (`benchmarking/2026-12-17-browser-lighting/results.md`) has the page's
  march within about 15 % of Python's at a 60 degree field of view. So this
  is not general.

Not chased further. What it means for the tiers: **a tier's numbers cannot
be set from Python's times; they are set from Chrome's on this card**, with
the 5080 as a check that nothing which helps here hurts there.

## A job over two seconds loses the device

This kernel's amdgpu (7.3.8) resets a ring whose job has run for 2 s. Six
runs of six: the kernel's "ring gfx_0.0.0 timeout" stamp is 2.006 to 2.03 s
after the clock at the submit, the context is lost, and the next submit
raises "Parent device is lost". Windows's default for the same thing (TDR)
is also 2 s. So on a weak machine no single submit may approach 2 s, whoever
makes it.

What crosses it today on this card:

- Congestus's majorant grid (`BrickBuilder.build`: five compute passes over
  25.4 million bricks in one submit, in `bricks.py` and `bricks.js` alike)
  takes 2.0 s. Earlier in the day it ended just under and congestus loaded;
  later it ended just over, every time, and congestus could not be set up
  on this card at all. The fence after it returns as if nothing happened and
  the loss shows at the next submit, which is the lighting's upload. DYCOMS
  and stratified are far under.
- A witness frame at Low at lodDegrees 0 in Chrome is 1.3 to 1.55 s (below):
  one frame is most of the way there. A tier probe that climbs has to start
  at the bottom and stop well short of it.
- The bake's default 2^20 lanes on congestus, and a 1920 x 1080 witness
  frame in one draw (above).

Not fixed here: the majorant build is not this branch's file. It wants its
passes dispatched in row ranges, each submit sized to SUBMIT_BUDGET_S as the
bake's and the grid fill's are.

## 7ef1d3f: a step at least as long as an angle seen from the camera

`lm.lod_tan` (word 72 of the block, now 304 bytes): a step through the box
is `max(step, far * lod_tan)`, `far` the distance from the camera along the
light's way (the camera's leg, and for the ray on from the sea the leg's
length plus its own). It is glimpse's law (0.6 degrees times the tier's
lodStrength there). The samples stay jittered points of the field itself and
a hop over empty cells stays whole steps from the hop's start, so the
optical depth along a ray is still unbiased and a ray still sees only cloud
it crosses; what changes is the noise of one ray, and, because the light a
ray returns is not linear in its optical depth, a small bias that does not
average away (measured below). `lod_degrees` / `lodDegrees` in the hosts; 0
in every tier (d95fd51 puts the word in every tier's block through
`MARCH_SETTINGS`), and at 0 the float32 pictures are the bits of 1f83e76's
(DYCOMS, Minimal, three views: means, single frames, depth).

Milliseconds a frame, DYCOMS, opening / under / down30.

Chrome, `screen` pass (what a flying frame costs):

| lodDegrees | Minimal 384 x 216 | Low 672 x 378 |
|---|---|---|
| 0 | 343 / 335 / 268 | 1351 / 1290 / 1008 |
| 0.3 | 98 / 110 / 79 | 263 / 296 / 281 |
| 0.6 | 57 / 66 / 54 | 167 / 191 / 173 |
| 1.2 | 35 / 42 / 33 | 83 / 93 / 109 |
| 1.8 | 29 / 31 / 29 | 63 / 71 / 74 |
| 0 again | 358 / 345 / 228 | 1451 / 1553 / 1046 |

Python host:

| lod_degrees | Minimal | Low |
|---|---|---|
| 0 | 180 / 182 / 149 | 703 / 693 / 633 |
| 0.3 | 51 / 56 / 51 | 145 / 160 / 176 |
| 0.6 | 31 / 36 / 35 | 86 / 93 / 108 |
| 1.2 | 18.7 / 20.5 / 21.7 | 52 / 57 / 65 |
| 1.8 | 14.7 / 16.1 / 17.0 | 41 / 45 / 51 |
| 3.0 | 11.4 / 12.6 / 13.4 | 33 / 35 / 40 |

The picture, Minimal, 10,000,000-photon lighting, against steps of 0.5
voxel on both legs; rms and largest pixel in 8-bit levels, "bias" the part
of the rms that more frames would not remove (the product of the errors of
two halves of the seeds, averaged over the picture).

DYCOMS, 16 seeds, opening / under (bias not separated in this run):

| | rms | largest | cloud's summed light |
|---|---|---|---|
| the tier (1.5 voxels) | 0.030 / 0.025 | | |
| 0.3 | 0.048 / 0.046 | 1.3 | |
| 0.6 | 0.105 / 0.096 | 2.3 | 1.0011 |
| 1.2 | 0.27 / 0.20 | 6.8 | 1.0036 |
| 1.8 | 0.45 / 0.30 | 13 | 1.0076 |
| 3.0 | 0.91 / 0.53 | 21 | 1.022 |

against a parked picture's grain of 5.0 / 3.7 and a flying frame's 16 / 10.

Congestus, opening view, 128 seeds:

| | rms | bias | largest | cover | changed sides of depth 0.05 | summed depth | thin sides' light |
|---|---|---|---|---|---|---|---|
| the tier | 0.024 | 0.013 | 0.55 | 51.44 % | 0.03 % | 1.0000 | 1.0000 |
| 0.3 | 0.055 | 0.032 | 1.6 | 51.44 % | 0.10 % | 1.0000 | 0.9998 |
| 0.6 | 0.19 | 0.14 | 5.2 | 51.45 % | 0.22 % | 0.9999 | 0.9985 |
| 1.2 | 0.65 | 0.58 | 15 | 51.37 % | 0.46 % | 0.9992 | 0.9930 |
| 1.8 | 1.30 | 1.23 | 28 | 51.28 % | 0.62 % | 0.9987 | 0.9874 |

against a parked picture's grain of 0.86 and a flying frame's 2.5 (cover is
the share of the picture whose mean depth is over 0.05; the reference's is
51.44 %).

- On the deck the error stays under a tenth of what the tier already shows
  through 1.8 degrees. On congestus it is nearly all bias, and by 1.2
  degrees it is the size of the parked grain: it would show in a parked
  picture.
- Where the cloud is: nothing appears where there is none; thin edges get
  more transparent with the angle (cover down 0.07 points at 1.2 degrees,
  0.16 at 1.8), and thin sides darker by 0.7 and 1.3 %. An edge does not
  move outward or thicken.
- Congestus at Low, 32 seeds, 1.2 degrees against the tier, seven views of
  which four look along and down at the cloud's sides (s1 to s4, at
  10235, 10235 and 1500 to 3500 m): rms 0.5 to 1.8 with noise and bias
  together, largest pixel 8 to 40; the difference pictures show speckle
  inside the cloud and no displaced edge.
- Not measured yet: the side views at Minimal with the bias separated, and
  a field stored as bricks (stratified, utah). Congestus on this card waits
  on the majorant build above.

## The sea's dark pixels in a single frame

In one frame at Minimal (DYCOMS, opening view) 1443 pixels of the sea are
under a fifth of their own mean, 1262 under a twentieth. A copy of the
shader that marks the rays `mc_sea_onward` gives no way on (the reflection
off the drawn facet goes below the mean plane or the horizon, so the ray
ends at the sea) marks 1415 pixels, and 1412 of the 1443 are among them:
those pixels keep the water's body and the glint and lose the reflected sky,
a median of 4 % of their mean. They are 5 % of the sea's pixels in a frame
(2 to 8 % by row), other pixels each frame. Under the deck the same rays are
2.7 % of the sea but are not dark there (median 27 % of the mean). No pixel
anywhere is zero, negative or not finite.

So the dots are the estimator's, and show in the frames after the hold is
reset. Removing them without moving the mean is lighting, not geometry: draw
the facet again on a rejection and weight the ray by the chance of
acceptance, which depends on the view's angle and the roughness only. Not
done; the sea's draw is `transport.wgsl`'s.

## Notes for the automatic tier and the visitor's flight

- witness's automatic tier only climbs and re-tests on every switch. On this
  card a probe frame at Low is 1.3 s or more, near the limit above.
- Minimal has `autoExposure` false, and witness's automatic tier mostly
  settles there on a busy card, so under witness the exposure is whatever
  glimpse last metered. What metering costs under witness is not measured
  yet.
- "Soft and grey at low tiers": Minimal and Low draw 0.2 and 0.35 of the
  window. The distance step is what could pay for more pixels: at 0.6
  degrees Minimal's frame in Chrome is a sixth of today's.
