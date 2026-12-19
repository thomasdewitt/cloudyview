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
  runs past the driver's 10 s); `--lanes 65536` bakes it. TWP-ICE in the
  draft's demo set does not load (its ice block is the old format), so it is
  not here.
- A device lost on this card (a dispatch over about 10 s: a full 1920 x 1080
  witness frame in one draw is one) resets its ring and takes every other
  context on it down too, the Chromes included. Time at a tier's render
  size.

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
