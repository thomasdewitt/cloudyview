# The sea in flight, the history, and witness's tiers

2026-12-21 to 22, by the session that had the sea, the frame's history and the
quality tiers. Thomas's words for the first: "the ocean has bad reflection
speckles, they seem to "jump" in right when motion stops. motion is mostly
fine, stills are fine. That's for witness", and "It will need to be
approximated in some better way." For the last: tiers "much better spaced",
the resolution cranked "much further down across the board (spaced evenly in
compute), keeping high similar", and no Max in glimpse.

Cards: an RTX 5080 and the integrated Radeon 610M of the same machine. Unless
said otherwise frames are 1920 x 1080 in Chrome, and a "level" is one of 255.

## The jump at a stop

Two things made it.

1. A hold rung that changed only how the march samples (the last one at Medium
   and at Low) threw the history away with the average, so one raw frame, one
   ray a pixel, was shown alone. And the first held sample was given a third of
   the history's weight, with the hand-over to the held average done in eight
   frames, while that average was still the noisier of the two. Now every rung
   begins from the history, which counts for up to 16 samples at the stop
   (`REPROJECT_PARK_CARRY`), and the hand-over takes 16 frames
   (`REPROJECT_BRIDGE_FRAMES`). Past 16 more carry changes nothing.
2. What that raw frame showed was the sea's reflection as one real facet's ray a
   pixel. What a facet meets (cloud, gap, the glow round the sun) differs so
   much from one to the next that one ray is mostly noise.

`stop.mjs` flies, stops, and writes the frames; `stop.py` compares them with the
view held to convergence. A speck is a pixel whose fine detail (its difference
from the 5 x 5 mean round it) is more than 12 levels off the reference's. In
10,000 pixels, on the 5080:

| | flying | first held frame | after |
|---|---|---|---|
| congestus, Medium, before | | 1905 (the raw frame) | |
| congestus, Medium, after 1 alone | | 6 | |
| congestus, High, after 1 alone | 0 | | 18.7 at frame 8 |
| congestus, High and Low, now | 0 | 0 | 0 in every frame |
| DYCOMS, High, now | 968 | 221 | 80, 54, 28, 14 (frame 8), 1.3 (12), 0 |
| DYCOMS, Medium, now | 899 | 431 | 369 ... 48 (frame 6), 0.1 (32) |

DYCOMS is still far from its converged picture while it flies, and closes on it
from the first held frame without a step back. How much of its count is sea and
how much cloud was not separated.

## The sea from a table

In flight the reflection of the sky and the clouds in the sea is read from a
table of the light that comes down on the sea: 48 x 48 places, 32 azimuths and
16 heights, marched once from whatever light is in use (`seasky.wgsl`,
`seasky.py`, `seasky.js`). A pixel of the sea has no ray of its own then
(`"table"`): it takes the table's light over eight facets drawn. A held view's
last rung, a video and a still trace a real facet's ray (`"guided"`), chosen
among the eight by what the table says each has and weighted so that its mean is
the real facets' whatever the table holds. `"traced"` is the plain real facet
both are checked against.

**Bias** (`sea_bias.py`; mean of the sea against `"traced"`): `"guided"` within
0.05 % everywhere. The table is within 1 % in most views; at ten places a field
.2 to .9 % on average; at worst 6.5 %, at single places looking toward a low sun
(stratified, sun at 4.5 degrees).

**Noise** of one frame, as a share of the mean: traced .43 to .56, guided .22,
table .13 to .15.

**Cost**, whole frame, ms, table / guided / traced, before the march's own
speedups of the same night:

| | opening | under cloud | 30 degrees down |
|---|---|---|---|
| 5080, DYCOMS, Minimal | .25 / .66 / .36 | .32 / .71 / .33 | .30 / .76 / .39 |
| 5080, DYCOMS, Medium | 4.5 / 13.0 / 11.2 | 4.3 / 15.9 / 18.3 | 1.0 / 10.1 / 19.6 |
| 5080, DYCOMS, High | 57 / 99 / 170 | 56 / 122 / 155 | 28 / 113 / 143 |
| Radeon, DYCOMS, Minimal | 5.8 / 19.2 / 9.8 | 6.4 / 21.2 / 14.4 | 3.2 / 20.8 / 11.5 |
| Radeon, DYCOMS, Low | 39 / 138 / 77 | 42 / 167 / 92 | 22 / 197 / 98 |

So a guided ray is dearer than a plain one in flight, and the table is up to ten
times cheaper than either (`WITNESS_SEA_SAVES`).

Tried and left:

- A factor for the sun's glow, on the guess that the glow was what the table
  lost toward a low sun. It made the error larger: the glow is not the cause.
- What the low sun's error is, is the table's grain in direction. Stratified,
  toward its sun at 4.5 degrees, table over reference: 1.057 at 32 x 16
  directions, 1.040 at 48 x 24, 1.030 with a finer step as well, 1.015 at
  128 x 64. That last is 68 MB and 2.7 s to make on the 5080, against 4 MB and
  0.1 s, and it is the light of a flight, so the coarse one is kept.
- 16 voxels marched toward the sun before the grid, in the table's rays: no
  difference (1.057 and 1.057). But a table made with other settings than the
  march it is compared with reads as half a percent of bias that is not there.
- The height of the plane the table is made at, on congestus from 25 to 2335 m:
  the mean stays within 1.4 % in every direction looked at, with no height best
  in all of them.

## The history

**The drift budget.** `REPROJECT_DRIFT_BUDGET_PX`, how far the old samples of a
pixel may have slid before they are let go, went from 1 pixel to a quarter.
Error in flight against the converged picture, RMS in levels, High:

| | 1.0 | 0.25 |
|---|---|---|
| congestus, over the sea | 2.95 | 1.70 |
| congestus, ahead | 1.05 | .73 |
| DYCOMS | 3.05 | 1.89 |
| stratified | 5.26 | 4.04 |
| glimpse, High | 2.63 | 1.84 |
| the night city, High | 8.43 | 7.80 |

Every tier gains. Two views lose a little: DYCOMS flown sideways (1.83 to 2.01)
and Minimal ahead (3.68 to 3.94). At a quarter pixel the other settings of the
history are flat (the width a sample is spread over, how much a hole is filled
by, how hard an old sample is held to its neighbours, how long it lives), so
they are as they were. Letting old samples be, without holding them to their
neighbours, is much worse: ghosts. Nothing in the history is anything but
samples that were marched.

**The draws.** Over frames, a pixel's random numbers are now places of one even
sequence and not independent draws (`draws.wgsl`), which is what an average over
frames wants.

Over the *picture* the same idea is a dead end here. The places of the steps and
the facets by an R2 sequence or interleaved gradient noise across neighbouring
pixels, against a random place for each: within .1 of a level on congestus and
slightly noisier on DYCOMS and stratified, in all three trees tried. Why was not
looked into.

**The renderer in files.** `renderer.js` is now a class over `renderer/*.js` by
concern, with no line of a method changed; pinned stills hash the same before
and after.

## The tiers

What a tier may differ in, scored in flight (`flight.mjs`, `flight.py`): four
flights at 30 frames a second, each frame against the view held to convergence
at the same camera, RMS in levels. "Ahead" is over congestus, "level" over DYCOMS
at 200 m/s, "turning" over DYCOMS at 1500 m/s and 20 degrees a second, "low sun"
over stratified.

| | scale | step no shorter than | grid | ahead | level | turning | low sun |
|---|---|---|---|---|---|---|---|
| High | 1 | 0.15° | full | .71 | 1.88 | 2.15 | 3.99 |
| | 1 | 0.3° | full | .74 | 1.88 | 2.15 | 4.03 |
| Medium | .5 | 0.3° | full | 1.18 | 2.28 | 2.46 | 4.19 |
| | .5 | 0.3° | half | 1.18 | 2.29 | 2.46 | 4.22 |
| | .5 | 0.6° | half | 1.20 | 2.29 | 2.47 | 4.22 |
| Low, before | .35 | 1.2° | half | 1.74 | 2.46 | 2.66 | 4.43 |
| | .3 | 0.6° | half | 1.83 | 2.60 | 2.80 | 4.51 |
| | .25 | 0.6° | half | 2.13 | 2.77 | 2.95 | 4.57 |
| Minimal, before | .125 | 1.8° | small | 3.95 | 3.33 | 3.58 | 5.12 |
| | .125 | 1.2° | small | 3.81 | 3.34 | 3.60 | 5.09 |
| | .125 | 1.2°, step 1 | small | 3.84 | 3.34 | 3.60 | 5.09 |

(Congestus's grid is at half whatever is asked: the full one is over the budget.)

So the render scale is the one thing that shows. The angle, the grid and the
step do not, at any scale, and the history hides most of the scale: from High
to Medium a quarter of the rays is .1 to .5 of a level. Held, Medium on the half
grid is .2 levels from the full one.

What they save is not even over the cards and fields. On the Radeon over DYCOMS,
opening view, whole frame: High 2891 ms with no angle, 1420 at 0.15, 870 at 0.3;
Medium 310 on the full grid and 199 on the half. On congestus there the same
three Highs are 771, 941 and 796, and the two Mediums 232 and 239: nothing. On
the 5080 over DYCOMS High is 28, 19 and 12.6 ms. Longer cells of the air at
Medium (0.05 to 0.2 in optical depth) and Minimal's step of 1.5 voxels save
nothing any more: the march's own speedups of this night took that time already.

The table, then: each tier at half the scale of the one above it, the angle and
the grid where they save and do not show, one step length for all, and every
held view ending on High's march with no angle and real facets.

| | scale | step no shorter than | air's cells | grid |
|---|---|---|---|---|
| High | 1 | 0.3° | 0.05 | full where it fits |
| Medium | 0.5 | 0.3° | 0.1 | half |
| Low | 0.25 | 0.6° | 0.2 | half |
| Minimal | 0.125 | 1.2° | 0.2 | half, or a quarter |

Whole frame in flight, ms, as they ship (`cost.mjs`, 1920 x 1080, the median of
three to seven runs), and each tier over the one below it:

TIMES
