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
