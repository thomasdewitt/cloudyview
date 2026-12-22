# witness's march, several times cheaper

2026-12-21 to 22, by the session that had `shader/lightmarch/`. The task: a
march that flies on ordinary laptops, with no cloud geometry invented and High,
stills and held views converging to the picture they had.

Cards: the integrated Radeon 610M, which decides, and an RTX 5080 in the same
machine. Unless said otherwise times are the Python host's, one dispatch a
picture at 1920 x 1080 times the tier's scale, the least of 4 or 5 timings, the
forms compared taking turns in one process (`march_lab.py`). "Before" is
d1489ce. Views are those of `../2026-12-17-browser-lighting/tier_views.json`.

## Times

The march alone, a real facet's ray on from the sea in both, each of the
night's three steps over the march before (tiers as they are now):

| High | opening: before, ms | 1 | 2 | 3 | under: before, ms | 1 | 2 | 3 | down30: before, ms | 1 | 2 | 3 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| DYCOMS | 70 | 0.78 | 0.77 | 0.61 | 78 | 0.77 | 0.76 | 0.56 | 69 | 0.75 | 0.75 | 0.51 |
| stratified | 141 | 0.55 | 0.53 | 0.48 | 169 | 0.50 | 0.44 | 0.43 | 151 | 0.36 | 0.35 | 0.32 |
| congestus | 62 | 0.50 | 0.43 | 0.43 | 135 | 0.53 | 0.42 | 0.39 | 123 | 0.47 | 0.36 | 0.34 |
| Utah | 121 | 0.46 | 0.38 | 0.37 | 146 | 0.44 | 0.36 | 0.34 | 151 | 0.37 | 0.31 | 0.28 |

| Low | opening: before, ms | 1 | 2 | 3 | under: before, ms | 1 | 2 | 3 | down30: before, ms | 1 | 2 | 3 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| DYCOMS | 60 | 0.81 | 0.78 | 0.63 | 66 | 0.76 | 0.76 | 0.60 | 69 | 0.77 | 0.77 | 0.53 |
| stratified | 139 | 0.43 | 0.48 | 0.45 | 189 | 0.42 | 0.39 | 0.36 | 229 | 0.31 | 0.29 | 0.27 |
| congestus | 67 | 0.51 | 0.44 | 0.43 | 161 | 0.51 | 0.42 | 0.40 | 165 | 0.45 | 0.35 | 0.34 |
| Utah | 127 | 0.47 | 0.37 | 0.37 | 159 | 0.45 | 0.35 | 0.34 | 196 | 0.37 | 0.30 | 0.28 |

(The Radeon, High at a fifth of its size: a whole frame there takes it seconds.
One run each.)

So the three steps leave .28 to .61 of the march's time at High and .27 to .63 at
Low. As flown the sea is read from its table as well (`sea-and-tiers.md`), which
saves most looking down. Before → now, ms, on the Radeon (High drawn at .2 of its
width and height, Medium at .3 in place of its .5):

| Radeon | High: opening | High: under | High: down30 | Medium: opening | Medium: under | Medium: down30 | Low: opening | Low: under | Low: down30 | Minimal: opening | Minimal: under | Minimal: down30 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| DYCOMS | 70 → 26.3 | 77 → 26.9 | 69 → 8.9 | 135 → 45.0 | 150 → 47.1 | 150 → 16.9 | 62 → 20.7 | 65 → 22.2 | 71 → 9.4 | 10.7 → 4.5 | 11.6 → 4.8 | 11.3 → 2.0 |
| stratified | 139 → 56.6 | 168 → 41.1 | 152 → 8.0 | 270 → 93.7 | 357 → 85.2 | 434 → 14.8 | 140 → 49.3 | 179 → 44.0 | 217 → 8.5 | 30 → 11.9 | 37 → 9.2 | 44 → 2.1 |
| congestus | 60 → 25.7 | 131 → 27.1 | 120 → 11.5 | 132 → 56.4 | 282 → 52.1 | 264 → 22.1 | 60 → 28.6 | 150 → 27.4 | 153 → 14.2 | 12.2 → 6.0 | 29 → 6.2 | 31 → 3.5 |
| Utah | 117 → 36.2 | 139 → 28.0 | 151 → 7.0 | 249 → 71.2 | 295 → 50.6 | 335 → 11.3 | 123 → 37.1 | 159 → 27.6 | 196 → 6.8 | 25 → 8.4 | 32 → 6.6 | 39 → 2.1 |

The geometric mean of now over before: High .19, Medium .16, Low .17, Minimal
.21; with real facets, the march's part of it, .41, .38, .40 and .43. On the
5080, High and Medium at their own sizes (Low and Minimal took it .4 to 5 ms
before, too little to time well beside other work):

| 5080 | High: opening | High: under | High: down30 | Medium: opening | Medium: under | Medium: down30 |
|---|---:|---:|---:|---:|---:|---:|
| DYCOMS | 21 → 5.6 | 24 → 5.7 | 24 → 2.1 | 3.8 → 1.4 | 4.2 → 1.5 | 4.0 → 0.5 |
| stratified | 28 → 8.8 | 36 → 8.2 | 41 → 1.8 | 7.5 → 2.6 | 9.1 → 2.3 | 9.8 → 0.6 |
| congestus | 9.3 → 4.8 | 35 → 5.5 | 38 → 2.8 | 3.2 → 1.7 | 11.1 → 1.9 | 11.4 → 1.1 |
| Utah | 24 → 7.3 | 38 → 5.8 | 50 → 1.9 | 8.5 → 2.5 | 12.2 → 1.9 | 13.2 → 0.6 |

Geometric means there: .15 and .19, with real facets .42 and .42.

Whole frames in Chrome on the Radeon at 1920 x 1080 (`cost.mjs`), median ms:
d1489ce with the tiers' present settings → 67a83f5. This is the night's work on
the march, the sea and the history together, not the march's alone:

| | Medium: opening | Medium: under | Medium: down30 | Low: opening | Low: under | Low: down30 | Minimal: opening | Minimal: under | Minimal: down30 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| DYCOMS | 563 → 145 | 642 → 155 | 720 → 66 | 106 → 38 | 117 → 39 | 116 → 16.7 | 18.6 → 8.1 | 24 → 8.3 | 21 → 4.9 |
| stratified | 574 → 195 | 757 → 193 | 841 → 52 | 127 → 55 | 204 → 51 | 192 → 14.1 | 24 → 13.2 | 33 → 12.9 | 35 → 5.0 |
| congestus | 431 → 180 | 844 → 180 | not run | 99 → 35 | 186 → 34 | not run | 17.6 → 8.9 | not run | not run |

Low's settings were heavier in d1489ce: with those its frames took 129, 142 and
150 ms on DYCOMS, 161, 265 and 282 on stratified. Utah was not timed in Chrome,
nor congestus 30 degrees down (the runs met their time limit).

A frame at Low in Chrome is the march and some 10 to 15 ms more: DYCOMS's
opening view takes 38 ms, of which the march is 21 in the Python host, and with
a quarter of the march's pixels it still takes 15 to 20. That rest, the history
and the picture made from it, is now the next thing to make cheaper on such a
card.

## What was done

**1. The air's light is read once a cell of air** (cbab25c). The march used to
read it at every step and every segment of clear air: half to nine tenths of a
frame. Now a ray's air is cut into cells by optical depth and height, wherever
the cloud is, and each cell's light is read at one point, drawn in proportion to
what a point sends to the camera (a reservoir of one over the cell's
stretches). The mean is the integral however long a cell is; its length sets
only the noise, so the tiers differ in it (`airDtau`). With it: a ray with
little left goes on one time in four with four times the weight, where it was
given up before; steps in cloud grow as the light left falls; one loop with one
place in the code for each kind of read; empty cells crossed by hops that know
the ray's octant.

**2. Hops by boxes, not cubes** (442cfa8). The empty space round a cell is kept
as the largest of 15 boxes, 1, 2 or 4 times as wide as high, 4 bits an octant:
cloud fields are layers. Two hops a turn, and the search for cloud no longer
waits for the air.

**3. Less kept, and light read where it counts** (64d6eb2). One transmittance
and the cloud's depth so far in place of three transmittances; random numbers
made where they are drawn. A step that adds little to its pixel has its light
(the depth toward the sun, the flux) read one time in up to four, and counted
for as many. No occupancy read while the ray is in cloud. The cloud is still
read at every step.

## Errors

Against the march before at half the step (High; the others at their own step),
a quarter of the air's cells and no ray given up; 768 rays a pixel, three views a
demo (`march_lab.py --pics`, `march_errors.py`). Each cell: the largest error of
the mean over the three views and the three colours, and the largest RMS
difference in levels of 255, with the part of it that is the two pictures' own
noise in brackets. Pixels that see the sun's own disc are in none: in
stratified's opening view a few of them hold 77 % of the air's light, and the
mean then tells how many rays met the disc (it came out at -.15 % with 768 rays
a pixel and +1.3 % with 3072; without them -.02 and -.01 %).

| | air | cloud | sea, real facets | sea, by its table |
|---|---|---|---|---|
| High, DYCOMS | -0.01 %, 0.05 (0.06) | +0.01 %, 0.03 (0.03) | +0.05 %, 0.52 (0.51) | -0.04 %, 0.53 (0.50) |
| High, stratified | -0.02 %, 0.04 (0.04) | +0.01 %, 0.11 (0.11) | -0.04 %, 0.76 (0.75) | -5.99 %, 3.94 (0.71) |
| High, congestus | +0.01 %, 0.03 (0.02) | +0.02 %, 0.07 (0.05) | +0.10 %, 0.65 (0.64) | -0.40 %, 0.95 (0.59) |
| High, Utah | +0.01 %, 0.03 (0.03) | -0.01 %, 0.06 (0.06) | +0.03 %, 0.75 (0.75) | +3.15 %, 5.07 (0.68) |
| Medium, DYCOMS | -0.01 %, 0.04 (0.04) | +0.02 %, 0.05 (0.05) | +0.06 %, 0.52 (0.52) | -0.05 %, 0.53 (0.49) |
| Medium, stratified | +0.02 %, 0.04 (0.05) | -0.01 %, 0.07 (0.07) | -0.03 %, 0.76 (0.75) | -6.14 %, 4.05 (0.71) |
| Medium, congestus | +0.01 %, 0.05 (0.04) | +0.02 %, 0.08 (0.04) | +0.11 %, 0.65 (0.64) | -0.37 %, 0.96 (0.59) |
| Medium, Utah | +0.02 %, 0.03 (0.03) | +0.02 %, 0.06 (0.05) | +0.05 %, 0.75 (0.75) | +3.20 %, 5.10 (0.68) |
| Low, DYCOMS | -0.01 %, 0.01 (0.01) | +0.04 %, 0.07 (0.07) | -0.08 %, 0.54 (0.53) | -0.10 %, 0.53 (0.49) |
| Low, stratified | +0.04 %, 0.05 (0.04) | -0.03 %, 0.09 (0.09) | -0.05 %, 0.76 (0.75) | -6.17 %, 4.05 (0.71) |
| Low, congestus | +0.04 %, 0.05 (0.04) | -0.01 %, 0.07 (0.06) | +0.05 %, 0.65 (0.64) | -0.40 %, 0.95 (0.59) |
| Low, Utah | +0.02 %, 0.04 (0.04) | +0.01 %, 0.07 (0.08) | -0.05 %, 0.76 (0.76) | +2.97 %, 5.03 (0.68) |
| Minimal, DYCOMS | +0.02 %, 0.16 (0.15) | +0.04 %, 0.07 (0.07) | -0.08 %, 0.54 (0.54) | -0.33 %, 0.55 (0.50) |
| Minimal, stratified | +0.04 %, 0.07 (0.08) | +0.06 %, 0.15 (0.15) | +0.03 %, 0.76 (0.76) | -6.22 %, 3.97 (0.72) |
| Minimal, congestus | +0.07 %, 0.06 (0.04) | +0.02 %, 0.12 (0.13) | +0.10 %, 0.66 (0.65) | -0.44 %, 0.94 (0.59) |
| Minimal, Utah | +0.02 %, 0.06 (0.07) | +0.01 %, 0.15 (0.15) | -0.03 %, 0.77 (0.77) | +2.55 %, 4.95 (0.69) |

**The price is noise in the low tiers.** One frame's noise as flown, one ray a
pixel, levels RMS, before → now, looking 30 degrees down, the opening view, and
from under (DYCOMS and congestus have too little air in some to count):

| | High: air | High: cloud | High: sea, by its table | Low: air | Low: cloud | Low: sea, by its table |
|---|---|---|---|---|---|---|
| DYCOMS | 1.4 → 1.3 | 0.6 → 0.8, 0.8 → 1.2, 0.5 → 0.7 | 7.5 → 2.3, 13.5 → 4.9, 8.6 → 2.3 | 0.2 → 0.7, 0.2 → 0.5, 0.2 → 0.5 | 0.6 → 1.1, 0.7 → 2.0, 0.4 → 0.8 | 7.3 → 2.4, 13.4 → 4.8, 8.4 → 2.4 |
| stratified | 0.5 → 0.8, 1.0 → 0.9, 0.8 → 1.1 | 3.9 → 4.0, 1.1 → 1.4, 1.7 → 1.9 | 8.2 → 2.4, 19.7 → 6.1, 2.5 → 0.7 | 0.4 → 1.9, 1.5 → 1.7, 0.7 → 1.7 | 3.3 → 4.2, 1.1 → 1.6, 1.6 → 2.0 | 8.3 → 2.4, 20.2 → 6.2, 2.6 → 0.8 |
| congestus | 1.2 → 0.6, 0.8 → 1.3 | 1.2 → 1.5, 2.6 → 2.7, 1.8 → 1.9 | 11.4 → 3.5, 16.2 → 5.0 | 0.5 → 3.0, 1.2 → 0.8, 0.8 → 3.8 | 1.2 → 3.1, 2.3 → 2.5, 1.7 → 2.8 | 11.2 → 4.0, 16.2 → 5.0 |
| Utah | 0.4 → 0.8, 1.5 → 2.4, 0.8 → 1.1 | 0.6 → 1.1, 2.9 → 3.1, 2.4 → 2.6 | 12.6 → 3.2, 18.7 → 6.5, 7.1 → 1.9 | 0.4 → 3.4, 1.4 → 3.8, 0.8 → 2.1 | 0.7 → 3.8, 2.7 → 4.0, 2.3 → 3.0 | 12.4 → 3.5, 18.5 → 6.7, 7.2 → 3.1 |

In air and cloud at High it is up to 1.9 times what it was, at most 4 levels. At
Low the air has
one light read for each .2 of optical depth, and looking down a long way through
air (congestus, Utah) its noise goes from .5 to 3 or 3.4 levels, and a far
cloud's behind it with it. The sea's fell by three to four, and is still the most
in most views. With cells of .1 at Low the air has 1.5 and 1.6 levels in those two
views, with .05 it has .8; what those cost on the Radeon is not measured
(constants.js `airDtau`, a number a tier).

- The optical depth returned beside the picture is up to 10 % more than before
  just over the horizon in two views (stratified and Utah, 30 degrees down).
  It is cloud behind air that has already spent the ray: the march before closed
  such a ray at its first step in cloud and counted none of it. With closing
  turned off both count more there. Nothing in the package reads that depth
  but the tests.
- Two pictures' difference is not split into halves of the seeds here: a
  pixel's places under two seeds differ by one number for the whole picture, so
  frames of two seeds can follow each other by up to .7, either way. Over 48
  seeds the mean comes out as evenly as it did before.

## What decides the time on the Radeon

- **Registers.** A shader of up to 128 vector registers runs 8 waves a SIMD;
  at 168 it runs 6, and that costs 10 to 30 %. The first form of step 3 went
  over, and was slower on three demos with fewer reads. That is why a ray keeps
  so little from turn to turn. 96 would give 10 waves, some 11 % more, and is out
  of reach without splitting the shader.
- **What is left at Low**, sea from its table, as the share of the frame saved
  if it were free: the air's light 10 to 36 %, the cloud's light 6 to 24 %, both
  30 to 43 %. The rest is the loop: turns, hops, reads of the cloud. The air's
  arithmetic is nothing (a constant in its place: no faster).
- **Chrome** compiles much the same shader as the Python host (128 registers, 8
  waves both). Its bounds checks on every read cost nothing that
  stood out of the scatter: DYCOMS at Low 38 ms with them, 35 without.

## Tried and left

Leans (moves the mean):

- The air's light ratio from the coarse grid in cells with cloud: cloud +.3 %.
- Densities gathered apart from the drawn point: +.35 %.
- Steps growing by the thinned light, or by 1 over the light left, or by up to 8
  on the way on from the sea: up to +1.5 %.
- Ending a ray at the cutoff, as before: the sea .2 to .6 % dark.
- One stretched random number for all of a reservoir's choices: its bits run
  out after some 16, and the two hosts' compilers then differ.

Sound, but no faster:

- The same reads at several places in the code: 1.27 to 1.82 times slower. Rays
  of a tile wait for each other at each.
- Several full steps sought a turn; chains of 1 or 8 hops against 2; other sets
  of boxes; clipping to the cloud's slab; the exact shortening of a hop.
- Reads issued together, ahead of being needed: 1.03 to 1.24 times slower.
- Switches compiled in and not read from the parameters: a third fewer
  instructions, 0 to 6 % less time on DYCOMS. Ice compiled out of a field with
  none: 0 to 3 % there, not done (a shader variant more in both hosts).
- Longer air cells still at Low (1000 to 4000 m, .4 of optical depth): the same
  mean, 0 to 30 % less time, 1.4 to 2.4 times the air's noise.
- A mip pyramid of the cloud for the low tiers: its blur shows at Low, and
  extinction reads no longer lead (doubling them costs 2 to 15 %).
- Workgroups of 8 x 4 in place of 8 x 8: up to 21 % faster on the Radeon in the
  Python host. The browser draws with a fragment shader, whose tiles are the
  driver's; a compute path there is not tried.

## Checked

On 7385fe8, the three steps with the night's other work and the new bake merged:
`test_lightmarch.py` (67), `test_lightmarch_air.py`, lint, the tiers' and the
JavaScript host's tests (277), the browser's march against Python's, the hops,
the sea's table and the bricks (62), all pass; `tint_check.mjs` 633 modules, none
failed. On 67a83f5, before the bake: `tests/app` (549 and 1 skipped), library and
tooling (408), the rest of `tests/renderer` (120). The eight goldens fail, as
they did before the night's march, and are not re-baked. Flown in Chrome on the
5080 at High, Medium and Low (DYCOMS, stratified, congestus), looked at against
the held picture.

Three tests changed. `test_brick_hops.py` and `test_field_bricks.py` hold the
boxes and not the cubes. `test_lightmarch.py`'s thin slab against the exact single
scattering takes 256 rays a pixel in place of 16, at the same tolerances: steps
that thin have their light read one time in four, so a pixel is noisier.

The longest ray in 55 million over Utah (160 cameras, some level, along an axis
or on the box's edge; two sea modes, three distance steps) takes 3577 turns of
the loop, against a limit of a million; no NaN.

## Scripts

`march_lab.py` times or pictures several forms of the march in turn, other
commits' shaders among them; `march_errors.py` compares its pictures;
`../2026-12-18-witness-perf/tier_profile.py` has the counters and the "read
taken out" variants for the march as it is now.
