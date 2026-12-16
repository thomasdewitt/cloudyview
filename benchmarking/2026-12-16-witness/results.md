# witness against the path tracer and the exact slab (2026-12-16)

RTX 5080, branch mc-witness. witness = the light bake (lightbake.wgsl: the
flux of scattered light per cell of 4 voxels, from the sun and the sky,
integer tallies) and the march (lightmarch.wgsl: the first scattering of the
sun's beam by the whole phase function, averaged over the disc; the rest of
the flux spread evenly over 4 pi, of which the share 1 - g counts; the
forward peak, f = 0.5, counted as beam). Linear radiance, no tone map.

## The bake is November's tally

TWP-ICE, 2^26 photons from the sun and from the sky, against November's
tally from the census branch (2^29 each, 2026-11-27-behold-majorants), cell
by cell in luminance over every cloudy cell: the scattered sun's flux
mine / November's 0.999-1.000 in every bin of optical depth toward the sun
from 0 to over 100 (median and ratio of sums), the sky's 0.994-1.001.

## A bug of this benchmark's, found on the way

The first TWP-ICE score was low (correlation 0.908, dark at view depth
3-30). `phase.ice_phase()` returns IceP11, which integrates to 4 pi; this
script wrapped it unnormalised, and the march read an ice asymmetry of -1.53.
The bake could not tell, because sampling uses only ratios. `grey()` now
normalises, as November's `phase_table` did, and the bake and the march raise
on a phase function that does not integrate to 1 (`require_normalised`).

## The optical depth toward the sun

soar's `light_march_tau`, a left sum on half-voxel steps, put the single
scattering of a thin tiled slab 2.3e-3 low, and stops after 512 steps (22 km
at TWP-ICE's step). The march now has its own (`lm_tau_toward`: the
midpoint rule, jumps past empty cells, no step limit). The grid made from it
and the march per point both meet the closed form within 3e-4
(`tests/renderer/test_lightmarch.py`).

## The exact slab (`slab_scores.py`, against `tests/renderer/slab.py`)

Droplets in colour, the sun 40 degrees from the vertical, radiance straight
up out of the top ("up", seen from above) and straight down out of the
bottom ("down", seen from below), the unscattered beam left out. 2^24
photons a bake; two bakes with different seeds differ by under 0.12 % in
every row, so what is left is the method. witness / exact, green:

| optical depth | 0.3 | 1 | 3 | 10 | 30 | 100 |
|---|---|---|---|---|---|---|
| up: witness | 1.017 | 1.042 | 1.051 | 0.969 | 0.946 | 0.935 |
| up: the beam not thinned | 1.018 | 1.054 | 1.080 | 0.985 | 0.953 | 0.934 |
| up: first scattering through the scaled cloud | 1.067 | 1.174 | 1.225 | 1.054 | 0.996 | 0.970 |
| up: the even part alone | 0.078 | 0.250 | 0.581 | 0.785 | 0.844 | 0.878 |
| down: witness | 0.921 | 0.767 | 0.515 | 0.527 | 0.931 | 1.036 |
| down: the beam not thinned | 0.897 | 0.732 | 0.559 | 0.656 | 0.950 | 1.036 |
| down: first scattering through the scaled cloud | 0.973 | 0.917 | 0.819 | 0.803 | 0.969 | 1.036 |
| down: the even part alone | 0.020 | 0.062 | 0.175 | 0.506 | 0.931 | 1.036 |

Seen from above, witness is within 5 % up to optical depth 10 and 6.5 % low
beyond. Seen from below, through a cloud of optical depth 1 to 10, it is a
quarter to a half too dark. The first scattering is exact (the thin-slab
test), so the missing light is scattered more than once and still on its
way forward: the broad forward lobe, not only the peak. An even source
cannot carry it. Counting the peak's light as beam, which November's march
did and which moves the demos' sums by under 0.5 %, takes some of it from the
zenith at depth 3 to 10 (0.52 against 0.66 with the beam exact): that light
is really spread a few degrees about the sun, not in the beam. Seeing the
first scattering through the scaled cloud makes up some of the deficit
below and overshoots above by up to 22 %: a cancellation, not a cure.

## The demos' opening views (`score_views.py`)

November's references (`temp/renders-2026-11-28/compare/<demo>` in the main
checkout: the path tracer at 1024 samples a pixel, 1920 x 963) and its
scores; witness baked at November's photon count, 2^29 from the sun and 2^29
from the sky, grey tables with albedo 0.9999, open box, black sea, the
demo's sky table. November saved no cloud mask; it is rebuilt from the
march's optical depth at the threshold that covers November's share of the
picture, and November's own pictures rescored with it agree with its stored
scores to 0.001 in sum and correlation. Sum of luminance over the mask,
pixel ratios 5/50/95 %, rms log ratio, correlation:

| demo | November 2b (first scattering exact) | witness |
|---|---|---|
| congestus | 0.962, 0.74/0.98/1.22, 0.145, 0.928 | 0.956, 0.73/0.97/1.21, 0.150, 0.924 |
| Utah | 0.808, 0.62/0.92/1.21, 0.209, 0.949 | 0.875, 0.60/0.93/1.23, 0.222, 0.891 |
| TWP-ICE | 1.045, 0.61/1.04/1.46, 0.348, 0.955 | 1.044, 0.62/1.04/1.45, 0.332, 0.955 |

November's even scattering (2a), for the record: 1.006/0.898, 0.610/0.526,
1.049/0.954 (sum/correlation, same order).

On congestus and TWP-ICE witness is November's 2b. On Utah the sun is in
the frame, behind the cloud, and witness's first scattering by the whole
phase function lights the silver lining next to it: within 5 degrees of the
sun witness / tracer is 1.37, from 5 to 40 degrees 0.84-0.87, beyond 0.96.
November's tracer took half of each scattering as straight on
(peak_share 0.5), which has no aureole, so near the sun it is the
reference, not witness, that is short; the corona below, against a tracer
that follows the peak whole, measures what witness does there. The 5-40
degree deficit is the slab's (seen from below, light that has come through
cloud). Seeing the first scattering through the similarity-scaled cloud
instead puts the forward peak's glare through Utah's silver lining at 400
times the tracer (sum 1.63, correlation 0.16): seen through the cloud as
thin as the beam is, it stays in bounds.

Costs (s), the GPU to itself:

| | congestus | Utah | TWP-ICE |
|---|---|---|---|
| field (voxels) | 2048 x 2048 x 385 | 2048 x 2048 x 495 | 1024 x 1024 x 206 |
| upload | 9.8 | 12.7 | 3.2 |
| majorant grid | 0.60 | 0.53 | 0.14 |
| bake, sun, 2^29 (events a photon) | 19.0 (164) | 67.6 (240) | 31.2 (360) |
| bake, sky, 2^29 | 25.2 | 63.7 | 30.1 |
| flux noise, median cloudy cell | 1.6 % | 1.5 % | 0.7 % |
| grid of the depth toward the sun | 0.18 | 0.53 | 0.02 |
| the even flux (beam taken out) | 0.01 | 0.01 | 0.00 |
| march, 1920 x 963, 4 rays a pixel: grid alone | 0.02 | 0.04 | 0.03 |
| the same, 16 voxels marched first (the default) | | 0.51 | |
| the same, marched all the way per point | 1.5 | 15.6 | 3.8 |

Upload, majorants and bake are once per field and sun; the grid and the even
flux once per sun; the march per view. The demo scores above were made with
4 voxels marched first; the grid alone and the march all the way give the
same scores to 0.005 in sum and 0.002 in correlation on all three.

## The grid of the depth toward the sun, against the march per point

Marigold's question: does the cache cost anything visible in thin cloud and
at edges? Luminance of witness from the grid / from the march all the way
per point, over the cloud's pixels:

| | congestus | Utah | TWP-ICE |
|---|---|---|---|
| grid alone: 99th percentile of the difference | 1.8 % | 5.9 % | 0.02 % |
| grid alone: pixels off by more than 5 % | 0.01 % | 1.5 % | 0 |
| at edges, 99th percentile | 1.1 % | 5.0 % | 0.16 % |

Utah, marching the first 4, 16, 64 voxels before reading the grid: 99th
percentile 4.4, 2.1, 0.4 %; pixels off by over 5 % 0.7, 0.13, 0.005 %; at
0.14, 0.51, 2.2 s a frame. The error falls with the distance marched, so it
is shadow edges along the whole way, not only the cloud's own sunlit face.
The per-point march has a point sun, so its shadows are harder than the
tracer's disc makes them (a 50 m texel is the disc's penumbra 5 km from the
cloud that casts it). Default: 16 voxels; per point is an option
(`direct_tau`).

## The corona (`corona.py`, `corona_figure.py`)

A tiled layer of droplets in colour, 1050-1450 m, column optical depth 0.3
to 3 (median 0.9), the sun at 35 degrees; the camera at 200 m looking at the
sun, 20 degrees across, 512 x 512. The path tracer follows the forward peak
whole (peak_share 0), 16384 samples a pixel in 17.4 s, 2.8 % noise a pixel;
witness baked with 2^26 photons (1.7 s) and marched in 0.04 s. Luminance,
witness / tracer, by angle from the sun's centre (the disc and a ring of 2.5
pixels left out):

| degrees | 0-1 | 1-2 | 2-3 | 3-4 | 4-6 | 6-8 | 8-10 | 10-15 |
|---|---|---|---|---|---|---|---|---|
| witness | 1.35 | 1.13 | 1.01 | 0.93 | 0.95 | 0.91 | 0.88 | 0.84 |
| the beam exact, seen through the scaled cloud | 1.30 | 1.09 | 0.98 | 0.90 | 0.93 | 0.89 | 0.87 | 0.85 |
| first scattering through the exact cloud | 1.10 | 0.91 | 0.82 | 0.75 | 0.76 | 0.71 | 0.67 | 0.61 |
| exact single scattering + even | 0.88 | 0.73 | 0.65 | 0.60 | 0.60 | 0.56 | 0.51 | 0.45 |

Correlation over the corona's pixels 0.999; the disc, pixels wholly inside
it, 1.009-1.017 (it holds the innermost aureole too). The ring appears in
witness where the tracer has it, a little crisper (the dip to 0.73 at 2
degrees and the rise to 1.08 at 2.7 in the ratio). Exact single scattering
misses up to half the light: the peak's repeated scatterings are real
light, and counting the peak's share as beam puts it back, but too near the
sun (1.35 inside a degree), because n scatterings through the peak spread
it about root n times as wide where witness spreads it once. Beyond 4 degrees the
deficit grows with angle, the slab's again: the broad lobe's second and
later scatterings, which an even source cannot carry forward.

## What this says about the method

Where witness is off, it is off for one reason: light scattered more than
once that is still going forward. It shows seen from below at optical
depth 1-10 (slab: a quarter to a half dark), in transmitted light round the
sun (Utah 5-40 degrees, 0.84-0.87; corona beyond 4 degrees, 0.84-0.95),
and, the other way, in the peak's light piled up within a degree of the
sun. Everything else (geometry, the bake, the first scattering, the sky)
meets its exact answer to within noise. A bake that also kept the direction
of the scattered light in each cell (the net flux, three more tallies per
cell and channel, or luminance only) would let the march give the rest of
the light a forward lobe instead of none; it is not built.
