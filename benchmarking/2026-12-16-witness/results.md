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

## The air, scored again after the two float fixes (2026-12-17)

`score_air.py` at `3471f03` (the march's hair that grows with the point,
the bake's air tally walking on level and column indices; the code merged
into monte-carlo-core as `e932075`), the even demos, both views, 480 wide,
witness baked at 2^26 photons in 8 rounds, the tracer's pictures of 12-16
(2048 samples a pixel). The tracer's noise is the scatter of each kind's
sum over 8 more seeds at 2048 samples (`tracer_scatter.py`; the film's own
error before `5dbeab3` is too small at bright pixels), in green. The
scores of 12-16 are in brackets; stratified had none.

**What the fixes moved.** The march's stopping transmittance changed
between the two runs as well (1e-4 to 3e-3, `0e6b0e8`), so dycoms and
congestus were also marched at 1e-4 from the same 1 km bakes. In green, at
1 km: from the fixes (new at 1e-4 against 12-16) every kind of pixel moved
by at most 0.14 % (clear sky +0.08 / +0.02 % dycoms opening / under, +0.07
/ -0.05 % congestus; floor +0.10 / +0.05, +0.06 / -0.14 %; cloud 0.00 to
-0.08 %), about a bake's own noise; from the cutoff (3e-3 against 1e-4,
same bake) cloud -0.15 to -0.44 %, clear sky 0 to -0.30 % (-0.71 % in
congestus's under view with the profile alone), floor nothing. The
cutoff also raises dycoms's clear-sky correlation, 0.47 to 0.55 (opening)
and 0.40 to 0.43 (under); dycoms's clear sky is 1 % of the picture, at the
horizon. So the light the old tally dropped, within about 5 degrees of
level, did not reach these scores at these suns; what the bug cost was
time (bakes 12 to 37 times slower at 4.5 degrees) and the hang. Utah
(no run at 1e-4) moved by at most 0.5 % except its opening view's floor,
the floor seen far off (9.5 % of the picture): 0.5, 0.6 and 1.3 % at 2 km,
1 km and 500 m, the floor in shade 1.7 % at 500 m, both ways; Utah's grid
cells are the noisiest (0.6, 0.9, 1.5 % a cell, median).

**dycoms, opening.**

| pixels | share | tracer noise | grid | sum r g b [12-16] | correlation r g b [12-16] |
|---|---|---|---|---|---|
| clear sky | 1% | 0.44 % | 2 km | 1.018 1.017 1.026 [1.022 1.020 1.028] | 0.52 0.55 0.42 [0.41 0.47 0.39] |
| | | | 1 km | 1.019 1.019 1.026 [1.023 1.020 1.028] | 0.52 0.55 0.43 [0.41 0.47 0.39] |
| | | | 500 m | 1.025 1.024 1.031 [1.028 1.025 1.032] | 0.52 0.56 0.43 [0.42 0.49 0.40] |
| | | | profile | 1.015 1.014 1.023 [1.020 1.017 1.026] | 0.50 0.53 0.41 [0.39 0.44 0.37] |
| floor | 32% | 0.46 % | 2 km | 0.971 0.980 1.001 [0.970 0.980 1.002] | 0.93 0.94 0.93 [0.93 0.94 0.93] |
| | | | 1 km | 0.984 0.992 1.007 [0.983 0.991 1.007] | 0.93 0.94 0.93 [0.93 0.94 0.93] |
| | | | 500 m | 1.010 1.016 1.028 [1.009 1.016 1.027] | 0.93 0.94 0.93 [0.93 0.94 0.93] |
| | | | profile | 0.959 0.969 0.992 [0.959 0.969 0.992] | 0.93 0.94 0.93 [0.93 0.94 0.93] |
| cloud | 67% | 0.07 % | 2 km | 0.911 0.897 0.902 [0.912 0.899 0.904] | 0.79 0.75 0.72 [0.79 0.75 0.72] |
| | | | 1 km | 0.911 0.897 0.902 [0.912 0.899 0.903] | 0.79 0.75 0.72 [0.79 0.75 0.72] |
| | | | 500 m | 0.914 0.901 0.905 [0.915 0.902 0.906] | 0.79 0.75 0.72 [0.79 0.75 0.72] |
| | | | profile | 0.911 0.898 0.903 [0.913 0.900 0.905] | 0.79 0.75 0.72 [0.79 0.75 0.71] |

**dycoms, under.**

| pixels | share | tracer noise | grid | sum r g b [12-16] | correlation r g b [12-16] |
|---|---|---|---|---|---|
| clear sky | 1% | 0.34 % | 2 km | 1.007 1.003 1.002 [1.011 1.006 1.003] | 0.37 0.42 0.19 [0.31 0.39 0.18] |
| | | | 1 km | 1.004 1.000 0.999 [1.008 1.002 1.000] | 0.38 0.43 0.21 [0.32 0.40 0.19] |
| | | | 500 m | 1.000 0.996 0.995 [1.004 0.999 0.996] | 0.38 0.44 0.21 [0.32 0.41 0.18] |
| | | | profile | 1.014 1.009 1.008 [1.017 1.012 1.009] | 0.35 0.40 0.18 [0.29 0.37 0.17] |
| floor | 55% | 0.09 % | 2 km | 1.021 1.022 1.026 [1.021 1.022 1.026] | 0.96 0.97 0.96 [0.96 0.97 0.96] |
| | | | 1 km | 1.017 1.019 1.020 [1.018 1.018 1.021] | 0.96 0.97 0.96 [0.96 0.97 0.96] |
| | | | 500 m | 1.010 1.010 1.013 [1.009 1.010 1.012] | 0.96 0.97 0.97 [0.96 0.97 0.97] |
| | | | profile | 1.036 1.037 1.039 [1.037 1.037 1.039] | 0.96 0.97 0.96 [0.96 0.97 0.96] |
| cloud | 44% | 0.03 % | 2 km | 1.120 1.116 1.105 [1.123 1.119 1.109] | 0.70 0.75 0.74 [0.71 0.75 0.74] |
| | | | 1 km | 1.117 1.113 1.102 [1.120 1.116 1.105] | 0.70 0.75 0.74 [0.71 0.75 0.74] |
| | | | 500 m | 1.115 1.110 1.099 [1.117 1.113 1.102] | 0.70 0.75 0.74 [0.71 0.75 0.74] |
| | | | profile | 1.133 1.129 1.118 [1.136 1.132 1.122] | 0.70 0.74 0.73 [0.71 0.75 0.74] |

**congestus, opening.**

| pixels | share | tracer noise | grid | sum r g b [12-16] | correlation r g b [12-16] |
|---|---|---|---|---|---|
| clear sky | 50% | 0.05 % | 2 km | 1.058 1.042 1.026 [1.059 1.043 1.027] | 0.92 0.94 0.93 [0.92 0.94 0.93] |
| | | | 1 km | 1.046 1.033 1.019 [1.045 1.032 1.020] | 0.93 0.94 0.94 [0.93 0.94 0.94] |
| | | | 500 m | 1.032 1.022 1.013 [1.032 1.021 1.012] | 0.93 0.94 0.94 [0.93 0.94 0.94] |
| | | | profile | 1.047 1.033 1.016 [1.046 1.032 1.016] | 0.89 0.91 0.91 [0.89 0.91 0.91] |
| cloud | 41% | 0.03 % | 2 km | 0.917 0.926 0.943 [0.919 0.928 0.945] | 0.92 0.92 0.91 [0.92 0.92 0.91] |
| | | | 1 km | 0.916 0.924 0.943 [0.919 0.927 0.944] | 0.92 0.92 0.91 [0.92 0.92 0.91] |
| | | | 500 m | 0.913 0.922 0.942 [0.916 0.925 0.944] | 0.92 0.92 0.91 [0.92 0.92 0.91] |
| | | | profile | 0.907 0.914 0.929 [0.909 0.916 0.930] | 0.92 0.92 0.91 [0.92 0.92 0.91] |

**congestus, under.**

| pixels | share | tracer noise | grid | sum r g b [12-16] | correlation r g b [12-16] |
|---|---|---|---|---|---|
| clear sky | 1% | 0.21 % | 2 km | 1.020 1.030 1.043 [1.021 1.031 1.043] | 0.92 0.93 0.93 [0.92 0.93 0.94] |
| | | | 1 km | 1.022 1.032 1.045 [1.025 1.033 1.046] | 0.92 0.93 0.93 [0.92 0.94 0.94] |
| | | | 500 m | 1.024 1.034 1.047 [1.028 1.034 1.046] | 0.92 0.94 0.93 [0.92 0.94 0.94] |
| | | | profile | 1.016 1.030 1.054 [1.025 1.039 1.062] | 0.91 0.92 0.91 [0.91 0.92 0.93] |
| floor | 55% | 0.27 % | 2 km | 1.023 1.044 1.077 [1.025 1.046 1.078] | 0.96 0.97 0.97 [0.96 0.97 0.97] |
| | | | 1 km | 1.066 1.084 1.111 [1.067 1.083 1.113] | 0.96 0.97 0.97 [0.96 0.97 0.97] |
| | | | 500 m | 1.091 1.105 1.125 [1.093 1.097 1.121] | 0.96 0.97 0.97 [0.96 0.97 0.97] |
| | | | profile | 0.893 0.914 0.950 [0.894 0.917 0.953] | 0.96 0.97 0.97 [0.96 0.97 0.97] |
| cloud | 43% | 0.06 % | 2 km | 1.012 1.017 1.029 [1.015 1.022 1.033] | 0.97 0.97 0.96 [0.96 0.97 0.96] |
| | | | 1 km | 1.012 1.018 1.030 [1.017 1.023 1.036] | 0.96 0.97 0.96 [0.96 0.97 0.96] |
| | | | 500 m | 1.013 1.020 1.033 [1.017 1.023 1.034] | 0.96 0.97 0.96 [0.96 0.97 0.96] |
| | | | profile | 0.991 0.997 1.013 [0.994 1.002 1.017] | 0.96 0.96 0.96 [0.96 0.96 0.96] |

**stratified, opening.**

| pixels | share | tracer noise | grid | sum r g b [12-16] | correlation r g b [12-16] |
|---|---|---|---|---|---|
| clear sky | 16% | 0.04 % | 2 km | 0.999 0.998 1.005 | 0.99 0.99 0.98 |
| | | | 1 km | 0.999 0.997 1.005 | 0.99 0.99 0.98 |
| | | | 500 m | 0.998 0.997 1.005 | 0.99 0.99 0.98 |
| | | | profile | 0.932 0.955 1.000 | 0.99 0.99 0.98 |
| floor | 17% | 0.13 % | 2 km | 1.003 0.994 1.014 | 0.99 0.99 0.99 |
| | | | 1 km | 1.001 0.993 1.018 | 0.99 0.99 0.99 |
| | | | 500 m | 0.998 0.991 1.022 | 0.99 0.99 0.99 |
| | | | profile | 0.922 0.935 0.999 | 0.99 0.99 0.99 |
| cloud | 38% | 0.02 % | 2 km | 0.940 0.937 0.954 | 0.99 0.99 0.98 |
| | | | 1 km | 0.939 0.936 0.955 | 0.99 0.99 0.98 |
| | | | 500 m | 0.940 0.936 0.955 | 0.99 0.99 0.98 |
| | | | profile | 0.892 0.903 0.946 | 0.99 0.99 0.98 |

**stratified, under.**

| pixels | share | tracer noise | grid | sum r g b [12-16] | correlation r g b [12-16] |
|---|---|---|---|---|---|
| clear sky | 2% | 0.06 % | 2 km | 0.997 1.002 1.004 | 0.96 0.98 0.99 |
| | | | 1 km | 0.996 1.001 1.004 | 0.96 0.98 0.99 |
| | | | 500 m | 0.997 1.002 1.004 | 0.96 0.98 0.99 |
| | | | profile | 1.015 1.016 1.012 | 0.95 0.98 0.99 |
| floor | 55% | 0.04 % | 2 km | 0.967 0.979 0.994 | 0.98 0.98 0.96 |
| | | | 1 km | 0.965 0.976 0.993 | 0.98 0.98 0.96 |
| | | | 500 m | 0.966 0.978 0.996 | 0.98 0.98 0.96 |
| | | | profile | 1.089 1.080 1.042 | 0.98 0.98 0.96 |
| cloud | 39% | 0.02 % | 2 km | 0.943 0.982 1.030 | 0.96 0.96 0.95 |
| | | | 1 km | 0.943 0.982 1.029 | 0.96 0.96 0.95 |
| | | | 500 m | 0.943 0.982 1.030 | 0.96 0.96 0.95 |
| | | | profile | 0.945 0.984 1.036 | 0.95 0.96 0.95 |

**utah-convection, opening.**

| pixels | share | tracer noise | grid | sum r g b [12-16] | correlation r g b [12-16] |
|---|---|---|---|---|---|
| clear sky | 17% | 0.04 % | 2 km | 1.024 1.021 1.015 [1.025 1.021 1.015] | 0.96 0.96 0.94 [0.96 0.96 0.94] |
| | | | 1 km | 1.016 1.013 1.009 [1.019 1.016 1.010] | 0.96 0.96 0.94 [0.96 0.96 0.94] |
| | | | 500 m | 1.017 1.011 1.008 [1.015 1.010 1.007] | 0.96 0.96 0.94 [0.96 0.96 0.94] |
| | | | profile | 0.981 0.986 0.992 [0.983 0.989 0.994] | 0.95 0.94 0.92 [0.95 0.94 0.93] |
| floor | 10% | 0.19 % | 2 km | 1.119 1.116 1.107 [1.115 1.110 1.110] | 0.98 0.98 0.98 [0.98 0.98 0.98] |
| | | | 1 km | 1.067 1.061 1.059 [1.071 1.067 1.063] | 0.98 0.98 0.98 [0.98 0.98 0.98] |
| | | | 500 m | 1.073 1.057 1.055 [1.056 1.043 1.048] | 0.98 0.98 0.98 [0.98 0.98 0.98] |
| | | | profile | 0.967 0.963 0.960 [0.964 0.961 0.959] | 0.97 0.98 0.97 [0.97 0.98 0.97] |
| cloud | 68% | 0.01 % | 2 km | 0.927 0.928 0.938 [0.929 0.930 0.941] | 0.90 0.91 0.92 [0.90 0.91 0.92] |
| | | | 1 km | 0.923 0.923 0.935 [0.926 0.927 0.937] | 0.90 0.91 0.92 [0.90 0.91 0.92] |
| | | | 500 m | 0.923 0.922 0.934 [0.925 0.924 0.936] | 0.90 0.91 0.92 [0.90 0.91 0.92] |
| | | | profile | 0.897 0.896 0.903 [0.898 0.898 0.905] | 0.90 0.91 0.92 [0.90 0.91 0.92] |

**utah-convection, under.**

| pixels | share | tracer noise | grid | sum r g b [12-16] | correlation r g b [12-16] |
|---|---|---|---|---|---|
| clear sky | 4% | 0.05 % | 2 km | 1.031 1.025 1.017 [1.027 1.023 1.015] | 0.93 0.91 0.90 [0.93 0.91 0.90] |
| | | | 1 km | 1.031 1.026 1.018 [1.027 1.023 1.015] | 0.93 0.91 0.90 [0.93 0.91 0.90] |
| | | | 500 m | 1.032 1.027 1.017 [1.028 1.022 1.015] | 0.93 0.91 0.90 [0.93 0.91 0.90] |
| | | | profile | 0.998 1.001 0.998 [0.996 1.004 1.001] | 0.93 0.89 0.88 [0.92 0.90 0.88] |
| floor | 55% | 0.05 % | 2 km | 1.046 1.038 1.025 [1.046 1.039 1.026] | 0.98 0.98 0.97 [0.98 0.98 0.97] |
| | | | 1 km | 1.049 1.042 1.028 [1.046 1.040 1.028] | 0.98 0.98 0.97 [0.98 0.98 0.97] |
| | | | 500 m | 1.051 1.044 1.027 [1.049 1.041 1.027] | 0.98 0.98 0.97 [0.98 0.98 0.97] |
| | | | profile | 0.950 0.940 0.928 [0.946 0.939 0.927] | 0.97 0.98 0.97 [0.97 0.98 0.97] |
| cloud | 40% | 0.03 % | 2 km | 1.016 1.015 1.015 [1.019 1.018 1.017] | 0.95 0.96 0.95 [0.95 0.96 0.95] |
| | | | 1 km | 1.016 1.015 1.016 [1.019 1.018 1.017] | 0.95 0.96 0.95 [0.95 0.96 0.95] |
| | | | 500 m | 1.018 1.017 1.016 [1.020 1.019 1.019] | 0.95 0.96 0.95 [0.95 0.96 0.95] |
| | | | profile | 0.982 0.978 0.972 [0.983 0.980 0.974] | 0.96 0.96 0.95 [0.95 0.96 0.95] |

**The grid's size.** Cloud does not care (at most 0.5 % between 2 km and
500 m). Where the grid matters it does not move one way: in green, 2 km /
1 km / 500 m / profile alone,

| | clear sky | floor |
|---|---|---|
| dycoms opening | 1.017 / 1.019 / 1.024 / 1.014 | 0.980 / 0.992 / 1.016 / 0.969 |
| dycoms under | 1.003 / 1.000 / 0.996 / 1.009 | 1.022 / 1.019 / 1.010 / 1.037 |
| congestus opening | 1.042 / 1.033 / 1.022 / 1.033 | (none) |
| congestus under | 1.030 / 1.032 / 1.034 / 1.030 | 1.044 / 1.084 / 1.105 / 0.914 |
| stratified opening | 0.998 / 0.997 / 0.997 / 0.955 | 0.994 / 0.993 / 0.991 / 0.935 |
| stratified under | 1.002 / 1.001 / 1.002 / 1.016 | 0.979 / 0.976 / 0.978 / 1.080 |
| Utah opening | 1.021 / 1.013 / 1.011 / 0.986 | 1.116 / 1.061 / 1.057 / 0.963 |
| Utah under | 1.025 / 1.026 / 1.027 / 1.001 | 1.038 / 1.042 / 1.044 / 0.940 |

1 km is nearer the tracer than 2 km in Utah's opening view (clear sky 0.8,
floor 5.5 points; the floor in shade 1.184 to 1.106), congestus's opening
clear sky (0.9) and dycoms's opening floor (1.2), level elsewhere, and
farther in congestus's under view (the floor, 55 % of that picture, 4
points). There the floor moves away from the tracer as the cells shrink,
which a grid that only resolves the light better would not do; the air
under the cloud seen nearly level is too bright at every size in congestus
and Utah (floor in shade 1.05 to 1.18 with a grid, against 0.93 to 1.02
with the profile alone). Not yet explained. Ruled out by measurement: the
grid cells less than 5 % clear (GRID_CLEAR_MIN), which take the profile's
flux, and the profile holds the light inside cloud (at congestus's cloud
levels 15 to 38 % above the clear air's mean, and the share of such cells
at those levels doubles from 2 km to 500 m); setting them to their level's
clear-air mean moves no pixel of congestus's views by more than 0.12 %.
Not measured: the grid scales J's size and keeps the period's spread over
directions, and under a cloud the light comes more from above than the
period's does.

**Seen in the pictures** (`side_by_side.py`: the tracer and witness side
by side at the tracer's automatic exposure; not in git). In congestus's
opening view witness's clear sky is about 5 % bright on the left and 10 to
15 % at the upper right (more than 15 % with the profile alone, about 8 %
at 500 m), and the strip between, where it meets the tracer, shows as a
faint vertical band; the cloud's thin rims are 15 % or more dark. Both are
there with the profile alone, so neither is the grid's. Utah's under view
has no stripes at the grid's columns: the floor's column-to-column
structure is 0.28 % rms at every size and 0.30 % with the profile alone.

## Witness's tiers (2026-12-17)

What witness's cost and error turn on, and five tiers from a still down to
a laptop: `tier_study.py` (the depth toward the sun), `step_tiers.py`
(the step), `divisor_errors.py` (the grid at a quarter), `tier_times.py`
(the cost).

**The depth toward the sun** (`tier_study.py --phase errors`). Each way of
finding it against a reference, at the tracer's width (480, 4 rays, black
floor). For DYCOMS the reference is the march all the way to the sun from
each point (`direct_tau`). For stratified and Utah it is the march 128
voxels from each point, then the grid at full resolution (`--ref-near
128`): the march all the way lost the device twice on stratified (NVRM Xid
109), whose tiled field under a 4.5 degree sun is 3,800 voxels toward the
sun, marched by one thread from every point of its view ray. Near 128
stands in for it because the error against all the way falls with the
distance marched: on Utah, 4, 16 and 64 voxels before the half grid gave
a 99th percentile of 4.4, 2.1 and 0.4 % (above). `render` now refuses a
march toward the sun of more than 2,000 voxels (`SUN_MARCH_MAX_VOXELS`).

Cloud pixels (optical depth over 1) off by more than 2 %, and the 99th
percentile, in the opening views; in the under views no setting has a
pixel off by 2 %, and the 99th percentile is at most 0.44 %:

| | near 16, half | near 8 | near 4 | near 0, half | near 0, full |
|---|---|---|---|---|---|
| DYCOMS | 1.51 % (2.5 %) | 1.70 % | 1.76 % | 1.68 % (2.8 %) | 0.15 % (0.9 %) |
| stratified | 0.04 % (1.1 %) | 0.06 % | 0.06 % | 0.06 % (1.1 %) | 0 (0.2 %) |
| Utah | 0.60 % (1.7 %) | 1.33 % | 2.31 % | 3.10 % (4.0 %) | 0.31 % (1.3 %) |

The full grid with no near march is nearer the reference than 16 voxels
marched before the half grid on all three, and cheaper (opening, 1920
wide, one ray, 60 degrees: Utah 161 ms against 501, DYCOMS 140 against
591). A march toward the sun before the half grid matters on Utah only.
Against the tracer the cloud's sum is the same for every way to 0.005.

The full grid is the field's own voxels in r16float: DYCOMS 0.1 GiB,
stratified 0.6, TWP-ICE 0.7 on its even levels, congestus 3.0, Utah 3.9.
A browser cannot see the card's memory (Chrome's limits bound one buffer
or texture, and a 3D texture only at 2048 a side), so the rule is a fixed
budget: full resolution up to 1 GiB, half above.

A quarter (`divisor_errors.py`, against the full grid, no near march, the
sea's light, 480 wide, 4 rays, one seed for all): in the opening views,
cloud pixels off by over 2 % are 4.8 % on DYCOMS (half: 0.96 %), 11.7 % on
Utah (1.9 %) and 3.6 % on congestus (0.23 %), with a 99th percentile of
6.6, 9.7 and 3.8 %; the under views at most 0.08 %. It saves no time on
the small fields; on the large ones it takes a third off the lowest
tier's (Utah 25 to 16 ms at 576 x 324) and 0.3 to 0.4 GiB off the grid.

**The step** (`step_tiers.py`). Steps of 1, 1.5 and 2 voxels against 0.5,
over the sea at 5 m/s with the ray on at four times the step and no near
march, 960 wide, one ray, the mean of 16 seeds. Thin cloud (optical depth
0.05 to 1) in the opening views, the 99th percentile and the share off by
over 2 %:

| | step 1 | 1.5 | 2 |
|---|---|---|---|
| DYCOMS | 0.00 % | 0.00 % | 0.00 % |
| stratified | 0.07 % | 0.11 % | 0.30 % |
| TWP-ICE (even levels) | 0.55 % | 1.34 % (0.26 %) | 2.30 % (1.61 %) |
| congestus | 0.45 % | 1.25 % (0.14 %) | 2.64 % (2.37 %) |
| Utah | 0.72 % (0.01 %) | 2.24 % (1.48 %) | 4.90 % (9.61 %) |

Edges (cloud next to clear) are as thin cloud; the whole cloud at most
1.26 % (congestus, step 2); the under views at most 0.62 %. A step of 1 is
safe everywhere; 1.5 and 2 cost thin cloud and edges a few percent on
Utah, congestus and TWP-ICE.

**The cost** (`tier_times.py` as of f8fc237, which held the tiers
proposed below). A window of 1920 x 1080 at the app's 100
degrees, over the sea at 5 m/s; one tier a process, its views in turn,
the median of 15 renders after 10 (stills 7 after 3), each with its
read-back; the card alone, its clock 2.6 to 2.8 GHz. The dearest of three
views a demo: the opening; under the cloud 2 degrees down; 300 m up, 30
degrees down toward the sun (the last two hold the horizon). In ms:

| | still | high | medium | low | minimal |
|---|---|---|---|---|---|
| DYCOMS | 1,220 | 145 | 38 | 16 | 11 |
| stratified | 1,339 | 206 | 60 | 30 | 15 |
| TWP-ICE (even) | 632 | 65 | 21 | 7 | 4 |
| congestus | 1,425 | 116 | 45 | 20 | 10 |
| Utah | 1,957 | 196 | 75 | 34 | 9 |

The two lowest are near the host's own cost per frame (346 x 194 takes
nearly what 576 x 324 does), so their times here are an upper bound; the
app's are to be measured. By construction (pixels, then the step) each
flying tier is about 4 times the next: high to medium 3.7 (measured 2.6
to 3.9), medium to low 4, low to minimal 4.4. The still is 6.5 to 12 times
high (4 rays, and the ray on at the step itself). On congestus and Utah,
where the still takes the half grid, 16 voxels marched first cost 3.3 to
11 times as much in the views with the horizon (to 8.0 s on congestus,
6.8 s on Utah) for Utah's 3.1 % of cloud pixels off by 2 % brought to
0.6 %; 4 voxels, 1.8 and 3.1 s for 2.3 %.

**Five tiers, proposed** (this section's first version). A tier's own
settings, and what the field's size
decides apart from them:

| tier | scale | rays | step | ray on | grid (own) | congestus, Utah |
|---|---|---|---|---|---|---|
| still | 1 | 4 | 0.5 | 0.5 | full up to 1 GiB, else half | half |
| high | 1 | 1 | 0.5 | 2 | full up to 1 GiB, else half | half |
| medium | 0.7 | 1 | 1 | 4 | full up to 1 GiB, else half | half |
| low | 0.35 | 1 | 1 | 4 | half | half |
| minimal | 0.18 | 1 | 1.5 | 6 | half up to 256 MiB, else a quarter | quarter |

(Steps and the ray on are in voxels; the ray on is four times the step but
in the still.) No near march in any: where a still takes the half grid it
costs Utah's opening 3.1 % of its cloud pixels off by 2 to 5 %. The two
lowest hold the grid at half or less whatever the field, for machines
with little memory, and the grid is filled again when the tier changes.
The lowest is aimed at a laptop without a fast GPU: 2 to 4 ms here by the
scaling of medium, so 60 to 120 ms on a GPU 30 times slower.

**Five tiers, taken** (Marigold, 2026-12-17; `tier_times.py` holds these
now):

| tier | scale | rays | step | ray on | grid (own) |
|---|---|---|---|---|---|
| max (the still) | 1 | 4 | 0.5 | 0.5 | full up to 1 GiB, else half |
| high | 1 | 1 | 1 | 4 | full up to 1 GiB, else half |
| medium | 0.6 | 1 | 1 | 4 | full up to 1 GiB, else half |
| low | 0.35 | 1 | 1 | 4 | half |
| minimal | 0.2 | 1 | 1.5 | 6 | half up to 256 MiB, else a quarter |

What changed from the proposal: High steps 1 voxel, not 0.5, with the ray
on at 4, and Medium and Minimal are 0.6 and 0.2. Marigold's reason: the
step's own numbers say a step of 1 is safe everywhere (thin cloud's 99th
percentile at most 0.72 %), and the ray on at 4 moves the sea by under
1 %, so the top flying tier should not pay twice as much for an error
nobody can measure; High at a step of 0.5 flew at 5 to 9 frames a second
at 1080p here. By pixels times the step the flying tiers are 2.8, 2.9 and
4.6 apart, and Max about 8 above High. The three choices put with the
proposal, as decided: no near march for Max on the half grid (the capture
panel may offer one under Advanced, off by default); a quarter for
Minimal on the big fields; no step of 2. Not timed here: Python's host
compresses the spacing at the small sizes (from medium at 0.7 to low at
0.35, a fourth of the pixels, the views measured 1.6 to 3.2 times), so the
app's measurement sets the ratios.

## TWP-ICE's dark open sides (2026-12-17)

TWP-ICE is the one demo that does not tile; against the tracer its clear
sky was 15 % dark. Scored with `score_air.py` (480 wide, the sea at 5 m/s,
2^27 photons, the tracer at 2048 spp), luminance, witness over the tracer
of the same scene:

| | opening: cloud / thin / clear sky / floor | under: clear sky / floor |
|---|---|---|
| open, margin 6.5 km (the box's top over tan of the sun's elevation) | 0.970 / 0.847 / 0.852 / 0.806 | 0.864 / 0.891 |
| open, twice the margin | 0.984 / 0.878 / 0.874 / 0.839 | 0.900 / 0.903 |
| open, the new wall rule (ca30807) | 0.972 / 0.851 / 0.856 / 0.810 | 0.870 / 0.893 |
| tiled in both renderers (`--tile`) | 1.004 / 0.908 / — / 0.870 | 0.849 / 0.907 |

**The wall rule** (`clear_column.py`): the same box emptied of its cloud,
open, against a tiled clear column, which it must equal. A photon was
marked on entering the box's volume and, marked, let go at the period's
wall; the box is 79 % of the period up to 17.9 km, so most clear light
was. The profile was 0.58 to 0.91 of the column's level by level (median
0.68), the grid's columns in the box 0.92 at 250 m, 0.86 at 2 km and 0.72
at 8 km, the views over the clear box 0.93 to 0.95; twice the margin, 0.66
to 0.94. Marked at its first scattering off the box's cloud instead, the
emptied box is the column to its noise (profile 0.9987 to 1.0005, grid
0.999 to 1.002, views 0.9997 to 1.0005) and nothing leaves by the wall.
With the cloud it moves TWP-ICE by 0.2 to 0.6 % only: what reaches its
wall has nearly all scattered off cloud (the wall's share 0.115 before,
0.111 after), and that light leaves the box in the tracer too.

**The walls' share** (tiled against open): the opening view's cloud is
1.00 of the tracer tiled and 0.97 open, so the open field's sides cost it
about 3 %, half of which twice the margin recovers. What is missing is
light coming in by the sides: the tracer's outside is a whole clear sky,
the bake's inflow the clear light that crossed the box without meeting
cloud, which the cloud has thinned.

**The rest is TWP-ICE's own**, tiled as well: the under view (camera on
the sea at the box's middle, near the horizon) at 0.85 to 0.91, the
opening view's floor at 0.87 and thin cloud at 0.91. Marched with the
profile alone instead of the grid, the under view is 1.00 to 1.05 open
and 1.10 to 1.14 tiled.

**Not the shape of J** (a trial, not kept): the profile and J tallied in
clear air only, a cell with cloud adding nothing to them, each level over
its clear volume (TWP-ICE's clear share of a level: 0.93 at the floor,
0.76 at 2 km, 0.39 at 5 km, 0.07 at 10 km, the anvil's ice in nearly
every cell above). Tiled TWP-ICE, before and after: under clear sky 0.849
and 0.844, floor 0.907 and 0.909, opening thin 0.908 and 0.904, cloud
1.004 and 1.009. The clear air's light has the period's shape over
direction to within what moves these. DYCOMS (its levels above and below
the deck all clear already): opening floor 0.859 and 0.858.

**DYCOMS's opening sea is not the air's light**: its floor is 0.859 of the
tracer marched with the grid and 0.859 with the profile alone, so neither
J nor the grid's columns move it. Its cause is elsewhere; the sea's own
reflection of the low sky under the deck is next to look at.

## Where the light goes wrong: the split, the light at points, the first moment (2026-12-17)

What remains of TWP-ICE's dark air once its walls are out (tiled in both
renderers, `--tile`), and DYCOMS's dark opening sea, taken apart in both
renderers alike. The switches were scratch and are not kept: they multiply
terms inside the shared WGSL's shipped paths. A tracer limit on the order
of scattering (which also ends a path at the sea), and a filter on the kind
of the camera path's first event (air, cloud, sea); in the march the same
kinds, and the first scattering alone (no J, no even light, no sea body, no
ray on from the sea; past the sea everything is the sea's). One bake per
case, marched per part; the march's parts add up to its whole exactly. The
kinds are the same thing in both renderers only where the camera's leg
crosses no cloud (clear sky, the floor): through cloud the march lights the
air behind it through the similarity-scaled transmittance and calls that
air, where the tracer's path has scattered in the cloud first, and the
march's first scattering in cloud carries the peak along the camera's leg,
which the tracer counts as a second. 480 wide, the sea at 5 m/s, 2^27
photons, the tracer at 2048 spp; luminance sums, witness over the tracer.

**TWP-ICE, tiled.** The sun's first scattering is 0.02 to 0.2 % of the
light in every kind of pixel, in both renderers: the anvil (0.93 to 1.00
cloud cover from 10 to 14 km) shades the whole period, so the stored
shadow cannot be the cause. What is low is the light last scattered by
the air: under view clear sky 0.845, opening view's floor (the air before
the sea) 0.864, under view thin 0.88. Last scattered by cloud: under view
0.94, opening view 0.995. With a black floor (no sea in either renderer
or the bake), under view clear sky 0.852, all 0.900: not the sea. Thin
cloud's own part is 0.17 to 0.33 of the tracer's, the labelling above,
and 5 to 9 % of thin pixels.

**The light at points** (`cube_points.py`, `scatter_points.py`,
`lobe_bins.py`, `sym_points.py`). The tracer's radiance arriving
at a point, as six cube faces of 48^2 at 4096 spp, against the bake there.
At grid cells' centres in clear air (a column clear to 6 km at 125 and
875 m, a cell beside a tower at 875 m, a clear cell at 5 km) the grid's
flux is the tracer's scalar flux to 1.5 % (1.015, 1.010, 1.002, 0.997); the
profile alone would give 0.67 to 0.88. Along the under view's rays (3
degrees up, square to the sun, 1, 3, 10 and 20 km out, 52 to 1047 m up):
grid flux 1.016, 1.017, 0.984, 1.005; the light the molecules scatter
toward the camera 0.980, 0.986, 0.990, 0.985; the haze's 0.683, 0.717,
0.888, 0.855. The haze's lobe is forward (g 0.7), so what it scatters
toward the camera is the light already travelling that way. The bake's J
holds the light by direction folded about the sun's vertical plane
(azimuth 0 to pi), and at these points the light is not symmetric about
it: the haze's light toward the camera against toward its mirror across
the plane, 0.0423 / 0.0232 at 1 km, 0.0467 / 0.0248 at 3 km, 0.0558 /
0.0384 at 10 km, 0.0616 / 0.0521 at 20 km. The fold's mean at 1 km,
0.0328, is what the tracer's own radiance gives put in the bake's bins
(0.0327, 0.77 of exact); finer bins (48 in the vertical cosine, 32 in
azimuth) give the same, so the bins' resolution is not it. The rest, 0.88
to 1.05, is the period's shape against the point's. Over the domain, 16
points of clear air 100 m up: toward over mirror 0.50 to 1.69, geometric
mean 1.017, sd 0.30; with the field's cloud removed, 0.984 (sd 0.001, the
faces' pixels across the lobe). The field is symmetric on average and
strongly not at a point: which side a point's light comes from is set by
the towers about it, and the grid's columns carry its amount but not its
direction. This qualifies "Not the shape of J" in the section before: the
period's shape is right on average over the field and not at a point.
Whether the under view's points are chance or a selection (a clear line
of sight brighter along itself than the average direction) is not yet
tested.

**DYCOMS's opening sea.** Its floor (0.859) is 95 % the sea's own light
after the sunlit facets, 0.851 of the tracer's; the air before it is 0.97.
With the water's body black in both renderers and the bake, 0.857: what is
missing is what the facets reflect. The opening view stands under the
deck, 12 m up, looking toward the sun's azimuth (232 against 211), and
sees the sea 1 to 17 degrees down: the deck's base mirrored toward the
sun. Seen directly from below (the table's first column, below), the base
is 0.74 to 0.85 of the tracer toward the sun, 0.96 to 1.08 square to it
and 1.08 to 1.23 away; the profile alone is within 0.01 of these, so it is
the cloud's light, not the air's. The light below the deck runs along the
sun's beam and downward (the net flux tallied in the bake, below: F over
the scalar flux -0.45 vertically and +0.29 along the beam at the base,
its size 0.23 to 0.48 over the cloud's cells, 5 to 95 %), and the march's
even light is isotropic in a cell.

**The first moment, a trial** (scratch, not kept: it changes what a cell
stores). The bake tallied each cell's net flux F (a vector, luminance,
floats); the march's even term became (Phi + 3 g' F.w) / (4 pi), w the
light's direction toward the camera, with the light the march counts as
the sun's beam (the peak, E (exp(-c tau) - exp(-tau))) taken out of F as
it is out of Phi. Three forms: g' = g / (1 + g) (delta-Eddington's, which
goes with a forward share f = g^2) on the present k = sigma (1 - omega g);
g' = g on the same k, as a bound; and the consistent one, f = g^2 in the
view's k = sigma (1 - omega g^2) and the even weight, with g' = g / (1 +
g). With f = g, as now, the scaled scattering is isotropic (g' = (g - f)
/ (1 - f) = 0), so the first two count part of the asymmetry twice. The
form with f = g^2 is one expression in `lightmarch.wgsl`; the bake, the
stored sun depth and the camera leg's peak are untouched, and the even
terms evaluated fall 15 to 35 % (rays end sooner in the scaled cloud).
Cloud pixels; dnDEGaREL looks at the top from 1 km over the box,
upDEGaREL at the base from half way up to it (REL 0 toward the sun, 90
square, 180 away):

| DYCOMS | isotropic | g/(1+g) | g | f = g^2 |
|---|---|---|---|---|
| up10a0 | 0.759 | 0.899 | 1.020 | 0.815 |
| up10a90 | 1.081 | 1.152 | 1.213 | 1.051 |
| up10a180 | 1.227 | 1.090 | 0.972 | 1.031 |
| up30a0 | 0.846 | 1.018 | 1.167 | 0.897 |
| up30a90 | 0.961 | 1.110 | 1.239 | 1.016 |
| up30a180 | 1.079 | 1.093 | 1.105 | 1.058 |
| up60a0 | 0.771 | 0.990 | 1.180 | 0.933 |
| up85a0 | 0.737 | 0.932 | 1.101 | 0.955 |
| opening, cloud | 0.898 | 1.033 | 1.150 | 0.954 |
| opening, floor | 0.859 | 0.986 | 1.095 | 0.896 |
| under, cloud | 1.085 | 1.136 | 1.180 | 1.051 |
| dn30a0 | 0.638 | 0.730 | 0.809 | 0.855 |
| dn30a90 | 0.977 | 0.911 | 0.855 | 1.066 |
| dn30a180 | 0.929 | 0.650 | 0.410 | 0.739 |
| dn60a0 | 0.851 | 0.871 | 0.888 | 1.122 |

| congestus | isotropic | g/(1+g) | g | f = g^2 |
|---|---|---|---|---|
| opening | 0.926 | 0.966 | 1.000 | 0.988 |
| under | 1.012 | 1.060 | 1.101 | 1.016 |
| dn30a0 | 0.797 | 0.859 | 0.913 | 0.957 |
| dn30a180 | 0.953 | 0.844 | 0.751 | 0.865 |
| dn60a0 | 1.061 | 0.991 | 0.930 | 1.133 |

Where 3 g' F.w exceeds Phi the term would go negative and was clamped at
zero: never with g' = g / (1 + g), on either k; with g' = g, 3.5 % of the
even terms in DYCOMS's dn30a180, 1.1 % in congestus's, 0.08 % in dn60a0.
F averaged to cells of 8 voxels (the ratio F / Phi over blocks of 2^3
cells, times each cell's Phi) moves no entry by more than 0.009 from
cells of 4, for both g/(1+g) and f = g^2: stored at 8, a vector is 31 MiB
on Utah where 4 is 248.

Below the deck the first moment does most of it: the base's spread over
direction goes from 0.74 to 1.23 to 0.82 to 1.06 with f = g^2, and the
opening view's sea from 0.859 to 0.896 (0.986 with g/(1+g) on the present
k). From above it turns the error over rather than shrinking it: toward
the sun 0.638 to 0.855, away from it 0.929 to 0.739, at 60 degrees down
0.851 to 1.122, and congestus alike. A cosine on the even light is the
right sign at the base and too much at the top, so it is not the form.
The view from above is also the larger finding: as things are, a top seen
30 degrees down is 0.64 to 0.98 of the tracer by azimuth on DYCOMS and
0.80 to 1.06 on congestus, where the four tiled demos' opening and under
views (the 0.90 to 1.08 quoted so far) look at no top that way. A
reading, not tested: 30 degrees down toward a sun 30 degrees up, the light
has turned through about 60 degrees, mostly in two or three forward
scatterings, which f = g counts as none and gives out evenly; the first
scattering is exact. That would make it low toward the sun from above and
from below alike.

## The peak's light counted more than once, and congestus from above (2026-12-18)

The same split on two views it had not been run on, over a black floor in
both renderers and the bake, so that every part is cloud or air
(480 x 270, tiled, 2048 spp, 2^27 photons; luminance, parts over the
tracer's whole). The switches are scratch, as before.

**DYCOMS's base toward the sun** (up30a0): witness 0.847. By angle from the
sun, witness / tracer: 1.65 within 4 degrees (the tracer's own error is 1.3 %
over that disc and 23 % in its innermost half degree: a few bright samples
hold the light there), 0.85 at 4 to 6, then falling steadily to 0.71 at 14 to
17. So the shortfall is not a missing aureole: close to the sun witness is
too bright, and what is missing is spread over the whole view and grows away
from the sun, light scattered many times that the even term gives out evenly.
The tracer's light is 93 % last scattered by cloud after the first order;
witness gives 42 % there, and 18 % as first scattering where the tracer has 3
% (some of that is the labelling above).

**Why it is too bright close to the sun.** The first scattering's two legs,
the beam to the point and the ray to the camera, are both thinned by c = 1 -
omega f, which counts the light turned by the peak as still in the beam. The
peak is also in the phase function of the scattering between them. Along a
line of depth t toward the sun the light turned by the peak alone is
exp(-c t) - exp(-t), and the march gives f t exp(-c t): more by f t / (1 -
exp(-f t)), which is 1.1 at t = 0.5, 2.3 at 4 and 4.1 at 8 (checked at 8 by
drawing 4 million photons: 0.0180, 0.0180 by the formula, 0.0733 as the
march has it). Over DYCOMS's columns, at the sun's slant, 2.7.

**Counting it once is not enough** (a trial: the peak's part of the first
scattering seen through the exact cloud, the rest as now). `corona.py`'s
layer against a tracer that follows the peak whole, its error under 0.05 % a
ring, at the layer's own depth (column 0.3 to 3, median 0.9; 16384 spp) and
at four times it (`--tau-scale 4`, 65536 spp):

| degrees | 0-0.75 | 0.75-1.5 | 1.5-2 | 2-3 | 3-4 | 4-6 | 6-8 | 8-10 | 10-15 | all |
|---|---|---|---|---|---|---|---|---|---|---|
| thin, now | 1.36 | 1.27 | 0.89 | 0.98 | 0.96 | 0.95 | 0.91 | 0.88 | 0.84 | 1.146 |
| thin, once | 1.11 | 1.03 | 0.73 | 0.81 | 0.81 | 0.83 | 0.83 | 0.82 | 0.80 | 0.956 |
| thick, now | 3.28 | 2.47 | 0.93 | 0.99 | 0.90 | 0.82 | 0.72 | 0.67 | 0.64 | 1.576 |
| thick, once | 1.57 | 1.19 | 0.46 | 0.51 | 0.52 | 0.55 | 0.57 | 0.58 | 0.59 | 0.850 |

Within 1.5 degrees it mends most of the error. Beyond, it makes every ring
darker, and DYCOMS's base goes from 0.847 to 0.749: the light counted twice
was standing in for light that is missing. The rings stay as sharp as
before, where the tracer's are washed out in the thick layer, because n
turns through the peak spread the light about root n times as wide and the
march spreads it once. So it is not proposed alone. What would be right is
the peak's light once and spread by its number of turns (the peak's n-fold
self-convolutions weighted by the Poisson share at depth f t, a table in
depth and angle for each phase function), together with a forward shape for
the light scattered more than once, which is the larger term. Neither is
built.

**Congestus 60 degrees down, toward the sun** (dn60a0), cloud pixels, with
the march as it is and with f = g^2 in k and the even weight (isotropic):

| | tracer | now | f = g^2 |
|---|---|---|---|
| whole | 1.000 | 1.010 | 1.335 |
| first scattering, cloud | 0.022 | 0.032 | 0.032 |
| light scattered more than once, last by cloud | 0.799 | 0.743 | 1.081 |
| light last scattered by air | 0.179 | 0.235 | 0.221 |

What f = g^2 adds is all the cells' even light. The first scattering does
not move and is 1 % of the whole, so pairing the beam's thinning with g^2
would not help. Looking away from the sun (dn60a180) it is the same: 0.903
to 1.132, the even light from 0.590 to 0.827 against 0.752.

These ratios are not the ones over a sea (1.061 and 1.225 for the same
view): there the sea gives 29 % of the light in cloud pixels. In absolute
luminance f = g^2 is over by the same amount in both, 0.0116 and 0.0122;
witness as it is by 0.0032 over the sea and 0.0004 over the black floor.

**The air over a black floor.** In the same view the floor's pixels, all of
them air, are 1.132, and 1.082 looking away from the sun. The first
scattering is exact (to 0.0005 of the whole) and all of the excess is light
the air scattered after something else had. The cause is the section after
this one.

## The air between the clouds: clear lines of sight are not the average (2026-12-18)

congestus tiled, over a black floor except where said, looking 60 degrees
down from 1 km over the box, toward the sun (dn60a0) and away from it
(dn60a180); the pixels whose ray meets no cloud down to the floor, all of
them air. `air_black.py` changes one thing at a time; `air_floor_points.py`
measures the light at points; `air_points_close.py` adds the points up.
Luminance throughout.

**What carries the extra light.** Only the air's own source, J: the first
scattering is exact and no cloud is on the line, so the cells' even light is
not in it. (Where the line crosses a clear corner of a cell with cloud, 4
voxels wide, J takes that cell's flux; that is next to clouds, where the
excess is smallest, below.) J is the bake's light by direction averaged
over the period at each height, times the grid's flux over the profile's at
the place. The amount is nearly right and the direction is not.

**What it scales with.** Witness over the tracer for the light scattered
more than once (the whole less the first scattering), and the excess in
luminance:

| | dn60a0 | excess | dn60a180 | excess |
|---|---|---|---|---|
| as it is (grid of 1 km) | 1.263 | 0.00111 | 1.166 | 0.00087 |
| grid of 2 km | 1.271 | | 1.186 | |
| grid of 500 m | 1.251 | | 1.156 | |
| no grid, the profile alone | 1.643 | | 1.346 | |
| no haze | 1.082 | 0.00013 | 1.074 | 0.00015 |
| half the haze | 1.226 | 0.00063 | 1.141 | 0.00050 |
| twice the haze | 1.263 | 0.00199 | 1.182 | 0.00158 |
| the haze scattering evenly (g 0 for 0.7) | 1.040 | 0.00032 | 1.054 | 0.00050 |
| no cloud | 1.002 | 0.00000 | 1.001 | 0.00000 |

Without cloud it is gone; without haze, or without the haze's forward lobe,
the ratios fall to 1.04-1.08. It grows with the haze, a little less than in
step. The grid's cell is a small part: going from 2 km to 500 m takes away
0.02 of 0.27 and 0.03 of 0.19, and it was still falling at 500 m, so light
lent by a cell that straddles a cloud's edge is there but is not the cause.
Nor is nearness to cloud: whole ratios of 1.120 within 3 pixels of a cloud and
1.142 beyond 20. A second seed for the bake gives 1.1320 for 1.1323 (whole).

**The tracer is converged.** Over the same pixels its standard error is 0.04
and 0.06 %; another seed gives 1.0009 and 0.9989 of it, 8192 samples a pixel
for 2048 gives 0.9998 and 0.9997, and following the peak whole, its one
approximation, 0.9992 +- 0.0020 and 0.9941 +- 0.0030.

**The cause: a clear line of sight is a selected one.** 64 points on such
pixels' rays ("seen"), and 64 at the same heights and for the same
directions at places drawn evenly over the period, in clear air
("anywhere"). Witness over the tracer, with the standard error over points:

| | seen, a0 | anywhere, a0 | seen, a180 | anywhere, a180 |
|---|---|---|---|---|
| the flux, all directions | 1.043 +- 0.006 | 1.018 +- 0.015 | 1.052 +- 0.007 | 1.013 +- 0.017 |
| scattered to the camera, molecules | 1.072 +- 0.007 | 1.019 +- 0.016 | 1.052 +- 0.011 | 1.020 +- 0.019 |
| scattered to the camera, haze | 1.401 +- 0.035 | 1.160 +- 0.082 | 1.230 +- 0.035 | 1.011 +- 0.118 |
| both, weighted as along the ray | 1.279 +- 0.019 | 1.111 +- 0.056 | 1.160 +- 0.023 | 1.015 +- 0.083 |
| the same, cloud on the line ahead | | 0.978 +- 0.069 | | 0.830 +- 0.085 |
| the same, the line ahead clear | | 1.292 +- 0.036 | | 1.300 +- 0.050 |

The points on the rays give the pictures' ratios (1.279 for 1.263, 1.160
for 1.166), so nothing else is needed. Of the haze's surplus at the seen
points, 0.32 of the 0.40 (a0) and 0.17 of the 0.23 (a180) arrives from within
30 degrees of the line ahead. Straight ahead of such a pixel there is only air
over a black floor; the period's average in that direction has sunlit cloud in
it, and the haze, scattering forward, takes most of its light from there.
Sorting the random points by their own line ahead shows the same: too bright
where it is clear, not where cloud is on it (13 and 14 points, so the second
is only rough).

This is the effect of "Where the light goes wrong" with the other sign. Near
the horizon, TWP-ICE's clear lines run on through lit air and are brighter
than the average, and witness is dark there; looking down on a black floor
they end in the dark, and witness is bright. It follows the sight line and
not the place, so no grid of amounts mends it, however fine.

**Over the sea** (5 m/s, the same split): the air's multiply scattered
light is 1.037 of the tracer's toward the sun, where the sun's glitter
lights the clear lines from below, and 1.145 away from it. The whole picture
there is 1.0006 and 1.037: toward the sun the sea is 74 % of the light, and
in both views the sea's own light after the first scattering is low (0.949
and 0.816), which hides part of the air's excess. So the 1.001 over the sea
is partly two errors cancelling.

## Proposals, for Thomas to look at; none is built (2026-12-18)

"The light file" is soar's (`lightfile.py`); "the lightings" the ready-made
ones beside the demos. The order matters: the first alone makes most of the
picture worse.

**1. The peak's light once, spread by its number of turns.** Now the first
scattering's peak is seen through the cloud thinned on both legs. Instead:
the peak's part through the exact cloud on the camera's leg, with the phase
function's peak replaced by its spread after the turns already made toward
the sun, sum over n of Poisson(n; f tau_sun) times the peak convolved with
itself n + 1 times. That is a table in f tau_sun and angle for each phase
function and channel, made once from the phase functions.
- The light file: nothing. The lightings: not remade. The table ships with
  the phase functions or is made when the page loads.
- Code: the march's first scattering, and the table in both hosts. One more
  table read a step in cloud near the sun's direction.
- Known: counted once but not spread, the excess within 1.5 degrees falls
  from 3.28 to 1.57 in the thick layer, and everything farther out gets
  darker (DYCOMS's base 0.847 to 0.749). Not known: what the spread itself
  gives. It should wash out the rings as the tracer does.

**2. A forward shape for the light scattered more than once.** The larger
term, and what has to come with 1. Two forms have been tried, both with f =
g^2 in the march's k, and neither is right everywhere:
- *A table of shapes by depth toward the sun* (12 depths x 384 directions).
  The light file gains 18 KB; the bake gains a tally; every lighting is
  remade, and the file's format number goes up. DYCOMS from above goes from
  0.64-0.98 to 0.94-0.99. Left: its base toward the sun stays at 0.76-0.78,
  and congestus 60 degrees down goes from 1.06 to 1.19.
- *The net flux in each cell*, a direction and a strength. The light file
  gains three numbers a cell, 31 MiB before compression on full Utah at 8
  voxels a cell (248 at 4); the bake gains three tallies; every lighting is
  remade, format number up. DYCOMS's base goes from 0.74-1.23 to 0.82-1.06
  over
  direction. Left: from above it is 0.74 to 1.12, the error turned over
  rather than mended.
- Both errors left are the even light's, so a third form would be the
  table's shape turned by the cell's own net flux. Not tried. A trial of it
  in scratch should come before any format change.

**3. The haze's forward lobe, for the error above** (not asked for; noted
because the diagnosis points at it). The ray itself knows what is ahead of
it. Treating the share g^2 of the haze's scattering as no scattering, for the
light scattered more than once, as the march treats the cloud's forward
scattering, would make that share of J the light the ray goes on to see:
dark over a black floor, bright toward a lit horizon, so it should act on
both signs.
- The light file: no new section, but J is made with the rest of the haze's
  phase function, so every lighting is remade. The first scattering and every
  transmittance of the sun's disc stay exact.
- Not known: how much it mends (a turn of 15 to 30 degrees is not none, so
  the share may have to be smaller), and what it does to the contrast of far
  cloud seen through haze, which it would sharpen.

2 and 3 both remake every lighting, so they would best be settled together.
