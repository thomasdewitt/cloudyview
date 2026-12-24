# The new soar on a Mac

2026-12-23, by Macaque Mackerel (Claude Opus 5.6). MacBook Air M1, 8 GB, Chrome 159,
at `6893097`. The first run of the redesign on a Mac.

## In flight, in an ordinary window

`fly.mjs`: canvas 2560 x 1426 device pixels (2 a point). Frame: median and 95th
percentile time between pictures, never under the screen's 16.7 ms. Card: the
app's own timing. One run each; "opens" is the click or load to a first picture.

| | opens | auto picks | Minimal | Low | Medium |
|---|---|---|---|---|---|
| cyberpunk, less detailed | 11.7 s cold, 1.5 s warm | Minimal | 17, 34 | 33, 50 | |
| marine-congestus-coarse | 3.0 s | Low | | 33, 34; card 34 | 117; card 117 |
| utah-convection-coarse | 2.9 s | Low | | 17, 18; card 15 | 50; card 52 |
| dycoms | 2.2 s | Low | | 33, 34; card 27 | 100; card 104 |
| stratified | 3.4 s | Minimal | 17, 17; card 11 | 33, 50; card 37 | |
| congestus (fine) | 6.5 s | Low | | 50, 84; card 59 | 117; card 119 |
| dycoms, Witness | 2.1 s | Low | | 33, 35; card 30 | 100; card 106 |

- Over the city Low was tried by the app and left for Minimal in both runs.
- Fine congestus, which did not fit in November, loads and flies. Swap rose from
  2.5 to 3.8 GB. In its automatic flight the card took 12 ms at Low, in the
  flight after it 59: another part of the field.
- A Witness lighting over dycoms at 1 M photons: 6.5 s (`bake.mjs`).
- **Not run: utah-convection (fine)**, for fear of the machine's memory.

## What a cheaper Glimpse can save here

`trials.sh`, back to back at Low, 2560 x 1426, ms; opening / under / looking down.

| dycoms | |
|---|---|
| as it is (seven or eight readings) | 25.6-30.4 / 26.8-30.9 / 12.6-14.8 |
| no light in the air | 30.1 / 26.8 / 12.4 |
| no air at all | 29.8 / 32.7 / 13.7 |
| sea without the sky's reflection | 28.6 / 25.7 / 11.4 |
| steps far off no shorter than 2.4 degrees, not 1.2 | 19.7 / 21.2 / 9.5 |
| **4 degrees** | **15.0 / 16.5 / 8.1** |

The haze and the sea's reflection, .78 and .70 on the Radeon, save 0 to 15 % here,
about the scatter of the readings. The steps through far cloud are where the time goes.

Spent on pixels (render scale .35 for .25, twice the rays; history .7 for .6):

| | dycoms | stratified |
|---|---|---|
| Low as it is | 28.4 / 30.2 / 14.2 | 36.7 / 33.1 / 12.6 |
| twice the rays, 4 degrees | 23.2 / 26.9 / 13.1 | 36.4 / 32.2 / 14.1 |
| twice the rays, 2.4 degrees and longer steps elsewhere (crisp24) | 26.5 / 29.2 / 15.4 | 38.3 / 34.2 / 14.2 |

## Whether it looks better

`looks.sh`: a flight's last frame at 1280 x 712 against the held High picture.
Detail: the share of its fine detail. Change: flicker from frame to frame.

| | dycoms rms, detail, change | stratified |
|---|---|---|
| Low as it is | 2.99, .07, .87 | 5.50, .05, 1.08 |
| 4 degrees | 3.21, .13, 1.62 | 5.97, .10, 2.64 |
| crisp24 | 2.91, .13, 1.40 | 5.35, .10, 2.04 |

Twice the detail, and 1.6 to 2.4 times the flicker. By eye the horizon and far
cloud are sharper and thin cirrus near the sun is speckled. Not a clear gain as it
stands. What came of it is the next section.

## Far cloud read from coarser copies of the field

Tried with Thomas's go-ahead, then kept by his ruling for glimpse's Low and Minimal
by day: it bends "geometry is exact", and "that's exactly the rule to be bending in
this situation". `web/soar/farcopy.js` averages the extinction over 2 voxels a side
(4 where that would take over 96 MB), with up to two coarser levels under it. The
march reads, at a distance, the level whose texels look no wider than `farDegrees`
from the camera, and the field itself nearer than that (`lm_sigma_from`,
lightmarch/field.wgsl).

Of the speckle that longer steps alone make, on stratified at twice the rays
(flicker): 1.67 with today's steps, 2.64 at 4 degrees, 2.01 and 1.77 with 4 and 8
reads a long step in place of 2. So it was the single points, but reads of the field
cost most of the frame (8 of them: up to 1.8 times). With the copies:

- 1.2 degrees cures the cirrus and melts the cumulus's edges (Utah's error 8.4 to 9.7).
- 0.4 keeps the edges. It does little for near cirrus, whose steps are kept to 2.4
  degrees instead, and makes them cheap. More reads a step then bought nothing.

**What is flown** (`farCopied` in constants.js). Low: scale .3 for .25, steps 2.4
degrees for 1.2, copies 0.4, history .65 for .6. Minimal: its own pixels, steps 2.4
for 1.8, copies 0.6. Witness, the night city, stills and videos are as they were.

The finished app against the one at 6893097, back to back, 2560 x 1426, ms, opening /
under / looking down:

| | Low before | Low now | Minimal before | Minimal now |
|---|---|---|---|---|
| dycoms | 28.0 / 32.2 / 14.2 | 12.8 / 16.0 / 9.6 | 10.4 / 10.4 / 5.0 | 4.1 / 5.0 / 3.6 |
| stratified | 40.2 / 34.3 / 13.0 | 31.1 / 25.0 / 11.8 | 11.8 / 10.2 / 5.3 | 8.3 / 8.1 / 4.5 |
| twpice | 25.0 / 26.6 / 11.7 | 24.4 / 27.1 / 12.8 | 8.3 / 11.8 / 6.7 | 7.0 / 9.5 / 6.5 |

Low now draws 44 % more pixels. The plain RCE demo, whose sides allow two levels of
copies and not three, takes 29 ms at Minimal for 37, in flight 34 for 37.

What the copies save by themselves, the same steps read from the field instead:
dycoms 1.2 to 1.9 times, stratified 1.1 to 1.2. Steps of 2.4 degrees and the copies
against no distance step at all, at scale .25, opening view: dycoms 211 to 10 ms,
stratified 225 to 22, twpice 47 to 18.

Low's picture (`looks.sh`), before and now:

| | rms | detail | flicker |
|---|---|---|---|
| stratified | 5.5-5.8, 5.6 | .04-.05, .07 | 1.08, 1.67 |
| utah-convection-coarse | 9.4, 8.9 | .04, .06 | 1.60, 2.03 |
| dycoms | 3.06, 3.01 | .06, .09 | .87, 1.16 |
| twpice | 2.05, 1.98 | .30, .30 | .41, .51 |

About what the pixels alone do to the flicker. Some speckle is left in thin cirrus.
Minimal's picture is as it was (rms 6.5 to 6.6, 11.7 to 11.7). Stratified was scored
again on the finished app, with 16 frames of the held picture: the same.

### When the copies are made

Not at the load: the first time a tier that reads them is kept, behind the frames, in
jobs that share the card. They take 9 to 91 MB and 60 to 280 ms, are let go when
a tier that reads none is kept or witness draws, and the field itself is read until
they are ready. Auto quality's probe asks for them at its first low verdict and takes
its second look with them, so a fast machine never makes them (`far_life.mjs`):

| auto, 1440 x 860 at 2 | first look | second, with the copies | in flight |
|---|---|---|---|
| dycoms | Minimal, 11.9 ms | 8.9 | raised to Low after 5 s, card 16.8 ms |
| stratified | Minimal, 12.8 ms | 10.8 | raised to Low after 2 s, card 34 ms |

Both stayed at Minimal at 6893097. Made in flight, dycoms's took 195 ms, and no frame
was longer than 21 ms.

**The ratios auto quality climbs by.** Low to Medium is 3.0 to 8.4 here with the
copies, so it is 8.4 (witness's 5.5). Minimal to Low is 2.6 to 4.4; it is left at
witness's, because a card with so little to do slows its clock and Minimal reads
too long already. On stratified that climb is to 34 ms a frame, 30 pictures a second.

### Is far cloud as opaque, where it is?

Otter's question. `through.mjs` draws exp(-depth) over 96 frames and `through.py`
holds it against the march with no distance step; shares of 1. The mean is over
pixels with cloud, + thinner; wide is the error left after averaging 8 x 8 pixels.

| | Low before: mean, rms, wide | Low now | Minimal before | Minimal now |
|---|---|---|---|---|
| twpice opening | +.001, .011, .006 | -.001, .031, .015 | +.003, .022, .013 | -.005, .044, .023 |
| twpice under | +.001, .011, .003 | -.005, .041, .012 | +.003, .021, .006 | -.013, .075, .025 |
| stratified opening | +.001, .005, .003 | -.000, .013, .006 | +.003, .010, .006 | -.002, .016, .008 |
| stratified under | +.001, .003, .001 | -.002, .012, .004 | +.001, .007, .002 | -.003, .016, .006 |
| dycoms, both | 0 | 0 | 0 | 0 |

So it is 2 to 4 times the old error a pixel, and nearly none in the mean. It is in thin
lines: the far edges of clouds a little too wide and thin gaps toward the horizon
partly closed (more opaque), small near holes the other way. The share of the picture
under cloud rises by at most .003 at Low and .007 at Minimal.

**Uneven levels** are averaged as if even. In TWP-ICE the larger of a pair is at most
.503 of it. The worst demo is `rce`: .531 of a pair, and .083 to .172 of eight levels
where an even share is .125.

## White sky over the city's streets: found and mended

The white is where the cloud at the street's end is opaque and no steam stands in
front. `fs_over_clouds` (city/cloudlayer.wgsl) took the light left in front of the
steam as `pow(soft, share)`, there 0 to the 0, which WGSL leaves open. Metal gives
not-a-number, which the picture shows white. Otter finds
the same patch on the 5080 at 6893097, gone with the change, and none on the Radeon.
The power is now taken only where some of the cloud is in front. It shows in a still,
`city_still.mjs`, at camera (11854.1, 4187.7, 1.1) m, surfacePosition (24024.0,
69072.4), azimuth 316, elevation -5: .25 % pure white before and none now, at Low and
at Minimal, still and held.

The night city's cloud pass, which had come to 16 sampled textures, WebGPU's
guaranteed most, has 15 again: it never read the sea's table.

## The Python side on a Mac

At 6893097 `glimpse` and `witness` could not run on Metal from Python at all: wgpu
handed a struct's packed vector to an addition in `lm_empty_run`, which does not
compile. Named first, it does. With only that put into 6893097, `soar_shader_ab.py`
finds this branch's pictures the same to the bit: day at High and at Low, city and
nested, 36 views.

**Tests** (all of `tests/` but `tests/ui`, which was not run). What fails here, fails
at 6893097 with that one line in it too, with the same numbers where compared:

- `test_pathtracer_js.py` (3) and `test_witness_js.py` (1): the last digit of sums.
- `test_witness_browser.py` (11) and `test_quicklight_browser.py` (4): Chrome's
  pictures and lights against Python's, further apart on Metal than the tests allow.
- `test_lightmarch.py`, no dark pixels in the sea in air, the case `1-many`.
- The eight golden views of glimpse, which wait for the look to settle.
- `test_pathtrace.py`, the white furnace, the case `True-field`: too few deep paths.

`tint_check.mjs`: 680 shader variants compile in Chrome.

## Merged with monte-carlo-core at b954c27

The figures above are from before the merge. After it, dycoms on auto does the same
(copies at the first low verdict, Low after 2 s), and 680 variants compile. Drawn on
the M1, b954c27's night city had lost its tone map in the browser: `cityPipelines` no
longer asked for it, and the street's mean level was 30 of 255 for 76. Asked for
again here, and held by `test_programs_kept.py`. The automatic exposure's meter marches
with Minimal's plain settings, which read no copies.

## The fields on the finished branch

2026-12-24, at `0d2f75f9`, `fly.mjs --tiers minimal,low` as above, one run each
(`flights.jsonl`, name `copies`). Median ms between pictures, and the card's ms;
16.7 is the screen's 60 a second. The far copies are in at both tiers.

| | grid | auto picks | Minimal | Low |
|---|---|---|---|---|
| rce | 540 x 540 x 88 | Minimal | 32.5; 31 | 83; 85 |
| rce-dales | 504 x 504 x 77 | Low | 16.7; 8 | 32.5; 28 |
| rce-sam | 480 x 480 x 84 | Minimal, after trying Low | 16.7; 11 | 33; 40 |
| utah-convection-coarse (100 m) | 512 x 512 x 118 | Low | 16.7; 9 | 16.7; 14 |
| dycoms | 640 x 640 x 140 | Low | 16.7; 9 | 16.7; 14 |
| marine-congestus-coarse | 1024 x 1024 x 193 | Low | 16.7; 9 | 33; 30 |
| twpice | 1024 x 1024 x 206 | Low | 16.7; 9 | 33; 31 |
| stratified | 1024 x 1024 x 300 | Low | 16.7; 8 | 33; 31 |
| congestus (fine) | 2048 x 2048 x 385 | Low | 16.7; 8 | 34, p95 84; 42 |

- The night city is as in the first table; it reads no copies.
- rce-sam left to itself was raised to Low at 1.6 s and put back to Minimal at
  16 s; 32 ms between pictures over that flight.
- A 50 m Utah would be about 1024 x 1024 x 247. None has been made or flown. Its
  steps near by would be half as long as at 100 m, so by the count of them Low would
  take at most about twice the 14 ms: some 30 pictures a second, as the three
  fields of that size give, and 60 at Minimal. That is a reckoning, not a reading.
- Swap rose from 2.9 to 3.9 GB over these flights, fine congestus last.

## Left

- An open field's copies have no taper at its sides.
- Not flown here: fine Utah (memory); cyberpunk, more detailed.
- The night city with copies: not measured.
- Auto quality's first verdict takes 4 to 24 s in these windows (RCE the longest),
  before this change too; the app flies at Minimal meanwhile. Not looked into.
- The costs auto quality counts by are the M1's for the copies, the Radeon's for the
  rest. Firefox and other cards: not run.
