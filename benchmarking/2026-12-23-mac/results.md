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

## A trial: far cloud read from a coarser copy of the field

Thomas's go-ahead, for Low and Minimal, on this branch. `web/soar/farcopy.js`
averages the extinction over 2 voxels a side (4 where that would take over 96 MB),
with two coarser levels under it, once a field. The march reads, at a distance, the
level whose texels look no wider than `farDegrees` from the camera, and the field
itself nearer than that (`lm_sigma_from`, lightmarch/field.wgsl). It takes 9 to 91 MB
on the fields run. A field with a nest, or whose sides are not whole texels, has none.

Of the speckle, on stratified at twice the rays (flicker): 1.67 with today's steps,
2.64 at 4 degrees, 2.01 and 1.77 with 4 and 8 reads a long step in place of 2. So
it was the single points, but reads of the field cost most of the frame (8 of
them: up to 1.8 times). With the copy:

- 1.2 degrees cures the cirrus and melts the cumulus's edges (Utah's error 8.4 to 9.7).
- 0.4 keeps the edges. It does little for near cirrus, whose steps are kept to 2.4
  degrees instead, and makes them cheap. More reads a step then bought nothing.

**What the branch now flies.** Low: scale .3 for .25, steps 2.4 degrees for 1.2, copy
0.4, history .65 for .6. Minimal: its own pixels, steps 2.4 for 1.8, copy 0.6. Back to
back, ms, opening / under / looking down:

| | Low before | Low now | Minimal before | Minimal now |
|---|---|---|---|---|
| dycoms | 31.2 / 26.9 / 14.5 | 14.1 / 16.1 / 9.5 | 9.0 / 9.6 / 5.0 | 4.1 / 4.7 / 3.6 |
| stratified | 34.0 / 31.2 / 12.6 | 29.0 / 25.2 / 11.5 | 10.1 / 11.1 / 5.2 | 7.7 / 8.1 / 4.5 |
| twpice | 25.3 / 28.0 / 12.1 | 24.6 / 28.0 / 13.8 | | |

Low at its old scale .25 with the same steps and copy: dycoms 11.4 / 11.3 / 7.8,
stratified 21.9 / 20.4 / 9.1, twpice 18.8 / 19.5 / 10.5.

Low's picture (`looks.sh`), before and now:

| | rms | detail | flicker |
|---|---|---|---|
| stratified | 5.5-5.8, 5.6 | .04-.05, .07 | 1.08, 1.67 |
| utah-convection-coarse | 9.4, 8.9 | .04, .06 | 1.60, 2.03 |
| dycoms | 3.06, 3.01 | .06, .09 | .87, 1.16 |
| twpice | 2.05, 1.98 | .30, .30 | .41, .51 |

About what the pixels alone do to the flicker. Some speckle is left in thin cirrus.
Minimal's picture is as it was (rms 6.5 to 6.6, 11.7 to 11.7).

In an ordinary window: dycoms at Low 17 ms a frame for 33, card 13.6 for 27;
stratified at Low card 31 for 37, and auto still picks Minimal there. The city opens
and flies as before (33 to 35 ms at Low); it reads the same settings.

**Checks.** With the copy off the picture is the old app's but for 0.005 % of its
bytes, by at most 3 of 255 (the old app repeats itself to the bit). Of the app tests
that cover this, 7 fail by the change: they pin the tiers as decided, or the list
of the march's settings. One more, and the ten of `test_lightmarch.py` that ran
before it was stopped, fail here at 6893097 too: wgpu's shader translation to Metal
fails in `lm_empty_run`. So **the Python host's side, a stand-in texture, has not
been run**. `tests/ui` was not run.

**Left.** 2.4 degrees' entry in WITNESS_LOD_SAVES is a guess. Uneven levels are
averaged as if even. An open field's copy has no taper at its sides. Fine congestus
and Utah were not flown with it. Firefox and other cards: not run. The night
city's stage now has 16 sampled textures, WebGPU's guaranteed most.

## A possible fault: white sky over the city's streets

In four of six pictures taken at the end of a cyberpunk flight, all four of them
down in the street, the gap between the cloud base and the skyline is pure white,
at Minimal and at Low. One: camera (11854.1, 4187.7, 1.1) m, azimuth 316.0,
elevation -5.0, exposure 3.28. From 15 m and higher, and from three of
city_cost.mjs's views, it is not there (`city_views.mjs`). Whether other machines
show it is not known.

Where it was, for the city: `temp/mac-2026-12-23/warm/cyberpunk-fly-less-low.jpg`,
soar.camera.surfacePosition (24024.0, 69072.4), worked out from that run's flights by a
rule that gives a later run's recorded places to 0.1 m. That later run did not go
down into the street and has no white.
