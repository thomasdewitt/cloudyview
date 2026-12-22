# A lighter flight: which tenth of the look is worth giving up

2026-12-22. Thomas asked for Glimpse to be made faster at some cost to its look:
no haze shafts, coronas or halos, a simpler sea, single scattering, and anything
else "that would more or less remove the last 10% of the look but preserve like
the bulk of the look". Glimpse by day is Witness's march in another light, so
what is found here holds for both.

Cards: an integrated Radeon 610M and an RTX 5080. Fields: DYCOMS, stratified,
congestus, TWP-ICE, each from `tier_views.json`'s three views (opening, under,
down30). The lights are those of the new default haze (1e-5 per metre dry, 33 km
to 1/e). Whole frames are Chrome's at 1920 x 1080 (`../2026-12-21-overnight/cost.mjs`).

## What each thing costs

The march alone at Low as it was, with one thing changed, on the Radeon, forms
in turn in one process (`march_lab.py`, `arms.py`; `arms-radeon.txt`): time left,
the geometric mean over DYCOMS, stratified and TWP-ICE's three views. Drift is
against the march as it was, over 96 seeds (`arms-drift.txt`).

| changed | time left | the look |
|---|---|---|
| no coronas or halos | .99 | |
| no shafts: haze lit as if no cloud were there | .82 | wrong under a deck: DYCOMS 22 % too bright, looking down 40 to 98 % |
| shafts from the air's coarse grid only | .88 | the same fault |
| no light in the air at all | .78 | |
| sea without the sky's reflection | .70 | the sea 50 to 97 % darker |
| 2 facets for the sea's reflection, not 8 | .88 | right in the mean, twice the sea's noise |
| no light scattered more than once | .93 | RMS 14 to 30 levels |
| cloud's light read at fewer points | .97 | |
| ray closed in cloud at 3 % of its light, not .3 % | .94 | RMS up to .3 levels |
| step in near cloud twice as long | .92 | |
| the air's cells to 1 in optical depth, 4 km high | .87 | right in the mean, 1.4 to 5 times the air's noise |
| step far off 1.2 degrees, not .6 | .75 | RMS .1 to 1.2 levels |
| step far off 2.4 degrees | .58 | RMS .3 to 2.8 levels |
| cloud's shadows on a grid of 4 voxels, not 2 (`coarse_grid.py`) | .97 | RMS up to 2.6 levels |

Coronas and halos are a table read either way. Single scattering saves little
because the march never bounces: one ray a pixel reads a light worked out once
for a sun. The sea in flight was a table already, but for open fields (below).
The pass that blends each frame with the last is about 1 ms of a Low frame on
the Radeon.

Two of them are worth having: longer steps far off, and longer cells of the air.

## In flight

Five flights at 30 frames a second, each frame against the view held to
convergence at High (`flight.mjs`, `flight.py`), RMS in levels. The first four
are sea-and-tiers.md's; the fifth is over TWP-ICE's opening view.

| | step far off | air's cells | ahead | level | turning | low sun | TWP-ICE |
|---|---|---|---|---|---|---|---|
| Medium, before | 0.3° | .1, 500 m | 1.36 | 2.08 | 2.17 | 3.78 | 1.31 |
| **now** | 0.6° | .2, 1500 m | 1.48 | 2.11 | 2.27 | 3.80 | 1.33 |
| Low, before | 0.6° | .2, 500 m | 2.54 | 2.53 | 2.55 | 4.39 | 1.47 |
| **now** | 1.2° | .5, 1500 m | 2.79 | 2.55 | 2.66 | 4.44 | 1.51 |
| | 1.2° | 1, 3000 m | 2.89 | 2.57 | 2.73 | 4.48 | 1.55 |
| before, a third fewer rays | 0.6° | .2, 500 m | 3.10 | 2.72 | 2.75 | 4.64 | 1.56 |
| Minimal, before | 1.2° | .2, 500 m | 4.64 | 3.16 | 3.19 | 5.31 | 1.92 |
| **now** | 1.8° | .5, 1500 m | 4.98 | 3.17 | 3.29 | 5.37 | 1.99 |
| | 2.4° | 1, 3000 m | 5.47 | 3.21 | 3.40 | 5.50 | 2.13 |

So each shows less than the fewer rays that would save as much. High is as it
was. A still, a video and a held view's last rung have no distance step.

## An open field's sea

The sea's table covered the field and no more, and a reflected ray that left an
open field's sides was traced. TWP-ICE is the only demo that is open; a file
dropped on the page may be. The table now goes half the field's extent past each
side (72 places a side, 22 MB, for 48 and 10 MB) and its edge is read beyond.
Against real facets, the sea's RMS in levels (`sea_edge.py`):

| margin | in the field, opening | looking down | at its edge, out | half an extent out, back | 1.2 out, back |
|---|---|---|---|---|---|
| none | 2.15 | .96 | 5.05 | 12.38 | 12.76 |
| .25 | 2.35 | 1.07 | .43 | 3.88 | 6.75 |
| **.5** | 2.64 | 1.05 | .30 | .40 | 1.66 |
| 1 | 2.84 | 1.30 | .29 | .42 | .21 |

On the Radeon over TWP-ICE, whole frame, before the tiers' change: opening view
at Low 47.7 to 37.6 ms, looking down 34.4 to 15.0.

## What it comes to

Glimpse, whole frame, now over before (`glimpse-old.jsonl`, `glimpse-new.jsonl`;
before is aa26ed6, with the thicker haze, which is up to a third cheaper):

| | Radeon: mean, range | RTX 5080: mean, range |
|---|---|---|
| Minimal | .81, .51 to .98 | .79, .56 to .99 |
| Low | .69, .41 to .93 | .70, .45 to .89 |
| Medium | .69, .39 to .96 | .72, .48 to .99 |
| High | .95, .39 to 1.35 | 1.01, .49 to 1.37 |

At Low on the Radeon the views are now 10 to 33 ms; they were 11 to 50.

From tier to tier (`ladder.jsonl`), what `WITNESS_COST_RATIO_TO_NEXT` is from:
Minimal to Low 2.5 to 3.3 on the Radeon and 1.3 to 2.6 on the 5080; Low to
Medium 3.4 to 4.4 and 2.6 to 3.1; Medium to High 3.9 to 5.9 and 3.4 to 5.5. The
Radeon's Minimal over DYCOMS (5.6 ms) is now let climb to Low (17.3 ms).

What a longer step and longer cells save at most, for the limit on a frame not
yet drawn (`saves.jsonl`, the largest of twelve views at a quarter, a half and
the whole of the scale): 0.3° 3.7, 0.6° 4.8, 1.2° 6.8, 1.8° 8.1; cells of .2 1.4
and of .5 1.45. The numbers before (4.3 at 0.6° and 6.0 at 1.2°) were from
fewer views and too low. Real facets on the sea are up to 5.7 times its table
(`seasaves.jsonl`).

With those, a view held at Low on the Radeon would have been refused the march
with no distance step (DYCOMS: 46 ms a frame, reckoned at 465 and really 351,
where the limit is 400). A held view therefore goes by way of a short distance
step (0.6°) first, and is reckoned from that.
