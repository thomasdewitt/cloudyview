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

So a guided ray is dearer than a plain one in flight, and the table was up to ten
times cheaper than either. With the march as it is at the end of the night the
table is 1.0 to 5.0 times cheaper than guided on the 5080 at High and 1.3 to 5.5
on the Radeon (`WITNESS_SEA_SAVES`).

The table itself takes .05 to .14 s on the 5080 and 4.2 to 4.5 s on the Radeon,
behind the first frames; the small one a page starts with takes .02 to .04 s and
.17 to .43 s.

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

**The first frame of a view with no history** (a flight's first, the switch to witness)
was the one raw sample alone, and the frame after it mostly the history, begun by then.
The history begun with the first frame itself is what the resolve makes of that sample, softer
than the sample, and is now carried over from like any other (Lenticular Lou's
suggestion, after doing it for another sun). Off the settled picture in the first frame, mean of 255, on the
5080 at 960 x 540, before and after: DYCOMS 1.66 and 1.13 at High, 1.43 and 1.26 at
Low, 1.61 and 1.44 at Minimal; stratified 2.04 and 1.66, and 2.18 and 2.09 at Minimal; congestus 0.55
and 0.37, and 0.75 both at Low. From the second frame on it is as before.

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

(Medium, Low and Minimal have had longer steps far off and longer cells since
2026-12-22: `../2026-12-22-lighter-flight/results.md`.)

The table, then: each tier at half the scale of the one above it, the angle and
the grid where they save and do not show, one step length for all, and every
held view ending on High's march with no angle and real facets.

| | scale | step no shorter than | air's cells | grid |
|---|---|---|---|---|
| High | 1 | 0.3° | 0.05 | full where it fits |
| Medium | 0.5 | 0.3° | 0.1 | half |
| Low | 0.25 | 0.6° | 0.2 | half |
| Minimal | 0.125 | 1.2° | 0.2 | half, or a quarter |

Whole frame in flight, ms, as they ship (`cost.mjs`, 1920 x 1080), and each tier
over the one below it. The march is the one of adb9b35, with the night's three
speedups in it. One page load a field, the least of three runs a row, with the
card's and the box's locks held (two for congestus on the Radeon); on the Radeon
nothing else drew meanwhile. The rows are in
`tier_times.jsonl`. A faster march moves the times, and where it moves the steps
between them the ratios below want timing again:

    node benchmarking/2026-12-21-overnight/cost.mjs --cdp PORT --demo dycoms \
        --views opening,under,down30 --rounds 3 --out FILE.jsonl --look "minimal|minimal|" \
        --look "low|low|" --look "medium|medium|" --look "high|high|"

| | Minimal | Low | Medium | High | times |
|---|---|---|---|---|---|
| 5080, DYCOMS, opening | 0.22 | 0.58 | 1.86 | 6.55 | 2.6, 3.2, 3.5 |
| 5080, DYCOMS, under cloud | 0.26 | 0.62 | 2.08 | 6.72 | 2.4, 3.3, 3.2 |
| 5080, DYCOMS, 30 degrees down | 0.19 | 0.33 | 0.94 | 2.80 | 1.8, 2.8, 3.0 |
| 5080, stratified, opening | 0.34 | 1.05 | 3.34 | 11 | 3.1, 3.2, 3.2 |
| 5080, stratified, under cloud | 0.41 | 1.00 | 3.15 | 9.90 | 2.4, 3.2, 3.1 |
| 5080, stratified, 30 degrees down | 0.29 | 0.46 | 0.94 | 3.03 | 1.6, 2.0, 3.2 |
| 5080, congestus, opening | 0.97 | 0.95 | 2.42 | 6.65 | 1.0, 2.5, 2.8 |
| 5080, congestus, under cloud | 0.49 | 0.97 | 2.77 | 7.80 | 2.0, 2.9, 2.8 |
| 5080, congestus, 30 degrees down | 0.77 | 1.14 | 2.19 | 4.80 | 1.5, 1.9, 2.2 |
| 5080, TWP-ICE, opening | 0.61 | 1.33 | 5.21 | 11 | 2.2, 3.9, 2.0 |
| 5080, TWP-ICE, under cloud | 0.73 | 1.45 | 3.41 | 12 | 2.0, 2.4, 3.6 |
| 5080, TWP-ICE, 30 degrees down | 0.52 | 0.85 | 2.17 | 7.67 | 1.6, 2.6, 3.5 |
| Radeon, DYCOMS, opening | 7.28 | 26 | 119 | 412 | 3.5, 4.6, 3.5 |
| Radeon, DYCOMS, under cloud | 7.68 | 28 | 129 | 447 | 3.6, 4.7, 3.5 |
| Radeon, DYCOMS, 30 degrees down | 4.64 | 14 | 54 | 183 | 2.9, 4.0, 3.4 |
| Radeon, stratified, opening | 14 | 53 | 197 | 1028 | 3.8, 3.7, 5.2 |
| Radeon, stratified, under cloud | 10 | 46 | 184 | 880 | 4.4, 4.0, 4.8 |
| Radeon, stratified, 30 degrees down | 4.77 | 12 | 50 | 240 | 2.5, 4.2, 4.8 |
| Radeon, congestus, opening | 9.24 | 37 | 182 | 646 | 4.0, 4.9, 3.5 |
| Radeon, congestus, under cloud | 9.38 | 37 | 178 | 573 | 3.9, 4.8, 3.2 |
| Radeon, congestus, 30 degrees down | 6.85 | 19 | 70 | 256 | 2.8, 3.6, 3.6 |
| Radeon, TWP-ICE, opening | 14 | 49 | 181 | 807 | 3.6, 3.7, 4.5 |
| Radeon, TWP-ICE, under cloud | 16 | 62 | 188 | 840 | 3.8, 3.0, 4.5 |
| Radeon, TWP-ICE, 30 degrees down | 11 | 34 | 125 | 599 | 3.1, 3.7, 4.8 |

Before tonight the Radeon over DYCOMS's opening read 10.8, 58, 336 and 2891 ms:
5.4, 5.8 and 8.6 times.

How far to trust a single time on the Radeon: to a third. Inside one page load a look repeats
to 3 %, whatever was drawn before it. From one load to another the same look, Low
over stratified's opening, read 45, 45, 49, 56, 59 and 72 to 76 ms on one and the
same march, with nothing else on the card. The cause was not found. The card's own 2 GB were
full (2036 MiB) about when it read slowest and a little less so (1960 at most) when it read faster,
which fits a field placed in slower memory and does not show it. So the ratios are
each taken inside one load, and times of different loads are not to be compared
closely.

An earlier version of this table was timed on the evening's march under the wrong
lock (the box's and not the Radeon's own), with other sessions drawing on the card
at times. Timed again on that march with both, stratified came out within 8 % at the
opening and under the cloud and up to 22 % shorter looking down, and DYCOMS from
45 % shorter to 52 % longer.

**What the app picks.** The ratio a climb is priced by
(`WITNESS_COST_RATIO_TO_NEXT`) was 7.0, 4.2 and 6.9 and is 4.4, 4.9 and 3.6. In
flight a climb is now tried only where the card's own time for a frame and that
ratio put the next tier inside the rate; before, holding
the rate was enough, which says nothing of by how much, and a card found out by
seconds of slow flight, and again after each wait. `settle.mjs` runs the app's own probe and governor over the
times above, 40 s a view and back to the first:

- 5080: High at 1920 x 1080 on every field of the table (RCE (CM1) is not in it: below), without a move after the first
  seconds, and at 2560 x 1440 too, but that TWP-ICE opens at Medium there and goes
  up under the cloud. At 3840 x 2160 High on DYCOMS, Medium on the others with High
  where the view is cheap.
- Radeon at 1920 x 1080: Low over DYCOMS (Minimal before the march's last
  speedups), Minimal on the others, with Low looking down over stratified and
  congestus. At
  3840 x 2160 witness is given up after 6 or 7 s for glimpse on stratified and TWP-ICE,
  as it is meant to be where Minimal misses the rate.
- Where the browser lets the queue be no clock (Firefox), there is only the beat
  to go by, so a dearer tier is still tried and left within 1 to 3 s, once a view.

Live in Chrome on the 5080 (`settle_live.mjs`, W held for 12 to 25 s; flown before
the march's last speedups, with the ratios at 4.9, 4.6 and 3.7): DYCOMS and
stratified go from Minimal to High in 6 to 7.5 s and stay, DYCOMS at 3840 x 2160
too. Congestus at
2560 x 1440 stayed at Medium by the old ratios (6 to 9 ms a frame); by the new ones
it starts at High and stays (15 ms). There the page had chosen the beat for its
clock, on the others the queue.

**The probe's clock, on an integrated card.** The replay above takes the queue for a
clock. In Chrome on the Radeon the probe did not: in five of six loads it found a
wait on an empty queue to take 2.4 to 5.7 ms, over its limit of 2, and went by the
beat alone. The queue was not empty. After a load the full table of what the sea
reflects is filled behind the frames, there for some 5 s in 124 jobs of about 11 ms, and
the page did not count that as sharing the card, as it does the grid's fill. So the
clock was tested, and the first tiers timed, among those jobs; with the card idle
the same wait takes .1 ms. It came in with the table, that evening, and under
Glimpse by day its light is made behind the frames as well. The interface session
found the same fault from its side, on Utah's coarse field, and the fix is its own
(dcffc4e): that work counts as sharing the card, and the probe chooses its clock once
the card is idle. With it six loads of six go by the queue, each at Minimal, 8.8 to
11.2 ms a frame where it had read 19.5 among the jobs. Of the six before, one had
come to Minimal, four to High and one to Medium; but this Chrome had no window, and
without one the beat never slows, so in a window they would likely have come down again after
some slow flight. The verdict on that card is said at 8 s after the load and not at
5. Not loaded in a window on the Radeon.

**The joined tree** (8313cdb: the quick light, the grid toward the sun by lines, the
probe's clock), loaded once a field on witness and automatic at 1920 x 1080, then W
held for 15 s:

| | the probe settles on | flies at after 15 s | the sea's full table is in |
|---|---|---|---|
| 5080, DYCOMS, stratified, congestus | High, High, High | High, High, High | with the first frames, in 0.03 to 0.13 s |
| Radeon, DYCOMS | Minimal | Low, from 3 s | 5 s after the load |
| Radeon, stratified | Minimal | Minimal | 14 s |
| Radeon, congestus | Minimal | Low, from 11 s | 16 s |

That is what the replay said, but for Low over congestus (25 ms a frame there), where
the replay stays at Minimal. Loaded again with the two changes below, the Radeon stayed at
Minimal over congestus for all of the 15 s and did as before on the other two, so
congestus lies between the two tiers. The 5080 was loaded three times and said the same each time; on congestus it once stopped at Low for a second to
measure again. A grid finer than the one the page opened with is filled at the
first moment the camera is still, as meant.

The table's times against that tree's:

- *5080.* No row slower by more than a third. Medium and High were 13 to 23 % slower
  over DYCOMS and stratified, at the opening and under the cloud, than on the march
  before the lines, three loads of each tree in turn. It was not the grid by lines: with that off it was as slow. It was the test of
  `direct_tau` at each read of the grid, which soar never sets (march.md, "A branch
  that cost more than it looked"). With the switch in its place (367986c), two loads
  of each in turn, Medium and High are within -1 to +2 % of the march before the lines.
  Quicker by more than a third are two rows of congestus: Minimal at the opening
  (0.97 to 0.48) and Low looking down (1.14 to 0.73).
- *Radeon.* That test cost nothing measurable there: Low and Medium over DYCOMS and
  stratified are within -8 to +5 % of each other before the lines, with them and with
  the switch, two loads of each in turn. Rows more than a third off are High over
  stratified in all three views (595, 566 and 143 for 1028, 880 and 240), and of congestus
  Medium and High at the opening (100 and 344 for 182 and 646), Low under the cloud
  (51 for 37) and Medium looking down (102 for 70). These are single loads, and go both
  ways: the spread from load to load again, by the trees timed in turn over stratified at Low and
  Medium. Over congestus only the opening was timed in turn, with others on the card part of the
  time: Minimal and Low some 30 % quicker than before the lines, Medium 12 %.

**RCE (CM1) on the 5080 settles on Medium, and the march is not why.** It was seen to take
High before the joined tree and Medium after. Timed with nothing else on the card, 1920 x
1080, the least of two loads of each tree in turn, ms: the march before the lines
(197c9c2), the joined tree (8313cdb), and now (d84f62a):

| | before the lines | joined | now |
|---|---|---|---|
| opening, Low | 3.14 | 3.15 | 3.17 |
| opening, Medium | 8.32 | 8.74 | 8.42 |
| opening, High | 29.3 | 30.2 | 29.2 |
| under cloud, Low | 2.83 | 2.92 | 2.82 |
| under cloud, Medium | 7.28 | 7.32 | 7.25 |
| under cloud, High | 22.3 | 23.0 | 22.8 |

So -1 to +2 % now, and 0 to +5 with the `direct_tau` test. High is just dear on this field, 29 ms
at the opening. The probe goes on to High only where three quarters of the rate, 25 ms,
would hold it: at 3.6 times Medium's 8.5 it would not (30.6). On automatic, by loads:

- before the lines: Medium twice, by the queue; High twice, by the beat, after a wait on
  a queue that was not empty (2.2 and 3.4 ms). That is the clock's fault told above, and in a
  Chrome without a window the beat never slows, so by it every tier holds.
- joined: Medium three times, Low once. Now: Medium seven times, Low twice. All by the queue.

In flight the governor climbs where the whole rate, 33 ms, holds the next tier, so it goes up
to High within 2 to 3 s of flight in most loads (three of four flown for 2 s, two of three flown for
20 s; the third went from Low to Medium). Whether High at 30 ms flies well there was not seen: without a window
the frames come in faster than that and pile up. (They no longer do: interface.md, "Frames waiting
on the card".)

Not explained: the probe reads some 1 to 2 ms more than the frames cost here (Low 5.2 to 6.5
for 3.2, Medium 9.2 to 10.8 for 8.5), on the old march as well. By it Low sometimes misses
the step to Medium (5.1 ms). The card's clock is not it: it is at 2.8 GHz by then.

**The sea's fill froze a flight begun at once.** On the Radeon the full table takes 4 s
of the card over stratified and 8 over congestus, and was held to the grid's plan of
8 s. A card that cannot keep the plan has frames waiting behind each job, the rule
took their waiting for a reason to make the next job longer, and that let more of them
wait, up to jobs of a quarter second: with W held from the first frame, 14 gaps over
150 ms in 11 s over stratified and 16 in 10 s over congestus, the longest 288. Nothing waits
on this table, since the small one is drawn meanwhile, so it has no plan now, only
jobs of 12 ms or one plane: no gap over 52 ms on the three fields. It ends as soon as
before over DYCOMS (3 s) and stratified (10 s), and takes 17 to 19 s over congestus where it had
taken 8 to 10 and once 20. The probe waits for it, so over congestus its verdict comes at 26 s
after the load and not at 17, the flight at Minimal until then. A plan of 30 s still ran away
over congestus (9 to 13 gaps over 150 ms). In this Chrome without a window frames are not held
back by the card, which makes the piling up worse than a window would; a window
was not tried.

**What a held view may try.** It takes its next rung only where the most that can
cost stays under 400 ms, and those mosts were an older march's. Timed again on the
Radeon, a distance step saves 3.9 times at most at 0.3 degrees, 4.3 at 0.6 and 6.0
at 1.2 (`WITNESS_LOD_SAVES` had 3.9, 6.5 and 11.1), and the sea's table 5.5 (10).
So on that card a held view now goes further before it stops. By the old numbers
High on the 5080 at 3840 x 2160 would have stopped short of real facets, some
700 ms at the most they allowed for a frame that is about 120; now it is on them
2.5 s after letting go (DYCOMS, live). On the faster march, DYCOMS on the Radeon,
they save less still: 2.5 at 0.3 degrees, 3.9 at 0.6, 5.0 at 1.2, and the table 3.4.
The constants stay, as the most it can be; the view that set each was not timed
again.

**Held.** Every tier climbs to the hold scale by its own march, then drops the
distance step, then takes real facets, one change at a time and each from the
history. On the 5080 at 1280 x 720 that is done at the ninth held frame from High
and the fourteenth from Medium. Grain over congestus at High is 1.21 levels in the
last moving frame, .52 in the first held one, .30 at the eighth and .21 at the
32nd; from Medium 1.17, .78, .41 and .22. No held frame is noisier than the one
before it by more than .004, no speck comes in (0 to .3 in 10,000 pixels from the
first held frame on), and where a rung changes the picture moves by .23 to .25 of
a level, once .49 where Medium goes to full scale. DYCOMS at High: 2.96, 2.11,
.92, .61, rising by .05 at most from one frame to the next, and moving by .8 and
.7 at its rungs.
In the live page the flights at 1920 x 1080 and 2560 x 1440 were on real facets
within half a second of letting go.

**After the march.** What a flight's frame costs besides its march, on the Radeon,
each pass timed by itself over the textures of a real frame (DYCOMS's opening,
1920 x 1080, ms):

| | Minimal | Low | Medium |
|---|---|---|---|
| whole frame | 7.1 | 25.1 | 117 |
| the history (`reproject.js`) | 1.22 | 3.12 | 8.60 |
| of which the nine samples' sub-pixel draws | 0.47 | 1.19 | 3.33 |
| the present, a hash a channel | 1.31 | 1.31 | 1.03 |
| the present, one hash | 0.98 | 0.98 | 0.71 |

So at Low the rest is some 4 ms, not the 10 to 15 that `march.md` has from a whole
frame less a march timed elsewhere; Low's frame was 38 ms in that sitting and is
25 here. The dither now draws its six numbers from one hash of the pixel where it
drew three hashes, the same one at an offset. That is also the better noise: over
3840 x 2160 the worst correlation between pixels up to 8 apart went from .036 to
.0075, and the strongest line of its spectrum from 2300 times the mean to 26 (15 is
what chance gives). `tests/app/test_present_dither.py` holds it; the old one fails it.

Tried on the same frame and left:

- A half-precision history, read by filtered reads instead of whole loads: at Low
  3.11 ms as a format alone, 2.95 with nine reads, 2.91 with five. The reads are not
  what the pass costs, and a half-precision history has to be rounded by hand
  or it darkens as it feeds back.
- A filtered read in the present in place of four loads: .33 ms, but only with that
  half-precision history.
- The seeds of the sub-pixel draws kept in a texture: 2.6 ms for 3.1 at Low, 1.02 for
  1.22 at Minimal. Nine more loads cost most of what the nine hashes did. Two per cent
  of a frame, for a texture the size of the march.
- The dither's pattern kept in a 256 x 256 tile: .62 ms for 1.31, .36 less than the one
  hash, for a texture and its binding.

**Max.** It flew at more than one sample a frame, with settings of its own for
the light, and nobody could fly it. Gone from the browser: the tier, the columns
of the table only it used, and the loop over samples in the renderer. What a
still used of it is `WITNESS_STILL`: a held view at half the step. Python's
`glimpse --quality max` stays, as a still's recipe and for old tracks.

Tried and left:

- High at 0.15 degrees: 1.4 to 1.6 times the time of 0.3 over DYCOMS on the
  Radeon, for a picture .04 levels closer at most.
- Low at .3 of the scale: closer by .06 to .3 levels, and 59 ms on the Radeon over
  DYCOMS's opening, 3 times below Medium and nearly 5 above Minimal.
- The full grid at Medium: see the table. It also takes the memory and a refill
  where the app moves between Medium and Low.
