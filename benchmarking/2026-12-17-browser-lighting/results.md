# Where a lighting computed in the page spends its time (2026-12-17)

RTX 5080, headless Chrome for Testing 149.0.7827.55 (Vulkan), branch
mc-browser-witness. congestus, its lighting remade with the shared phase
function (1e5769d), over the sea at 5 m/s; the sun screen's own path
(`computeSunLighting`), from Compute to witness drawing. Two suns in a row
in one page: 250°/30° first, then 200°/40°. The live loop held off unless
said. `stage_probe.mjs` times each stage; `--profile` adds Chrome's CPU
profiler. Pipeline compiles came from Chrome's disk cache in every run
here; a reader's very first computation adds about 1.0 s
(`LightBaker.create`, measured once on a cold profile).

## Before (at a0e7e9c)

67,108,864 photons, the second sun: 35.15 s in all, of which the walk's
batches 30.5 s. The rest, about 4.7 s:

| stage | s |
|---|---|
| bake, from its last batch to its return | 2.20 |
| from the bake's return to the witness screen (marchLightOf) | 1.63 |
| the witness screen (of which the sun's τ grid, on the GPU, 0.36) | 0.67 |
| bake, to its first batch | 0.09 |
| LightBaker.create | 0.04 |

The bake's readbacks after the last batch took 0.15 s; the rest was
JavaScript on the main thread, the page frozen with the bar at 100 %. The
CPU profile (inclusive): marchLightOf 1.58 s (halves 0.55, airScattered
0.50, its own loops 0.53), cellFlux 0.40 s, the bake's own 0.83 s; the
garbage collector 0.94 s over the whole computation. Most of the bake's
own was one line, found by timing it alone at the box's size in node: the
cells a walk read were marked with a mapped `Uint8Array.from` over 25.4 M
cells, about 2 s in V8, against 15 ms for a plain loop.

## After (2ec70d8)

The same to the bit: `fixed_ab.mjs` gives the same bytes for every
function before and after, and tests/renderer/test_witness_browser.py
passes. Outside the walk, 1.6 s: the bake's tail 0.52 s, marchLightOf
0.26 s, the witness screen 0.67 s. At congestus's size in node, cellFlux
is 0.24 s (its arithmetic; a faster form would move bits) and marchLightOf
0.44 s on a case's first sun (airScattered's kernels are made once) and
0.25 s after.

| photons | first sun (250°/30°) | next sun (200°/40°) |
|---|---|---|
| 16,777,216 | 14.1 s (walk 12.6) | 12.6 s (walk 11.6) |
| 67,108,864 | 39.2 s (walk 37.7) | 32.1 s (walk 31.1) |

The walk's time depends on the sun: the lower sun's paths are longer.

## The walk has a part that does not grow with the photons

Fitting the walk's batches (from the first batch to the last) as a + b N
through the two counts, one sun at a time:

| sun | b, s per million photons | a, s |
|---|---|---|
| 200°/40° | 0.39 | 4.5 |
| 250°/30° | 0.49 | 3.7 |

Two points a fit, one run each: a rough intercept, not a measured one. The
host's work at each of the 8 rounds' ends (the fold, the readback of the
level and grid tallies, their sums in JavaScript) is tens of milliseconds
a round, so it does not explain 4 s.

A guess, not measured: the GPU at each round's end, when few long-lived
photons are left in flight and the lanes are mostly idle (lb_pack packs
them, `PACK_FLOOR` and `PACK_SHARE`), about half a second a round. The
batch reports (`onProgress`: photons done, round, seconds) are enough to
test it: the time of each round's last few percent of photons against its
first.

The sun screen's estimate of the wait (`sunScreenWait`) is proportional:
seconds per photon from the case's last computation. The app computes at
one count, so it is right from the second computation on; a choice of
counts in the panel would need the a + b N form.

## 2026-12-17 (Opus 5.5) — Where the fixed part went: each round's first batch

`rounds_probe.mjs` (this folder) records every batch's report through the
sun screen's own path: congestus over the sea at 5 m/s, the loop held, one
computation at 250°/30° to warm the page, then the sun at 200°/40° at each
count. 8 rounds, 1,048,576 lanes. The card was otherwise quiet for both
runs.

Before (at dd3d718), every odd round was one batch: the dispatches a batch
sends (`perSubmit`) followed the last batch's time, a round's last batches
have few lanes flying and are fast, so the count reached its cap of 4096
and the next round's first batch ran its full lanes up to 4096 dispatches,
far past its last photon. That batch was a single submission of up to
5.7 s, during which the bar could not move nor Cancel act (a submission
that long also risks the 2 s GPU watchdog some systems keep). Each round
now starts at the count its predecessor's first batch, with every lane
flying, led to (lightbake.js `roundSubmit`; Cirrus has the same rule for
lightbake.py). Batching moves no photon: test_witness_browser stays equal
to the bit against Python, whose batches are timed differently again.

| photons | in all, before → after | walk, before → after | dispatches, before → after |
|---|---|---|---|
| 1,000,000 | 5.67 → 3.74 s | 4.15 → 2.20 s | 20,561 → 8,379 |
| 3,000,000 | 6.94 → 5.46 s | 4.89 → 3.39 s | 16,148 → 9,360 |
| 10,000,000 | 11.20 → 8.43 s | 9.28 → 6.48 s | 21,568 → 9,895 |
| 30,000,000 | 17.81 → 15.41 s | 16.36 → 13.96 s | 15,828 → 13,304 |
| 100,000,000 | 55.79 → 40.78 s | 46.78 → 39.02 s | 21,205 → 12,386 |

One run a count. After, the rounds are even: 0.26 to 0.30 s each at a
million (5 to 8 batches), 4.9 to 5.0 s each at a hundred million (58 to 64
batches), and a round's first report comes 0.06 to 0.14 s in. Outside the
walk, 1.5 to 2.1 s.

The walk is not a + b N with one b: per million photons it costs 0.60 s
from one to three million, 0.44 s from three to ten, 0.37 s from ten to
thirty and 0.36 s from thirty to a hundred. At a million a round's 125,000
photons fill an eighth of the lanes; from about ten million on (1.25
million a round) they fill them, and the time per photon settles. So the
sun screen's wait (witnessscreen.js `lightingWait`) uses a line only
beyond the counts computed, where it can only promise more than it
delivers, and says "at most" for a bound: from one count, its time for
fewer photons, and its time outside the walk with the walk scaled for
more (67 s for a hundred million from ten million's 8.4 s, which took
40.8 s); between two counts, the lesser of those (a line between a
million and a hundred million would say 7.1 s for ten million, which took
8.4 s). tests/app/test_witness_js.py holds every wait against these times.

## 2026-12-17 (Opus 5.5) — A lighting that does not fit the card

Chrome's GPU process held 7.1 GB with congestus open under witness on its
ready-made lighting, and 7.2 GB after each of four lightings computed in a
row (1, 10, 1, 10 million): nothing leaks. With another process's bakes
on the 16 GB card at the same time, two lightings ran out of memory
(VK_ERROR_OUT_OF_DEVICE_MEMORY): building the witness screen, whose still
then came out black, and in the bake, whose walk then sent invalid batches
without end. Both are now ended by closeAllocations (gpu.js) with a
sentence in the sun screen; checked in the page on dycoms by making one
allocation oversize (a validation error takes the same path), not by
filling the card.

## 2026-12-17 (Opus 5.5) — Walk-back: batching does move photons on congestus

The round-start section above says "Batching moves no photon", from
test_witness_browser staying equal to the bit. Cirrus found otherwise the
same day, in Python on congestus at 16,777,216 photons with the old loop
and the dispatches a batch pinned: 4096 twice gave the same light (bar the
header's timing); 1 against 4096 differed in 8 arrays, 0.7 % of the sun
grid's values, by noise-sized amounts (a cell's relative difference up to
0.33 where it is noisy; the profile by up to 2e-4). DYCOMS came out the
same either way. So the bake's result depends on when lanes are packed
(lb_pack, decided per batch), against the head of lightbake.wgsl. Cirrus
ruled out: lb_pack copying part of a lane, a photon's stream (it starts
from the photon's own number), private state, and the level tally (keyed
by the photon's number). Cause not found.

What the browser shows: test_witness_browser's "few lanes" case packs
(8192 lanes) and stays equal to the bit between the hosts, whose batches
are sized by their own timings. So equality there holds for those cases,
not in general, and the timings above are of a walk whose result moved a
little with the change of rule.

## 2026-12-17 (Opus 5.5) — The water view's frame: the march is all of it, and the field of view is why it is dear

Marigold, in a Helium window at 1560 x 888, High, one ray, the card
otherwise idle: the opening view flies at 37.7 frames a second, the water
view (camera at 0, 0, 300 m, azimuth 90°, elevation −30°, W held) at
13.3, 78 ms a frame. Cirrus's table had the march at 43 ms for congestus
30° down at 1920 x 1080.

`frame_parts.mjs` (this folder) flies each view in headless Chrome with W
held through the live loop, reads the march's words the flying frame
writes, then with the loop held times, each draw fenced on an idle queue
(median of 15 after 4): witness's march alone, the march with the motion
guide, and the whole frame (drawFrame as the live loop calls it, into an
offscreen target of the canvas's format, the camera moved 3 m a frame).
`py_views.py` times the march in Python (wgpu) at the same views and
settings: High's (step 0.5 voxel, the ray on 2.0, no near march, one ray),
the sea at 5 m/s, and render()'s own seconds, which include reading the
picture back. Congestus, the sun at 100°/51.5°, 1560 x 888 unless said.

| view | fov | march alone | with the guide | whole frame | Python's march |
|---|---|---|---|---|---|
| water (0, 0, 300 m, az 90°, el −30°) | 100° | 64.6 ms* | 65.5–65.7 | 65.5 | 85.1 |
| water | 60° | 41.3 | 41.4 | 41.5 | 35.5 |
| down30 (the middle, 300 m, toward the sun, −30°) | 100° | 64.5* | 66.3–66.4 | 66.6–66.8 | 90.6 |
| down30 | 60° | 43.3 | 43.3 | 43.3 | 38.9 |
| down30 at 1920 x 1080 | 60° | | | | 45.8 (Cirrus: 43) |
| opening | 100° | 20.2 | 20.2 | 21.3 | |

\* The first series after a flight is bimodal on some runs (63 or 82 ms
in one series; a second run gave medians of 81): the march-with-guide
series after it, which costs at most a millisecond more, gave 65 to 66 ms
every time. Two runs.

- The flying frame writes the step as 5 m and the ray on as 20 m (the
  voxel is 10 m): the ray on at four times the step reaches the frame that
  flies, as well as the still. Near 0, the sea and the air on.
- The march is the frame: the guide and everything after the march (the
  reprojection, the present) cost about a millisecond together.
- The app flies at a field of view of 100° (DEFAULT_CAMERA, and congestus's
  meta.json); time_one.py timed 60°. At 60° the page's march is 11 to 16 %
  slower than Python's, view for view; the 43 ms is not this page's
  frame because the frame is a wider view. At 100° and 30° down the
  picture's top row looks about 4° above the horizon, and the rows near it
  cross the field along it: 1.5 to 1.6 times the march at 60° in the page,
  2.3 to 2.4 times in Python.
- Scaling 43 ms at 1920 x 1080 by the pixels gives 29 ms at 1560 x 888;
  measured in Python it is 39: the march does not go as the pixels.
- Headless, the whole water frame is 65.5 ms; Marigold's window gives 78
  ms. What is left, about 12 ms a frame, is outside what headless Chrome
  can fence (the swap chain, the compositor, Helium itself).

## 2026-12-17 (Opus 5.5) — witness's tiers in the app, and where the auto tier lands

The tiers are Marigold's table, from Cirrus's study
(`benchmarking/2026-12-16-witness/`). No tier marches toward the sun before
the grid.

| tier | scale | rays a pixel | step | ray on | grid of the depth toward the sun |
|---|---|---|---|---|---|
| max | 1 | 4 | 0.5 | 0.5 | full if ≤ 1 GiB, else half |
| high | 1 | 1 | 1 | 4 | the same |
| medium | 0.6 | 1 | 1 | 4 | the same |
| low | 0.35 | 1 | 1 | 4 | half |
| minimal | 0.2 | 1 | 1.5 | 6 | half if ≤ 256 MiB, else a quarter |

The full grid is the field's voxels × 2 bytes. DYCOMS, TWP-ICE and
stratified get the full grid in the top three tiers; congestus (3.0 GiB)
and Utah (3.9 GiB) get half, and a quarter at Minimal.

`tier_frames.mjs` (headless Chrome on the RTX 5080) chooses each tier as
the Quality panel does and waits for its grid. It then draws the whole
frame with drawFrame, as the live loop calls it, into an offscreen target
of the canvas's format at 1920 x 1080 and 100°. The camera moves 3 m a
frame and each frame is fenced on an idle queue; the figure is the median
of 11 after 4. The views are Cirrus's three (`tier_views.json`, from
`score_air.view_of`): the opening; under the cloud, 2° down, at half the
cloud base; and 300 m up, 30° down toward the sun. The last two have the
horizon in them. DYCOMS and Utah have no ready-made lighting, so each had
one computed in the page, 10 M photons at its own sun.

ms a frame, opening / under / down30:

| tier | DYCOMS | congestus | Utah |
|---|---|---|---|
| minimal | 6.5 / 7.6 / 7.6 | 5.4 / 11.7 / 8.5 | 6.6 / 7.6 / 5.6 |
| low | 15.1 / 19.3 / 14.2 | 5.7 / 15.6 / 16.5 | 20.2 / 26.6 / 20.2 |
| medium | 31.9 / 34.2 / 31.9 | 15.0 / 42.9 / 36.0 | 32.9 / 40.2 / 35.9 |
| high | 74.8 / 78.3 / 77.2 | 26.7 / 74.0 / 84.5 | 77.1 / 82.4 / 77.1 |
| max | 838 / 950 / 1080 | 125 / 584 / 623 | 468 / 620 / 712 |

- The frames wrote the words the tiers ask for. On congestus (10 m
  voxels): Minimal step 15 m, ray on 60 m, one grid texel a cell (/4);
  Low to Max at /2, two a cell. On DYCOMS (2.5 m): /1 from Medium up.
- The frames drew at the tier's flight scale: 384 x 216, 672 x 378,
  1152 x 648, then 1920 x 1080. The run recorded here printed the held
  rung's scale (0.25, 0.5 and 1 for the three lowest), which the live
  loop climbed to while the grid settled; the script now prints the
  flight scale. The live loop is held off while the frames
  are timed (`_capturing`).
- A tier that changes the divisor fills the grid again in 1.8 to 2.0 s on
  these fields. The app says "Preparing witness's grid of the depth toward
  the sun at …" after 60 ms, and the frames go on with the old grid until
  the new one is in place.
- High is too slow to fly here, as expected: 74 to 85 ms in every view
  but congestus's opening (27 ms). Max flown live is 0.5 to 1.1 s a frame
  (four marches). The still draws one ray a frame, so it doesn't
  multiply them.

### The cost ratios

Each ratio is a tier's frame over the one below it, in the same view:

| | measured, 9 views | by pixels × step |
|---|---|---|
| minimal → low | 1.06 to 3.61 | 4.6 |
| low → medium | 1.51 to 2.75 | 2.9 |
| medium → high | 1.72 to 2.42 | 2.8 |

`WITNESS_COST_RATIO_TO_NEXT` is the largest of each row, rounded up:
3.7, 2.8 and 2.5. The probe climbs while `measured × ratio < 25 ms`,
which is 0.75 of 33.3, as for glimpse. The ratios fall below pixels ×
step most at the two lowest tiers. On this card, 5 to 8 ms of Minimal's
frame doesn't shrink with the march. A slower card should come nearer
the ratios of the work, and there a climb lands on a tier up to a quarter
dearer than predicted, which the governor corrects.

### Where the auto tier lands (RTX 5080, 1080p)

By the probe's rule, from the frames above, starting at Minimal:

| | queue clock | cadence clock (climb while ≤ 41.7 ms) |
|---|---|---|
| DYCOMS, opening | Low (15.1 ms; Medium predicted 42) | Medium (High 75 breaks it) |
| congestus, opening | Medium (15.0; High predicted 38) | High (26.7) |
| Utah, opening | Low (20.2; Medium predicted 57) | Medium |
| under / down30, all three | Minimal, except Utah down30: Low | |

The landing therefore depends on which clock the browser's calibration
picks. Headless Chrome refuses the queue clock for canvas frames, and its
loop doesn't wait on the GPU, so this can't be run end to end headless.
The table is the rule applied to the measured frames, not an observed
probe. The headless page does probe witness now:
`tools/witness_flight.mjs` on congestus says "auto quality gave witness
minimal, and is probing it".

A frame drawn while the grid is being filled shares the card with the
fill, and is no tier's cost. Climbs from Minimal to Low on congestus and
Utah, and from Low to Medium on DYCOMS, start a fill. So the loop now
gives neither the probe nor the governor such a frame, and the probe's
count starts again after the fill.

### Smoothing, hold rungs and parked frames

These are glimpse's, unchanged. `flight_look` was a scratch script, not
kept. On congestus's opening it drew each tier's frame after 24 frames of
flight at the camera's speed (1500 m/s at 30 frames a second), then drew
on with the camera still, through the hold ladder's climb (`holdTick`),
until the view parked. The pictures showed no ghosting at the cloud edges
in flight. Minimal's flying frame is softer, as its scale makes it.
Flying against parked, RMS on 0–255: Minimal 1.58, Low 1.12, Medium 0.95,
High 0.85, Max 0.58. Each tier's parked view against Max's parked: 1.01,
0.48, 0.39, 0.36. Under witness the hold ladder climbs Minimal 0.2→0.25,
Low 0.35→0.5 and Medium 0.6→1, the top rung sampled as High is. That rung
costs about High's frame here, inside the 400 ms gate. A held view keeps
the tier's grid, which is not worth filling again to hold. One view,
straight flight, no turning: a turn would show ghosting more than this
check does.

### The still

The still uses Max's settings (step 0.5, ray on 0.5) at 64, 256 or 1024
rays a pixel, on the grid Max's rule gives the field. Under Advanced it
offers a march toward the sun before the grid: 0 (the default), 4 or 16
voxels. The PNG records `near_voxels` and `tau_divisor`. The still takes
High as its tier (one march a frame) and draws `rays` frames. It refuses
to draw unless its grid is the one its rule asks for.
`tools/witness_flight.mjs --stills` on congestus: 64 rays, near 4, grid
/2, 1280 x 720 in 3.2 s.

### Not ported

Cirrus's a7c5c0f, Python's round-start rule and the 4096 cap
(`SUBMIT_CAP`), is the twin of what lightbake.js already does
(`roundSubmit`, the cap of 4096). Its shader change is a comment. Nothing
to port.

## 2026-12-17 (Opus 5.5) — A governor that steps down, replayed on congestus; turning, per tier

Marigold flew congestus at 1560 x 888 in Helium with auto on. Auto chose
High, the cadence clock's column above. High flew the opening at 60
frames a second and the view down onto the water at 18 to 19, and stayed
High for 30 s, as the climb-only governor says it should. Her question:
how often would a step-down rule fire in an ordinary flight, and would it
bounce? The rule: a window median over 50 ms in two windows running
steps down one rung. It is not built.

`flight_frames.mjs` times witness's whole frame at each point 30 m apart
along a flight of W held for 30 s. W flies level along the azimuth at the
camera's speed, 1500 m/s, as camera.js `move` does. Each tier is chosen as
the menu chooses it, then the frames are drawn offscreen and fenced, one
a point in order. Three flights: witness_flight's, from the opening view;
Marigold's, from (0, 0, 300 m) at azimuth 90° and 30° down onto the
water; and a level cruise across the sun through the cloud layer, at
1500 m, azimuth 190°, elevation 0.

ms a frame, the median and the 10 to 90 % range:

| flight | High | Medium | Low |
|---|---|---|---|
| opening, 1560 x 888 | 12.9 (10.8–16.1) | 7.5 | 4.4 |
| water, 1560 x 888 | 51.9 (50.8–53.9) | 26.5 | 11.8 |
| cruise, 1560 x 888 | 40.2 (15–44.5) | 17.0 | 8.6 |
| opening, 1920 x 1080 | 17.0 (13.9–21.2) | 9.5 | 5.4 |
| water, 1920 x 1080 | 67.7 (65.6–69.9) | 34.8 | 14.9 |
| cruise, 1920 x 1080 | 51.8 (21.2–59.4) | 23.4 | 11.6 |

At the same size these agree with Marigold's window: the water at 51.9 ms
against her 53 to 56 ms (18 to 19 frames a second), and the opening under
a vsync. Presentation therefore adds 1 to 4 ms; the replay takes 3.

`governor_replay.py` walks the clock frame by frame:

- A frame's rAF delta is max(1000/60, frame + 3 ms).
- The camera goes on by speed × min(delta, 0.1 s).
- The governor is `_governorFrame`: windows of at least 30 frames and
  1.5 s; a window holds at a median of 41.7 ms or under; a tier that
  holds climbs on trial; a trial that breaks steps back and puts the
  refused rung on a 60 s cooldown; a second strike refuses it for good.

Three governors, each starting at High:

- **As it is:** no moves on any flight.
- **"Plain":** the step-down added, nothing else changed.
- **"Strike":** the step-down also counts as a failed trial of the rung
  it leaves.

**How often it fires.** At 1560 x 888, never on the opening or the
cruise. The cruise's median is 40 ms: it holds, and the 41.7 to 50 ms
band between the two thresholds moves nothing. On the water it fires
once, 3.5 s in. At 1920 x 1080 it also fires on the cruise.

**Whether it bounces.** The plain rule bounces once at once. Medium holds
over the water (26 to 30 ms), so the governor climbs back to High on
trial 1.6 s later, and the trial breaks 1.7 s after that. With the
cooldown, the next trial comes a minute later and is the second strike.
Over 150 s on the water that is 5 moves under the plain rule, and 3 under
the strike rule (no bounce at once). Then High is refused for good.

Alternating flights give the same counts. Two orders were run: water,
opening and cruise in 20 s stretches; and opening 20 s, water 20, opening
30, cruise 20, water 20, opening 30. Both gave 5 moves (plain) or 3
(strike) in 150 to 160 s, at both sizes. The bouncing is bounded by the
two strikes, not by the regimes.

The cost is the other way round. Once High is refused, the light
stretches fly at Medium too, although High flies the opening at 60
frames a second at 1560 x 888. Time at High:

| flight | as it is | step-down |
|---|---|---|
| water first | 100 % | 3 to 6 % |
| opening first | 100 % | 19 to 23 % |

The second trial lands wherever the cooldown puts it: in a water stretch,
or at a cruise into the water.

The replay's limits:

- The 3 ms of presentation is taken from Marigold's one water figure.
- A flight longer than its 45 km line repeats the line. That jumps where
  the line is not along an axis of the 20.48 km period; the water's is.
- A change of flight in a sequence is a jump where a hand would turn.

### Turning, per tier

**Offscreen** (a scratch `turn_look.mjs`): congestus at 1560 x 888, each
tier parked, then turned at 90° a second for 30 frames at the frame
interval a window would give it:

- the opening: 16.7 ms for every tier;
- the cruise: High 42, Medium 19, Low and Minimal 16.7 ms.

The last turning frame was compared with the parked frame at the same
heading. RMS on 0 to 255:

| | edges, opening | elsewhere, opening | edges, cruise |
|---|---|---|---|
| Minimal | 1.60 | 0.53 | 1.62 |
| Low | 1.03 | 0.44 | 1.18 |
| Medium | 0.88 | 0.46 | 1.40 |
| High | 0.82 | 0.42 | 1.05 |

The edge band is the parked frame's top 5 % of gradient, widened by 3
pixels. The 99th percentile is at most 5. Correlating the rows shows no
shift: the turning frame is at its own heading, not behind it.

**In a real window** (scratch `turn_window.mjs`): a headed Chromium on
the desktop (x11, Vulkan, 1560 x 1000), with the live loop running. The
camera was turned at 90° a second by a rAF driver, and the window grabbed
with xwd 1 s into the turn. The loop kept 59.4 to 60.3 frames a second at
every tier, 1.5° a frame. Mid-turn, the cloud edges show no trail or
double edge at any tier; Minimal is softer, as its 0.2 scale makes it.

Not looked at: turns faster than 90° a second, and a turn over the water
at High's 18 frames a second in a window. The cruise's 3.8° a frame at
High covers that rate offscreen.
