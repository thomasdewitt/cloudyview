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

## 2026-12-17 (Opus 5.5) — Three more demos in a real window; witness's grid refilled in flight; what the card holds

### Three ready-made lightings (scratch, not in git)

These were made for flying the draft on more than one demo. They sit in
the scratch demo set, `temp/witness-demos/{dycoms,stratified,utah-convection}`.
Which suns ship is still Thomas's to choose. Each was made with
`tools/demo_light.py` at 100 M photons over the sea at 5 m/s, with the
wall rule (ca30807) in. Each is at the sun the app opens that demo with.
Stratified's meta has 4.5°, which the app raises to its 30° floor. None
refused: no floor check, no levels, no memory.

The flights were in a real window: a headed Chromium (x11, Vulkan,
1560 x 1000, canvas 1516 x 813, 60 Hz), served from localhost, so no
download is in the wait. Storage was cleared, auto quality was on, and W
was held from the opening view. The script is `window_demo.mjs`.

- **The wait** runs from asking for witness to its first frame.
- **The card** is nvidia-smi's total less the total before the page.
- **Chrome** is the PSS summed over the browser's processes.

The table is at the code as it was before the change below. "Hand" is
each tier picked by hand from the opening, then flown for 4 s, in frames
a second, Minimal / Low / Medium / High.

| | dycoms | stratified | utah-convection | congestus |
|---|---|---|---|---|
| sun | 211 / 30.5 | 277 / 30 | 65 / 45.5 | 100 / 51.5 |
| computing (100 M) | 49 s | 54 s | 94 s, 17.0 GiB host RAM | (Marigold's) |
| gzipped / inflated | 3.3 / 6.2 MB | 12.3 / 34.6 MB | 47.9 / 196.9 MB | 27.2 / 153.4 MB |
| wait in the app | 0.3–0.4 s | 1.1–3.3 s | 3.6 s | 2.3–2.4 s |
| the probe lands at | Low (12 ms) | Minimal (13 ms) | Low (16.6 ms) | High (13.6 ms) |
| the governor, in flight | Medium, High tried (51 ms), back to Medium | Low, then Medium, stuck (below) | Medium, High tried (46–48 ms), back to Medium | stays High |
| 20 s flight | 44 fps | 19–21 fps | 40 fps | 60 fps |
| hand | 60 / 60 / 44 / 19.5 | 60 / 27–29 / 15 / 7 | 60 / 60 / 46 / 23 | 60 / 60 / 60 / 60 |
| card / Chrome, MiB | 622 / 1336 | 2247 / 1320 | 8667 / 1952 | 7251 / 1853 |

Utah's lighting was computed with Cirrus's correctness trial (at most
3 GB) on the card beside it. The card peaked at 10,639 MiB, so Utah's
own share is not separable from that log.

### The refill in flight, as it was

What happened on stratified:

1. Low holds at 32–37 ms, under the governor's 41.7 ms mark, so the
   governor tried Medium.
2. Medium asks for the full grid of the depth toward the sun (stratified's
   is 0.59 GiB); Low has the half. The loop counts no frame while a grid
   fills, so the trial waited on the fill.
3. The fill sized each slab from the wall time of the last one, `n x 0.1 s
   / took`. In a window that time includes the frames queued ahead, so
   behind Medium's 66 ms frames a slab stayed at one plane. That made 113
   slabs in 20 s of flight, against 331 frames.
4. The fill had not finished after 146 s of flight. With the camera
   stopped, it finished in 4.1 s.

DYCOMS's same climb, 640 planes behind 22 ms frames, filled in under 2 s.
Utah and congestus have the half grid at Low, Medium and High, so climbing
from Low never refills there.

### The change

Two parts, as Marigold set them.

**The app's own tier changes hold the grid.** A tier the app picks itself
keeps the grid in hand: the probe's, the governor's, and Auto's first
Minimal. This is `setQualityTier(tier, null, { holdGrid: true })`. The
frames are judged on that grid. The viewer releases it
(`releaseWitnessGrid`) on the first frame the camera has not moved with
no probe running or re-confirming. The probe flies a still camera as if
it moved, so a held grid is never filled under it. A tier picked by hand
fills at once. The Quality panel names the grid in use. When the tier
asks for another, it adds "…; full resolution once the camera is still".

**The fill is sized to its own time.** Before each slab, the fill asks the
queue for two promises: when the work ahead of the slab (the frames) is
done, and when the slab is. The slab's own time is the difference. The
slabs are sized to `GRID_FILL_SLAB_S` = 12 ms of that, growing at most
fourfold a slab.

`tauSlabPlanes` sets a floor on top of that:

- The rest's own time is fixed, whatever the slabs.
- What is left of `GRID_FILL_PLAN_S` = 8 s pays one wait (the last
  slab's) per slab.
- So no slab may be so small that the slabs left would outrun it.

The even term follows as one dispatch, 0.04–0.18 s. The only limit is the
slab's buffer (`TAU_SLAB_BYTES`, 85 planes on stratified's full grid, so
13 slabs at the least). `test_witness_tiers.py` runs the plan against
modelled frames, at 3 and 6 ms a plane:

- With up to 133 ms of frames ahead of each slab, the fill ends within
  10 s.
- With 400 ms ahead, it takes 8.7 and 11.7 s, the buffer's bound.

### After, in the same window (`check_fill.mjs`)

**Stratified, auto on, 25 s from the opening.**

- witness opened with the full grid in hand, made at glimpse's High at
  load.
- The probe landed at Minimal (13.7 ms). The governor raised Low (16.6
  ms), then tried Medium (69.7 ms) and stepped back to Low 2.2 s later.
- No fill in flight; the flight averaged 28 fps.
- On stopping, Low's half grid filled in 1.1 s: 5 slabs, the depth 0.75 s,
  the even term 0.12 s.

**DYCOMS, auto on, 20 s.**

- The probe landed at Minimal (7.3 ms). The governor went Low, Medium,
  tried High (51 ms) and came back to Medium.
- The full grid was in hand throughout: no fill in flight, and none on
  stopping. The flight averaged 45 fps.

**Medium picked by hand in flight, after Low.**

| | the fill | slabs | fps during | fps after, at Medium |
|---|---|---|---|---|
| stratified | 3.1 s | 14 | 13.8 | 14.7 |
| stratified | 3.0 s | 14 | 14.7 | 15.0 |
| stratified | 3.2 s | 14 | 11.7 | 14.0 |
| dycoms | 0.43 s | 6 | 41.7 | 44.7 |

So a fill in flight costs 2–16 % of the frame rate on stratified (three
runs) and 7 % on DYCOMS, for 0.4 to 3.2 s.

Logging each slab on stratified showed:

- 85 planes take 9–16 ms of the card's own time, about 0.13 ms a plane.
  The whole full grid is about 130 ms of work.
- Each slab waited 110–265 ms for 2–4 of Medium's frames queued ahead.
- The fill's time is the buffer's 13 rounds of that wait. The old sizing
  counted the wait as the slab's cost.

Partway through, the display was switched to a TV, and the window then
drew at device scale 2 (canvas 1472 x 628). Those runs are left out. The
window was restarted with `--force-device-scale-factor=1`.

Not looked at:

- A governor trial cut short by stopping stays at the trial's tier until
  the next flight. Utah's allocation count below was taken at High for
  that reason.
- Slower cards, where a plane costs more than 0.13 ms.

### What the card holds under witness (`alloc_demo.mjs`)

`createBuffer` and `createTexture` were wrapped in the page before the app
started. Each object's label, size and caller were recorded, and an
object counted as gone once destroyed or collected. Each demo was flown
6 s with auto on, stopped, and its grid let fill. Sizes are in MiB.

| | Utah, High | congestus, High |
|---|---|---|
| the field (r16float) | 3960 | 3080 |
| its ice fraction (r8unorm) | 1980 | 1540 |
| glimpse's cache of the depth toward the sun (rg16float, half grid) | 992 | 772 |
| witness's grid of the depth toward the sun (r16float, half) | 496 | 386 |
| the cells' light (witness-flux and witness-even, rgba16float, 4-voxel cells) | 496 | 388 |
| witness's majorants (buffer) | 124 | 97 |
| the air's grid and light | 2.4 | 1.1 |
| targets (accumulation, history, sample, guide, the dart's depth) | 128 | 135 |
| the rest (the minimap 16, the ocean tile 10.7, meshes) | 28 | 28 |
| the app's, in all | 8207 | 6428 |
| nvidia-smi, for the page | 8692 | 7217 |
| not in any object the app made | 485 | 789 |

Notes:

- witness's march reads the ice fraction: lightmarch.wgsl's group 0
  binds the field and the ice.
- witness never binds glimpse's cache (`lightCache: false`), but the cache
  is held while witness draws.
- The targets include those of tiers flown earlier, at their scales
  (910 x 488, 531 x 285), still held.
- The field and its ice are most of it: 72 % of the app's on both.
  witness's own share (the grid, the cells' light, the majorants, the
  air) is 1.09 GiB on Utah and 0.85 on congestus.
- What nvidia-smi counts beyond the app's objects (485 and 789 MiB) is
  Chrome's and the driver's. It is not separable from here.

## 2026-12-17 (Opus 5.5) — glimpse's cache of the depth toward the sun, timed: kept under witness

The question was whether glimpse's cache (`soar-light-tau`, rg16float at
half the field's resolution) could be let go while witness draws and made
again on the way back. It is 992 MiB on Utah and 772 on congestus. The
rule given was to do it if the fill takes under about 2 s.

It was timed by `cache_fill.mjs` in the same window as above (1516 x 813,
60 Hz, auto quality on). Both fields have 1024 planes at half resolution.
The app bakes 8 planes a frame (`LIGHT_CACHE_BAKE_SLICES_PER_FRAME`), so
the fill is at least 128 frames.

| | Utah | congestus |
|---|---|---|
| the sun set again, parked (three runs) | 2.12–2.13 s, 128 frames, at Low | 2.12–2.14 s, at High |
| the same, flying | 2.5–3.6 s, at Medium | 2.2 s, at High |
| witness, then G back to glimpse with the cache to fill | 4.4 s, 144 frames | 2.5 s |
| the bake's own time, 64 planes a step, frames held off | 0.61 s | 0.37 s |

The bake doesn't step while a probe runs, and a switch starts glimpse's
probe. On the way back the probe ended at 0.26–0.32 s, and the fill then
went at the frames' pace.

So the cache stays held under witness. The bake's own work is under
0.7 s: the 2.1 s and more come from the 8-planes-a-frame pacing. Meanwhile
glimpse marches to the sun live, and its sky visibility (the cache's
green) is part-filled.

The targets of tiers flown earlier stay too. `_targetsFor` keeps up to 6
sizes on purpose, for the hold ladder's rungs: "held instead of churned".

## 2026-12-17 (Opus 5.5) — glimpse's cache let go under witness and made again at once on G: what it saves and what G costs

The previous section kept the cache under witness. The decision went the
other way after it: the fill's own work is under 0.7 s, and only the
pacing made it 2 s. So under witness the cache is now freed. On the way
back to glimpse (G, the sun screen's preview, ice detection, a still), it
is filled at once, 64 planes a step, with the frames held off and the
"Preparing…" line shown. Then glimpse draws. A change of sun inside
glimpse still fills at 8 planes a frame (commit 41d7221).

Measured in the same window as above: headed Chromium, 1516 x 813,
60 Hz, device scale 1, auto quality on. "Before" is f34650d, the commit
under 41d7221, run by the same scripts.

What the page holds under witness (`alloc_demo.mjs`, flown 6 s and
stopped, at High), in MiB:

| | Utah, before | Utah, after | congestus, before | congestus, after |
|---|---|---|---|---|
| the app's, in all | 8207 | 7195 | 6428 | 5662 |
| nvidia-smi, for the page | 8692 | 7645 | 7217 | 6370 |

`soar-light-tau` is gone from the live objects. Its 1-texel dummy is
bound in its place. The app's total fell by 1012 MiB on Utah and 766 on
congestus, against a cache of 992 and 772. The remainder is the targets
of earlier tiers, which differ from run to run.

G from witness back to glimpse (`glimpse_back.mjs`): parked, three round
trips each. Times are from the key to glimpse's first frame, in seconds.

| | Utah | congestus |
|---|---|---|
| before (the cache kept and full) | 0.011, 0.019, 0.023 | 0.019, 0.015, 0.015 |
| after | 0.87, 0.99, 0.97 | 0.65, 0.62, 0.54 |

After, the wait is almost all in the preparation: 0.86–0.97 s on Utah and
0.53–0.63 s on congestus, before glimpse is switched in. The bake's own
time, timed in the previous section, was 0.61 s and 0.37 s. The rest of
the preparation (about 0.3 s and 0.2 s) was not broken down. The
allocation, with its check for running out of memory, is part of it. The
first frame was done on the card within 1 ms of being submitted, both
before and after.

Under glimpse after the switch, the page holds what it did before:
congestus 7301–7329 MiB against 7294–7308. Utah's figures move with the
tier glimpse settles at.

Seen in both versions, and not caused by this change: on Utah, witness
came back from a round trip at Minimal, parked. It had been at High or
Medium before the first G. On congestus it stayed at High. Not looked
into.

Checks on 41d7221:

- CPU suite: 476 passed, 1 skipped.
- `tests/renderer/test_witness_browser.py`: 15 passed.
- `tools/browser_smoke.mjs`: 40 ok, 0 failed, 4 skipped.
  - Pointer lock, twice: this Chrome doesn't grant it to a DevTools
    click.
  - K and I on the city: that mode has neither control.

## 2026-12-17 (Opus 5.5) — glimpse on the sun screen, in a haze as thick as witness's air: what thinning with height costs

The sun screen now draws glimpse in a haze about as thick as the air chosen
there: the e-folding at the ground of witness's green extinction,
molecules included. It also turns on the haze's thinning with height, on
witness's 1.5 km (commits b1e48b7, 012b661). Thinning was off by default
for range: an upward ray in thinning haze is bounded only by the range
ceiling. `sunscreen_frames.mjs` times glimpse's frame there with thinning
on (as the screen draws it) and off, at the same haze.

Method:
- headless Chromium on the RTX 5080, 1516 x 813;
- the demo opened with auto quality on, witness chosen, then the sun
  screen opened, at its opening air, 5e-5 dry haze at 80 % (glimpse haze
  0.966, 9.4 km);
- drawFrame into an offscreen target, fenced, the median of 15 after 4.

Medians in ms, with thinning on / off:

| | congestus (High, scale 1) | Utah (Medium) |
|---|---|---|
| the opening, parked | 3.3 / 3.3 | 11.8 / 5.4 (scale 1) |
| the opening, moving 3 m a frame | 3.3 / 3.3 | 9.7 / 4.4 (scale 0.7) |
| 3 km up, looking level, parked | 7.6 / 6.5 | 6.6 / 4.3 (scale 0.7) |
| 3 km up, looking level, moving | 7.6 / 6.5 | 7.5 / 4.4 (scale 0.7) |

Each on/off pair was drawn back to back at one render scale. Utah's scale
fell from 1 to 0.7 between blocks; the scale is given for each.

The opening views look up:
- congestus at 46°: the rays leave the field's box before either cap
  matters, and the cost is the same.
- Utah at 26°: the rays run far through the box, and thinning costs 2.2
  times as much.

Looking level from 3 km, the uniform haze ends a ray at about 37 km
(3.9 e-foldings). The thinning haze there is e^-2 as thick, so the ray
runs to about 270 km, short of the 400 km range ceiling: 1.2 times on
congestus, 1.5 to 1.7 on Utah.

The flyer's own haze at these tiers (congestus High -0.038, Utah Medium
0.40, both uniform) was not timed.

## 2026-12-19 (Opus 5.5) — The first batch of a lighting no longer runs near the driver's two seconds

The photon walk began with one dispatch of every lane, 2^20 of them at 32
events each, timed by nothing before it; so did the path tracer, at 64 steps.
A driver ends a job that has run about 2 s
(`benchmarking/2026-12-18-witness-perf/results.md`). The rule is now one, for
both and in both hosts: `web/soar/batches.js` and `cloudyview/soar/batches.py`,
whose head gives it.

`bake_batches.py` (this folder) computes a lighting in the app and times each
batch. At 10 million photons, the app's own choice, in headless Chrome, old at
319a72c:

| card, demo | longest batch, old | new | the walk, old | new |
|---|---|---|---|---|
| Radeon 610M, DYCOMS | 1.57 s | 0.13 s | 94.9 s | 84.4 s |
| Radeon 610M, stratified | 0.86 s | 0.40 s | 99.8 s | 97.7 s |
| RTX 5080, DYCOMS | 0.11 s | 0.11 s | 3.1, 3.1, 3.1 s | 3.2, 3.1, 3.1 s |
| RTX 5080, congestus | 0.10–0.14 s | 0.09–0.14 s | 6.5, 6.5, 6.5 s | 6.5, 6.5, 6.4 s |

One run each on the Radeon, three in turn on the 5080. Stratified's 0.40 s is
the bake's very first batch, 4096 lanes; the next longest is 0.25 s. The
Radeon carries 66 thousand lanes on DYCOMS and 141 thousand on stratified.

**The old code did not lose the device in Chrome on this card.** It did in
Python, in clear air: `test_an_open_box_of_clear_air_is_the_tiled_column`
(kernel: "ring gfx_0.0.0 timeout", 01:04:09). The new one passes there, in
81 s.

**Tried first and dropped: one event of every lane, then more.** It passed on
simulated cards and lost the device in that same clear air. For 2^20 lanes on
the Radeon the first event took 0.010 s, the second and third 0.14 s together,
and those after about 0.3 s each: a lane's first event only draws its photon.
A full dispatch of few lanes has the whole run of events in it, and says what
more lanes will cost. Lanes alone, without fewer events a dispatch where they
grow dearer within a round, left stratified's batches at 0.40 s through every
round.

Not measured: a card weaker than the Radeon (simulated down to a tenth of
it, no batch over 1 s), and the path tracer on the Radeon.

## 2026-12-20 (Opus 5.5) — witness steps down a tier in flight: replayed with the app's own governor

Under witness the governor now leaves a tier whose frames have been over 83 ms
(`GOVERNOR_BAD_MISS` times the rate's limit) for 6 s of flight
(`WITNESS_MISSES_RATE_SECONDS`), for the tier below. The tier left is tried
again once the cooldown of a minute has passed; two failed trials refuse it
for the field, a step down does not. At the cheapest tier, where any miss of
the rate counts, witness is refused for the field instead, and Basic goes back
to glimpse. glimpse itself still only climbs.

`governor_flights.mjs` flies `web/soar/viewer/autotier.js` itself over a list
of frame times, where `governor_replay.py` (the 12-17 section) has a copy of
the governor of that day. `--soar` gives it another checkout's, here 98ac47e
for "before". Nothing is drawn.

**The flights timed on 12-17 (RTX 5080, congestus, from High), at 1560 x 888
and 1920 x 1080: no move.** Opening, water and cruise, and the two sequences of
all three, stay 100 % at High, as before: the dearest view is 73 ms. The
step-down at 50 ms tried then made 3 moves in 150 s and left High 3 to 23 % of
the time.

**The Radeon 610M's congestus, and cards some times faster.** Not flown: its
times are from the samples of `benchmarking/2026-12-18-witness-perf`, whole
frames of 30 ms at Minimal and 124 at Low at the opening, 46 and 51 at
Minimal, 523 and 599 at Low, under the cloud and looking down.

| card, flight | before: moves, under 24 fps | after |
|---|---|---|
| Radeon: opening 30 s, under the cloud 60, opening 30, looking down 60, opening 60 | 4, 53 % | 4 and the refusal (36 s), 51 % |
| Radeon: under the cloud 300 s | 0, 100 % | the refusal (6 s), 100 % |
| 3.5 times as fast: the same four views | 0, 50 % | 4, 7 % |
| 3.5 times: opening 90 s, under 12, opening 90, under 12, opening 90 | 0, 8 % | 4, 5 % |
| 3.5 times: under the cloud 300 s | 0, 100 % | 5, 3 % |

The Radeon starts at Minimal and the faster card at Low, where the probe leaves
them at the opening. The Radeon's "after" is with the renderer kept, as in Research. In Basic the
flight is glimpse's from the refusal on. A card 3 to 6 times the Radeon's
speed climbs to Low at the opening and is where the step-down acts; at 2 to
2.5 times Low fails its trial, and at 8 times Low is under 83 ms everywhere.

**Tried first and dropped: a step down as a strike**, like a failed trial. In
the flight with two 12 s dips, Low holds the rate for 92 % of the time and was
refused for the field at the second dip.

The rule's two numbers are chosen, not measured, and the dear views' times are
of a still camera.

### On the final tiers, and the field as it is stored now (the same day)

Medium has a 0.3 degree distance step since e486c39, and congestus is stored
as bricks since 12-18. The three flights timed again (`flight_frames.mjs`, the
draft demos, headless Chrome, RTX 5080 alone, 1501 points each), median ms:

| flight, size | High 12-17 | High | Medium | Low | Minimal |
|---|---|---|---|---|---|
| opening, 1560 x 888 | 12.9 | 11.8 | 5.4 | 2.2 | 2.2 |
| water | 51.9 | 96.1 | 22.2 | 5.4 | 2.2 |
| cruise | 40.2 | 57.1 | 17.1 | 5.4 | 2.2 |
| opening, 1920 x 1080 | 17.0 | 15.9 | 7.5 | 2.2 | 2.2 |
| water | 67.7 | 136.5 | 29.8 | 7.5 | 2.2 |
| cruise | 51.8 | 79.2 | 31.9 | 6.5 | 2.2 |

**High looking far costs up to 2.5 times what it did, and it is the bricks.**
One code (the march of e486c39), 1560 x 888, 61 points a flight, each arm twice in turn:

| High, median ms | stored whole | as bricks |
|---|---|---|
| opening | 11.7, 11.7 | 12.7, 12.8 |
| water | 39.9, 40.1 | 98.6, 99.3 |
| cruise | 34.0, 34.0 | 64.5, 64.4 |

On the water, 80f460c gives 51.9 to 52.8 on the field stored whole and nine
commits from 2e28d54 to 7a2347f give 96 to 101 on bricks, so no change of the
march is in it; stored whole, the march is faster than on 12-17. "Whole" is
the site's volume file with the new ice file and the light of 12-17, the
lighting's check of its files switched off in a scratch copy. Not looked at:
other cards, other demos, the other tiers, the Python host on these views.

The cause was found afterwards, and it is not the bricks by themselves:
the page makes the field's texture with a usage (`RENDER_ATTACHMENT`, for
loading on Windows) with which Chrome is slow to read the bricks, and the
Python host has neither the usage nor the cost (`../2026-12-18-witness-perf`,
"The brick atlas is slow to sample in Chrome"). Without it High's march on
bricks is 41 ms in that record's view over the water, where it was 95, and
the opening is as it was. So in this section every time on the water and
the cruise, and the step-down's moves below, hold for the page as it was
then; they are taken again at the end of this file.

So **the step-down now does act on the 5080**, from High, by the two
governors (before: e486c39's):

| flight | 1560 x 888: moves, under 24 fps | 1920 x 1080 |
|---|---|---|
| opening, 30 s | 0, 0 % -> 0, 0 % | 0, 0 % -> 0, 0 % |
| water, 30 s | 0, 100 % -> 1, 24 % | 0, 100 % -> 1, 22 % |
| cruise, 30 s | 0, 78 % -> 0, 78 % | 0, 88 % -> 1, 41 % |
| water, opening, cruise, ... 150 s | 0, 59 % -> 5, 6 % | 0, 61 % -> 5, 6 % |
| opening, water, opening, cruise, ... 140 s | 0, 41 % -> 3, 6 % | 0, 41 % -> 3, 10 % |

The cruise at the smaller size is a median of 57 ms, under the 83, and stays
at High. In the 150 s sequence High ends refused for the field by its trials:
it holds the rate at the opening only.

The card 3.5 times the Radeon's speed, from Low, its Medium now 5 times its
Low: the four views 4 moves and 55 % -> 8 and 7 %; the two dips 4 and 12 % ->
8 and 6 %; under the cloud 0 and 100 % -> 5 and 3 %. Four of the eight moves
are Medium tried and left.

### Where the automatic tier lands, flying at the opening

The probe and governor themselves over the whole frames of
`benchmarking/2026-12-18-witness-perf` ("Medium takes a small distance step"),
the 5080's times a number, Chrome's queue clock; where each ends after 10 min.
"Before" is the tiers and the automatic tier of 7a2347f.

| 5080 times | DYCOMS | congestus | Utah | stratified |
|---|---|---|---|---|
| 1 | Medium 31 ms -> Medium 10 | High 18 -> High 18 | Medium 26 -> Medium 14 | Medium 14 |
| 1.5 | Low 18 -> Medium 15 | High 27 -> High 27 | Medium 39 -> Medium 21 | Medium 21 |
| 2 | Low 24 -> Medium 19 | High 36 -> High 36 | Low 26 -> Medium 29 | Medium 29 |
| 3 | Low 35 -> Medium 29 | Medium 27 -> Medium 23 | Low 39 -> Low 14 | Low 10 |
| 5 | Minimal 28 -> Low 12 | Low 28 -> Medium 38 | Minimal 28 -> Low 23 | Low 17 |

None misses the rate. A tier above is tried twice on the way, 2 to 5 s in all
of frames over the rate. **The 5080 on congestus reaches High**: the probe
stops at Medium (7.6 ms times 6.9 is over its 25 ms), and the governor climbs
after its first window of flight, 1.6 s later; 1.8 s from the first frame. A
ratio of 3 in place of 6.9 lets the probe do it at 0.2 s and changes none of
the other three demos there.

### With the field's texture a render target by its size only (2026-12-20)

Pika's change (`../2026-12-18-witness-perf`, "The usage by the texture's
size") makes congestus's bricks fast to read in Chrome. The flights again
(`flight_frames.mjs`, now also from the views "under" and "down30" of
`tier_views.json`; 94cd00e, the draft demos, headless Chrome, RTX 5080 alone,
1501 points each), median ms, in brackets High as timed before the change:

| flight | 1560 x 888: High | Medium | Low | 1920 x 1080: High | Medium | Low |
|---|---|---|---|---|---|---|
| opening | 11.8 (11.8) | 5.4 | 2.2 | 15.0 (15.9) | 6.5 | 2.2 |
| water | 42.6 (96.1) | 13.9 | 4.3 | 60.3 (136.5) | 19.1 | 5.4 |
| cruise | 33.9 (57.1) | 10.8 | 3.2 | 47.6 (79.2) | 15.1 | 4.3 |
| under the cloud | 45.4 | 13.8 | 4.3 | 61.3 | 18.2 | 5.4 |
| looking down | 42.9 | 13.9 | 4.3 | 60.3 | 19.0 | 5.4 |

Minimal is 2.2 ms everywhere.

**The step-down as merged (83 ms) no longer acts on the 5080 at either
size**, and the tier that stays is High at 16 to 22 frames a second where
Medium flies at 45 to 60. `governor_flights.mjs` over these frames from High;
"factor" is the step-down's alone, times the 41.7 ms a tier must hold on
trial (the trial's early end kept at 2). Moves, time under 24 frames a
second, time at High:

| flight | size | factor 2 (merged) | 1.25 | 1 |
|---|---|---|---|---|
| opening, under, opening, down, 30 s each | 1560 | 0, 50 %, 100 % | 0, 50 %, 100 % | 3, 6 %, 31 % |
| | 1920 | 0, 50 %, 100 % | 3, 7 %, 32 % | 3, 7 %, 32 % |
| the same, 60 s in the heavy views, 240 s | 1560 | 0, 50 %, 100 % | 0, 50 %, 100 % | 4, 5 %, 49 % |
| | 1920 | 0, 50 %, 100 % | 4, 6 %, 49 % | 4, 6 %, 49 % |
| water, opening, cruise, ... 150 s | 1560 | 0, 39 %, 100 % | 0, 39 %, 100 % | 5, 6 %, 6 % |
| | 1920 | 0, 58 %, 100 % | 5, 7 %, 7 % | 5, 7 %, 7 % |

1.25 (52 ms) helps at 1920 x 1080 and does nothing at 1560 x 888, where the
heavy views are 46 to 48 ms a frame with the 3 ms taken for presenting. At 1
the limit is the one a trial must hold, and no tier can be flown on that
could not have been climbed to. On this card's frames times 1.5 and 2 all
three give the same, since High there is over 83 ms; times 3, where Medium is
what stays, these three flights are 52 to 61 % under 24 with 2 and 7 to 9 %
with 1.25 or 1. Lowering the trial's early end with it, to the same factor,
takes off 1 or 2 % more in some and is not needed.

**High can still be lost for the field**, not by stepping down but by two
failed trials, about 65 s apart, in a heavy view that lasts: 20 s at the
opening, 150 s under the cloud, 300 s at the opening ends at Medium for good
(factor 1, 1920 x 1080: High 7 % of the time). The merged rule does the same
on a card 1.5 times slower. Replayed with a tier that has held for one window
on this field never refused for good, only for the minute: High 61 % of that
flight, at the same 2 % under 24; and 300 s under the cloud goes from 4 to
5 %, one try of 2 s a minute.

Both are in the code since this was measured: the factor is 1
(`WITNESS_STEP_DOWN_MISS`, the trial's early end still 2), and a tier of
witness's that has held for a window on this field is not refused for good.
Its wait doubles with each trial it fails, 1, 2, 4 and at most 8 minutes, and
a window it holds puts the wait back to one (`_governorWait`; now it takes a
climb that lasts, see "a climb that does not last" below). The doubling is
for what the visitor sees: every trial writes two lines on the screen
("testing High.", "set to Medium") besides its 2 s of slow flight. 20 s at the
opening and then under the cloud, from High; moves of the tier, and time
under 24 frames a second, at 1560 x 888 and 1920 x 1080:

| under the cloud for | refused for good | a minute each time | doubling |
|---|---|---|---|
| 300 s | 5, 3 to 4 % | 9, 4 to 5 % | 7, 4 % |
| 900 s | 5, 1 % | 29, 3 to 4 % | 9, 1 to 2 % |

Back at the opening after 300 s under the cloud, High is flown again within
200 s with the doubling (40 s with a minute each time), and after 900 s in
about 80 s (40 to 60), by where the wait stood; refused for good it never is.

**Where the automatic tier lands**, flying at the opening, the 5080's times a
number, Chrome's queue clock, after 10 min:

| 5080 times | DYCOMS | congestus | Utah | stratified |
|---|---|---|---|---|
| 1 | Medium 10 ms | High 17 | Medium 14 | Medium 14 |
| 1.5 | Medium 15 | High 26 | Medium 21 | Medium 21 |
| 2 | Medium 20 | High 34 | Medium 28 | Medium 28 |
| 3 | Medium 29 | Medium 20 | Low 14 | Low 10 |
| 5 | Low 11 | Medium 33 | Low 23 | Low 17 |

On the Radeon's own times all four end at Minimal (12, 20, 33 and 24 ms), and
**Low is still tried there, twice**: the probe leaves it (12 ms times 7.0 is
over its 25), but the governor climbs after its first window of flight
whatever the ratio says, so long as the next frame is under a second. 2 to
5 s of slow flight in all by the queue clock.

Not looked at: the frames of a page on a display, whose loop is held to the
card as headless Chrome's is not; other demos' flights; Utah away from its
opening.

## 2026-12-20 (Opus 5.5) — the change to glimpse with the picture moving

Since 17 December glimpse's stored sun shadows are let go under witness and
made again on the way back with the frames held off. That is 0.4 to 0.6 s on
the 5080, and 15 s of Utah on the integrated Radeon 610M, with no frame in
them (Pika's flight, `../2026-12-18-witness-perf`, "The governor's miss at
the floor"). Now witness goes on drawing, the planes are filled between its
frames (`renderer.js` `shareLightBake`), and the line "Preparing glimpse's
stored sun shadows…" stays up with its percentage until they are done.

How much of the card the shadows take decides how long it lasts. Utah in
Basic, 1920 x 1080, on that Radeon, in Pika's headless page whose animation
frames wait for the card (`onSubmittedWorkDone`); the camera put at
`tier_views.json`'s "down30" with forward held, where the governor refuses
witness at 50 ms a frame. Each lot of planes is sized to take so many times
as long as a frame:

| times a frame | the change takes | frames a second in it | median between frames |
|---|---|---|---|
| frames held (before) | 15 s | 0 | |
| 1 | 35.5 s | 12.0 | 81 ms |
| 2 (in the code, `LIGHT_CACHE_SHARE`) | 23.7 s | 7.7 | 130 ms |
| 4 | 19.3 s | 4.6 | 224 ms |

The longest time between two frames is 245 to 252 ms in all three. One
flight each; the frames are the renderer's draws, counted with the camera
moving through them, and the pictures were not looked at.

**The pictures, on the RTX 5080**: Utah, the same view with forward held,
1280 x 720, the animation frames waiting for the card, every frame copied off
the canvas's texture. The script called the viewer's `toggleRenderer()`
directly, in flight; no key does that (G went in df6bc0e), and the menu's
Lighting model row, which calls it too, is on a paused view. 17 frames in 767 ms;
each of the 16 that have one before them differs from it. In the five looked
at the sea moves under the flyer while the percentage goes from 2 to 96.
glimpse's first frame has its cloud shadows in place.

**In a page whose frames do not wait for the card** the same change was still
going after 2.1 s, with 121 frames submitted and no percentage on the line
yet; it was not followed to its end. The reading, not tested: headless Chrome
submits frames faster than the card draws them, and each lot of planes waits
behind that queue, which could not grow while the frames were held. A window
should hold the loop to the card. Nobody has watched this change in a window.

**By hand** (95d3a06, RTX 5080, headless, 1280 x 720, the animation frames
waiting for the card; keys and clicks sent to the page as a visitor's). Two
routes in Research, on a field with a ready-made lighting:

- In flight: I, ice detection. It is glimpse's to draw, so under witness the
  same change runs, and the flight is not paused. The field needs its ice
  fraction too: congestus, stratified and Utah of the demos.
- Esc, the Lighting model row. The view is paused, and on Utah the change is
  over 0.64 s after the click with the menu still up: the line counts up, then
  "glimpse draws.", and nothing moves.

I pressed with forward held, on Utah at "down30" and on stratified from its
opening view:

| | Utah | stratified |
|---|---|---|
| first I: from the key to glimpse's first frame | 0.77 s | 0.17 s |
| frames by witness in it, each unlike the one before | 15 of 15 | 7 of 7 |
| longest time between two of them | 70 ms | 34 ms |
| the line's percentages | 2 to 91 | 4 to 61 |
| second I: witness's first frame | 0.03 s | 0.03 s |
| third I: to glimpse's first frame | 0.72 s | 0.16 s |
| frames by witness in it, each unlike the one before | 30 of 30 | 7 of 7 |

glimpse comes at Minimal in the ice colours, its cloud shadows in place, and
is at High 0.2 s later. Witness comes back at Minimal, its sea coarse, and in
flight climbs to Medium in 4.3 s, tries High at 6 and is at Medium again at
7.6, on both fields; the probe stops at Minimal there (4.2 ms times the ratio
of 6.9 is over its 25 ms) and the governor does the climbing.

The steps, as tried:

1. Open Utah in Research. (The run set the mode in the page's storage; the
   menu's own switch was not used.)
2. Esc, Lighting model, witness. When witness draws, Esc back to the flight.
3. Hold W and press I: the line "Preparing glimpse's stored sun shadows…"
   counts up for about 0.7 s while the sea goes on moving, then the ice
   colours. (The run put the camera under the cloud by script.)
4. Press I again: witness is back at once, coarse for a few seconds. Each
   further I shows the change again.

## 2026-12-20 (Opus 5.5) — witness given with room under the line it is refused at

In Basic, Utah on the integrated Radeon 610M came up with one renderer or the
other by the load. In a fresh Chrome the probe's frame of witness at Minimal
is 40.5, 40.6, 41.0 and 44.6 ms over four loads (Pika's,
`../2026-12-18-witness-perf`, "Why Utah on the Radeon moves between
sittings"). 41.7 ms (`WITNESS_HOLDS_RATE_MS`) was the line for giving witness
and for taking it away in flight, so three of the four flew it, had it refused
after 8 s from the opening view, and took 23 s to change back.

Now the probe's frame at the cheapest tier must be under 0.85 of that line,
35.4 ms, for the page to keep witness (`WITNESS_GIVEN_UNDER_SHARE`, proposed
by Marigold, Thomas's to change). The refusal stays at the line. Research and
`?renderer=witness` do not ask it. Against the readings there are, all on that
card, none taken again with the rule in:

| field, Chrome | probe's frame, ms | before | now |
|---|---|---|---|
| Utah, fresh | 40.5, 40.6, 41.0 | witness, then refused | glimpse |
| Utah, fresh | 44.6 | glimpse | glimpse |
| Utah, up for hours | 31.5, 32.1, 32.6, 33.2 | witness | witness |
| DYCOMS / congestus / stratified, fresh | 13.3 / 20.5 / 23.7 | witness | witness |

The room covers the spread over loads (a reading of 35.4 ms can be 39 on
another), not another view: from 31.5 to 33.2 ms at the opening, Utah's frame
looking down was 50 to 53 ms, and witness was refused there.

**Glimpse's line, 66.7 ms** (`WITNESS_TRIED_UNDER_GLIMPSE_MS`; since moved
to 41.7 ms, the line witness holds in flight:
benchmarking/2026-12-18-witness-perf/results.md, "Witness is tried where
glimpse holds the rate"), has no such
fault: it says only whether witness is tried, and nothing is taken away at it.
A glimpse reading close to it can still have witness tried on one load and not
on the next. **The probe's own step back** holds a tier at 41.7 ms and is asked
once, so it cannot go to and fro either.

**The governor's tiers above the cheapest did have it**; the section after this
one is about them.

### Which Chrome the Radeon's figures here came from

Utah does not fit in that card's own 2 GB, and its times depend on how long the
Chrome has been up. Every figure of this record on the Radeon from 20 December
is from one long-lived Chrome, Pika's on port 9334, started 19 December 22:34
and closed by 05:12; the samples' files are from 00:40 to 03:12. None is from a
fresh one:

- **The change to glimpse at shares 1, 2 and 4** (35.5, 23.7, 19.3 s; witness
  at 50 ms a frame before it): my flights, 04:04 to 04:08, that Chrome up 5.5
  hours. How much of the card it held then was not read. Pika has 23.7 and 32 s
  for share 2 in it, so its spread is wider than the step from 2 to 4; in a
  fresh one 23 s each time, at share 2 only.
- **Utah at 33 ms in "Where the automatic tier lands"**, and the 15 s with the
  frames held: Pika's samples and flight, the same Chrome. In a fresh one the
  probe reads 40.5 to 44.6, and Basic flies glimpse.
- **Congestus at 30, 46 and 51 ms** ("cards some times faster"): the same
  Chrome, and from before the storage usage came off the fields' textures. It
  has been 20, 31 and 36 since, under the line in all three views, so the two
  Radeon rows of that table no longer hold: nothing there refuses witness.
  In the old Chrome witness's probe there read 24 ms in one busy sitting, and
  20.5 and 21.5 in fresh ones. glimpse's start-up frame does move with it: 32 ms
  in that sitting, 20.9 and 21.5 fresh (Pika's, "Witness is tried where glimpse
  holds the rate" in that record). No figure here uses the 32.

The batch times of 19 December (DYCOMS and stratified, the photon density
computed on the card) are older than that Chrome; which one they ran in is not
recorded. Both fields fit.

## 2026-12-20 (Opus 5.5) — a climb that does not last is a failed trial

A tier above the cheapest is held at 41.7 ms and stepped down from at over
41.7, and one window that held put the doubled wait back to a minute. So a tier
of witness's with its median on the limit held the 1.5 s of its trial, missed
soon after, and was tried again every minute for the rest of the flight.

Now a step down within 20 s of the climb counts as a failed trial
(`WITNESS_CLIMB_LASTS_MS`, proposed, Thomas's to change): the waits go 1, 1, 2,
4, 8 minutes. A tier that was up for longer has its strikes put back to none
when it is left. The strikes are settled there only; that a window held no
longer clears them. A tier that has never held is still refused for the field
by two failed trials.

All of it replayed (`governor_flights.mjs`), none flown. **On the limit:** the
5080's congestus cruise at 1920 x 1080, 30 min from Medium, every time scaled by
one factor so that High's median is as given:

| High's median, ms | moves, before -> now | under 24 fps | High's share of the time | High up for, s, before |
|---|---|---|---|---|
| 38, 39 | 1 -> 1 | 15, 20 % -> the same | 100 % -> 100 % | all of it |
| 39.5 to 41 | 35 to 40 -> the same | 13 to 15 % -> the same | 34 to 43 % -> the same | 29 to 89 |
| 42, 43, 45 | 52 -> 12 | 7 to 8 % -> 1 to 2 % | 13 % -> 2 to 3 % | 2 to 16 |

Nothing improves at 39.5 to 41 ms: High holds for half a minute or more at a
time there, and the rule leaves such a tier alone.

**Why 20 s.** A minute was tried first. It takes the case above as well, and
takes away a tier that held: the cooldown uses up most of a minute of every
light stretch, so with 90 s of a light view and 12 of a heavy one in turn the
tier is up for 40 s at a time, though it holds in all of the light. The opening
and under the cloud in turn, 30 min, from High, at 48 rhythms of 20 to 110 s of
the one and 12 to 45 of the other; means:

| a climb lasts from | moves | High's share of the time | most of High lost in one rhythm |
|---|---|---|---|
| no rule | 36 | 32 % | |
| 20 s | 30 | 31 % | 25 -> 4 %, 20 s light and 20 heavy |
| 30 s | 25 | 29 % | 32 -> 9 %, 25 and 20 |
| 45 s | 19 | 24 % | 37 -> 9 %, 50 and 45 |
| 60 s | 16 | 20 % | 52 -> 13 %, 100 and 20 |

At 30 and 45 s the moves at 39.5 to 41 ms fall to 14 to 20, and High's share to
13 to 18 %; 30 s is also where that replay's stays are (29 s, the cruise's line
come round again), so which side they fall on is the replay's doing.

Eighteen flights of this record (six sequences, the two with the longest views
and the two dips of 12 s among them; 1560 x 888, 1920 x 1080 and the latter's
times three) come out the same, move for move.
