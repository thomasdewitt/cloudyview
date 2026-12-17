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
