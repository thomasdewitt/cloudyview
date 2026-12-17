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
