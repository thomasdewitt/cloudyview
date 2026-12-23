# Witness's bake: a walk 3 to 10 times faster

2026-12-21, by the session that led the night. The bake is what a visitor waits
for when they drop a file on Soar or change the sun (the demos ship their
lights), and on a small graphics card it was minutes.

Cards: an RTX 5080 and the integrated Radeon 610M of the same machine.

## Where the time went

The old walk (`shader/lightbake.wgsl` at a5bfa9e) took one event a loop, whatever
the event, and cut every stretch of clear air at each level and each column of
the air's grid it crossed: some 140 pieces a photon, six atomic adds each. With
all the tallies off, the walk on the Radeon was 3.5 times as fast. The weights
in air, which are what the closed forms compute, cost next to nothing.

## What changed

1. **The air takes points, not pieces** (`LbWay`). A round's way gives the
   profile one point of it, chosen evenly along it and standing for its whole
   length, and the grid up to 16 evenly spaced points of its clear part. On
   average that is the same as tallying every metre.
2. **A round is a photon's whole turn**: at most one scattering in air or off the
   sea, up to 8 steps through the cells (cloud scatterings among them, at every
   fourth), and one stretch outside the box. What is common is done often, what
   is rare once, and the lanes of a subgroup do each together.
3. **A cell's three counters lie side by side** in one line of the card's memory,
   and an add does not wait for the old value. A counter that wraps is found
   otherwise: amounts over 2^24 are still watched, and a counter past half its
   range at a round's end voids the bake.
4. **262,144 photons in flight** instead of 1,048,576: as fast on either card at
   10 million photons and up, and a quarter of the memory (32 MB).

## Speed

`bake_time.py`, 40 million photons at each demo's own sun, on the 5080, old and
new one after the other. Other sessions were using the card, the old walk's
turn more than the new's, so read the ratios as rough:

| | old walk (s) | new walk (s) | old whole bake (s) | new whole bake (s) |
|---|---|---|---|---|
| DYCOMS | 29.8 | 2.7 | 31.1 | 4.2 |
| stratified | 18.1 | 1.7 | 21.2 | 3.1 |
| congestus | 52.3 | 10.2 | 69.0 | 13.7 |
| Utah | 41.7 | 5.4 | 67.6 | 9.9 |
| RCE | 18.8 | 2.4 | 19.3 | 3.1 |

At Soar's default of 10 million photons on a quieter card the walk went from
2.3 to 0.9 s on DYCOMS, 5.7 to 1.4 s on congestus and 9.0 to 2.8 s on Utah.

The steady rate, every photon in flight (millions of photons a second, best
eighth of 24 batches):

| | DYCOMS | stratified | congestus | Utah |
|---|---|---|---|---|
| Radeon, old | 0.13 to 0.17 | 0.13 to 0.16 | 0.11 | 0.073 |
| Radeon, new | 0.89 | 0.86 | 0.33 | 0.23 |
| 5080, new | 36 | 44 | 19 | 11 |

So 10 million photons are about 11 to 45 s on the Radeon, where they were 60 to
140. No Mac was at hand. By the ratio of the two chips' arithmetic an M1 is some
4 to 5 times the Radeon, which would make it 3 to 10 s: an estimate, not a
measurement.

Steps a round (6, 8, 12), scatterings at every 2nd or 4th step, and grid points
from 4 to 16 are all within the timings' noise of each other.

The rest of the Python host's bake was the field's own bricks: made on one
thread with fancy indexing, and every half float compared three times. It is now
0.5 s instead of 2.5 s for 0.5 G voxels, byte for byte the same. A field narrower
than one brick (16 voxels) along x used to crash there, and does not now.

## In the browser

A new sun on the sun screen, 10 M photons, from the click to the picture, in
Chrome (2026-12-22, at 39b27df):

| | photons | in all |
|---|---|---|
| DYCOMS, RTX 5080 | 0.8 s | 1.1 s |
| stratified, RTX 5080 | 0.8 s | 1.3 s |
| DYCOMS, Radeon 610M | 15 to 17 s | 18 s |
| congestus, Radeon 610M | 46 to 49 s | 66 to 70 s |

The 5080's are the best of six on a card others were using. Of congestus's other
20 s on the Radeon, 11 are the march's grid of the depth toward the sun, 5 the
rest of its set-up, and 3.4 the bake's.

## The same light

`bake_time.py --compare`, 40 million photons each. z is the difference in units
of the two bakes' own noise: rms 1 is two bakes of one light.

| | cells: sum | z rms | noise | grid: sum | z rms | noise |
|---|---|---|---|---|---|---|
| DYCOMS | +1.2e-4 | 1.04 | 1.00 | -1.7e-4 | 0.94 | 1.17 |
| stratified | +3.4e-4 | 0.82 | 1.00 | +4.4e-4 | 0.93 | 1.47 |
| congestus | +2.2e-5 | 1.01 | 1.00 | -4.7e-4 | 0.96 | 1.10 |
| Utah | +4.1e-4 | 1.04 | 1.00 | +1.9e-4 | 1.02 | 1.14 |
| RCE | +3.4e-5 | 0.90 | 1.00 | +8.1e-5 | 0.95 | 1.17 |

"Noise" is the new bake's over the old's at the same photons. The cells, which
light the clouds, have the same. The grid's is 10 to 47 % more, and the
profile's levels are at 0.05 to 0.2 % instead of 0.02 to 0.08 %.

**The profile does differ, and the old one was wrong.** It put all of a cloudy
cell's light at the level of the cell's middle. Cells and levels are not the
same height, so neighbouring levels got two cells and three, or one and none:
on RCE, whose cells are tall, one level had 3958 and the next 4, where the
light is 1230 on both. The new one puts light at the height where it flew, and
is smooth. Above the box, where no cell is, the two agree (z rms 1.14).

What it did to pictures depends on the field. The march divides the grid's light
by the profile's at the same height, so most of the comb cancels but for the
light's direction. The new light over the old, four views each (the demo's own,
level toward the sun and away, and down from above):

| | mean of a picture | median of a row of pixels |
|---|---|---|
| RCE | -0.1 to +0.3 % | -0.4 to +1.3 % |
| Utah | 0.0 to +0.1 % | -0.7 to +1.1 % |
| stratified | -0.1 to +0.1 % | -0.9 to +0.5 % |
| TWP-ICE, toward the sun | **-5.0 %** | **-10 to -3 %** |
| TWP-ICE, the other three | -0.4 to +0.2 % | -1.5 to +2.5 % |

Against the path tracer (256 samples a pixel, 240 x 136), TWP-ICE toward the sun
is 9.3 % too bright by the old light and 3.8 % by the new; its opening view is
1.1 and 0.9 % too dark. The demos' lights were made by the old walk. TWP-ICE's is
worth making again; the others gain little.

What is left of witness's error on that view is not the bake's: the band of
pixels at the horizon is 20 % too bright, the sea at the bottom 13 % too dark.
Under the overcast the opening view's sea is 14 % too dark as well. DYCOMS's
sea is dark for a known reason, that a cell gives the light it scattered many
times out evenly to all sides
(`benchmarking/2026-12-16-witness/results.md`, its proposals 1 and 2); whether
this is the same was not tested.

## The crash on the integrated Radeon (2026-12-22)

Lights computed one after another in the browser (DALES, 1 million photons)
lost the Radeon 610M: `VK_ERROR_DEVICE_LOST`, a job over the driver's limit. It
was not a job of the photons. The sea's table of the light before was still
being filled (`fillSeaSky`), in slabs sized by the last one's time from the end
of the work ahead of it to its own. With the photons queued beside it the
browser reported both ends at once, the slab seemed free, and the next was four
times larger: 4, 16, 64 planes (0.8 to 1.3 s), and next 256 (3 s).
`tauSlabPlanes` now sizes a slab too quick to be told from its wait by the two
together. 18 lights and four runs of the test that had crashed in each of three:
no loss, the longest job 0.45 s.
