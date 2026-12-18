# The cloud field read through bricks: a timing trial (2026-12-17)

Branch `mc-bricks-trial`, Python host only, not for merging. RTX 5080, the
card alone. One run of each; dense and bricks are separate processes.

## What was tried

The field cut into bricks of 16 voxels; each stored brick is 17 a side (its
own voxels and the next one beyond each high face), so a trilinear read whose
lower corner is in the brick is made wholly inside it by the card's own
filtering. Bricks with no extinction are not stored. An r32uint grid of one
entry a brick says where each stored brick is in the packed r16float texture.
`volume.wgsl` `sample_bricked` does the lookup and the read; an empty brick
returns 0 with no second read. Switched by `CLOUDYVIEW_BRICKS=16`
(`cloudyview/soar/fieldbricks.py`). In the trial the dense texture stays
bound as well (the majorant builder and every `textureDimensions(vol)` still
read it), so the trial shows the speed of the reads, not the page's memory.

`fieldbricks.pack` was checked on the CPU against small tiled and open
fields: every voxel and every trilinear partner read through the bricks is
the dense field's.

## Memory (the field alone, MiB)

| demo | dense | bricks | bricks used |
|---|---|---|---|
| Utah | 3960 | 1344 | 28 % |
| congestus | 3080 | 696 | 18 % |
| DYCOMS | 107 | 114 | 84 % |

(The demo loader's z band differs a little from `meta.json`'s; an earlier
count from the demo files gave 1390, 713, 115, and stratified 600 to 264.)

## witness (`bricks_time.py`): 1560 x 888, 100 degrees, the app's High

Median of 15 frames, ms, dense / bricks.

| view | DYCOMS | congestus | Utah |
|---|---|---|---|
| low over the water | 45.3 / 48.9 | 59.0 / 43.8 | 98.3 / 51.4 |
| under the cloud, 30 up | 40.6 / 45.6 | 46.6 / 27.5 | 55.1 / 37.9 |
| inside the layer, level | 23.4 / 26.1 | 24.9 / 25.8 | 67.4 / 50.1 |
| above, 30 down, toward the sun | 28.0 / 30.8 | 61.7 / 50.1 | 280.9 / 126.2 |
| above, 60 down, away | 16.4 / 19.1 | 20.0 / 21.6 | 23.2 / 25.2 |

The bake of 10 M photons, s: DYCOMS 2.47 / 2.47, congestus 5.79 / 5.81,
Utah 9.86 / 10.06.

The pictures (`compare.py`, one lighting and one seed for both): the mean is
the same to 4 parts in a million or better in every view; the 99.9th
percentile pixel is 0.003 to 0.3 % of the picture's mean away, the worst
pixel 0.04 to 1.8 %. Not bit for bit: the card's filtering weights come from
a different coordinate in the packed texture.

## glimpse (`tools/soar_bench.py --demo`, day scene, High, 1560 x 888)

Fastest of 3 x 8 frames, ms, dense / bricks.

| view | DYCOMS | congestus | Utah |
|---|---|---|---|
| thick_backlit | 7.9 / 11.9 | 12.3 / 8.1 | 11.0 / 9.0 |
| under_base | 7.9 / 11.2 | 11.0 / 8.3 | 23.9 / 9.5 |
| overview | 3.8 / 6.0 | 9.7 / 6.6 | 15.5 / 12.9 |
| thick_lit | 5.9 / 11.3 | 4.0 / 3.7 | 9.4 / 9.4 |
| ocean_down | 3.5 / 6.2 | 5.3 / 5.8 | 7.7 / 6.3 |

## Reading

On the fields with clear air between clouds the bricks are both smaller and
faster: a read in clear air is answered from the small index, where the dense
texture is 3 to 4 GiB being read at scattered places. On a deck that fills its
bricks they save nothing and cost a read: 8 to 16 % of a witness frame, 40 to
90 % of a glimpse frame (glimpse reads the field several times a sample). So
a field would be stored as bricks only where that is smaller, and dense
otherwise; the shader keeps both reads.

Not tried: bricks of 8; the ice share and the light's cells in the same
slots; the eight-read form that would be bit for bit.

## 2026-12-18: where the rule's threshold goes

One run of each, Python host, card alone, 1560 x 888, High; ms per frame,
whole field / bricks.

**Congestus with empty bricks filled** (`fill_sweep.sh`,
`fieldbricks.trial_fill`: a faint extinction, 1.2e-7 /m, written into empty
bricks from the low-x face until the stated share is stored). The first
attempt filled bricks at random and each dragged its neighbours into storage
(35 % asked, 82 % stored; 50 % asked, 93 %); it is kept below as the two
high points.

| stored | field MiB | witness: water, under_up30, inside_level, above_down30, above_down60_away | glimpse: thick_backlit, under_base, overview, thick_lit, ocean_down |
|---|---|---|---|
| 18 % (as it is) | 3080 / 696 | 59/44, 47/28, 25/26, 62/50, 20/22 | 12.3/8.1, 11.0/8.3, 9.7/6.6, 4.0/3.7, 5.3/5.8 |
| 35 % | 3080 / 1344 | 114/116, 71/80, 44/62, 144/154, 36/37 | 11.8/8.6, 11.0/9.4, 9.5/7.4, 3.2/3.8, 4.5/5.8 |
| 49 % | 3080 / 1894 | 160/171, 98/97, 71/85, 242/249, 65/64 | 12.1/10.0, 11.3/11.0, 9.8/9.0, 3.2/3.9, 4.6/6.1 |
| 63 % | 3080 / 2458 | 215/247, 135/159, 104/123, 429/594, 86/94 | 13.1/12.4, 12.5/12.7, 10.8/11.0, 4.1/4.0, 5.4/6.4 |
| 82 % (scattered) | 3080 / 3170 | 459/504, 417/576, 183/246, 2363/2892, 107/131 | 11.8/14.0, 11.2/13.4, 9.3/10.7, 3.2/4.0, 4.6/6.6 |
| 93 % (scattered) | 3080 / 3597 | 509/673, 424/546, 225/264, 3196/3879, 122/139 | 12.3/15.5, 11.8/17.0, 9.8/13.2, 3.3/4.1, 4.6/6.6 |

**Stratified as it is** (1024 x 1024 x 300, 34 % stored, 600 / 253 MiB):
witness 62/65, 65/61, 77/77, 91/99, 41/40; glimpse 6.5/9.2, 10.7/9.4,
8.6/10.6, 8.2/11.5, 4.2/5.0. Computing photon density, 10 M: 4.61 / 4.62 s.

What it says. The memory is the stored share times (17/16)^3 = 1.2, so bricks
are the smaller below 83 % stored. The time has no clean crossing: a read in a
stored brick costs more than a read of the whole field (the index lookup), a
read in an empty brick costs less, and a view is some mix. Below about 30 %
(Utah, congestus) bricks are mostly the faster; from 35 to 50 % a frame is
anywhere from 27 % faster to 42 % slower by view, witness within about 20 %
but for one view; above 60 % bricks are slower nearly everywhere. The filled
bricks are a harsh stand-in for cloud in witness, since their faint extinction
makes the march step through air it would have skipped (the whole-field
frames slow as much as the bricked ones).

The rule is set at 0.5: bricks when at most half the bricks are stored, which
is where they save at least 40 % of the field's memory. None of the four demos
is between 36 and 85 %, so no real field has tested the number.

The scripts named here (`bricks_time.py`, `compare.py`, `fill_sweep.sh`) and
the trial's switches `CLOUDYVIEW_BRICKS` and `CLOUDYVIEW_BRICK_FILL` are on
branch `mc-bricks-trial` (882ce5d), which is not merged; the renderer has
`fieldbricks.store_as_bricks` and a `bricks=` argument on each host instead.

## 2026-12-18: the brick's size, and what the flag costs a whole field

### Size: 8, 16 and 32 voxels

Memory of the field as bricks, MiB (stored bricks with their shared planes,
and the index), counted on the CPU from the demos' own files; the share of
bricks stored in brackets.

| demo | whole | 4 | 8 | 12 | 16 | 24 | 32 | 64 |
|---|---|---|---|---|---|---|---|---|
| utah-convection | 3960 | 1445 | 1189 (0.21) | 1252 | 1335 (0.28) | 1594 | 1804 (0.40) | 2586 |
| congestus | 3080 | 716 | 582 (0.13) | 625 | 682 (0.18) | 859 | 1008 (0.28) | 1663 |
| stratified | 600 | 199 | 186 (0.21) | 218 | 251 (0.34) | 332 | 391 (0.56) | 527 |
| twpice | 412 | 457 | 358 (0.60) | 346 | 341 (0.68) | 355 | 359 (0.73) | 395 |
| rce-sam | 37 | 22 | 24 (0.43) | 28 | 31 (0.61) | 41 | 46 (0.99) | 67 |
| dycoms | 109 | 159 | 122 (0.76) | 117 | 114 (0.84) | 121 | 126 (0.92) | 144 |

A stored brick of side b holds ((b + 1) / b)^3 of its own voxels: 1.42 at 8,
1.20 at 16, 1.10 at 32. Smaller bricks fit the cloud closer and pay more in
shared planes; the least memory is at 8 to 12 on the three large fields.

Time (`size_sweep.sh` on branch `mc-bricks-trial`, the trial's
`CLOUDYVIEW_BRICKS=N`; Python host, card alone, one run of each; ms per
frame at 1560 x 888, High). Witness views: water, under_up30, inside_level,
above_down30, above_down60_away. Glimpse: thick_backlit, under_base,
overview, thick_lit, ocean_down.

| demo | form | witness | glimpse |
|---|---|---|---|
| utah-convection | whole | 109.8 77.8 62.9 326.0 21.9 | 10.7 23.8 15.4 9.4 8.0 |
| | 8 | 46.9 30.0 33.9 77.5 23.4 | 9.1 9.6 12.8 9.2 6.3 |
| | 16 | 49.5 33.7 35.5 105.3 39.2 | 9.0 9.6 12.9 9.3 6.3 |
| | 32 | 57.2 39.0 38.3 146.9 23.7 | 9.3 10.8 13.6 9.8 6.5 |
| congestus | whole | 57.3 43.2 25.5 78.3 20.5 | 11.5 10.2 8.9 3.2 4.5 |
| | 8 | 45.3 27.5 26.9 49.9 21.8 | 7.8 8.1 6.5 3.8 5.8 |
| | 16 | 41.8 27.3 25.8 43.2 20.5 | 8.0 8.3 6.6 3.9 5.9 |
| | 32 | 42.1 27.2 25.8 42.8 20.5 | 8.4 8.8 7.0 4.0 5.9 |
| stratified | whole | 62.4 65.0 68.5 92.2 38.0 | 6.6 10.7 8.6 8.3 4.3 |
| | 8 | 61.5 59.2 70.0 94.4 40.3 | 9.1 8.9 10.2 11.4 4.9 |
| | 16 | 60.2 57.2 63.3 90.9 41.0 | 9.4 9.5 10.6 11.6 5.0 |
| | 32 | 58.7 60.2 68.8 93.9 40.3 | 9.9 11.0 11.3 12.0 5.2 |
| dycoms | whole | 45.6 39.7 23.9 26.4 16.8 | 8.5 8.7 4.5 6.6 4.3 |
| | 8 | 48.9 46.6 26.8 32.1 19.2 | 12.3 11.6 6.2 11.5 6.5 |
| | 16 | 49.4 45.7 26.8 30.9 20.8 | 11.8 10.9 5.7 10.9 5.5 |
| | 32 | 46.8 44.0 26.1 31.7 18.4 | 12.0 10.9 5.4 10.5 5.5 |

The size moves the time little: 8 against 16 is within a few per cent in
glimpse everywhere and in witness on three demos; on utah-convection
witness is 5 to 26 % faster at 8 in four views (the fifth, 39.2 at 16, is an
outlier of one run: 23 at 8 and at 32), and slower at 32. Computing the
photon density (10 M) is the same at every size.

The download goes the other way (Kestrel, atlas and index, gzip 6): utah-
convection 613 MB at 8 against 560 at 16 (515 as the whole field), congestus
264 against 240 (223), stratified 72 against 66 (60). Packing a dropped
field of utah-convection's size in the browser takes about 0.5 s longer at 8.

### What the flag costs a field stored whole

The form is read from the uniform block at every sample (`u.field_bricks`),
so a field stored whole pays for the test. Glimpse, High, 1560 x 888,
`tools/soar_bench.py`, before the bricks (91869be) against after (de4e968),
two runs of each, alternated, card alone; ms per frame.

| demo | run | before | after |
|---|---|---|---|
| twpice | 1 | 4.3 6.1 6.3 4.1 4.8 | 4.6 7.1 7.5 4.3 5.4 |
| twpice | 2 | 4.3 6.1 6.2 4.0 4.8 | 4.5 7.0 7.4 4.2 5.4 |
| dycoms | 1 | 8.5 8.6 4.4 6.7 4.2 | 9.0 8.9 4.1 7.0 4.1 |
| dycoms | 2 | 8.6 8.7 4.6 6.7 4.4 | 9.6 9.9 4.8 7.9 4.9 |

twpice is 5 to 19 % slower in every view, both runs alike; dycoms from 7 %
faster to 18 % slower, the two runs differing by as much. A compile-time
switch would take the test away, at twice the shader modules. Witness on a
whole field has not been timed before and after.

### After the switch (2026-12-18, afternoon)

`FIELD_BRICKS` is a compile-time switch from fa7151e, so a field stored whole
is compiled without the test. The same measurement, before the bricks
(62e3f3a, which is 91869be's code) against 82bd634, card alone:

| demo | before the bricks | with the switch |
|---|---|---|
| twpice | 4.3 6.1 6.3 4.1 4.9 | 4.3 6.1 6.2 4.1 4.8 |
| dycoms | 8.7 8.7 4.7 6.8 4.4 | 8.5 8.9 4.8 6.7 4.4 |

The cost is gone. A second pair of runs is not a comparison: the worktree
that held the older code was moved to 82bd634 between them. Its four runs,
all of 82bd634: twpice 4.4 6.1 6.2 4.1 4.9 and 4.3 6.1 6.2 4.1 4.9, dycoms
8.6 9.0 4.6 6.6 4.3 and 8.1 8.2 3.7 5.8 3.5.
