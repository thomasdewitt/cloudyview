# A light for the march without photons

Witness's march reads a light: per cell of 4 x 4 x 4 voxels near cloud the flux of
scattered light, the clear sky by height and direction, and the flux in the air. Photons
make it in 2 to 10 s on an RTX 5080 (10 M of them). The quick light is the same object
(`BakedLight`), made without them, so glimpse by day is now witness's march in another
light. The method is in the heads of `cloudyview/soar/quicklight.py` and
`cloudyview/soar/shader/quicklight/*.wgsl`. In short:

1. The beam through cloud, scaled for forward scattering: D* = E exp(-tau'), with
   tau' the depth times 1 - omega g of the cloud on the way.
2. The clear sky by discrete directions and orders of scattering, on 1-D levels, dimmed by
   the cloud's mean cover.
3. In the cloud, diffusion of what leaves D*, on a volume of about 128 x 128 x 48, by
   multigrid with whole columns relaxed at once.
4. Each cell's flux by looking from it in 48 directions through that volume, at the cloud's
   light, the sky and the sea beyond it.
5. 2 to 4 twice: the air lights the cloud and the cloud the air.

Machine: RTX 5080 and the Radeon 610M in the same box, 2026-12-21. "The reference" is a bake
of 10 M photons. Cases: A sun 50 degrees up, B 12, both with the default haze (5e-5 /m dry
at the ground); C and D the same suns with a tenth of it. Azimuths are the demos' own.

## How close it comes

Ten demos, the four cases, four views each (the demo's opening, level with the cloud, from above,
straight up), 800 x 400, both lights drawn by the same march with the finest steps. Mean luminance of each
region over the reference's, and the red and blue shares of the colour, median over demos and views
(`quick_light_score.py --table`):

| case | region | median | 10 to 90 % | worst | red | blue |
|---|---|--:|--:|---|--:|--:|
| A | lit cloud | 0.95 | 0.90 to 1.00 | 0.83, rce level | 1.00 | 1.00 |
| A | sea | 1.06 | 0.97 to 1.14 | 1.28, twpice opening | 1.02 | 0.98 |
| A | shaded cloud | 0.99 | 0.96 to 1.09 | 1.31, twpice opening | 1.01 | 0.99 |
| A | sky | 1.02 | 0.97 to 1.07 | 1.20, twpice opening | 1.00 | 0.99 |
| B | lit cloud | 0.94 | 0.87 to 1.00 | 0.73, twpice opening | 1.00 | 1.00 |
| B | sea | 1.05 | 0.99 to 1.11 | 1.32, twpice level | 1.02 | 0.97 |
| B | shaded cloud | 1.03 | 0.96 to 1.13 | 1.17, utah-convection up | 1.01 | 0.98 |
| B | sky | 1.02 | 0.97 to 1.07 | 1.10, utah-convection-coarse up | 1.00 | 0.99 |
| C | lit cloud | 0.94 | 0.90 to 0.97 | 0.82, rce level | 1.00 | 1.00 |
| C | sea | 1.03 | 0.98 to 1.07 | 1.12, twpice above | 1.00 | 0.99 |
| C | shaded cloud | 0.97 | 0.93 to 1.14 | 1.27, twpice opening | 1.00 | 0.99 |
| C | sky | 1.02 | 0.99 to 1.05 | 1.11, rce-sam level | 1.00 | 0.99 |
| D | lit cloud | 0.94 | 0.90 to 1.02 | 0.54, twpice up | 1.00 | 1.00 |
| D | sea | 1.04 | 0.98 to 1.07 | 0.69, twpice opening | 1.01 | 0.98 |
| D | shaded cloud | 1.04 | 0.92 to 1.11 | 0.46, twpice up | 1.01 | 0.98 |
| D | sky | 1.03 | 0.97 to 1.06 | 1.06, rce-dales opening | 1.00 | 0.99 |

Of the 520 regions 88 % are within 10 % and 98 % within 20 %. All eleven that are further out are
TWP-ICE's: 1.27 to 1.32 of the reference in the sea and the shaded cloud (A, B, C), and with a 12 degree sun
0.73 and 0.78 in lit cloud with haze and 0.46 to 0.69 with little. Why its opening view is too bright under a high
sun is known only in part ("The leak behind the storm's wall"). The references' own noise, 40 % a cell under
that anvil, is in the numbers for D.

The contact sheets, 40 of them, were all looked at beside the reference and the old glimpse: no
break at a box's edge, no tiling, no step at a cloud's base. The one difference that shows at a glance is
TWP-ICE under the anvil in case D, darker and greyer than it should be.

These were drawn with the march's grid of the depth toward the sun by places. Four of the demos (TWP-ICE,
DYCOMS, congestus, RCE; A and B) were scored again with the grid by lines and references baked anew. The median change
of the 94 regions' ratios is 0.003, and 86 are within 20 % where 89 were. Only TWP-ICE from the sea, case B,
moved much, 1.08 to 0.75 in shaded cloud: the two references differ there by 19 % in the median pixel, with
blotches in other places, while the quick light has none.

## The draft

The browser draws first with a draft: the grid of the depth toward the sun a texel a cell, and 4 x 4
directions a cell for 6 x 8. Flux in the cells near cloud over the light the draft is
replaced by (the grid a texel every two voxels, 48 directions): mean, and rms of the log.

| field | A, 48 directions | A, 16 | B, 48 | B, 16 |
|---|--:|--:|--:|--:|
| RCE | 1.064, 0.063 | 1.102, 0.082 | - | 1.045, 0.085 |
| RCE, SAM | - | 1.053, 0.078 | - | 1.023, 0.099 |
| RCE, DALES | - | 1.030, 0.084 | - | 1.021, 0.087 |
| TWP-ICE | - | 1.003, 0.039 | - | 0.983, 0.054 |
| congestus | 0.996, 0.030 | 1.035, 0.047 | 0.992, 0.038 | 1.026, 0.056 |
| marine congestus, coarse | 0.989, 0.047 | 1.026, 0.061 | 0.983, 0.061 | 1.024, 0.079 |
| DYCOMS | - | 1.014, 0.015 | - | 1.016, 0.027 |
| stratified | - | 1.003, 0.021 | - | 1.011, 0.040 |
| Utah, coarse | 0.949, 0.062 | 0.985, 0.080 | 0.931, 0.104 | 0.963, 0.120 |
| Utah | 0.991, 0.017 | 1.022, 0.047 | - | - |

A dash: the number was not kept. 2 x 4 directions are up to 12 % off in the mean and were left.

## How long it takes

Seconds in Python (`quick_light_times.py`, median of 3 on the 5080 and of 2 on the Radeon, sun 50 degrees up), with the
march's grid of the depth toward the sun by lines (`march.md`). "All" is a new sun from asking to a march
ready to draw: that grid at a texel every two voxels, the light with 48 directions, and the even term.

| field | 5080: light | all | Radeon: light | all |
|---|--:|--:|--:|--:|
| DYCOMS | 0.12 | 0.23 | 1.28 | 1.42 |
| Utah, coarse | 0.13 | 0.29 | 1.85 | 2.01 |
| RCE, DALES | 0.15 | 0.28 | - | - |
| RCE, SAM | 0.15 | 0.29 | - | - |
| RCE | 0.18 | 0.31 | 2.92 | 3.14 |
| marine congestus, coarse | 0.23 | 0.40 | 1.63 | 1.94 |
| TWP-ICE | 0.27 | 0.44 | - | - |
| stratified | 0.27 | 0.47 | - | - |
| congestus | 0.59 | 1.02 | - | - |
| Utah | 0.67 | 1.19 | - | - |

A dash was not measured. The bake of 10 M photons takes 2 to 10 s on the 5080.

**The first picture on the Radeon comes later than it did.** Seconds from the page's start to the first picture
off the card, in Chrome, a fresh one with no programs cached for every load, 1280 x 720, median of three:

| field | glimpse before | the quick light at first (one load, to the frame's submission) | now |
|---|--:|--:|--:|
| marine congestus, coarse | 1.06 | 4.45 | 3.01 |
| DYCOMS | 1.02 | 3.65 | 2.44 |
| Utah, coarse | 0.69 | - | 2.15 |

The aim was no later than before, and it is missed by 1.4 to 2 s. What was won came from the grid by lines
and the draft from 16 directions. In marine congestus the 1.6 s after the scene stands are the draft's
light, 1.0 s, the first small table of what the sea reflects, 0.15 s, and the rest the grid toward the sun and
the first frame. The old glimpse drew at once and filled its shadow cache behind the frames. The light from all directions, and
the sea's full table, are made behind them now and take the Radeon some ten seconds more, in jobs under
0.3 s.

**In flight there** it is as fast as the old one within a factor of two either way: ms a frame, 20 frames behind each
other with the camera turning and one wait at the end, 1280 x 720, a demo's opening view. One page load a number, and
on this card the same view has read up to 1.7 times apart from one load to the next (the sea's and the
tiers' timings the same night), so no single row says which of the two is faster.

| field | Minimal before | now | Low before | now |
|---|--:|--:|--:|--:|
| marine congestus, coarse | 3.3 | 5.2 | 15.8 | 17.9 |
| DYCOMS | 5.7 | 4.1 | 20.9 | 13.1 |
| Utah, coarse | 2.1 | 3.6 | 6.7 | 9.8 |

Minimal draws at 1/8 of the size; Low now at 0.25 and before at 0.3, so a pixel of Low costs more than the table
says, up to twice what it did. While the light or the sea's table is still being made
behind the frames they are slower: DYCOMS at Minimal took 14 ms, the card waited for after every frame.

Auto quality on that card, in six cold loads of the night's merged tree: Minimal for marine congestus,
Low for DYCOMS and Utah, two of two each, and first pictures as in the table (2.98 and 3.13, 2.46 and 2.48, 2.12 and
2.21 s). Before that merge it had taken High in two loads: it timed the wait for an empty queue while the light was still
being made behind the frames, took the queue for no clock, and went by the beat of the frames.

## Fewer photons do not win

DYCOMS, sun 50 degrees up; the noise is the median over cells near cloud.

| photons | 5080 | Radeon | noise per cell |
|--:|--:|--:|--:|
| 100 k | 0.26 s | 1.16 s | 45 % |
| 1 M | 0.53 s | 8.65 s | 14 % |
| 10 M | 2.28 s | - | 4 % |

The noise is blotches 4 voxels wide that change with every new sun. The quick light has none.

## What was tried and left

- The part of diffusion's error at grazing sun that adds light, (2m - 1) D* for m > 1/2:
  every field got worse. A cloud's top is no slab's.
- Holding the light in clear air to the flux by line of sight; tilting the cells' light with
  the solver's gradient; porous cells (the share of a cell that is clear passes light by
  sight), with mean conduction or nearest sampling: none better on more than one field.
- A 48 x 48 x 48 volume: saves 0.25 to 0.35 s on the Radeon, and thin decks lose their
  shape.
- Finer volumes (192 x 192 x 128): the error on TWP-ICE goes from 0.24 to 0.21 rms (case C,
  before the beam under ice was put right), for six times the cells.
- The light always from the coarsest grid of the depth toward the sun (a texel a cell). On
  coarse voxels the error grows, on RCE at 50 degrees from 0.16 rms to 0.27 (before the
  same fix). It is what the browser draws first (below), not what it keeps.
- The light from all around taken at every cell and not in blocks of 2 x 2: four times the work, and the
  even term 0.3 to 2.4 % rms another.
- One workgroup a row in the column's scattering: slower on both cards.

## The beam under ice

TWP-ICE was 14 % too bright in the mean and twice too bright in the darkest cells. Not
resolution (volumes of two to three times the cells changed 1.145 to 1.12), not the haze (the same
with a tenth of it), not absorption (droplets keep all but 5e-7 of what they scatter in
green), and not thickness: a plain slab of depth 267 comes out within 3 to 7 % at every
height. It was the ice: D* below an anvil was scaled by the droplets' 1 - omega g (0.135)
where the anvil's is 0.25, so at a depth of 10 in ice three times too much of the beam came
through. D* now goes by the cloud on the way. With it, and with the light of the sea and the
low air taken by the sun that reaches them, the flux in the cells against the reference:

| field, case | before: mean, rms of the log | after |
|---|--:|--:|
| TWP-ICE A | 1.145, 0.302 | 1.007, 0.168 |
| TWP-ICE B | - | 0.912, 0.329 |
| RCE A | 1.082, 0.146 | 1.032, 0.114 |
| RCE B | 1.061, 0.184 | 0.983, 0.136 |
| Utah, coarse, A | - | 0.958, 0.121 |
| Utah, coarse, B | - | 0.904, 0.193 |

The "before" of the two RCE rows already has the sea's part.

## The leak behind the storm's wall

TWP-ICE's opening picture stayed far too bright (case A: sky 1.45 of the reference, sea 1.83,
shaded cloud 1.65) while the cells were right in the mean. A map of the low air showed why: a
patch 20 km wide, shut in behind the core under a thick lower deck, had twice the light;
everywhere else the ratio was near 1. A cell of the volume is 375 m tall and in such a deck 5
scaled depths deep, and a ray read its light at the cell's middle, where it is several times that
at the face the ray comes in by. Now the light runs evenly with depth from step to step (`ql_look`,
the usual linear source), and the volume holds light in its clear cells too, which is the light
at the face. On the sunlit side the same thing had made clouds too dim. With it, three smaller
things were put right:

- The sea's light into the levels was taken at the middles of the directions' bins. The image of
  a 12 degree sun in the sea is narrower than a bin: a quarter of it was sent up, and twice the
  sky's. It is now averaged over the bins (`ql_sea_fill`), and the flux up at the lowest level is
  within a few percent.
- The air on a sight line gives by the sun that reaches it, as far as what it scatters is the
  sun's own light. Scaling all of its light that way made high suns better and low suns too dark;
  scaling the rest by the diffusion's own light at the place did the same.
- The share of the sea's light that is the sun's own is taken by direction.

Cells' flux over the reference's, mean and rms of the log:

| field | A before | A after | B before | B after |
|---|--:|--:|--:|--:|
| TWP-ICE | 1.007, 0.168 | 0.991, 0.145 | 0.912, 0.329 | 0.930, 0.295 |
| RCE | 1.032, 0.114 | 1.033, 0.118 | 0.983, 0.136 | 0.997, 0.121 |
| DYCOMS | 0.936, 0.091 | 0.921, 0.097 | 1.029, 0.140 | 1.026, 0.128 |
| Utah, coarse | 0.958, 0.121 | 0.943, 0.120 | 0.904, 0.193 | 0.977, 0.169 |
| marine congestus, coarse | 0.994, 0.152 | 0.979, 0.135 | 0.932, 0.184 | 0.972, 0.171 |

What is left is the rain shaft under TWP-ICE's anvil with the sun at 12 degrees and little haze
(case D): the cells there have about half the reference's light, and none of its warmth. They
hold a fifteenth of what the lit side does, and the reference's own noise there is 40 % a cell.

## What hung the card

While the light was made over and over on the 5080 (driver 620.73.04), a job of it sooner or later
never ended: Xid 109 in the kernel log, then an Xid 31 when the program was stopped, always a read by
the constant cache near address 0. In Chrome the app lost its device; in Python the light never
came. It took no other load on the card.

It is the read of the grid of the depth toward the sun, `sample_light_cache` in `volume.wgsl`. That
function asked the grid its size, multiplied the point's fraction of the box by it, divided by it
again, and sampled there. Now it samples at the fraction. The values are the same to rounding.

**One pass, run again and again** in Python, on one congestus light (`ql_grid` unless said):

| the pass | runs that hung | after |
|---|---|---|
| as it was | 5 of 5 | 1.2 s four times, one not timed |
| as it was, without the driver's cache of programs on disk | 1 of 1 | 6.6 s |
| as it was, 12 s of rest before the first run | 1 of 1 | 1.2 s |
| its parameters in a storage buffer | 2 of 2 | 6.1 and 2.0 s |
| no `break` in `ql_grid_point`; no early return in `ql_depth_beyond` | 2 of 2 | 6.4 and 6.7 s |
| without the look, without the beam, without the point outside cloud | 4 of 4 | 6.1 to 6.8 s; a second run 2.6 s |
| the beam alone, twice; the depth toward the sun alone | 3 of 3 | 6.1 to 6.8 s |
| six cut-down versions that do not read the grid | 0 of 6 | ran 13 to 15 s |
| one `sample_light_cache` a texel, in no loop | 3 of 3 | 2.0 to 2.1 s |
| the same, a texture of one texel bound for the grid | 1 of 1 | 2.0 s |
| the grid's size asked, no sample | 0 of 1 | ran 10 s |
| the grid sampled at the fraction, size not asked | 0 of 1 | ran 10 s |
| `ql_profile`; `ql_emit`, as they were | 2 of 2 | 2.8 and 1.2 s |
| `ql_gather`; `ql_flux`, as they were | 0 of 3 | ran 30, 20 and 25 s |
| **`ql_grid`; `ql_profile`; `ql_emit`, as they are now** | 0 of 3 | ran 25, 15 and 12 s |

**Whole lights in Python**, the sun turned 0.7 degrees from one to the next:

| | field | runs that hung | lights made |
|---|---|---|---|
| before (every pass a job of its own in two runs, `ql_grid` left out in one) | congestus | 4 of 4 | 3, 5, 5 and 24 before the hang |
| before, one block of parameters kept and copied into | congestus | 1 of 1 | 26 |
| before | stratified | 1 of 1 | 28 |
| now | congestus | 0 of 2 | 128 and 59 |
| now | stratified | 0 of 1 | 161 |
| now, with the grid by lines | congestus, stratified | 0 of 2 | 40 and 90 |

**Whole lights in Chrome**, the version that hung most (it had hung in 6 of 6 runs
on Utah convection, after 2 to 4 lights) and the same with this one function changed, in turn:

| | field | runs that hung | lights made |
|---|---|---|---|
| that version | Utah, congestus | 2 of 2 | one not counted; 3 |
| that version with the read changed | Utah | 0 of 2 | 68; 91 with no frames drawn |
| that version with the read changed | congestus | 0 of 1 | 85 |
| the code as it is now | Utah, congestus | 0 of 2 | 56 and 67 |
| the same, with the grid by lines | Utah, congestus | 0 of 2 | 65 and 77 |

The old march of glimpse reads the same function. Its pictures are bit for bit what they were: the
judge's views, the tier High with and without tiling, the night city and a nested field
(`tools/soar_shader_ab.py`; a version made wrong on purpose showed up in it).

Why the driver does it is not known. The time to the hang was the same from run to run and went by
how lately the program had been built, not by how many jobs had run, and the memory in use rose by
6 MB at the hang. That would fit a second build of the program that the driver makes in
the background and changes to. It is a guess.

I first took the cause for `hasDynamicOffset`, by which the passes got their parameters: with an offset
fixed in a group for every pass, Chrome made 162 lights without a hang. It only made the hang rarer
there; Python hung with it. Each pass has kept its own group.

**Same shape, never seen to hang**: other functions ask a texture its size and then sample it, and have
drawn and baked for hours: the field (`sample_level`, the bricks), the ice's share, the sky's tables
and the sea's. `ocean_sun_tau_cached` (`ocean.wgsl`, glimpse's old march over nested fields) still asks
the grid its size and then reads it. Run for 40 s over a nested field at the tier High (1500 pictures of 20 frames, four
views) it held. Whoever meets the next Xid 109 should
look at these first.

## Two other faults on the way

`%` of a negative integer is not defined under Vulkan, and wgpu hands it on: a tiled field's columns
past the seam were read from the wrong place. `ql_column_at` adds the side first.

The jobs were also sized wrongly. A job takes passes until their costs come to its time, at the rate
of the jobs before it. On the Radeon `ql_grid` took 7 to 16 times its cost and `ql_flux` 0.2 to 0.6,
and both ends of a job may be read off the queue at once, as no time at all; the app had jobs of
0.67 s where 0.1 is asked for. The costs are now the Radeon's measured times (`quick_light_times.py
--passes`), and at least half the time since a job was sent is taken as its own.

## A fault this found in the bake

A photon's flight through a cell near cloud goes into the air's profile and grid at the level the
cell's middle is in (`lb_flush` in `lightbake.wgsl`). Where cells are taller than the 250 m
levels, a level with no cell's middle in it gets nothing from the cloudy cells and its neighbour
gets twice its share. In TWP-ICE's light, 18 of 80 levels hold from four fifths down to a sixth of the light of
the levels beside them, and the profile's others up to 1.5 times too much. In a picture it is
stripes in the haze between clouds at those heights. Put right the same night, in the bake's new
walk (`bake.md`, 5e2dbbc). The references here were baked before that, so their air has the fault;
the cells' flux, which the light's error by cell is taken against, does not come from the profile.
