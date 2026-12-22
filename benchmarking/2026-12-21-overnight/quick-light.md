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

## Offsets that hung the card

In Chrome on the 5080 (driver 620.73.04) the app lost its device now and then while the light was made
again: Xid 109, a job that does not yield. It took no other load on the card and no frames drawn, and
the job left on it was always one of the light's.

Every pass reads its own block of parameters. They were bound as one group a kind of pass, with the
block's offset set as each pass was run (`hasDynamicOffset`, the only use of it in the app). Now each
pass has a group of its own at a fixed offset. Utah convection, the light made over and over with frames
drawn or without, 2026-12-22 from 00:19 to 00:41, the versions in turn, the card's lock held:

| the offset | `ql_grid_point` | runs that hung | lights made |
|---|---|---|---|
| set as run | leaves its loop at the first point outside cloud | 6 of 6 | 2 to 4 before the hang (two not counted) |
| set as run | goes through all four points | 3 of 6 | 18, 25 and 26; 10 and 36 before the hang (one not counted) |
| fixed | leaves its loop | 0 of 3 | 40, 42 and 36 |
| fixed | goes through all four | 0 of 2 (no frames) | 50 and 33 |

The third row is the code as it is. It also made 44 lights on congestus, where the second row's had hung,
and 20 in Utah through the app's own remaking on a change of the grid.

Why is not known. The Python host set offsets the same way and never hung in some hundreds of lights,
so it takes something of Chrome's besides; both hosts now bind alike. Going through all four points
made the hang rarer and did not end it, and is not kept. What did not matter: memory (4 to 5 GB of 16 in
use); keeping the buffers and textures from light to light (hung after 32); the march's step limit;
a change of tier (2 runs, none hung).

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
