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
