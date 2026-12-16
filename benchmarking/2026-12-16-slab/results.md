# The path tracer against an exact slab and against Mitsuba (2026-12-16)

RTX 5080, at commit 473ce40 (colour; no air, no sea, black all round).

**Slab** (`slab.py`, `slab.json`). Uniform droplet cloud, horizontally
endless, the sun 40 degrees from the vertical, radiance straight up and
straight down, optical depth 0.1, 0.3, 1, 3, 10, 30, 100, three channels.
The reference is `tests/renderer/slab.py`, adding and doubling with 256
angles a hemisphere.

- Forward peak traced whole (`peak_share` 0): 42 values, rms 0.94 standard
  errors from the reference, largest 2.2. Standard errors 0.08 to 0.43 %.
- Half of each scattering taken as straight on (0.5, the renderer's): at most
  0.92 % off, at optical depth 1 to 3 seen from above; under 0.2 % from below.
- For the same noise the first takes 76 to 375 times the samples of the second.

The first runs were 1.5 % off: the field fades to half over the outer half
cell of its box (`volume.wgsl`, `edge_taper`), a quarter of a cell from each
column, which the reference had not been told.

**Cloud** (`prepare.py`, `trace.py`, `mitsuba_trace.py`, `compare.py`).
`TWPICE_subvolume_128x128_5km.nc` on 100 m levels, 64 x 48 pixels, Mitsuba
3.8.0 `volpath`. Mitsuba / ours - 1 in mean radiance, our peak traced whole:

| phase function | from outside | from below |
|---|---|---|
| Henyey-Greenstein, g 0.6 | +0.09 +- 0.11 % | +0.02 +- 0.04 % |
| droplets, green | +1.36 +- 0.76 % | -0.29 +- 0.25 % |

Blocks of 8 x 8 pixels differ by 0.8 to 1.1 standard errors rms. With
Mitsuba's `rr_depth` at 64, thick parts came out up to 10 % dark: past that
depth it ends at least 5 % of the paths at every scattering, and the light is
left to a few enormous samples. It has to be off here.
