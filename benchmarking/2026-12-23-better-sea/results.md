# A sea without a visible repeat

2026-12-23. The asked-for: a better-looking ocean, "not any slower than what we
have now".

**What was wrong.** The wave tile (a FIF, 102.4 m) had 29 % of its slope variance
in one train of 10 m waves and 4 % in anything longer than 15 m. In the sun's
glint from 300 m up the same bright group of waves showed once every 102 m, and
from 9 km the glint was a lattice of dots.

**What it is now** (`tools/ocean_waves.py`, `ocean.wgsl`).

- The waves come from Elfouhaily et al.'s (1997) spectrum at the renderer's own
  wind, 5 m/s, whose energy peaks at 23 m, with a faint swell (120 m long, 0.45 m
  high) from another direction.
- Two layers share the tile's four channels: waves under 9 m on 102.4 m, longer
  ones on 1638.4 m. The short ones are steeper on the long ones' forward faces, so
  what is seen of them does not repeat either.
- The waves the tile holds have a mean square slope of 0.0158, Cox and Munk's for a
  slick sea at 5 m/s; it was 0.0097. The facets below them have that much less, so
  the whole is Cox and Munk's as before.
- One filtered read a layer. The one layer took two reads, a level each, placed
  half a coarse texel apart.
- Slopes are rounded to 1/512: the tile is 5.14 MiB to download, and was 5.17.

**Cost in the app** (`../2026-12-21-overnight/cost.mjs`, glimpse, DYCOMS, 1920 x
1080, RTX 5080; ms a frame, two loads of each build in turn):

| view | tier | before | after |
|---|---|---|---|
| 30 degrees down | High | 2.88, 2.88 | 2.89, 2.90 |
| | Low | 0.27, 0.27 | 0.28, 0.27 |
| | High, traced reflection | 15.23, 15.23 | 15.20, 15.20 |
| under the deck | High | 6.85, 6.77 | 6.77, 6.77 |
| | Low | 0.46, 0.45 | 0.47, 0.46 |
| | High, traced reflection | 15.30, 15.43 | 15.30, 15.30 |

**Cost of the march alone** (`cost.py`, Python host, the sea from its table, over
the old one's; the old one timed twice is within 2 %, but 4.5 % in one row):

| | 30 degrees down | straight down | skimming |
|---|---|---|---|
| RTX 5080, DYCOMS | 0.86 | 0.88 | 0.99 |
| RTX 5080, congestus (coarse) | 0.98 | 0.95 | 0.98 |
| Radeon 610M, DYCOMS, 480 x 270 | 0.74 | 0.71 | 0.95 |

With the traced reflection of a still, `cost.py` gives 0.94, 0.47 and 1.08. The
0.47 is not to be believed: the old sea takes 13 ms there with one field shared by
both and 6 to 9 with a copy each, for a reason not found. The app, above, has no
difference.

**What it changes besides.** The lightest wind the sea can be drawn at goes from
1.33 to 2.52 m/s (`WIND_RANGE_M_S`), because the tile alone has more slope than a
lighter wind. A light made for the old sea stays good: it depends on the whole
slope variance only.

**Tried and left.**

- A stronger, narrower swell (0.9 m high): regular ridges from 9 km.
- The same waves at the old tile's slope variance: as fast, and less relief.
