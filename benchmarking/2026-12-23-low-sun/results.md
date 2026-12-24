# Bands and speckle under a low sun

2026-12-23, before is `286d08e`. Thomas, of a Witness still: *"Can you see the
horizontal lines in the render i just downloaded?"* And of flight: *"some of the
superpixels that have very little but nonzero cloud can be quite speckly during
flight."* Both views are of congestus under a sun 6° up. Cards: an RTX 5080 and
an integrated Radeon 610M.

## The bands

**Why.** The optical depth toward the sun is stored on lines to the sun
(`lm_tau_lines`), and a point reads it between the two stored levels up and down
its own line. Under a 6° sun those are 96 m apart along the line here, the line
crosses 2.3 texels between them, and the depth between them was taken as even.
It is not, so near cloud had a band for every level. Marching 128 voxels toward
the sun before reading the grid leaves none.

**Now.** A line that crosses more than a texel between two levels is followed
for one texel of that, and each level is read there: two texture reads for one
(`sample_sun_lines`). A line that crosses less is read as before, to the bit.

His view, zoomed in, High's still, off the one marched 128 voxels. "Bands" is
what is left after a filter down the picture at the bands' spacing.

| | off, rms | bands | frame, 5080 |
|---|---|---|---|
| before | 6.65 % | 5.09 % | .05 s |
| **now** | 4.75 % | 1.61 % | .05 s |
| read straight above and below | 4.79 % | 1.31 % | .06 s |
| before, 4 voxels marched first | 5.67 % | 3.41 % | .15 s |
| before, marched up to the next level | 3.53 % | 2.35 % | .20 s |
| before, 16 voxels marched first | 1.66 % | .79 % | .39 s |
| the grid of places | 6.54 % | 1.85 % | .06 s, and 2.5 s to fill for .025 |

The beam itself at random points, off a march in quarter voxels, rms
(`../2026-12-21-overnight/sun_grid.py`):

| | air, before | now | cloud, before | now |
|---|---|---|---|---|
| congestus, 30° | .0202 | .0204 | .0155 | .0145 |
| congestus, 6° | .0230 | .0221 | .0146 | .0107 |
| TWP-ICE, 12° | .0213 | .0213 | .0092 | .0090 |
| DYCOMS, 5° | .0167 | .0160 | .0068 | .0063 |
| RCE (CM1), 20° | .0462 | .0497 | .0679 | .0666 |
| RCE (CM1), 6° | .0230 | .0247 | .0630 | .0621 |

On a test cloud with levels up to 300 m apart (`test_uneven_levels.py`, a 40° sun)
Glimpse's picture is 2.5 times nearer the one marched all the way.

The floor is unchanged in all of them. Shadows in the air over RCE are the one
thing a little worse (its lines cross up to 2.7 texels a level): a shadow read
off its own edge is softer. Reading straight above and below throughout made that
worse still (.0202 to .0247 in the air of congestus at 30°), hence the one texel.

**Did not help:** moving the reads at random along the line (7.8 % off, 5.0 %
bands); more levels and fewer texels a level for the same memory (`LINES_SHEAR` 2
and 1).

**What is left.** Faint bands in the nearest cloud. "March toward the sun: 16
voxels" in the still's Advanced settings takes those too, for about 8 times the
wait.

## The speckle

**Why.** Not the thin cloud: the haze. Below High the air's light is read once in
a long stretch of the ray, at a point that is in a cloud's shadow or is not, and
toward a low sun the haze is at its brightest. Elsewhere earlier frames average
that out. Where a thin cloud is in front of far sea the two cross the screen at
different speeds, the earlier frames are dropped, and one frame's noise is what
shows, with the outline of the cell.

**Now.** Toward the sun the stretches are shorter by as much as the haze there is
brighter than one that sent its light evenly, down to a quarter of the tier's own
or to High's (`lm_air_open`). The mean does not move. High is unchanged, and so
is every view away from the sun.

A Medium frame alone in the worst patch: 21.3 % noise before, 6.1 % after with
High's stretches. In flight, 8-bit levels off High's held picture in the same
patch (`../2026-12-21-overnight/flight.mjs`), fine detail and soft blotches:

| | fine, before | now | soft, before | now |
|---|---|---|---|---|
| Medium | 6.76 | 1.71 | 6.71 | 1.64 |
| Low | 3.56 | 1.77 | 14.1 | 5.0 |
| Minimal | 1.63 | 1.16 | 16.7 | 6.0 |
| High | 2.19 | 2.18 | 1.20 | 1.22 |

Frame times looking toward a low sun, which is where it costs most, both changes
together:

| ms | Minimal | Low | Medium | High |
|---|---|---|---|---|
| 5080, congestus, before | .69 | 1.00 | 2.63 | 9.80 |
| **now** | .80 | 1.12 | 2.94 | 10.4 |
| Radeon, coarse congestus, before | 10.4 | 32.3 | | |
| **now** | 11.5 | 36.2 | | |
| Radeon, RCE (CM1), before | 40.9 | 145 | | |
| **now** | 46.6 | 167 | | |

High's stretches toward the sun for every tier cost Low 17 % instead of 12 % on
the Radeon over the coarse congestus, and left less of the soft blotches (2.4 for
5.0 at Low, 3.2 for 6.0 at Minimal).

**Did not help:** reading the cloud's light at every step (19.41 % noise, 19.40 %
after). Telling the cloud from the sea behind it in the frame history, so that it
lives longer: a little less speckle than the shorter stretches alone, and the sea
and its glitter 2 to 3 times further off. A longer life for the history anywhere:
thin cloud smears.
