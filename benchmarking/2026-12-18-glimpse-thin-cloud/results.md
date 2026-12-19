# glimpse's thin cloud against the path tracer

Thin clouds looked too opaque in glimpse. Two things could do that: too
little of what is behind comes through, or the cloud itself is too bright.
Both are off. The brightness was off by far more and is fixed here. The
see-through may be geometry, so it is only measured, and tried in scratch at
the end.

| | before | after |
|---|---|---|
| own light of droplet cloud, depth 0.1 to 1 | 6 times the tracer's | 0.9 to 1.1 |
| own light of ice cloud (stratified), depth 0.1 to 1 | 1.3 to 3.3 times | 1.0 |
| own light at depth 1.7 to 3: droplets, ice | 3.9, 6.6 times | 0.8, 1.3 |
| light that glimpse's straight view ray leaves out | 3 to 11 % of a thin pixel | the same |

## How it was measured

`thin_cloud.py` renders the same view with both renderers, 480 x 270, 50 deg
across, the tracer at 1024 paths a pixel. The tracer's paths are labelled, so
its picture splits into the cloud's own light and the light from behind, the
latter by the angle the cloud turned it. 25 views: congestus (droplets, sun
at its own 51.5 deg), stratified (ice, sun at 45), TWP-ICE (both, sun at 45).

- **Depth** is the slant optical depth of the whole sightline, marched in
  half voxels. In every view with thin cloud the tracer's unscattered share
  is exp(-depth) to within 0.1 %, so both see the same cloud. (High's own
  step, which grows with distance, lets 1 % more through near by and up to
  9 % more at 8 km.)
- **One brightness scale.** glimpse's unit is its own. Its thick cloud
  (deeper than 10) is 4.0 to 5.1 times dimmer than the tracer's, field by
  field, and 3.5 to 8.7 view by view. 4 is used everywhere, before and
  after. That scatter is the error on any "times the tracer's" below: a
  factor of 1.5 is not a finding, a factor of 6 is.
- On that scale glimpse's clear sky and sea are 0.2 to 1.2 times the
  tracer's in most views (twice in one), so the thin cloud does not stand
  before a background that is itself too bright.

## The cloud's own light

glimpse x 4 over the tracer, summed over pixels more than 2 deg from the sun:

| depth | droplets before | after | ice before | after |
|---|---|---|---|---|
| 0.05 - 0.1 | 5.95 | 1.15 | 0.99 | 1.04 |
| 0.1 - 0.2 | 6.23 | 1.12 | 1.26 | 1.02 |
| 0.2 - 0.35 | 6.34 | 1.09 | 1.82 | 1.02 |
| 0.35 - 0.6 | 6.16 | 1.02 | 2.85 | 1.05 |
| 0.6 - 1 | 5.83 | 0.94 | 3.26 | 1.02 |
| 1 - 1.7 | 5.15 | 0.87 | 6.30 | 1.16 |
| 1.7 - 3 | 3.86 | 0.83 | 6.56 | 1.34 |
| 3 - 5 | 2.09 | 0.88 | 2.93 | 1.19 |
| 5 - 10 | 0.94 | 0.91 | 1.31 | 1.12 |
| 10 - 20 | 0.82 | 0.82 | 0.83 | 0.83 |

The two came back together at a depth of about 6. The bins mix angles, and
most of the excess was toward the sun. By angle, depth 0.35 to 0.6:

| from the sun (deg) | 5-10 | 10-25 | 25-45 | 45-75 | 75-105 | 105-135 | 135-180 |
|---|---|---|---|---|---|---|---|
| droplets before | 13.5 | 6.8 | 3.6 | 2.9 | 2.6 | 3.4 | 2.1 |
| droplets after | 1.6 | 0.95 | 0.70 | 1.3 | 1.3 | 2.4 | 1.1 |
| ice before | | | 7.5 | 1.8 | 1.5 | 2.0 | 1.6 |
| ice after | | | 1.3 | 0.90 | 0.87 | 1.1 | 1.1 |

Why: the octaves stand for light scattered many times and are tuned on thick
cloud. Thin cloud has scattered the light about once. The powder hid part of
this, and only at the smallest depths and away from the sun.

## The change

In `clouds.wgsl` and `march.wgsl`. On a ray whose whole cloud is thin, the
beam's light is 0.12 of the octaves' sum, without powder. The handover to
today's light is 1 - (depth / 6.2)^3, taken when the march ends and the whole
depth is known. No pre-march is needed, so it works on every tier, and there
is no new uniform, so neither host changes. Within 30 deg of the sun thin
cloud also gets a narrower, higher diffraction spike (HG 0.985) in place of
the old one, which on ice was too low inside 0.7 deg and 10 to 17 times too
bright from 2 to 10.

0.12 is read off `thin_tables.py`'s last table: the share that would match
the tracer is 0.05 to 0.23 in the sunlit cells below depth 1, but for
droplets at 105 to 135 deg, where the fills alone are already too bright.

**The thick end does not move.** One frame, no jitter, the whole picture:
of 1 086 640 rays that stop at the march's cutoff, 2 changed, by at most
0.0044 (the rounding of two compilations); of 916 941 rays through cloud of
depth 0.1 to 3, 913 515 changed; of 433 253 through no cloud, none. A thin
wisp in front of thick cloud is such a thick ray and keeps its old light.
Correcting each stretch of cloud by its own depth instead was tried: it
dimmed those pixels to 0.7 of the tracer's, where they had been right.

A single frame is also less noisy (congestus, three views, against 64
frames: 5.4, 4.6, 3.7 display counts rms before, 3.2, 3.4, 2.4 after).

### What it makes worse, and what it leaves

- **Thin ice over TWP-ICE's bright anvil** goes from about right (0.96 to
  1.08 at depth 0.2 to 0.6) to a third too dim (0.66 to 0.70), and to 0.55 at
  depth 3 to 4. In the tracer more than half of that ice's light has been
  scattered by cloud more than once, so I take it to come from the anvil
  below, which glimpse does not carry; two errors used to cancel.
- Thin cloud in the shade of other cloud (TWP-ICE's opening view) stays 1.4
  to 1.9 times too bright. I wrote here that the skylight fills light it. They
  do not: see "Thin cloud in shade" below.
- Ice from 1 to 4 deg off the sun is still 3 to 5 times too bright (it was 7
  to 17).
- Not measured: a low sun, the night city against any reference (its moonlit
  cloud changes by the same rule), and the cost, since the card was shared.

### Checks

- The suite: 1286 passed, 34 skipped, 8 failed. The 8 are the soar goldens
  that failed before this; not re-baked.
- `tint_check.mjs`: 633 modules, none failed.

## How much comes through

Share of what is behind that arrives turned by less than an angle. 0.071 deg
is a pixel at the middle of a 1920-wide picture 100 deg across (the demos'
opening views), 0.213 is three.

| depth | | glimpse | 0.071 | 0.213 | 0.5 | 1 | 2 | 4 |
|---|---|---|---|---|---|---|---|---|
| 0.35 - 0.6 | ice | 0.63 | 0.66 | 0.74 | 0.77 | 0.78 | 0.79 | 0.79 |
| | droplets | 0.64 | 0.63 | 0.64 | 0.66 | 0.72 | 0.76 | 0.78 |
| 0.6 - 1 | ice | 0.44 | 0.48 | 0.59 | 0.63 | 0.65 | 0.66 | 0.67 |
| | droplets | 0.47 | 0.46 | 0.47 | 0.50 | 0.58 | 0.63 | 0.66 |
| 1 - 1.7 | ice | 0.25 | 0.30 | 0.41 | 0.46 | 0.48 | 0.50 | 0.51 |
| | droplets | 0.29 | 0.27 | 0.28 | 0.32 | 0.40 | 0.46 | 0.50 |
| 1.7 - 3 | ice | 0.10 | 0.13 | 0.23 | 0.28 | 0.30 | 0.31 | 0.32 |
| | droplets | 0.12 | 0.11 | 0.11 | 0.14 | 0.21 | 0.26 | 0.30 |

Counting everything within 2 deg, what comes through is exp(-0.51 depth) for
ice and exp(-0.58 depth) for droplets, at every depth from 0.05 to 3.

**Read in pixels the two differ.** Of the extra light within 2 deg at depth
0.6 to 1, ice puts 18 % in the same pixel and 69 % within three. Droplets put
1 % in the same pixel and 5 % within three; the rest is smeared over up to 28
pixels. Through ice one sees more, sharply. Through droplets one sees no more
detail than glimpse shows, only a blurred glow of the background.

That light is 3 to 5 % of a droplet pixel and 4 to 11 % of an ice pixel at
depth 0.1 to 1.7.

### Tried in scratch, not built: the view ray's extinction

Whether glimpse may do this is Thomas's decision ("geometry is exact"; asked
on 2026-12-18, not answered when this was written). `see_through.py` edits
the march in memory: thin ice shows what is behind it as if half of its
extinction were not there, which is the share of ice's scattering that turns
light by so little that it still counts as straight on. Droplets are left
alone: their peak is wide, and a crisp show-through draws an edge where the
tracer has a smear (tried at 0.42 on congestus: worse from above, a little
better looking up).

Three forms, all with the opaque end in view:

- **backdrop**: the whole ray is one stretch, and only sea and sky count as
  behind it.
- **all**: each stretch of cloud by itself, so cloud behind cloud counts too.
- **scaled**: every step of the view ray has half the ice extinction, with no
  stretches and no handover to the opaque end.

Luminance over the tracer's (rms of the log ratio), by the ray's depth. Both
TWP-ICE views look down through thin anvil ice at lower cloud and sea:

| view, depth | now | backdrop | all | scaled |
|---|---|---|---|---|
| twpice -50a0, 0.35-1 | 0.77 (0.26) | 0.96 (0.08) | 0.97 (0.09) | 0.89 (0.14) |
| 1-1.7 | 0.69 | 0.86 | 0.91 | 0.80 |
| 1.7-3 | 0.61 | 0.71 | 0.78 | 0.70 |
| twpice -75a90, 0.35-1 | 0.83 | 0.94 | 1.02 | 0.82 |
| 1-1.7 | 0.76 | 0.85 | 0.96 | 0.77 |
| 1.7-3 | 0.67 | 0.72 | 0.83 | 0.68 |
| stratified -30a0, 0.35-1 | 0.66 | 0.81 | 0.81 | 0.72 |
| 1-1.7 | 0.56 | 0.73 | 0.74 | 0.64 |
| stratified -50a180, 0.35-1 | 0.89 | 1.02 | 1.06 | 0.86 |

**The gain is larger than this page first said.** It said at most about a
tenth of a pixel's light, from the figures in "How much comes through". In
the two TWP-ICE views, with bright lower cloud behind the thin ice, it is up
to a quarter of the pixel, and at depth 0.35 to 1 nearly all the darkness
glimpse has left there goes with it.

**Each form costs something in the picture:**

- **backdrop** draws dark rims around lower cloud seen through ice: the
  show-through stops where what is behind turns from sea to thick cloud. Rays
  that reach the march's cutoff do not move.
- **all** draws jagged seams, because one nearly empty step decides where a
  stretch ends. Over TWP-ICE most rays at the cutoff move, by 21 to 25 % in
  the median, so it breaks "the thick end is unchanged".
- **scaled** has neither seams nor rims. But it moves every ray at the cutoff
  (4 to 17 % in the median), softens the detail in stratified's ice, and
  gains the least.
- Ice against the open sky (twpice 20a180) is already 1.10 to 1.23 of the
  tracer's, and every form makes it brighter still.

The outline does not move in any of them: where cloud starts is the same, and
what changes is how much is seen through it. The sun's disc keeps the full
extinction, or the light that the spike draws would count twice.

A built version would also need each host to give glimpse the ice's share,
which Python's does not do today (binding 8 is a dummy there).

**Not ready to build as it stands.** The see-through does matter, for thin ice
over bright cloud. Only `scaled` is free of artifacts, and it would need its
light tuned again to keep the thick end where it is.

## Files

- `thin_cloud.py` renders a demo's views into npz files.
- `thin_change.py` adds glimpse before and after, does the exact comparison,
  and draws contact sheets. The shader before is that of 62cf8fb.
- `see_through.py` is the trial of the view ray's extinction. It edits the
  module in memory.
- `thin_tables.py` prints the tables: `--own before` or `--own after`, with
  `--scale 4`.

## Cost (Marigold, 5080, card alone, 2026-12-18)

`tools/soar_bench.py`, 1560 x 888, five day views, ms a frame, before
(ab40d97) and after (82d19db), two alternated runs:

| | before, run 1 | after, run 1 | before, run 2 | after, run 2 |
|---|---|---|---|---|
| twpice, High | 5.0 6.7 6.9 4.6 5.3 | 4.7 6.8 6.3 4.5 5.0 | 3.5 5.3 5.4 3.3 4.0 | 4.3 6.1 6.2 4.1 4.9 |
| dycoms, High | 9.0 9.1 4.6 6.9 4.6 | 8.6 8.9 4.7 6.9 4.4 | 8.5 8.7 4.4 6.8 4.4 | 9.1 9.6 5.1 7.4 4.7 |

The runs differ from each other by more than before differs from after, in
both directions, so no cost is resolved here. Minimal is 0.3 to 0.5 ms on
this card either way, too short to say anything; its cost on a weak card is
not measured.

## Thin cloud in shade

`shade.py`, 2026-12-18: glimpse's own light with one of its lights left out at
a time, in the same 25 views, against the same tracer pictures. Thin is a
slant depth of 0.1 to 3; shade is the depth toward the sun.

**The diffused beam carries it** (`DIFFUSE_BEAM_STRENGTH`, the sunlight that
has leaked through cloud): 70 to 78 % of glimpse's light on thin droplets 8 to
100 deep in shade, seen from above. The ambient fill is 6 to 10 %, the high-sun
skylight 3 to 8 %, the bounce 6 to 9 %.

**It is wrong by direction.** Glimpse x 4 over the tracer, droplets:

| depth toward the sun | 0-1 | 1-3 | 3-8 | 8-20 | 20-100 |
|---|---|---|---|---|---|
| looking down, now | 0.90 | 1.16 | 1.73 | 2.24 | 1.87 |
| looking up, now | 0.94 | 0.83 | 0.67 | 0.77 | 0.87 |
| looking down, weighted | 0.69 | 0.62 | 0.66 | 0.75 | 0.75 |
| looking up, weighted | 0.89 | 0.73 | 0.41 | 0.39 | 0.44 |
| looking down, directed | 0.84 | 0.93 | 1.10 | 1.13 | 0.96 |
| looking up, directed | 0.95 | 0.87 | 0.87 | 1.07 | 1.08 |

Glimpse sends that light every way alike. In the tracer light that has leaked
through cloud is still going down, and a thin cloud turns it little. Thick
cloud in the same shade shows no such difference: glimpse has it at 0.5 to 0.9
of the tracer's both ways.

- **Weighted**: the thin-ray weight of the beam, 0.12, on this light too. It
  does not cure it: from below the cloud goes to 0.4 of the tracer's.
- **Directed**: this light times 1 + 1.2 dir.z on a thin ray, brought in over a
  depth toward the sun of 3. It does, for droplets. Two constants and one line
  in `march.wgsl`, no uniform, neither host. Tried in memory, not built.

The thick end does not move: through cloud deeper than 7 a pixel of the
displayed picture changes by 1.4 counts of 255 at most, 0.001 in the mean.

What it costs, and what it does not do:

- **TWP-ICE's opening view, where this was first seen, does not change** (1.6
  and 1.6 at 20 to 100). Its sightlines are near level, where the factor is 1.
- **Thin ice seen from above** goes from 0.88 to 0.71 at 1 to 3 deep, from 0.80
  to 0.74 at 0 to 1. It was already too dim.
- The 1.2 and the 3 are fitted to congestus, with a little of TWP-ICE, and then
  tried on those same views. The sun was at 51.5 and 45 deg; straight down and
  away from the sun are nearly the same direction there, so a low sun is open.
- It is a small thing to look at: wisps in a cloud's shadow dim by 10 to 17
  counts in the mean in the two views that show it best.
