# glimpse's colour against witness's

Thomas, 2026-12-18: *"glimpse is currently slightly blue compared to witness,
even clouds. That should be fixed"*. It is so, and two things make cloud blue:

- **The light diffused through cloud had a blue tint.** This is most of it in
  shaded cloud at High. Fixed here (91e6bbe), at the same luminance.
- **The haze over cloud takes the colour of glimpse's horizon, which is blue.**
  This is most of it at Medium and below. Not changed: it is the sky's and the
  sea's look too, and the choice is below.

## How it was measured

`colour.py` renders congestus, dycoms and stratified over the sea, five views
each, sun 20, 45 and 70 deg up, in glimpse (High's march), witness and the path
tracer (both in behold's default air). Colours are displayed ones: after the
tone map and gamma, at the exposure the automatic one gives each picture.
R/G and B/G of white are 1, 1. Cloud farther than 30 km is left out.
"Sunlit" is thick cloud less than 3 deep toward the sun, "shaded" more than 15.

Median over the nine files, at High's haze:

| | glimpse before | glimpse after | witness | tracer |
|---|---|---|---|---|
| sunlit thick cloud | 0.982 1.026 | 0.990 1.019 | 0.996 1.010 | 0.996 1.006 |
| shaded cloud | 0.956 1.052 | 0.990 1.035 | 0.990 1.010 | 0.990 1.005 |
| thin cloud | 0.953 1.074 | 0.978 1.062 | 0.951 1.089 | 0.957 1.078 |
| sky, 0 to 5 deg up | 0.806 1.327 | same | 1.010 0.971 | 1.014 0.963 |
| sky, 15 to 40 | 0.440 1.690 | same | 0.912 1.151 | 0.906 1.156 |
| sky, 40 to 90 | 0.380 1.730 | same | 0.781 1.355 | 0.773 1.353 |
| sea, 5 to 30 below | 0.868 1.339 | same | 0.978 1.047 | 0.984 1.035 |

Mean distance from witness (R/G and B/G together): shaded cloud 0.039 before,
0.020 after; sunlit 0.013 and 0.011. Thin cloud goes from 0.014 to 0.024: it is
now a little less blue than witness's. Luminance is unchanged to 0.01 in every
class.

## Where the blue comes from

Each light made grey at its own luminance, one at a time (`--parts`).
Congestus, sun 45 deg, what that does to R/G and B/G at High:

| made grey | sunlit | shaded |
|---|---|---|
| the diffused light's tint | +0.008 -0.007 | +0.030 -0.021 |
| the sky's fill | +0.002 -0.004 | +0.012 -0.019 |
| the haze over cloud | +0.002 -0.004 | +0.010 -0.018 |
| the sun's colour | +0.006 -0.010 | +0.006 -0.009 |
| the light off the ground | 0 0 | -0.001 +0.001 |

The haze's part grows with the tier's haze. On stratified, sunlit cloud is
0.975 1.038 at High's and 0.982 1.022 with the haze grey; at Medium's it is
0.956 1.072 and 0.986 1.018. The tone map is the same curve in both renderers
and is not a cause.

## The change

`DIFFUSE_BEAM_TINT` (0.85, 0.97, 1.08) is gone, and its luminance, 0.952, is in
`DIFFUSE_BEAM_STRENGTH` (0.75, now 0.714). The tint was there because water
absorbs red light. It took 0.002 of it at each scattering; the droplets witness
uses absorb 3e-6.

Not changed: the sun's base colour, which is slightly blue. Made neutral too,
sunlit cloud in congestus and dycoms is within 0.003 of witness's with the sun
at 45 and 70 deg, and shaded cloud's mean distance goes from 0.020 to 0.015.
But with the sun at 20 deg cloud gets too warm, by up to 0.036 in dycoms's
shade, and sunlit cloud's mean distance is no better (0.012).

The night city's moonlit cloud loses the same tint. How that looks was not
checked against anything.

Checks: `tint_check.mjs`, 633 modules, none failed. The suite: 1293 passed, 34
skipped, 8 failed, the soar goldens that failed before this; not re-baked.

## The choice left: the horizon's colour

glimpse's horizon is (0.10, 0.18, 0.38). Distant cloud and sea fade into it.
witness's horizon is nearly white, because the air toward it is deep enough to
scatter every colour alike. Two trials at the same luminance, after the change
above: neutral (0.177, 0.177, 0.177), and half way (0.139, 0.179, 0.279).

Mean distance from witness:

| | | as it is | half | neutral |
|---|---|---|---|---|
| sunlit cloud | High, 70 km | 0.011 | 0.012 | 0.014 |
| | Medium, 25 km | 0.020 | 0.011 | 0.014 |
| | Minimal, 8 km | 0.062 | 0.031 | 0.013 |
| shaded cloud | High | 0.020 | 0.017 | 0.015 |
| | Medium | 0.034 | 0.022 | 0.015 |
| | Minimal | 0.063 | 0.032 | 0.016 |
| thin cloud | High | 0.024 | 0.030 | 0.037 |
| | Medium | 0.021 | 0.022 | 0.047 |
| | Minimal | 0.057 | 0.024 | 0.055 |

What else it changes:

- The sea goes from blue toward grey, as witness's is.
- With the sun at 20 deg, neutral turns the horizon from mauve to orange brown.
- Looking down at thin cloud, neutral takes the blue out, where witness and the
  tracer both keep it. A short path through air is blue and a long one white,
  and one colour cannot be both.

**Half is the one I would take.** It gets cloud most of the way at Medium and
Minimal, does nothing much at High, and keeps some blue in the view down. It is
one colour in three files: `sky.wgsl`, `look.py`, `web/soar/constants.js`.

The deep blue of the sky overhead is a separate matter: its own constant
(`SKY_ZENITH`), and no trial here moves it. glimpse's is far bluer and darker
than witness's in behold's default haze.

## Files

- `colour.py` renders; `--parts` and `--try` are the knock-outs and the trials.
- `colour_tables.py` prints the tables, `colour_sheet.py` draws the pictures.
