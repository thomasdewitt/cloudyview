# Air in the volume: a trial (2026-12-08)

Branch `air-in-volume-trial` (local), off `ab-fitted-lighting`. The question:
what does it cost the path tracer to scatter in air and haze inside the
scene, with the molecules' extinction different in red, green and blue, in
place of a baked sky table.

## What was built

`pathtrace.wgsl`, with `render(air=...)` in `pathtracer.py`:

- Two scatterers above the sea, everywhere and not only in the cloud's box,
  each with extinction falling exponentially with height: molecules
  (Rayleigh's phase function, no absorption, extinction per channel
  5.8, 13.6, 33.1 x 10^-6 m^-1 at sea level, scale height 8 km) and haze
  (Henyey-Greenstein g = 0.76, albedo 0.95, one extinction for all
  channels, scale height 1.5 km).
- The sky table is not read. The sun's irradiance is the one above the
  atmosphere, and the sky is whatever the paths find by scattering in air.
- A path's distance to its next scattering in air is drawn from the closed
  form of the air's optical depth along a straight ray, when the ray starts.
  The walk through the bricks, and the skipping of empty ones, is as it was.
- One path carries all three channels. The distance to a scattering by the
  molecules is drawn for one channel chosen at random, and the throughput
  takes, per channel, the stretch's true transmittance (times the channel's
  extinction at a scattering) over the mean of the same over the three
  choices. That weight is never more than 3.
- Shadow rays do not scatter in air; what one collects is multiplied by the
  air's transmittance toward the sun.

Not built: ozone, a curved Earth, haze whose extinction depends on
wavelength, per-channel cloud phase functions, forced scattering in air
along camera rays, air under a field with no sea.

## Checks

- `air_check.py`: no cloud, molecules and haze (optical depth 0.15) over a
  black sea. The tracer's radiance in six directions, from 20 m and from
  3 km, against a numpy Monte Carlo that shares none of the shader's
  sampling (one channel at a time, delta tracking). At 4096 samples all 18
  channel values agree within noise (|z| < 3.4); at 32768 samples and three
  million reference paths the ratios are 0.995 to 1.002 (|z| < 2.8). The
  sun's disc through the air matches the exact transmittance to four
  digits.
- With air off the picture is the same but not bit for bit: at 256 samples
  the total differs by 8 parts in 10^8 and the pixels that differ do so by
  0.06 of their standard error (rms). The recompiled shader rounds a few
  paths' arithmetic differently.

## Cost

The STEAM opening view (hero.py: 960 x 720, tiled field, sea with waves),
2048 samples a pixel, RTX 5080. "Noise" is the median over pixels of
standard error over mean.

| | seconds | noise in cloud | noise in clear sky | cost at equal noise in cloud |
|---|---|---|---|---|
| no air, baked sky | 36.1 | 0.052 | 0 | 1 |
| air, haze depth 0.02 | 40.6 | 0.064 | 0.067 | 1.75 |
| air, haze depth 0.1 | 40.9 | 0.061 | 0.054 | 1.56 |
| air, haze depth 0.4 | 41.8 | 0.055 | 0.039 | 1.30 |

- A sample costs 12 to 16% more.
- Cloud pixels are noisier at equal samples, most in the clearest air. The
  skylight on the cloud used to be read from a table when a path left; now a
  path has to scatter in thin air to find it.
- Clear sky had no noise and now has the most in the picture: 4 to 7% at
  2048 samples. Forcing each camera ray to scatter once in air is the known
  remedy and is not built.

At 16384 samples the same view took 269 s without air (2026-12-01), 317 s
with air at haze depth 0.1 (noise in cloud 0.020) and 368 s at 0.4 (0.017).

## Pictures

`temp/air-trial-2026-12-08/` (not in git): `cost_*.png` at 2048 samples, and
`hero_air_haze0.4_960x720_16384spp.png`, `hero_air_haze0.1_960x720_16384spp.png`.
The sun's irradiance above the air is the baked sky's sun divided by the
transmittance of air with haze depth 0.1, so that at that haze the beam at
the sea is the one the airless pictures used.

## Why the light shafts are faint (2026-12-09)

`air_views.py`, pictures in `temp/air-trial-2026-12-08/views/`.

- The opening view's two hazy renders shown at 0.35 of the exposure
  (`hero_haze*_exposure-x0.35.png`): the lit column under the sun and its
  shadowed edge are plain. At the dissertation's exposure they sit on the
  tone curve's shoulder.
- Toward the sun with the sun above the frame, sun at 53 and at 30 degrees
  (`sun53_toward-sun_*`, `sun30_toward-sun_*`): no distinct shafts at
  either haze depth. The camera is under the large cloud, and the lines of
  sight cross the beams instead of running along them.
- Haze of depth 0.3 with a scale height of 5 km in place of 0.4 at 1.5 km
  (`hero_haze0.3_height5km*`): the extinction at the sea is 6e-5 m^-1 in
  place of 2.7e-4, the clouds stay visible to the horizon and the shaft is
  as plain as in any of the pictures.

## The shadows measured, and a correction (2026-12-09, later)

The "lit column with a shadowed edge" of the section above is not a shaft.
Along the sky's rows the luminance falls smoothly away from the sun (about
1% a pixel); it is the haze's glow about the sun. Thomas could not see
shafts in any of the pictures, and there are none to see there.

The test: `air_views.py --unshadowed` lights every scattering in air as if
no cloud stood between it and the sun (a switch in the shader, for this
only). The opening view at 4096 samples, with shadows over without,
`temp/air-trial-2026-12-08/shadow/shadow_ratio.png`:

| part of the frame | haze 0.1 | haze 0.4 |
|---|---|---|
| clear sky right of the sun | 0.99 | 0.98 |
| in front of the large cloud | 0.65 | 0.49 |
| the band above the horizon | 0.72 (0.53 to 0.92) | 0.56 (0.46 to 0.84) |
| the sea | 0.79 | 0.65 |

So the clouds do shadow the haze, by up to half and more, in streaks that
fan out from the sun. But the shadowed air lies in front of the clouds that
cast it and over the horizon's cloud field, where the picture's own texture
is the clouds'; across clear sky the shadows take 1 to 4%.

## Haze that follows the relative humidity (2026-12-09)

The field's file (`small_c002_s0100.nc`) kept qc and qi only. `steam_humidity.py`
runs the same STEAM case (profile, seed, amplitude, spheroscale) at 40 m
into `temp/air-trial-2026-12-08/steam/c002_s0100_dx40.nc`, 17 s, and leaves
T, qv and p in it. Its clouds are the 10 m field's: the two liquid-path maps
at 40 m correlate at 1.000, cloud cover is 0.468 against 0.487, and the
cloud fraction by height agrees to 0.005.

The haze (`air_views.py --humid`, `render(air={"haze_field": ...})`): dry
aerosol falling off as exp(-z / 1.5 km), its extinction times
(1 - RH)^-0.6 with RH taken as no more than 0.98, scaled to a mean vertical
optical depth. The growth averages 2.1 at the sea, 3.7 to 3.9 between 800
and 1600 m, 1.7 at 3200 m. In the tracer the closed-form haze is the most
the haze can be, a drawn scattering is real with the field's share as its
chance, and shadow rays meet the haze by ratio tracking. `air_check.py`: a
field of 0.25 everywhere of four times the haze gives the closed-form
haze's radiances (ratios 0.997 to 1.002, |z| <= 1) and the disc's
transmittance to 2 parts in 10^4.

`ray_search.py` looks for views where shadows cross clear sky. The view
rendered: camera at (1000, 0, 12 m) looking along +y at 12 degrees, sun 45
degrees high and 20 to the right, haze depth 0.2, 4096 samples
(`temp/air-trial-2026-12-08/humid/`). In a box of clear sky:

| haze | shadow ratio, mean | streaks in the ratio (rms about a 61 px mean) |
|---|---|---|
| humid, depth 0.2 | 0.895 | 0.7% |
| uniform, depth 0.2 | 0.890 | 0.6% |
| humid, depth 0.5 | 0.891 | 0.4% |

The ratio's picture shows a fan of rays from the sun across the clear sky,
but they are streaks of under 1% on a sky evenly dimmed by a tenth, and
they are not visible in the render. Humidity does not change that. Just
under the large cloud near the sun the streaks reach 7 to 10%, with the
cloud behind them. Over 48 views (4 x 2 camera places, 2 sun azimuths, sun
at 15, 30 and 45 degrees) the most streaks over clear sky were 2.4%, at 512
samples, noise included.

### Lower sun, less haze, 1920 x 1440 (2026-12-09)

The same camera and humid haze with the sun at 25 and 15 degrees and mean
haze depth 0.1 and 0.05, 4096 samples, 232 to 247 s each
(`temp/air-trial-2026-12-08/humid/B_*`). At 25 degrees the sun is behind
the large cloud, at 15 behind the small clouds near the horizon. From
960 x 720 pairs with and without cloud shadows in the air, over the 35% of
the sky with the fewest scatterings per sample (a rough mask of clear sky):

| sun | haze depth | shadow ratio, mean | streaks in the ratio (rms about a 61 px mean) |
|---|---|---|---|
| 25 | 0.1 | 0.901 | 2.2% |
| 25 | 0.05 | 0.918 | 2.2% |
| 15 | 0.1 | 0.968 | 0.9% |
| 15 | 0.05 | 0.976 | 0.8% |

One render failed its own check. Sun 15 degrees, haze 0.1, 1920 x 1440,
seed 1: one read of the field above its brick's majorant, in 1.1e10
samples. `air_views.py` raises on that and saved nothing; the picture kept
is seed 2, which had none. The cause is not found. Not known: whether the
haze-field code is involved, or whether the tracer could always do this
(`brick_majorant` is the exact maximum over the cells a read can mix, with
no slack for rounding at a brick's face). No earlier render of the trial or
of the 2026-11-28 benchmarks reported one.

### What it costs in this view (`humid_cost.py`)

Sun 45 degrees, 960 x 720, 2048 samples, one render each, the airless one
twice:

| | time | noise in cloud | noise in clear sky |
|---|---|---|---|
| no air | 26.9 s, 24.6 s | 0.040 | |
| uniform haze 0.2 | 28.3 s | 0.033 | 0.036 |
| humid haze 0.2 | 29.4 s | 0.033 | 0.038 |

Noise is the median relative standard error of luminance. The airless
render has a black sky here, so its clouds are lit by the sun alone and its
relative noise is not comparable with the other two. Humid against uniform:
4% more time, the same noise in cloud, 5% more in clear sky, so about 1.14
times the cost at equal noise in clear sky. The two airless times differ by
9%, which is the size of everything else in the time column.
