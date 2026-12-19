# The Sunset button under witness: why the picture is nearly black

The button puts the sun 0.5 deg up. glimpse's preview is an orange sunset;
witness's picture is nearly black. Nothing is changed here; this is the cause
and the choices, with pictures. Views: the opening ones of congestus, dycoms
and stratified, over the sea, in behold's default air. Utah was not rendered.

## Why

**1. The renderer is right about its air, and the air is flat.** The path
tracer, in the same air, is as dark as witness: leaving out the brightest half
percent of pixels, witness is 1.01 to 1.12 times the tracer at 0.5 deg. In flat
layers the sun's beam crosses 1 / sin(elevation) of the air. At 0.5 deg that is 115
air masses. Over a round Earth it is 29 for the molecules and 55 for the haze,
which lies lower.

What is left of the beam at the cloud's top, round over flat (mean of the
channels, `beam.py`):

| sun | dycoms, 850 m | congestus, 3.9 km | 15 km |
|---|---|---|---|
| 0.5 deg | 7660 | 40 | 3.2 |
| 1 | 23 | 4.4 | 1.7 |
| 2 | 2.5 | 1.7 | 1.2 |
| 3 | 1.5 | 1.3 | 1.1 |
| 5 | 1.1 or less | | |

**2. The exposure stops at 4.** This is the larger part of what is seen. By
day, without the sun in view, witness's pictures want 9 to 110 to put their
brightest 1 % at display white, and get 4, which shows them as bright as
glimpse's (`../2026-12-18-witness-exposure`). At 0.5 deg they want 1500 to 3400 in flat air and 380 to 1040
in round air (the tracer's, which have no false sun), and still get 4. A real
dusk is that dark too; an eye or a camera opens up.

**3. A false sun.** At 0.5 deg in dycoms and stratified, whose views hold the
sun, witness drew its disc 70 and 140 times as bright as a sunlit white wall
in its brightest channel. The tracer's brightest pixel is 0.01 and 0.8. A ray
that has spent its light on the air is given up below a cutoff (`lm.cutoff`),
and the disc was then shown through what the ray had left at that moment, not
through the rest of the air. It is small in the picture, but the automatic
exposure reads it. The disc alone mended, in flat air on dycoms at 0.5 deg:
5 pixels move, the brightest goes from 69 to 0.006, and the exposure wanted
from 87 to 3700.

Mended since, in `lightmarch.wgsl` (the last section). The numbers and pictures
before that section are of the march as it was.

## What each fix does

Displayed mean brightness, 0 to 1. "Past 4" is a trial rule: 4 times
(wanted / 100) where more than 100 is wanted, so daylight stays as it is.

| | congestus | dycoms | stratified |
|---|---|---|---|
| glimpse, 0.5 deg | 0.39 | 0.44 | 0.53 |
| witness now, 0.5 deg | 0.07 | 0.04 | 0.08 |
| round air | 0.15 | 0.09 | 0.14 |
| round air, past 4 | 0.36 | 0.28 | 0.31 |
| witness now, 3 deg | 0.20 | 0.12 | 0.26 |
| round air, past 4, 3 deg | 0.29 | 0.25 | 0.29 |

The pictures say more than the means. At 0.5 deg round air and exposure
together make a believable dusk, but a blue-grey one: the low beam has lost its
light, and what is left is the sky's. **The golden sunset is at 3 deg, and
witness draws it today.** glimpse's preview hardly changes between 0.5 and
3 deg, so it does not warn of this.

## Choices

1. **The Sunset button at 3 deg.** One number in the app, no change to the
   renderer, and it gives what the button promises. I would do this first.
2. **The false sun.** A bug and not a look: mended (the last section).
3. **An exposure that goes on past 4 in a dark scene.** For anyone who drags
   the sun below 3 deg. It is a rule on the light in the picture, the same for
   every field, and it leaves daylight alone. 100 and the slope are first
   guesses. It makes 3 deg brighter too in congestus and dycoms.
4. **Round air for the sun's beam.** The physically right one, and simple: the
   round air mass is the flat one with another cosine for each scatterer, which
   hardly depends on height, so every closed form the bake uses stays. It
   touches the bake, the march and the tracer, and every lighting already baked with a low sun would be a little
   off. Without 3 it only goes from nearly black to very dark.

A floor on the sun's elevation in the renderer would do what 1 does by taking
low suns away; I see no gain in it over 1.

## The round-air trial

`low_sun.py` edits the three modules in memory. Only the sun's beam is round;
scattered light stays in flat air (the pseudo-spherical approximation,
Dahlback and Stamnes 1991). The air mass is Chapman's function in Smith and
Smith's closed form (1972), within 2 % of the integral from 0.3 to 10 deg and
0 to 15 km. Bake and march with it agree with the tracer with it as well as
the flat ones do with the flat one: in congestus 1.01 to 1.02 at 0.5 deg
against 1.01 to 1.02, in dycoms 1.09 to 1.15 against 1.09 to 1.12.

witness is 9 to 15 % above the tracer in dycoms at both suns and in both airs.
That is not looked into here.

## Files

- `beam.py`: the beam, flat against round.
- `low_sun.py`: the renders. `tables.py`: the numbers and the sheet.

## The false sun, mended

The disc is now seen through all the air between the camera and the sun, in
closed form. For a ray given up on the way it is also seen through the cloud
toward the sun in `lm_tau`'s grid, which is what the shadows use.

That second part is needed. Without it a ray given up in the air knows nothing
of the cloud beyond. Views aimed at the sun, 1 deg across, 64 x 64; the disc's
brightest pixel, in sunlit white walls; the reference gives a ray up at 1e-9
and not 0.003:

| | before | air only | air and cloud | reference |
|---|---|---|---|---|
| stratified, 1 deg | 138 | 7.0 | 0 | 0.7 |
| 1.5 deg | 139 | 65 | 0 | 3.3 |
| 2 deg | 58 | 29 | 19 | 19 |
| 3 deg | 0.14 | 0.10 | 0 | 0 |
| congestus, 1 deg | 0.3 | 0 | 0 | 0 |

With the cutoff at 0.03, which a lower tier may want, the old disc is 1400 at
1 to 3 deg, air only up to 890, and the two together never above the reference.

What is left: the grid is coarser than the march, so for a given-up ray it
hides the sun where the reference still sees a little of it through a gap
(stratified at 1.5 deg: 3.3 in a few pixels, 0.02 in the mean). At the cutoff
of today that is a sun below about 2 deg; at 0.03, below about 3.
