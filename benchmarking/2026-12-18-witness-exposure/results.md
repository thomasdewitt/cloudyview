# Is witness shown too dark by day?

No. `2026-12-18-witness-low-sun` says that witness's daylight pictures "want"
an exposure of 10 to 110 and get 4. That is true of the automatic exposure's
formula and misleading as a reading of the pictures. Nothing is changed here.

## What the rule wants

`image.auto_exposure`, the app's: take the mean luminance of the brightest 1 %
of the pixels, and put it at 0.9 of the white point of 15, so at 13.5 going
into the tone curve. That is display white. A sunlit white wall at an exposure
of 4 is 4 there, and is shown at 0.88.

It is a guard against glare and not a meter for the whole picture. It was made
on 2026-08-14 to darken views toward the sun, and 4 is its ceiling on purpose
(`constants.js`, `AUTO_EXPOSURE_*`): a mid-tone meter was tried, and it
brightened the dark cloud bases 3 to 4 times. Away from the sun every picture
"wants" more than 4, glimpse's too (11 in congestus's opening view).

The 4 itself is older: the exposure the first volumetric witness was given by
eye on 2026-02-17 (927ed74), in that renderer's own light, kept since. It did
not come from cloud being dimmer in glimpse's numbers. In linear light, sun
at 45 deg, sunlit thick cloud is 0.85 in glimpse, 0.35 in witness and 0.39 in
the tracer; shaded cloud is 0.24, 0.24 and 0.25.

## What the pictures show

Displayed luminance, 0 to 1, in each demo's opening view at its own sun:

| | exposure | whole picture | sunlit cloud | shaded | sky | sky's B/G |
|---|---|---|---|---|---|---|
| **congestus, 51.5 deg** | | | | | | |
| glimpse | 4 | 0.46 | 0.85 | 0.59 | 0.27 | 1.72 |
| witness now | 4 | 0.54 | 0.70 | 0.65 | 0.44 | 1.21 |
| tracer, same rule | 4 | 0.54 | 0.71 | 0.65 | 0.43 | 1.22 |
| witness wanted | 27 | 0.87 | 0.96 | 0.93 | 0.81 | 1.14 |
| **dycoms, 30.5 deg** | | | | | | |
| glimpse | 3.3 | 0.53 | | 0.61 | | |
| witness now | 4 | 0.51 | | 0.56 | | |
| witness wanted | 4.6 | 0.54 | | 0.59 | | |
| **stratified, 4.5 deg** | | | | | | |
| glimpse | 3.4 | 0.40 | | 0.44 | 0.25 | 1.76 |
| witness now | 2.5 | 0.33 | | 0.32 | 0.30 | 0.86 |
| witness wanted | 1.5 | 0.26 | | 0.25 | 0.23 | 0.85 |

Over 45 daylight views (the three fields, sun at 20, 45 and 70 deg, five views
each) the median picture is shown at 0.59 in all three renderers. At what it
wants, witness's is at 0.92, with a third of its pixels above 0.95 and the
spread over thick cloud down from 0.13 to 0.05: washed out.

## Then why does it look grey?

Beside glimpse, witness has a brighter and paler sky and dimmer sunlit cloud,
so cloud stands out less. The tracer shows the same in the same air. More
exposure makes the sky paler still.

The haze in the air is part of it. Congestus, with the haze taken out of
witness's air: the sky goes from 0.44 to 0.33 (glimpse 0.27), its B/G from 1.21
to 1.43 (1.72), and the step from sky to sunlit cloud from 0.26 to 0.38 (0.58).
So haze is about 40 % of the difference in each of the last two. The rest is
glimpse's own look: its sky's blue, and cloud shaded more strongly than the
tracer has it. Dycoms is an overcast, grey in all three.

Resolution and noise, which the visitor's note also names, were not looked at.

## A choice, if cloud should be whiter

At an exposure of about 10 witness's sunlit cloud is as bright as glimpse's in
congestus (median 9 over the daylight views that have such cloud). The sky is
then at 0.63 and the whole picture at 0.71. It reads as a brighter, hazier day.
I would leave 4: the mean is right, and grey is mostly not the exposure.

## Files

- `exposure.py`: the tables and the sheet. The renders are
  `../2026-12-18-glimpse-colour/colour.py`'s, `--view opening` at each demo's
  own sun. Without haze: the same with `score_air.DEFAULT_HAZE` set to 0.
