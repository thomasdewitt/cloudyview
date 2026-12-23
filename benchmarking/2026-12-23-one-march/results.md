# One march: cyberpunk, nested fields and ice colours on the new Glimpse

2026-12-23. Thomas's words: "Can we upgrade cyberpunk to the new glimpse and
remove any of the older renderer code? I think it does not need witness,
however." And, of the exposure: "I want only one single camera model. or is
behold giving far higher radiance toward sun?" and "It could make sense for the
first step of the camera to just saturate radiances above some high value."

Before is ddd95a7. Cards: an RTX 5080 and an integrated Radeon 610M. Frames are
1920 x 1080 in Chrome.

## Cyberpunk in flight

Whole frame, ms, five views over the congestus case (`city_cost.mjs`):

| Radeon 610M | opening | aerial | base | street | horizon |
|---|---|---|---|---|---|
| Minimal, before | 17.4 | 26.4 | 27.4 | 24.0 | 27.2 |
| **now** | 16.0 | 20.3 | 20.9 | 17.8 | 18.3 |
| Low, before | 44.1 | 63.2 | 48.5 | 43.0 | 52.1 |
| **now** | 39.5 | 36.7 | 36.2 | 36.7 | 33.5 |
| Medium, before | 69.6 | 147.1 | 99.9 | 74.6 | 116.6 |
| **now** | 61.5 | 65.7 | 70.1 | 64.7 | 60.5 |
| High, before | 261 | 542 | 364 | 286 | 416 |
| **now** | 194 | 226 | 232 | 210 | 204 |

| RTX 5080 | opening | aerial | base | street | horizon |
|---|---|---|---|---|---|
| Minimal, before | 1.4 | 1.4 | 1.6 | 1.3 | 1.6 |
| **now** | .7 | .6 | .8 | .6 | .7 |
| Low, before | 2.1 | 3.7 | 3.6 | 2.4 | 3.4 |
| **now** | 1.1 | .9 | 1.1 | .9 | 1.0 |
| Medium, before | 3.2 | 4.5 | 4.1 | 2.4 | 4.5 |
| **now** | 1.6 | 1.4 | 1.7 | 1.6 | 1.4 |
| High, before | 4.6 | 9.9 | 8.1 | 5.4 | 7.1 |
| **now** | 3.7 | 3.7 | 4.5 | 4.2 | 3.5 |

The cost is now nearly the same wherever one looks: what is left of it is the
city. Most a step up costs: Minimal to Low 2.5, Low to Medium 1.9, Medium to High
3.4, all on the Radeon (`CITY_COST_RATIO_TO_NEXT`).

A first visit with every shader cache off, from the click to flying: 5.7 s on the
5080 (5.5 before). On the Radeon 9.7 s (3.3 before): the light of the clouds is
made there first, which takes it 6 s, as it does by day.

## By day

The march gained a branch for ice detection's colours and one for the nest, the
second compiled out where there is none. Over DYCOMS and congestus (three views
each, four tiers, `../2026-12-21-overnight/cost.mjs`) no frame's time moved by
more than the timing's own scatter on either card: Radeon, congestus' opening
view, 486, 118, 33.9 and 7.7 ms before and 483, 115, 33.1 and 7.3 after. Pictures
differ by 3e-6 to 2e-4 of their mean.

## Looks at night

Same city, to the pixel's noise. The clouds' light is worked out from the moon,
the sky and the streets, and no longer from terms set by eye: the amber stays
over the brightest districts, elsewhere they are blue-grey and moonlit, with less
contrast. Towers fade into a cloud base more softly. Thin cloud by the moon has a
corona. Means of the pictures, red, green and blue, at High:

| | before | now |
|---|---|---|
| aerial | .290 .234 .215 | .398 .307 .274 |
| base | .289 .225 .184 | .267 .215 .194 |
| street | .195 .164 .149 | .187 .156 .141 |
| horizon | .389 .271 .190 | .303 .228 .209 |
| moonrise | .291 .232 .220 | .373 .306 .322 |
| above the cloud | .325 .270 .260 | .286 .247 .259 |

## One camera

Is behold brighter toward the sun? The TWP-ICE subvolume at 960 x 540 from the
sea, sun 35 degrees up, in units of a sunlit wall:

| | behold | witness | glimpse |
|---|---|---|---|
| toward the sun: median | .207 | .205 | .197 |
| the brightest 1 % but the disc, mean | 2.21 | 2.08 | 2.03 |
| the brightest 1 %, disc and all, mean | 195 | 195 | 195 |
| pixels of the disc | 36 | 31 | 36 |
| away from it: median | .143 | .145 | .143 |
| the brightest 1 %, mean | .46 | .40 | .36 |

No. All three draw the same disc, far brighter than the rest. In the app behold's
meter read every pixel and so always found it, and set exposure 1 where the
others, whose meter reads 64 x 36 rays, met it by chance and mostly set 4. Now light
saturates at 30 walls before anything else is done with it (15, 60 and 100 were
tried), and one meter reads what is left: 4 for all three.
