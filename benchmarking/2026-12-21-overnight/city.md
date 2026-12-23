# The night city on small graphics cards

2026-12-21, by the session that led the night. Thomas's words: "a good perf goal
would be for cyberpunk mode to look good and be playable on most machines eg mac.
Rn it is not playable there at all, and the city looks bad on everything except
high and med".

Cards: an RTX 5080 and the integrated Radeon 610M of the same machine. Frames are
1920 x 1080 unless said otherwise.

## What was wrong

A frame of the city is two pictures: the city, all edges and lights, and the
clouds over it, soft. They were drawn at one resolution, and the clouds cost
nearly everything: on the Radeon at Medium, 38 to 296 of a frame's 70 to 324 ms, by view.
So the low tiers cut the resolution for the clouds' sake (to a fifth of the
screen's a side at Low), and the city, which looks its resolution, went to mush.

## What changed

- **The clouds are marched for one pixel in every 2 x 2 or 3 x 3** and laid
  under the city's own edges (`shader/city/cloudlayer.wgsl`). In flight only: a held
  view from its second rung on, and every capture, marches a ray for every
  pixel, and High always does. The marched pixel moves within its square from
  frame to frame, so in a few frames each has had its own ray; in between, a
  pixel takes the marched rays about it whose stretch of cloud ends where its
  own does.
- **What that saves goes to the city's resolution**: Low from 0.2 to 0.4 of the
  screen's a side, Minimal to 0.25 with a sharper history.
- A car's tail-light bar, inset in the body, came out at a coarse pixel as a red
  blob the size of the car. It now widens no further than the body and dims as
  it widens.
- The city has its own ratios between tiers for Auto quality
  (`CITY_COST_RATIO_TO_NEXT`): it had been judged by the day's.

## Time

`city_split.py`, ms of the card for a whole frame, least to most over six views:

| | Radeon 610M | RTX 5080 |
|---|---|---|
| Minimal | 11 to 28 | 0.6 to 4.0 |
| Low | 25 to 51 | 0.9 to 2.8 |
| Medium | 49 to 132 | 1.2 to 3.4 |
| High | 124 to 556 | 2.7 to 6.6 |

(The 5080 was shared with other sessions while Minimal was timed.) Low draws
four times the city's pixels it did, for about what the old Low's 16 to 67 ms
were. On a Mac nothing was measured. By the ratio of the chips' arithmetic an M1
is some 4 to 5 times the Radeon: 3 to 6 ms at Minimal, 6 to 12 at Low, 12 to 30
at Medium. An estimate, to be checked on the machine itself.

## Looks

`flight.py` in Chrome on the 5080 at 1512 x 944: the last frame of a flight
against the same view held at High. rms and flicker in levels of 255 (less is
better); sharp is the share of the held picture's fine detail (1 is all).

| cruise | rms | sharp | flicker | ms a frame |
|---|---|---|---|---|
| Minimal, before | 18.2 | 0.40 | 11.5 | 0.95 |
| Minimal, now | 14.3 | 0.54 | 10.0 | 1.28 |
| Low, before | 15.4 | 0.58 | 10.2 | 4.19 |
| Low, now | 10.9 | 0.72 | 8.5 | 2.17 |
| Medium, before | 9.6 | 0.79 | 8.1 | 7.14 |
| Medium, now | 9.7 | 0.77 | 8.1 | 3.90 |
| High | 8.5 | 0.81 | 7.5 | 4.77 |

Strafing and turning the camera give the same order.

## High at full resolution (2026-12-22)

Thomas, flying: "Cyberpunk now looks slightly low res while flying. can that be
helped?" High drew the city at 0.7 of the screen's a side with a ray for every
cloud. It now draws it at the screen's own, with the clouds marched at one pixel
in four as at Medium. ms of the card, `city_split.py`:

| | opening | aerial | base | street | horizon | moonrise |
|---|---|---|---|---|---|---|
| RTX 5080, before | 4.7 | 4.0 | 6.6 | 2.7 | 5.6 | 4.8 |
| RTX 5080, now | 5.8 | 4.2 | 5.7 | 2.9 | 4.8 | 3.4 |
| Radeon 610M, before | 189 | 243 | 341 | 118 | 370 | 270 |
| Radeon 610M, now | 249 | 243 | 276 | 164 | 287 | 176 |

At 1920 x 1080, 20 m/s, against the held view: rms 7.4 to 6.5 flying ahead, 7.2
to 6.0 sideways, 7.6 to 6.7 turning at 25 degrees a second; the held picture's
fine detail 0.59 to 0.64, 0.65 to 0.72 and 0.56 to 0.60. Medium at 0.7 (clouds at
one in nine) would be as sharp as the old High, for 15 to 75 % more time on the
Radeon, and was left at 0.5. A narrower splat (`REPROJECT_SPLAT_SIGMA` 0.35) gives as much
again, 0.71, and 10 % more change from frame to frame; also left. The app climbs
from Medium to High after about two seconds of flight on the 5080, not before.

A held view's ladder has a step of its own to a ray for every cloud, at High too.

## The far city's light at small sizes

The far city got darker as the picture got smaller: seen from the air at
480 x 270 it had 0.82 of the light it has at 3840 x 2160. A pixel wider than
a building's face averages the windows under it, and the part of the pixel
past the face's edge was counted as unlit wall. The average is now over the
face alone (`city_on_face`, `shader/city/windows.wgsl`). In linear light, the
view of `test_a_coarse_picture_keeps_the_citys_light`, as a share of the light
at 1280 pixels across:

| Pixels across | Before | Now |
|---|---|---|
| 80 | 0.68 | 1.03 |
| 160 | 0.80 | 1.02 |
| 320 | 0.90 | 1.01 |
| 640 | 0.96 | 1.00 |

It moves the finer pictures too: at 3840 x 2160 the city is 4 % brighter from
the air, as a pixel over an edge is there at every size.

## What is left

- In the streets the coarse city's light is up to 1.07 of the fine one's
  (480 x 270 against 3840 x 2160). Not looked into.
- Nearest the street, what costs most on the city's side is the relief of the
  fronts and the things on them ("things": 8 to 21 ms on the Radeon at Low and
  Minimal's opening views).
