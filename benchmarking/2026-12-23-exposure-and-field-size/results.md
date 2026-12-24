# The automatic exposure, and what a field's size costs

Both measured on `6893097`, 2026-12-23.

## The automatic exposure

Thomas: *"I'm finding that auto exposure is in general underexposing by a
significant amount, particularly at low sun angles. Even with zenith of 0,
though, one example image I find I want it around 5.5 but auto puts it at
4.14."* And: *"For a golden hour with sun in frame, auto gives 3.7 and I want
maybe ~9 or so."*

**Why it was.** The old rule put the brightest 1 % of the picture under the
white point, within 1 to 4. By day that 1 % is nearly always dim enough to ask
for more than 4, so nearly every view was at 4. Meanwhile the median light of a
view falls about 5 times from an overhead sun to one 6° up, and about 15 times
to one 2° up.

**The rule now.** 2.3 over the square root of the view's log-average luminance
(relative to a sunlit white wall, saturated at 30), within 1 and 16. Fitted to
the two views above; `view_light.py` makes the light it was fitted on, six
demos under suns at 90, 60, 35, 15, 6 and 2° from six cameras each.

| | old | now |
|---|---|---|
| overhead sun, typical | 4 | 5.9 |
| overhead sun, over DYCOMS' deck | 4 | 4.3 |
| 6° sun, the views where the old rule gave 3.6 to 3.9 | 3.6 to 3.9 | 8.1 to 8.5 |
| 6° sun, looking away from it | 4 | 11 to 16 |
| 2° sun | 4 | 16 |

Of the statistics tried (the mean, the log average, the mean without the
brightest 1 %), each fits two views; the log average moves least with how much
of the picture the sun's surroundings take.

The meter always marches with Minimal's settings and the same noise, so a view
asks for the same exposure in flight, held and in a still. (With the settings
of the frame it drifted by 0.3 % as a held view sharpened.) On the Radeon it
adds about 0.1 ms to a frame of 6 ms at Minimal and the same to one of 18 ms at
Low, read every seventh frame.

The night city is not metered. The old rule gave 4.0 in all six of its views,
which is what its lights were made for; it is held there.

White point 30 in place of 15 changes little: the brightest cloud is slightly
greyer, and the middle of the picture hardly moves.

## What a field's size costs

Glimpse, 1920x1080, a metre of flight a frame, the same five views of each
field; milliseconds a frame over the views. "Mid" is the fine Utah averaged to
50 m, made for this and not kept.

| | cells | spacing | download | start, 5080 / Radeon | peak memory, Radeon |
|---|---|---|---|---|---|
| Utah, coarse | 31 M | 100 m | 9 MB | 1.2 / 2.1 s | 263 MiB |
| Utah, mid | 260 M | 50 m | 84 MB | / 4.0 s | 725 MiB |
| Utah, fine | 2076 M | 25 m | 560 MB | 5.2 / 18.4 s | 4137 MiB |
| congestus, coarse | 202 M | 20 m | 36 MB | 1.3 / 2.7 s | 601 MiB |
| congestus, fine | 1615 M | 10 m | 240 MB | 3.3 / 9.0 s | 3263 MiB |

Start is with the files on this machine. Memory is the whole card's.

| | tier | coarse | mid | fine | fine over coarse |
|---|---|---|---|---|---|
| Utah, 5080 | High | 2.5 to 9.1 | | 3.5 to 15.9 | 1.5 |
| | Medium | .7 to 2.2 | | 1.1 to 3.7 | |
| | Low | .3 to .7 | | .5 to 1.1 | |
| Utah, Radeon 610M | Low | 9 to 24 | 10 to 38 | 15 to 49 | 2.0 |
| | Minimal | 4 to 8 | 4 to 11 | 4 to 12.5 | 1.5 |
| congestus, 5080 | all | | | | 1.02 to 1.08 |
| congestus, Radeon | Low | 15 to 22 | | 19 to 40 | 1.7 |
| | Minimal | 5 to 7 | | 7 to 12 | 1.5 |

So 67 times the cells is 1.5 to 2 times the frame. What still grows with a
field is its download, its start and its memory.
