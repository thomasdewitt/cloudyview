# witness on a weak card: where a frame's time goes, and what each change buys (2026-12-18)

Pika, branch mc-perf. The aim is Thomas's: "hardcore performance
optimization, especially to get at least some lower witness tiers flyable on
bad machines like my mac, similar to say glimpse low/med", and later "we are
not only shooting for the mac, we are designing for like the general public
here."

## No job may run two seconds

A driver gives one job on the card some 2 s and then ends it. Every submit
that grows with the field, the picture or the photons has to be cut to a
budget far under that (the hosts' is 0.25 s).

The 2 s are the job's own run, not the wait behind other programs: two
Chromes on this card each submitting 1.5 s jobs at the same time had their
jobs run one after the other, a job taking up to 2.24 s from its submit,
and none of the twelve was reset (`long_job.mjs` on both; every result
right). I had told Marigold and Kestrel that two programs share the 2 s,
from a reset during a test run beside a timing run; that reset was a test
whose own bake round is over 2 s (below), and the claim was wrong. What
another program does cost is the wait.

- Linux, amdgpu (this box, kernel 7.3.8), `modinfo -p amdgpu`:
  "lockup_timeout: GPU lockup timeout in ms (default: 2000. ...)". Measured
  six times of six with a job known to be over: the kernel's
  "ring gfx_0.0.0 timeout" is stamped 2.006 to 2.03 s after the submit.
- Windows: `TdrDelay`, default 2 seconds, "Specifies the number of seconds
  that the GPU can delay the preempt request from the GPU scheduler";
  "TdrDelay is effectively the timeout threshold" (Microsoft Learn, "Testing
  and Debugging TDR During Driver Development",
  https://learn.microsoft.com/en-us/windows-hardware/drivers/display/tdr-registry-keys,
  read 2026-12-18; `TdrDdiDelay`, the time the driver then has to answer, is
  5 s). This file first said 10 s; that was wrong.
- macOS: not looked up.

What the program sees, on this card:

- The Python host (wgpu): the context is lost. The fence after the job
  returns as if nothing had happened, the next submit raises "Parent device
  is lost", and Python aborts (leaving a core dump of some 630 MB unless
  `ulimit -c 0`). Other contexts on the card can go down with it.
- Chrome (Dawn on Vulkan): the job's own completion promise resolves as if
  it had finished, and the device is lost at the next submit; sometimes it
  is not lost at all. "What a page is told when its job is ended", below.

Submits that grow with the field, congestus (2048 x 2048 x 385) on this
card, the Python host, each submit waited for by itself (`submit_times.py`):

| what | submits | longest | how it is cut |
|---|---|---|---|
| the majorant grid (`bricks.py`) | 65 | 0.26 s | a fixed count of reads a submit (46e6900); before, one submit of 2.0 s |
| the grid of the depth toward the sun (`_sun_tau`) | 159 | 0.375 s | planes, from the last submit's time, to 0.25 s |
| the up table | 2 | 0.02 s | one |
| the field's uploads | 23 | 0.15 s | |
| a frame through the compute entry (`LightMarcher.render`, both hosts) | | | tiles, from the last tile's time, to the budget; the first tile is 8 rows of the picture's width, unmeasured |
| a frame on the screen in the browser (`WitnessScreen.encode`) | 1 | the whole frame: Low on DYCOMS is 1.3 to 1.55 s in Chrome | bands of pairs of rows spread over the picture, to 0.25 s from the frames before ("The frame in bands", below); before c2c9885, one job |
| the photon bake (`lightbake.py: bake`), DYCOMS and stratified at 10 million photons and 65536 lanes | 693, 852 | 0.30 s, 0.49 s (medians 0.13 s, 0.16 s) | whole dispatches to 0.25 s, at least one; one dispatch steps every lane 32 events, so its time is the lanes' and nothing cuts it. At the default 2^20 lanes one dispatch is 16 times these medians, over 2 s: DYCOMS, stratified, congestus and `test_an_open_box_of_clear_air_is_the_tiled_column` all lose the device there. The browser's bake sizes a submit the same way (lightbake.js: `budgetS`, at least one dispatch, the lanes capped only by what a buffer may hold). Not cut yet |

Not timed yet: glimpse's light cache, the ice share's fill, the even pass,
and all of it on Utah.

## The weak card, and how a frame is timed

The box's integrated Radeon 610M (RADV RAPHAEL_MENDOCINO, two RDNA2 compute
units, shared memory) stands in for a weak machine: `VK_LOADER_DRIVERS_SELECT
='radeon*' WGPU_BACKEND_TYPE=Vulkan` for Python, and a headless Chrome
started with the same variable for the browser. Nothing else uses it and no
display hangs off it. **Every number here is from that card unless it says
otherwise, and a conclusion drawn on it alone is a conclusion about RADV on
RDNA2**, not about a Mac's Metal or Windows' D3D12.

- `tier_profile.py` times witness and glimpse in the Python host at each
  tier's own render size (a 1920 x 1080 window times the tier's renderScale,
  fov 100, as the app flies), on the three views of
  `benchmarking/2026-12-17-browser-lighting/tier_views.json` (opening, under,
  down30). `ms` is one dispatch of the whole picture, frames back to back,
  waited for once; `host_ms` is `LightMarcher.render`'s own median. They
  agree within 2 %.
- `tier_error.py` says what a setting or a shader change does to the picture
  (its head has the columns). Pictures are compared at a tier's own render
  size against the tier's own sampling grain.
- `chrome_sample.mjs` times the same views in the app in a real Chrome, the
  live loop held: `screen` (lm_screen with the motion guide, as a flying
  frame samples), `plain` (without the guide), `compute` (lm_pixel through
  the JavaScript marcher).
- The card's times drift by 8 to 15 % from run to run with what else the
  machine is doing (its memory is the system's; other sessions' Python and
  Chrome were running throughout), and more in Chrome. Before and after are
  therefore run back to back and the ratio is what is quoted; a difference
  under a tenth is not a finding unless it was interleaved and repeated.
- Lightings are baked here at 10,000,000 photons (the demos ship 100
  million; the march's cost does not depend on the count), with
  `--lanes 65536`: at the bake's default 2^20 lanes one dispatch runs past
  the driver's limit on this card and the device is lost (the table at the
  top). DYCOMS's and stratified's were baked again at 22:54 and 22:57 on
  the 18th with the wrap of e3886c6 (their air grids, 3 and 102 columns
  across, were wrong at the wall before; the bake takes the same time with
  the old shader and the new, 91.5 and 90.8 s for DYCOMS); everything
  under "The ray's end" and after it is on the new ones. TWP-ICE in
  the draft's demo set does not load (its ice block is the old format), so
  it is not here.
- A job that runs longer than the driver allows (a full 1920 x 1080 witness
  frame in one draw is one) resets the card's ring and takes every other
  context on it down too, the Chromes included. Time at a tier's render
  size (the top of this file).
- A Python that loses the device aborts and leaves a core dump of some
  630 MB with systemd; `ulimit -c 0` before it keeps none.

## Where Minimal's frame goes (DYCOMS, before any change)

DYCOMS, 640 x 640 x 140 voxels of 5 x 5 x 2.5 m, not bricked. Python host,
core at 76297a7.

| tier | size | witness ms (opening / under / down30) | glimpse ms |
|---|---|---|---|
| Minimal | 384 x 216 (witness), 240 x 135 (glimpse) | 210 / 210 / 173 | 8.5 / 6.1 / 1.7 |
| Low | 672 x 378, 576 x 324 | 889 / 897 / 810 | 40.8 / 30.7 / 12.2 |
| Medium | 1152 x 648 | about 2400 | |

witness's Minimal frame is some 25 to 100 times glimpse's. 2.56 times of
that is pixels (render scale 0.2 against 0.125). The rest is steps a ray and
reads a step:

- Steps a ray at Minimal, mean over the picture, the camera's leg: in cloud
  152 / 144 / 47, in a cell with cloud where the sample is clear 16.5 / 16.5
  / 9.3, jumps past empty cells 8.6 / 8.6 / 5.2, clear air 19 / 18 / 13. The
  ray on from the sea: in cloud 18 / 23 / 34, air 6.8 / 9.3 / 15.3.
- A step in cloud reads the field, the grid of the depth toward the sun and
  the cells' light, and worked out the air's light (two more reads and a
  profile, since removed below). With one of them replaced by a constant the
  frame takes: the cells' light 0.79 of the whole, the depth toward the sun
  0.79 to 0.81, the air's light 0.69 to 0.74; all three 0.33 to 0.36. Without
  the ray on from the sea, 0.79 / 0.74 / 0.55.
- The step is the lever glimpse pulls and witness does not: glimpse's step
  is at least its distance from the camera times the tangent of 0.6 degrees
  times the tier's lodStrength (3.0 at Minimal: 31 m at a kilometre), and
  witness's is 1.5 voxels (3.75 m here) at every distance. At 240 x 135 with
  one step for the whole ray: 1.5 voxels 93 / 91 / 80 ms, 3 voxels 50 / 51 /
  46, 4 voxels 40 / 40 / 37, 6 voxels 29 / 29 / 28.

## How a ray ended, before

When both the similarity-scaled and the thinned transmittance are under
lm.cutoff (3e-3) the march set `going = false` and `carry.scaled = 0`:
the ray was dropped, and nothing was added for the cloud behind.

## Minimal's sampling grain (DYCOMS)

One ray a pixel, 1,000,000-photon lighting, 16 seeds, 8-bit display levels:
a parked picture (the mean of Minimal's 8 frames) against another is 3.7 to
5.0 rms in the three views, one flying frame against another 10 to 16. The
march step moves the converged picture (against 0.5 voxels) by: 1.5 voxels
(the tier) 0.03 to 0.05 rms; 3 voxels 0.06 to 0.12; 4 voxels 0.09 to 0.17,
largest pixel 2.8; 6 voxels 0.14 to 0.27, largest 5.1; the cloud pixels'
luminance within 0.5 % at the 99th percentile throughout. The grain there is
the sea's glitter and the pixel's jitter, not the step.

All three DYCOMS views look at a smooth deck from beneath: the kindest case
for a long step. It says nothing about an edge, a tall cloud or a thin side.

## 1f83e76: each thing read once along a ray (the picture unchanged)

A ray works out its azimuth and the air's two phase functions once; J and
the air's profile are kept at the two levels the ray is between and mixed
(both are linear in height there, and a level is 250 m), so they are read
again only when the ray crosses a level; a step in cloud reads the cells'
light once, not twice; with no march toward the sun before the grid,
lm_tau_sun reads the grid without first finding where the sun's ray leaves
the box.

- Python host, Minimal: 226.5 / 231.4 / 182.1 -> 185.3 / 193.0 / 155.4 ms;
  Low: 838.7 / 874.9 / 795.0 -> 774.0 / 721.1 / 650.2. One run each, the
  runs a few minutes apart.
- Chrome, lm_screen with the guide, Minimal, opening: 382, 383 -> 346, 335.
- Picture: the mean of 16 frames, same seeds, three views: rms 8e-5 of an
  8-bit level, largest pixel 0.001. Not equal to the bit: the mix between
  two levels is the same arithmetic in another order.
- `lm_tau_sun` with near 0 used to return 0 for a point whose ray toward the
  sun leaves the box at once (a point on the box's sunward faces or outside
  it), and now reads the grid there. The march asks only at points inside
  the box, where the two differ on a set of measure zero, which is what the
  0.001 says. A caller that asks from outside the box with near 0 gets the
  grid's edge value now, not 0.
- `tint_check.mjs`: 633 modules, 0 failed. test_lightmarch, test_lightmarch_
  air, test_witness_browser, test_uniform_parity: 83 passed on this card.
  Marigold: 553 passed on the 5080 before merging (core 0f66de6).

## Chrome takes 1.7 to 2 times the Python host's time for the same march (this card)

Minimal, 384 x 216, the shader after 1f83e76:

| view | Python (lm_pixel) | Chrome screen | Chrome plain | Chrome compute (lm_pixel) |
|---|---|---|---|---|
| opening | 185 | 383 | 396 | 406 |
| under | 193 | 349 | 322 | (568, a noisy run) |
| down30 | 155 | (365, noisy) | 250 | 259 |

- The compute entry costs in Chrome what the fragment pass does, so it is
  not the fragment pass, the motion guide or the tone map.
- The two hosts write the same words (the step is 3.75 m in both; cutoff,
  air steps, grids, levels all equal) and bind textures of the same formats
  (the field r16float, the grid of the depth r16float 70 x 320 x 320, the
  cells' light rgba16float 35 x 160 x 160).
- The card is at 100 % and at its full clock (2200 MHz) for the whole of a
  Chrome sample.
- So it is the code each compiler hands the driver: Tint's SPIR-V (Chrome)
  against naga's (wgpu). Dawn's `disable_robustness` toggle: two interleaved
  pairs, the first favouring the toggle and the second showing nothing;
  inconclusive under the machine's noise.
- On the 5080 the record of the 17th
  (`benchmarking/2026-12-17-browser-lighting/results.md`) has the page's
  march within about 15 % of Python's at a 60 degree field of view. So this
  is not general.

Not chased further. What it means for the tiers: **a tier's numbers cannot
be set from Python's times; they are set from Chrome's on this card**, with
the 5080 as a check that nothing which helps here hurts there.

## 7ef1d3f, dc302ea: a step at least as long as an angle seen from the camera

`lm.lod_tan` (word 72 of the block, now 304 bytes): a step through the box
is `max(step, far * lod_tan)`, `far` the distance from the camera along the
light's way (the camera's leg, and for the ray on from the sea the leg's
length plus its own). It is glimpse's law (0.6 degrees times the tier's
lodStrength there). The samples stay jittered points of the field itself,
so a ray still sees only cloud it crosses; what changes is the noise of one
ray, and, because the light a ray returns is not linear in its optical
depth, a small bias in the light that does not average away (measured
below). `lod_degrees` / `lodDegrees` in the hosts; 0 in every tier (d95fd51
puts the word in every tier's block through `MARCH_SETTINGS`), and at 0 the
float32 pictures are the bits of 1f83e76's (DYCOMS, Minimal, three views:
means, single frames, depth), before dc302ea and after it.

**As first merged (7ef1d3f) it counted thin far cloud too deep.** A hop over
empty cells was whole steps of the length the step had at the hop's start.
With a step that grows along the ray, where the steps then fell depended on
the jitter, and the sum of extinction times step was no longer the optical
depth: in a one-dimensional copy, a 60 m slab between 2 and 6 km came out
2.1 % too deep at 1.2 degrees and 3.2 % at 1.8, and in the shader a 40 m
sheet 3 km from a camera outside the box a third too deep at 1.8. dc302ea:
`lm_hop_end` ends a hop where the march without hops would have put a step
(steps of the near length up to the distance where the angle's is longer,
then steps growing by 1 + lod_tan each, counted in closed form). The sheet's
mean depth over its exact one is then 1.0002, 1.0002, 1.0006, 0.9989,
1.0022 at 0, 0.6, 1.2, 1.8 and 3.0 degrees, and
`test_a_long_step_counts_a_thin_far_cloud_at_its_depth` holds it and fails
on 7ef1d3f. What I told Marigold of 7ef1d3f, that the depth stayed unbiased,
was wrong.

Milliseconds a frame, opening / under / down30.

Chrome, `screen` pass (what a flying frame costs), DYCOMS, timed on 7ef1d3f
(the Python host's times did not move with dc302ea):

| lodDegrees | Minimal 384 x 216 | Low 672 x 378 |
|---|---|---|
| 0 | 343 / 335 / 268 | 1351 / 1290 / 1008 |
| 0.3 | 98 / 110 / 79 | 263 / 296 / 281 |
| 0.6 | 57 / 66 / 54 | 167 / 191 / 173 |
| 1.2 | 35 / 42 / 33 | 83 / 93 / 109 |
| 1.8 | 29 / 31 / 29 | 63 / 71 / 74 |
| 0 again | 358 / 345 / 228 | 1451 / 1553 / 1046 |

Python host, dc302ea, DYCOMS (640 x 640 x 140, stored whole):

| lod_degrees | Minimal | Low |
|---|---|---|
| 0 | 184 / 179 / 148 | 707 / 706 / 660 |
| 0.3 | 54 / 59 / 53 | 146 / 163 / 183 |
| 0.6 | 31 / 35 / 37 | 84 / 95 / 108 |
| 1.2 | 18.9 / 21.5 / 23.1 | 55 / 60 / 70 |
| 1.8 | 15.0 / 16.5 / 17.8 | 41 / 45 / 51 |

Python host, dc302ea, stratified (1024 x 1024 x 300, stored as bricks):

| lod_degrees | Minimal | Low |
|---|---|---|
| 0 | 190 / 247 / 156 | 658 / 918 / 586 |
| 0.3 | 77 / 98 / 97 | 208 / 276 / 319 |
| 0.6 | 55 / 71 / 82 | 150 / 199 / 247 |
| 1.2 | 41 / 56 / 65 | 113 / 157 / 197 |
| 1.8 | 36 / 50 / 59 | 101 / 140 / 179 |

The bricked field gains half as much: at 1.2 degrees Minimal is a ninth of
its time on DYCOMS and a quarter on stratified. What is left there (the
air's steps, the hops, the ray on from the sea) is not profiled yet.

The picture after dc302ea, Minimal, 10,000,000-photon lighting, 64 seeds,
against steps of 0.5 voxel on both legs; opening / under / down30. rms and
largest pixel in 8-bit levels; "bias" is the part of the rms that more
frames would not remove (the product of the errors of two halves of the
seeds, averaged over the picture); "summed depth" is the sum over the
picture of the optical depth a ray counts, each pixel's held to 1, over the
reference's.

DYCOMS (a parked picture's grain is 5.0 / 3.7 / 4.0):

| | rms | bias | largest | summed depth |
|---|---|---|---|---|
| the tier (1.5 voxels) | 0.021 / 0.023 / 0.036 | 0.017 / 0.021 / 0.033 | 0.2 / 0.1 / 0.2 | 1.0000 / 1.0000 / 1.0000 |
| 0.3 | 0.035 / 0.040 / 0.053 | 0.029 / 0.038 / 0.047 | 0.7 / 0.2 / 0.5 | 1.0005 / 1.0000 / 1.0035 |
| 0.6 | 0.075 / 0.079 / 0.106 | 0.062 / 0.072 / 0.094 | 1.2 / 0.5 / 1.1 | 1.0008 / 1.0000 / 1.0080 |
| 1.2 | 0.191 / 0.158 / 0.248 | 0.158 / 0.143 / 0.222 | 3.2 / 1.3 / 3.1 | 1.0012 / 1.0000 / 1.0152 |
| 1.8 | 0.344 / 0.242 / 0.434 | 0.298 / 0.219 / 0.396 | 6.3 / 2.0 / 5.2 | 1.0014 / 1.0000 / 1.0201 |

Stratified (grain 5.1 / 1.2 / 4.2):

| | rms | bias | largest | summed depth |
|---|---|---|---|---|
| the tier (1.5 voxels) | 0.008 / 0.003 / 0.029 | 0.000 / 0.001 / 0.005 | 0.1 / 0.0 / 0.4 | 1.0000 / 1.0000 / 1.0004 |
| 0.3 | 0.035 / 0.017 / 0.040 | 0.003 / 0.005 / 0.008 | 8.0 / 0.5 / 1.0 | 1.0013 / 1.0003 / 1.0206 |
| 0.6 | 0.095 / 0.045 / 0.103 | 0.000 / 0.020 / 0.029 | 16.5 / 2.3 / 3.7 | 1.0021 / 1.0003 / 1.0352 |
| 1.2 | 0.255 / 0.119 / 0.269 | 0.000 / 0.068 / 0.122 | 14.1 / 4.2 / 13.4 | 1.0028 / 1.0002 / 1.0492 |
| 1.8 | 0.454 / 0.214 / 0.463 | 0.227 / 0.148 / 0.279 | 21.5 / 6.1 / 31.0 | 1.0028 / 1.0002 / 1.0546 |

- The light: through 1.8 degrees the error is under a tenth of the parked
  grain on both fields in the opening view and down30, and a fifth of it
  under stratified's deck at 1.8 (0.21 against 1.16). On DYCOMS most of it
  is bias.
- Where the cloud is, opening and under: the summed depth is within 0.3 %
  of the reference's at every angle, and the share of the picture with a
  mean depth over 0.05 moves in its fourth digit (DYCOMS opening 65.075 %
  against 65.085 to 65.107 %; stratified opening 64.071 % against 64.055 to
  64.125 %, not in order of the angle).
- down30's summed depth rises with the angle, to 2 % on DYCOMS and 5.5 % on
  stratified at 1.8 degrees, and dc302ea did not move it (stratified was
  1.02, 1.035, 1.049, 1.055 before), so it is not the hop. A guess, not
  shown: toward the horizon a ray is given up in the air, the depth is
  counted while the ray lives, and the last, long step is counted whole. The
  measure is then of where rays are given up and not of where cloud is.
  `test_a_step_by_angle_counts_thin_cloud_as_a_short_step_does` (below)
  takes the far limit out.
- Congestus's numbers were taken on 7ef1d3f and are withdrawn; it sets up on
  this card again as of 46e6900 and is next, with the side views and Utah.

## What a page is told when its job is ended

`long_job.mjs`: a bare page in the Chrome on this card makes one compute job
of a chosen length (a loop in every thread) and notes everything WebGPU
tells it.

| the job | onSubmittedWorkDone | error scopes, uncapturederror | the next submit | read back |
|---|---|---|---|---|
| 0.5 s | resolves at 0.50 s | nothing | works | every thread's result right |
| 1.5 s | resolves at 1.49 s | nothing | works | right |
| 3 s asked | **resolves at 2.06 s** | nothing | `device.lost` resolves: reason "unknown", "vkQueueSubmit failed with VK_ERROR_DEVICE_LOST"; `mapAsync` rejects "[Device] is lost." | nothing can be read |

So the job that is ended tells the page nothing: its promise resolves, no
error scope holds anything, no uncapturederror fires. The page learns at its
next submit, through `device.lost`, which the app already watches
(`watchDevice` in gpu.js: it stops the frame loop and shows "The GPU device
was lost"). A program that submits a long job and then only waits on
onSubmittedWorkDone is told it finished.

It is not always even that. Congestus under witness in this Chrome from the
tree before 46e6900 (the majorant grid one job of 2.0 s), six loads, a
reset in the kernel's log during each. Two ended in the app's "The GPU
device was lost" (device.lost: unknown, VK_ERROR_DEVICE_LOST). Two more
never came up in 7 and 10 minutes, watched by a check that could not have
seen that message; probably the same, not seen. Two came up and drew, the
frame at Minimal 235 and 249 ms where the grid built in short submits
gives 111 and 117 ms. In the second of those `device.lost` was checked
after the frames and had not resolved (the first was not checked). I do
not know what those two pages held: the grid could not be read back in a
load that came up (the four tries at it were the four that did not come
up). A job that runs right at the limit can evidently be reset without
the context being marked, and what it wrote is then anyone's guess. I first
reported this to Marigold and Kestrel as "the page carries on, told
nothing", from the first such load alone; that is one outcome of two.

What follows for the hosts: nothing on the page can vouch for a job that
ran near 2 s, so no job may come near it; and `chrome_sample.mjs` now
refuses a device that is lost when its frames are done (its load check did
not see the app's failure, whose `#loading` is hidden by then). A check
that would catch the unmarked case is a count written by a build's last
pass and read by the host; not built.

## 46e6900: the majorant grid in submits a weak card finishes

`BrickBuilder.build` put its five passes over every brick in one submit:
2.0 s for congestus's 25.4 million bricks on this card, which lost the
device six times of six in Python. Each pass now goes in submits of at most
`SUBMIT_READS` = 2^29 reads of the field or the grid (a brick of 4 voxels
reads 216 in the first pass, so a submit is at most 2^21 bricks, one
dispatch), the bricks of a dispatch counted from `BrParams.first` (the
block's spare word; still 48 bytes). Both hosts; still submitted and not
waited for.

- The grid is the same to the bit however it is cut: built with each pass
  whole and with each pass in submits of 64 bricks, tiled and open, stored
  whole and as bricks, and held to the path tracer's numpy
  (`test_the_majorant_grid_is_the_same_in_one_submit_or_many`); the page's
  the same in `tools/witness_parity.mjs`.
- Congestus on this card, Python: 65 submits, the longest 0.26 s, 2.9 s in
  all, no reset. Chrome: it loads, and Minimal's `screen` pass at 384 x 216
  from the opening view is 111 and 117 ms (two loads).

## e3886c6, fa98d91: a whole number wrapped by a float's quotient

`br_wrap_index` (bricks.wgsl), `lb_wrap_index` (lightbake.wgsl) and
`pt_stored` (pathtrace.wgsl) wrapped a cell's or a brick's index into a
tiled field's period as x - n floor(x / n) in float32, with the note that
it was exact at these sizes. It is not: a float's quotient may be 2.5 ulp
off in WGSL, and at whole multiples of some n the result is n, a place past
the grid, and not 0. `wrap_probe.py` on the card, x from -256 to 767 and n
to 512:

- the RTX 5080 (driver 620.73.04): wrong for 71 of the 512 n; x = n itself
  is wrong for n = 33, 37, 41, 47, 55, 66, 74, 75, 82, 94, 107, 109, 110,
  115, 121, 132, 139, 148, 150, 159, 164, 188, 214, 218, 220, 227, 230, 235,
  242, 245, 255, 264, 278, 296, 300, 318, 328, 376, 427, 428, 436, 440, 454,
  460, 470, 477, 484, 490, 495, 497, 510; other n only at negative
  multiples some periods out (7, 13, 14, 15, 26, 28, 30, 56, 60, ...);
- this Radeon under RADV (Mesa 26.2.8): wrong for 137 of the 512 n, each at
  every positive multiple: 3, 6, 7, 12, 13, 14, 15, 24, 26, 28, 30, 37, 41,
  45, 47, 48, 51, 52, 55, 56, 60, 61, 63, 74, 82, 83, 90, 91, 94, 96, 97,
  102, 104, 107, 109, 110, 112, 115, 119, 120, 121, 122, 123, 126, ...

What it broke in a tiled field that many cells, bricks or air columns
across: the majorant grid's reach at the period's wall; in the bake, a
photon across the +x or +y wall was put in a cell past the grid, and its
periods were counted by the same quotient, so its position was not moved;
the air grid's tally at the wall; in the tracer, the brick read at the
wall. Under a uniform sky a tiled box 37 by 13 cells had its mean flux off
1.1 % on the 5080 and 6 % on the Radeon, and the cells by the wall by tens
of per cent (6 cells across on the Radeon: the first column 0.64 of its
due).

The fix: a result a period off is put back (exact for |x| under 2^23
whatever the quotient's rounding), and the bake counts the periods from the
wrapped cell in whole numbers. Where the quotient was exact nothing changes.
`tests/renderer/test_integer_wrap.py` holds the three functions to numpy on
the card, and `test_the_sky_is_even_across_a_tiled_box_37_cells_wide` the
bake; both fail on the old shaders on both cards. On the Radeon the old
shaders also failed `test_the_majorants_are_numpys[True]`,
`test_a_uniform_sky_gives_2pi_everywhere[True]` and two tiled cases of
`test_witness_through_bricks_is_witness`.

Which earlier results could carry it. Widths of the nine tiled demos
(congestus, dycoms, marine-congestus-coarse, rce-dales, rce-sam, rce,
stratified, utah-convection-coarse, utah-convection): cells of the bake and
bricks of the tracer across, both of 4 voxels, 512, 160, 256, 126, 120,
135, 256, 128, 512; the air grid's columns across (the period over 1000 m)
20, 3, 20, 101, 96, 108, 102, 51, 51. TWP-ICE is open; its air grid's width
depends on the margin and was not checked.

- Made on the 5080 (every shipped lighting and every tracer picture, by
  Marigold's account): none of those widths is wrong at x = n or anywhere
  from -33 to n + 33, which is as far as the bake's walk and the grid's
  reach go, so the lightings' cells and majorants are clean. Further out
  the 5080 has 120 and 126 wrong from 3 periods to the -x or -y side
  (x = -360, -378, ...), and 51 and 102 from 7 periods (-357, -714), the
  rest nowhere within 200,000. The tracer's grid is endless along x and y,
  so a tracer path of rce-sam or rce-dales three or more periods (288 and
  302 km) to the -x or -y side read a brick past the grid: not measured in
  a picture. The air grid's tally follows a photon's stretch through the
  air unwrapped, so Utah's at 357 km and stratified's at 714 km to that
  side could be touched; a stretch that long is rare and I have not counted
  them.
- Made on this Radeon, mine: the bake's cells of rce-sam and rce-dales
  would be wrong (not baked here). The air grids of DYCOMS (3 across) and
  stratified (102) are in RADV's list, so the two lightings behind this
  file's DYCOMS and stratified numbers had their air grid's tally wrong at
  the wall. Every number here is one march against another under the same
  lighting, or a time, so none is withdrawn for it; the lightings are baked
  again before the tier block.

## The standing check on where cloud is (de4011e)

`test_a_step_by_angle_counts_thin_cloud_as_a_short_step_does`: thin cloud
kilometres from the camera past empty cells, thinner than a step by the
angle is long, with no air and no ray given up, so nothing but the steps is
measured. Eleven fields (a sheet, a column, a layer, a lattice of columns;
open and tiled; even and uneven levels; stored whole and as bricks; the
camera inside the box and outside it) at 0.3, 0.6, 1.2 and 1.8 degrees.
Over a 128 x 128 picture and 16 seeds the mean optical depth is the one at
0 degrees within 4 standard errors of the difference, the standard error
from the scatter of the seeds' own means (0.01 to 0.2 % of the depth). With
7ef1d3f's hop put back 38 of the 44 fail, by 0.1 to 13 % of the depth; with
dc302ea's all 44 pass on both cards.

## The ray's end: closed, at a share of what its leg began with

Before, a ray in cloud was dropped when both of its carried weights were
under 3e-3 (`lm.cutoff`): what it would still have gathered was lost. Now
it is closed (`lm.close_at`, 3e-3, `CLOSE_AT` in both hosts): at the stop
it takes the light at that point as the even and first terms already
define it there, times what it carries over the extinction there, which is
the march's own limit in a uniform medium. The share is of what the leg
began with: the ray on from the sea begins with a facet's few per cent, and
an absolute 3e-3 closes it just under the cloud's skin, where the cloud
beyond is nothing like that point.

Minimal, 32 seeds (the same for every arm), DYCOMS and stratified on the
lightings baked again, against the same shader closed at 1e-6; rms in
8-bit levels at opening / under / down30 (the sea under the deck), the
cloud's summed light, and the share of all pixels over 2 % off. Minimal's
grain is 5.0 / 3.7 / 4.1 (DYCOMS) and 5.1 / 1.2 / 4.2 (stratified).

| DYCOMS | rms | cloud's sum | pixels over 2 % off |
|---|---|---|---|
| dropped at 3e-3 (before) | 0.189 / 0.207 / 0.214 | 0.9992 / 0.9984 / 0.9966 | 0 / 0.2 / 3.1 % |
| closed, absolute 3e-3 | 0.093 / 0.170 / 0.252 | 1.0001 / 1.0003 / 0.9999 | 0 / 3.2 / 11.0 % |
| closed, relative 3e-3 (now) | 0.041 / 0.043 / 0.007 | 1.0001 / 1.0003 / 0.9999 | 0 / 0 / 0 |
| closed, relative 0.01 | 0.085 / 0.093 / 0.034 | 1.0000 / 1.0006 / 0.9995 | 0 / 0 / 0 |
| closed, relative 0.03 | 0.402 / 0.350 / 0.096 | 1.0003 / 1.0028 / 0.9984 | 4.9 / 4.1 / 0 % |
| closed, relative 0.1 | 1.17 / 1.24 / 0.35 | 0.9950 / 1.0060 / 0.9944 | 27 / 29 / 12 % |

| stratified | rms | largest |
|---|---|---|
| dropped at 3e-3 (before) | 0.006 / 0.010 / 0.013 | 0.2 / 0.2 / 1.0 |
| closed, absolute 3e-3 | 0.004 / 0.005 / 0.009 | 0.2 / 0.2 / 0.6 |
| closed, relative 3e-3 (now) | 0.003 / 0.003 / 0.006 | 0.2 / 0.2 / 0.5 |
| closed, relative 0.01 | 0.014 / 0.011 / 0.043 | 0.6 / 0.7 / 4.6 |
| closed, relative 0.03 | 0.063 / 0.056 / 0.149 | 4.2 / 1.9 / 18.6 |

What it costs, this card, the Python host, ms a frame at opening / under /
down30, dropped timed before and after the others (it came back within
1 %):

| | DYCOMS Minimal | DYCOMS Low | stratified Minimal | stratified Low |
|---|---|---|---|---|
| dropped (before) | 184 / 184 / 150 | 707 / 718 / 651 | 191 / 243 / 154 | 655 / 887 / 583 |
| closed, relative 3e-3 | 187 / 190 / 158 | 720 / 742 / 686 | 215 / 271 / 178 | 731 / 991 / 667 |
| closed, relative 0.01 | 166 / 169 / 141 | 633 / 663 / 601 | 192 / 258 / 160 | 659 / 935 / 599 |
| closed, relative 0.03 | 143 / 146 / 123 | 537 / 569 / 514 | 168 / 239 / 144 | 571 / 854 / 516 |

So as built (3e-3 for every tier) the frame is 2 to 5 % dearer on DYCOMS
and 12 to 16 % on stratified: the ray on from the sea goes deeper than
the absolute stop let it. Closed at 0.01 it is 6 to 10 % cheaper than
before on DYCOMS and within 1 to 6 % on stratified, and still nearer the
1e-6 march than dropping was on DYCOMS. A share per tier is the next
commit; not done.

## A closed ray's depth is counted to where it was closed

A ray's `depth` was counted to the end of the step that took it under its
share. A step by `lod_degrees` is long, and a ray the air has all but
spent is closed by its first step in cloud, so the depth of rays that are
given up rose with the angle. This, not the far limit, was the rise in
down30's summed depth. A thick slab or deck that ends every ray, the
picture's mean depth over its own at 0 degrees, at 0.3 / 0.6 / 1.2 / 1.8:

| | before | now (`lm_past`) |
|---|---|---|
| a slab, open, from outside | 1.012 / 1.032 / 1.037 / 1.033 | 1.00000 at all four |
| a deck, tiled, from under it | 1.009 / 1.021 / 1.044 / 1.063 | 1.00000 |
| the same in air | 1.010 / 1.023 / 1.049 / 1.069 | 1.00000 |
| a deck 20 to 100 km off in haze | 1.20 / 1.44 / 2.02 / 2.60 | 1.0001 / 1.0003 / 1.0011 / 1.0018 |

The picture's mean light in the same cases moved by 0.0002 to 1.5 % with
the angle, before and now alike: that is the long step's lighting, not
this. `test_a_closed_ray_has_crossed_the_same_cloud_at_every_angle` holds
the four.

The real demos with this in (Minimal, 64 seeds, against the same march at
steps of half a voxel): the picture's optical depth over the reference's,
each pixel's capped at 1, at 0.3 / 0.6 / 1.2 / 1.8 degrees.

| | before | now |
|---|---|---|
| DYCOMS, opening | 1.0005 / 1.0008 / 1.0012 / 1.0014 | 1.0000 / 1.0000 / 0.9999 / 0.9999 |
| DYCOMS, under | 1.0000 at all four | 1.0000 at all four |
| DYCOMS, down30 | 1.0035 / 1.0080 / 1.0152 / 1.0201 | 0.9997 / 0.9993 / 0.9985 / 0.9978 |
| stratified, opening | 1.0013 / 1.0021 / 1.0028 / 1.0028 | 1.0000 / 0.9999 / 0.9996 / 0.9990 |
| stratified, under | 1.0003 / 1.0003 / 1.0002 / 1.0002 | 1.0000 / 1.0000 / 0.9999 / 0.9999 |
| stratified, down30 | 1.0206 / 1.0352 / 1.0492 / 1.0546 | 0.9997 / 0.9998 / 0.9975 / 0.9961 |

The rise is gone. In its place the depth falls with the angle, by 0.03 to
0.4 % in down30 and a tenth of that elsewhere. down30's cover (the share of
pixels whose mean depth is over 0.05), at 0 / 0.3 / 0.6 / 1.2 / 1.8 degrees:
DYCOMS 6.715 / 6.708 / 6.705 / 6.692 / 6.691 % (before: 6.717 / 6.729 /
6.746 / 6.737 / 6.742), stratified 4.180 / 4.180 / 4.178 / 4.179 / 4.168 %
(before: 4.181 / 4.215 / 4.232 / 4.240 / 4.239). Pixels on the other side of
0.05 from the reference: 0.03 % of the picture or fewer in both, where
stratified had 0.07 %.

Where the fall comes from is not measured. My reading of it: a ray that is
closed has the depth at which it was closed, one that leaves the cloud
first has its estimate of what it crossed, so a ray's depth is the smaller
of an estimate and a fixed number, and the mean of that is under the
smaller of the two means, by more the noisier the estimate; a longer step
is a noisier one. If that is it, the fall sits in the pixels whose depth is
near the depth at which their rays are closed. Not checked.

The closure moves brightness only: a closed ray was opaque before and is
opaque now. So it is on the tuned side of Thomas's line. The depth is on
the exact side, and has the test above.

Checked for both by me: test_lightmarch.py, test_lightmarch_air.py,
test_witness_js.py, test_uniform_parity.py and lint on this card. By
Marigold on the 5080, on the trial merge of e6fd68f and 7196fb3 over core
319a72c: the renderer, app, lint and library suites 1197 passed, 25
skipped, the 8 soar goldens that were failing before still failing
(test_witness_browser among the passes); tint_check 633 modules, none
failed; tests/ui 121 passed. Merged as core 68bb3d3.

## 7196fb3: the share at which a ray is closed is a tier's setting

`closeAt` in each tier's `witness` block, 3e-3 in all five for now, read by
the march's settings (`MARCH_SETTINGS`) and written into a still's
metadata as `close_at`. `tier_profile.py` and `tier_error.py` take a tier's
`lodDegrees` and `closeAt` from the tier unless an arm sets them. No
picture moves: the number is the one the hosts had. tests/app and
tests/lint: 556 passed, 1 skipped (no card needed).

## The closure at High on the 5080

One picture of each real demo before and after e6fd68f, as asked: High's
settings at 1920 x 1080 on the 5080, 64 seeds, against the same march
closed at 1e-6. Rms in 8-bit levels, opening / under / down30.

| | the ray dropped (before) | closed at 3e-3 (now) |
|---|---|---|
| DYCOMS | 0.195 / 0.219 / 0.234 | 0.043 / 0.045 / 0.008 |
| stratified | 0.006 / 0.010 / 0.014 | 0.005 / 0.005 / 0.009 |

DYCOMS's cloud summed over the reference's: 0.9992 / 0.9984 / 0.9966
before, 1.0001 / 1.0003 / 0.9999 now; 4.2 % of down30's pixels were over
2 % off, none now. One frame's grain there is 1.6 to 2.3 levels. The same
as Minimal on the Radeon showed (0.189 / 0.207 / 0.214 against 0.041 /
0.043 / 0.007).

## The frame in bands

A witness sample's march was one job on the card, whatever it took. It now
goes as bands, each a submit of its own (`web/soar/bands.js`,
`renderer.js`), so that no job is longer than a band: 0.25 s is aimed at,
an eighth of what a driver allows. The picture is the one drawn whole, to
the byte: `test_the_bands_of_a_picture_are_the_picture` draws lm_screen as
a frame does, whole and in bands of 1, 3 and 5 pairs of rows, in Chrome,
and compares the sample and the motion guide (three fields, their eight
views; the 5080).

**A band is not a strip.** Its pairs of rows are spread evenly over the
picture (their numbers with the bits reversed), because a march's cost sits
where the cloud is. DYCOMS at High, 1920 x 1080, 16 bands, each timed alone
on the 5080: the dearest band over the mean band was 2.85 (opening) and
4.68 (down30) for strips of neighbouring rows, 1.15 and 1.52 spread. With
strips, a band's time says little of the next band's, and a band sized
from the picture's mean can be several times its budget; DYCOMS fills the
view, and a field with sky above it is worse.

**How much a band holds** comes from what a pixel of the marches before
cost with the same settings and grid (the sample's time on the queue over
its pixels; the dearest is kept and let go by 2 % a march, so a turn to
clear sky and back does not size the bands for sky). With none before, the
cost is found first, off the frame: bands from 2048 pixels, each waited for
and the next up to four times it, until one has taken a quarter of the
budget or the picture is drawn. A live frame is not drawn meanwhile
(`drawFrame` resolves false, as it does for a pipeline still compiling); an
offline render waits. On the 5080 that search is five or six bands and
tens of milliseconds.

**The margin.** A band is sized to take 0.25 s at the cost that is kept,
and a driver allows 2 s, so a band's pixels may turn out 8 times dearer
than that cost before a job is ended. Two things take from the 8:

- The bands of one picture are not equal. The dearest over the mean was
  1.03 to 1.85 (the Radeon and the 5080, the tables here), which leaves 4.3
  at the worst seen.
- The cost that is kept falls by 2 % a march while the view is cheaper
  than it: to a half after 34 marches of such a view, to an eighth after
  103.

A view reached by turning is measured on the way, a frame at a time, and
each frame's cost is kept at once where it is the dearer. What is not
covered is a view more than 4 to 8 times dearer than the cost kept, reached
in one frame: a cut to a dear view from a cheap one that has been on the
screen for a hundred frames or more, or from one that much cheaper than
anything drawn with the same settings.

**What a band costs a fast card.** A band has a time of its own, whatever
its size. The sample in one pass and all its bands submitted at once (ms,
headless Chrome, the 5080, DYCOMS opening):

| | whole | 6 or 16 bands | 54 or 135 | 540 |
|---|---|---|---|---|
| High, 1920 x 1080, strips | 62 | 91 | 152 | 535 |
| High, spread | 62 | 113 | 258 | 552 |
| Minimal, 384 x 216, strips | 5.3 | 7.5 | 41 | |
| Minimal, spread | 5.3 | 12.8 | 53 | |

So 1 to 3 ms a band at High's settings, and spread bands dearer than strips
by the draws they are made of. A first design drew a frame with nothing
measured in bands of 2048 pixels: 0.55 s for a 62 ms frame. That is why
the cost is searched for instead. A 64-ray witness still at 1280 x 720
(Max's march, whose sample is a quarter of a second there): 17.1 s before;
22.6 s with a budget of 0.1 s; 18.7 s at 0.25 s; 17.0 s with a budget no
sample reaches, the search alone. A band costs some 25 ms at those
settings, so what bands add is that over the budget, on a card that needs
none. 0.25 s is the Python host's `SUBMIT_BUDGET_S`.

A flight on the 5080 (tools/witness_flight.mjs, DYCOMS, High, headless):
witness comes up, both stills are saved, and the sample alone is 62.4 ms
where it was 62.2.

For the still: `drawFrame` takes `onBand({ done, total })`, in rows of the
sample being drawn, and `signal`, an AbortSignal, whose reason it rejects
with before the next band or sample; a stopped sample is not averaged in.
Both are an offline render's and refused otherwise.

Not done, not checked:

- The exposure meter's pass is still one job, of 64 x 36 pixels at the
  tier's march: some 14 ms on the Radeon at High's march, by the 6
  microseconds a pixel above, not timed by itself. Glimpse's frame is not
  in bands.
- A view many times dearer than the cost kept, reached in one frame, on a
  card whose whole frame is over 2 s ("The margin", above).
- One pair of rows is the least a band holds. At 3840 wide that is 7680
  pixels.
- With my headless Chromium (149, on the 5080)
  `test_a_light_from_a_file_is_drawn_the_same[tiled, uneven levels, ...]`
  fails with and without this change: the sea picture from a light read
  from a file is 2.9e-6 of the largest value off Python's in 0.19 % of
  pixels, where the test allows 1e-6. The other 17 pass.
- tests/ui on the draft's demo set with the bands (c2c9885, the 5080):
  121 passed in 330 s, where Marigold's run before them took 326 s.

### On the Radeon

`band_flight.mjs` draws frames as the live loop does (`drawFrame`, nothing
waited for inside a frame), into a target of 1920 x 1080 at the tier's
render scale, the queue waited for between frames. DYCOMS, headless Chrome
on the Radeon.

| tier | picture | before: one job | now | submits a frame |
|---|---|---|---|---|
| Minimal | 384 x 216 | 353 ms (349 to 397) | 375 ms (354 to 450) | 2 or 3 |
| Low | 672 x 378 | 1409 ms (1364 to 1604) | 1440 ms (1414 to 1519) | 6 or 7 |
| Medium | 1152 x 648 | **ended by the driver at 2.0 s, both frames** | 3.5 and 3.7 s | 20 |
| High | 1920 x 1080 | | 8.5 and 8.9 s | 54 |
| a still, 640 x 360, 2 samples of Max's march | | | 7.7 s | 32 in all |

Minimal and Low: the median of 12 frames, two runs of each in turn, "one
job" being the same code with a budget no frame reaches. Medium before is
the renderer at 8edbacd: each frame "took" 2.035 and 2.047 s, the kernel
logged a `ring gfx_0.0.0 timeout` for each, the device was not lost that
time, and the page had a picture from a job that was ended, with no error.
With bands no job was ended at any tier (the kernel's log), and the still's
mean is 128 of 255, not black.

So bands cost this card 2 to 6 % at the tiers it can fly, inside its drift
of 8 to 15 %, though of one sign.

Spread against strips, each band fenced (`chrome_sample.mjs --passes
bands`), the dearest band over the mean band:

| | bands | spread | strips |
|---|---|---|---|
| Minimal, opening | 6 | 1.11 | 3.02 |
| Minimal, down30 | 6 | 1.37 | 3.46 |
| Low, opening | 7 | 1.23 | 3.81 |
| Low, opening | 19 | 1.81 | 4.51 |
| Low, down30 | 7 | 1.38 | 4.02 |
| Low, down30 | 19 | 1.74 | 6.84 |

Low's opening view in 7 strips of 196 ms on average has one of 746 ms. A
strip sized to a quarter second from the picture's mean can be 1.7 s. All
the bands submitted at once take what the picture takes whole, spread or
strips (Minimal 357 to 364 against 346 ms; Low 1394 to 1442 against 1565,
1049 to 1066 against 1074): on this card a band's own cost is not seen.

`test_the_bands_of_a_picture_are_the_picture` passes in this Chrome too.

One thing the flight showed about the cost that is kept: it is a pixel's,
and a pixel of a small picture is dearer (a frame has a cost of its own).
The app's own window in that run was 320 x 180, 64 x 36 at Minimal, and
its 6.9 microseconds a pixel was carried to 384 x 216, where a pixel is
4.3: three submits where two would do. The error is on the side of more
bands, and goes by 2 % a march.

## The grid's fill asked for all the rest in one slab (6b4fdb9)

The first Medium flight on the Radeon lost the device before a frame was
drawn, in the fill of the grid of the depth toward the sun, which Medium
takes at full resolution (DYCOMS: 640 planes of 640 x 140; Minimal and Low
have it at half).

`tauSlabPlanes` sizes a slab of the page's fill to 12 ms of its own time,
and where a plan of 8 s for the whole is given, to no fewer planes than
keep it. Where no slabs can keep it, it asked for all the rest in one. On
this card a plane is 23 ms in Chrome, 14.7 s for the grid. Each job's time
on the card (`onSubmittedWorkDone` after every submit), ms:

    before  60, 2005, 23, 2025, 24, 2024, then 25 of 21 to 27, 2, 119
    now     59, 89, then 73 of 189 to 282, 2, 160

Before: one plane, then 204 planes (what the slab's buffer holds), ended by
the driver at 2 s; the 2 s read as that slab's cost made the next slab one
plane, whose 23 ms made the one after 204 again. Three jobs ended, three
kernel timeouts, 612 of the 640 planes never written, no error, and the
page drew with that grid. The run before it lost the device at the same
place. It has been so since 80f460c (the 17th) for any step up to a tier
with the full grid on a card that cannot fill it in 8 s.

Now a slab is at most a quarter second of its own time and at most four
times the slab before, whatever the plan: 75 slabs, the longest 0.28 s,
17.7 s, none ended. The fill on such a card runs past
`GRID_FILL_DEADLINE_S`, which nothing reads (Kestrel checked loop.js: it
asks only whether a fill is under way).

- The Python host's fill has no plan and was never wrong this way (its
  slabs go from the last one's time to 0.25 s). It has no limit on a
  slab's growth either: one cheap plane first, and the next slab is as
  many planes as a quarter second of those. Not changed, not seen to fail
  (congestus on this card: longest 0.375 s).
- For the read-back of what a picture rests on: a mark written by the
  fill's last slab would not have caught this. The slabs that were ended
  were in the middle, and the last 25 were written.
- The even term after the fill is one job: 0.12 to 0.16 s here.

## The step by angle in Chrome on the Radeon, four fields (2026-12-19)

`chrome_sample.mjs --sweep`, screen pass, 1920 x 1080 window, each tier's own
march with only `lodDegrees` changed, 10 M-photon lights. Milliseconds a
sample, views opening / under / down30 (congestus also the side views s2 and
s4). Run to run this card moves 8 to 15 %. No job was ended by the driver.

| field, tier | 0 | 0.3 | 0.6 | 1.2 | 1.8 degrees |
|---|---|---|---|---|---|
| DYCOMS, Minimal 384 x 216 | 347/346/255 | 102/130/90 | 59/69/60 | 34/38/36 | 25/29/28 |
| DYCOMS, Low 672 x 378 | 1354-1475/1339-1373/1061-1077 | 276/316/318 | 167/175/187 | 94/103/107 | 73/77/81 |
| stratified, Minimal | 316/398/246 | 126/159/157 | 90/114/129 | 66/86/102 | 57/76/91 |
| stratified, Low | | 345/445/504 | 245/324/392 | 178/242/304 | 156/214/271 |
| congestus, Minimal (grid /4) | 122/320/232/270/336 | 98/198/172/188/200 | 74/153/148/147/138 | 55/111/125/110/95 | 47/91/110/93/79 |
| congestus, Low (grid /2) | | 180/741/881/829/688 | 136/681/725/636/504 | 107/499/584/480/384 | 93/433/506/347/333 |
| Utah, Minimal (grid /4) | | 216/297/343 | 163/252/296 | 128/183/247 | 112/158/212 |
| Utah, Low (grid /2) | | 528/647/768 | 394/486/622 | 311/379/486 | 273/330/421 |

The largest saving over angle 0 is DYCOMS's at Low: 5.4, 8.8, 15.6 and 20.1
times at the four angles. On the three bricked fields it is 2 to 4 times at
1.8 degrees. `closeAt` 0.01 in place of 3e-3 with the step on is within 5 %
of these everywhere, so the closing share stays 3e-3 in every tier.

### What a ray's steps are at Minimal and 1.8 degrees

`tier_profile.py --variant count_cam` and `count_on`, mean steps a ray,
camera's leg plus the ray on from the sea, three views:

| field | in cloud | clear, in a cell with cloud | hops | air |
|---|---|---|---|---|
| DYCOMS | 6.4 to 10.7 | 0.7 to 1.0 | 2.6 to 3.5 | 18 to 20 |
| stratified (bricked) | 2.0 to 4.3 | 1.2 to 2.1 | 13 to 14 | 81 to 84 |
| congestus (bricked) | 1.8 to 3.9 | 1.3 to 1.9 | 21 to 27 | 34 to 45 |

On the bricked fields what is left is the air between clouds, not the cloud.
`air_dtau` 0.2 in place of 0.05 takes 15 % of stratified's air steps (81 to
69) and none of congestus's in the opening view, for 0.04 to 0.08 levels rms
of the picture; 0.4 takes no more. `air_dz` 1000 m in place of 250 costs
0.07 to 0.38 levels rms (not timed). So the air's steps are bound mostly by
where the hops end and by `air_dz`, not by the optical depth. Not done:
which, and whether a stretch of several hops can be one air segment.

The count variants on Utah lost the device twice (02:08, a compute march in
one submit over 2 s). That is the profiling tool: the page's compute march
(`lightmarch.js` `render`) is called by the parity tools only, and a still
in the app is the screen pass in bands.

## A long step's far cloud is fainter in the mean, and its depth lower

Two measures fell with the angle: `depth_sum`, by 0.03 to 0.4 %, and the
mean opacity (the mean over frames of 1 - exp(-depth)), by up to 0.035 at
1.8 degrees on congestus. They are one thing.

A ray's depth is counted to where the ray is closed, and what a frame shows
through a step is exp of minus the step's depth. With one read of the cloud
for a step hundreds of metres long, a frame's far cloud is all there or all
gone. The mean over frames of the depth is right, but the mean of the depth
capped at the closing point is less than the cap of the mean, and the mean
of exp(-depth) is more than exp of minus the mean. Both are the same
inequality, and both grow with the step.

What shows it (`tier_error.py`, Minimal, against 0.5-voxel steps):

- Closed at 1e-6 in place of 3e-3, `depth_sum` does not fall: stratified
  down30 at 0.6 / 1.2 / 1.8 degrees is 0.9998 / 0.9975 / 0.9961 at 3e-3 and
  1.0028 / 1.0032 / 1.0033 at 1e-6.
- By class of the reference's depth (32 seeds, 1.8 degrees, the arm's summed
  depth over the reference's): congestus opening 1.012 / 1.005 / 1.002 /
  1.002 / 0.997 in the classes under 0.05, to 0.5, to 2, to 5 and over 5;
  congestus down30, whose cloud is all far and behind much air, 0.53 / 0.61
  / 0.56 / 0.58 / 0.95; stratified down30 0.90 / 0.95 / 0.96 / 0.94 / 0.97;
  DYCOMS down30 0.44 / 0.75 / 0.80 / 0.98 / 1.000. In the down30 views the
  classes under 5 are 0.2 to 2 % of the picture each and 93 to 96 % of it is
  clear.
- The arms closed at 1e-6 read high at the horizon of the two tiled fields
  (DYCOMS down30, the rows at the horizon: 11.7 against the reference's
  9.1). Not explained; the suspicion is the reference's own end thousands of
  km out (`lm_ray`'s float32 break), not shown.

No edge moves: the mean depth where the ray is not closed is the
reference's, and `cover` (the mean depth over 0.05) moves by what a skewed
mean of 32 frames moves it.

Glimpse has the same law and one point a step, so it has the same fade at
the same angle; it has no read-out in the Python host to put a number on.

### The cure: a long step reads the cloud at two points

A step by the angle at least twice the near step reads the cloud at up to
`LM_LONG_READS` points (2), each 1 / reads of the step on from the last and
wrapped within the step, and uses their mean; the light is read once, at
the first read in cloud. It reads the field more and infers nothing.

The first form of it was wrong, and the tests that hold thin cloud's depth
said so (11 failed). It took a step only when the step's own point was in
cloud and hopped otherwise, so the reads of a hopped step that lay in cloud
were never taken, while the steps taken averaged in their empty part. On
the 40 m sheet 3 km off, exact depth 0.4, at 1.8 degrees: 0.4000 with one
read, 0.3889 with two, 0.3519 with four. The numbers for that form are
withdrawn. As committed, a step is taken if any of its reads is in cloud,
and a hop is shorter by the furthest a read lies from a step's first, for
the longest step it passes, so no hopped step has a read outside the cells
known empty; a read inside cells already found empty is not made. The
sheet then reads 0.3996 with two and 0.4000 with four, and one frame's
spread over the rays, as a share of the sheet's depth, is 0.56 / 0.18 /
0.10 with one / two / four reads
(`test_a_long_step_reads_a_thin_cloud_at_several_points`, which holds the
depth at 1, 2 and 4 reads and fails with the reads taken out).

Congestus, Minimal, 32 seeds, against 0.5-voxel steps. Mean opacity:

| view | reference | 1.2, one | 1.2, two | 1.2, four | 1.8, one | 1.8, two | 1.8, four |
|---|---|---|---|---|---|---|---|
| opening | 0.4367 | 0.4271 | 0.4345 | 0.4363 | 0.4180 | 0.4314 | 0.4356 |
| down30 | 0.0642 | 0.0604 | 0.0621 | 0.0631 | 0.0591 | 0.0613 | 0.0626 |
| s4 | 0.5368 | 0.5154 | 0.5284 | 0.5338 | 0.5018 | 0.5222 | 0.5313 |

With two reads `depth_sum` is 0.9997 to 0.9998 (opening), 0.9984 to 0.9989
(s4) and 0.987 to 0.991 (down30); `cover` is 0.5133 against 0.5141
(opening, 1.8), 0.6140 against 0.6168 (s4) and 0.0682 against 0.0692
(down30). The rms against the reference is 0.45 to 0.83 levels at 1.2
degrees and 0.55 to 1.34 at 1.8.

Chrome on the Radeon, Minimal, ms a sample, three frozen trees one after
another in one sitting, two reads and four over one read, the range over
opening / under / down30 at 1.2 and 1.8 degrees:

| field | two | four | one read, 1.8 | two reads, 1.8 |
|---|---|---|---|---|
| DYCOMS | 1.26 to 1.43 | 1.65 to 2.29 | 26 / 29 / 28 | 36 / 39 / 35 |
| stratified | 0.96 to 0.99 | 1.05 to 1.16 | 57 / 76 / 90 | 55 / 73 / 87 |
| congestus | 1.03 to 1.22 | 1.13 to 1.45 | 47 / 93 / 109 | 56 / 98 / 112 |
| Utah | 0.99 to 1.05 | 1.09 to 1.20 | 101 / 143 / 164 | 103 / 147 / 162 |

DYCOMS pays because its rays spend their steps in cloud; the others spend
them in hops and air. On the 5080 the page's sample at Minimal is at its
2 ms floor with either; congestus at Low, under, is 5.4 against 9.4 ms at
1.2 degrees and 4.3 against 6.4 at 1.8.

With the angle 0 no step is long. Held against the old shader in raw float
(`tier_error.py --save`, the tier's own settings, Minimal and Low, three
views, 2 seeds): DYCOMS is the same to the bit; on congestus, stratified
and Utah up to 0.3 %, 1.2 % and 0.35 % of the values differ, by at most
5e-4 of the value, on the Radeon and on the 5080 alike. The same values
differ, by the same amounts, under a shader whose path at angle 0 is the
old one statement for statement (the reads in a branch of their own that
angle 0 never enters), and under five other arrangements; the old shader
gives its own bits again when run twice, and with smaller edits (the
sample point a variable, the density read moved, a branch on the angle).
So it is the compilation, of a march that hops, and not a different
computation; which expression is not found. With the ray all but never
closed (closeAt 1e-9, congestus) the same share of values differs, the
radiance by at most 1.2e-5 of the value in place of 5e-4, the depth still
by up to 2.7e-4 in a few rays: the closure made a small difference large,
and is not where it starts. A few rays take a step or a hop differently;
the rest are the same to the bit. One arrangement of the test
for the box's end moved DYCOMS too and is not the one kept.

Checked with two reads: `tests/renderer/test_lightmarch.py`,
`test_lightmarch_air.py` and `test_witness_browser.py` with a Chrome
required, 94 passed on the Radeon and 94 on the 5080; `tint_check` 633
modules on both; `tests/app` and `tests/lint` 602 passed, 1 skipped. No
`ring gfx` timeout in the kernel log over any of it. Not run: the rest of
`tests/renderer`, `tests/ui`.

A sitting's absolute times are its own: the first sitting after the
Chrome was restarted had congestus under / down30 at 132 / 145 ms where
the one before and the one after had 91 / 110 and 93 / 109, on the old
tree too.

## The tier block: Minimal and Low fly with a distance step (2026-12-20)

Minimal is { renderScale 0.125, lodDegrees 1.8 } and Low { 0.35, 1.2 };
Medium, High and Max keep 0. The angles and Minimal's scale are glimpse's
for the same tiers. Marigold's ruling, to go to Thomas with the numbers
below.

Chrome on the Radeon, the shader of 426bdcc, one sitting, ms a sample at
the scale the tier had (Minimal 0.2), opening / under / down30, by angle:

| field, tier | 0 | 0.6 | 1.2 | 1.8 |
|---|---|---|---|---|
| DYCOMS, Minimal | 339 / 333 / 237 | 80 / 91 / 66 | 49 / 54 / 45 | 36 / 39 / 35 |
| DYCOMS, Low | 1330 / 1327 / 1061 | 220 / 248 / 225 | 130 / 144 / 146 | 99 / 106 / 107 |
| stratified, Minimal | 354 / 362 / 223 | 106 / 119 / 125 | 66 / 87 / 101 | 55 / 73 / 91 |
| stratified, Low | 1010 / 1339 / 850 | 252 / 340 / 401 | 175 / 248 / 312 | 148 / 208 / 272 |
| congestus, Minimal | 118 / 280 / 196 | 90 / 161 / 147 | 68 / 118 / 125 | 58 / 98 / 112 |
| congestus, Low | 248 / 1262 / 1125 | 158 / 690 / 730 | 121 / 520 / 596 | 103 / 438 / 545 |
| Utah, Minimal | 332 / 393 / 312 | 168 / 221 / 260 | 126 / 167 / 209 | 107 / 139 / 176 |
| Utah, Low | 1081 / 1113 / 781 | 423 / 502 / 561 | 320 / 379 / 442 | 274 / 322 / 379 |

The most an angle saves is on DYCOMS at Low: 6.1, 10.2 and 13.5 times at
0.6, 1.2 and 1.8 degrees, which is `WITNESS_LOD_SAVES` now (8.1, 16.3 and
21.5 with one read); 0.3 keeps its 5.2 from one read, not timed again.

Whole frames (`band_flight.mjs`, the opening view only, a 1920 x 1080
window, medians of 6, ms):

| field | Radeon: witness Minimal before | after | glimpse Minimal | witness Low after | glimpse Low |
|---|---|---|---|---|---|
| DYCOMS | 357 | 19 | 42 | 133 | 254 |
| stratified | 289 | 28 | 9 | 183 | 52 |
| congestus | 117 | 30 | 18 | 124 | 94 |
| Utah | 335 | 49 | 30 | 321 | 186 |

No device lost and no `ring gfx` timeout. On the 5080, before -> after:
Minimal 5.5 -> 2.4 (DYCOMS), 3.5 -> 2.7 (congestus), 5.6 -> 2.5 (Utah); Low
11.8 -> 2.2, 5.5 -> 2.3, 13.0 -> 4.4; Medium the same (30.8 / 30.4, 8.9 /
8.9, 26.1 / 25.5).

What the angle costs, congestus, 32 seeds, against 0.5-voxel steps with no
distance step, five views (opening, under, down30, s2, s4), reference ->
tier. Minimal's were taken at its old scale of 0.2.

| | Minimal, 1.8 | Low, 1.2 |
|---|---|---|
| cover | 0.5141 -> 0.5133, 0.4335 -> 0.4320, 0.0692 -> 0.0682, 0.5729 -> 0.5716, 0.6168 -> 0.6140 | 0.5091 -> 0.5089, 0.4308 -> 0.4301, 0.0683 -> 0.0676, 0.5691 -> 0.5688, 0.6094 -> 0.6082 |
| mean opacity | 0.4367 -> 0.4314, 0.4102 -> 0.4046, 0.0642 -> 0.0613, 0.4757 -> 0.4697, 0.5368 -> 0.5222 | 0.4368 -> 0.4345, 0.4102 -> 0.4069, 0.0642 -> 0.0621, 0.4757 -> 0.4725, 0.5367 -> 0.5284 |
| summed depth | 0.9997, 0.9979, 0.9865, 0.9993, 0.9984 | 0.9998, 0.9986, 0.9929, 0.9997, 0.9991 |
| rms, levels | 0.55 to 1.34 | 0.41 to 0.87 |

Glimpse's fade at the same angles has no read-out in the Python host, so
there is no number of glimpse's beside these.

The fall in summed depth has no bound that does not grow with the angle.
On down30, far thin cloud behind much air, it is 1.35 % at 1.8 degrees
with two reads and 1.38 % with one (same seeds; at Low and 1.2 degrees
0.71 % and 1.35 %); on the opening view 0.03 % and 0.31 %. A ray's depth
is counted to where the ray is closed. A ray the air has nearly spent is
closed inside its first step in cloud, and that step's depth is counted
only up to the closing point: a frame whose reads met the cloud counts
that much, a frame whose reads missed counts none, and the mean is the
share of frames that met it times the depth to the closing point, where
short steps count the whole of that depth in every frame. So the fall is
confined to rays closed inside a long step, and there it is as large as
the share of the step's reads that miss; more reads shrink it (Low), and
at Minimal on this view two do not. Closed at 1e-6 it is gone (above).
Where cloud is does not move.

The held view. Its top rung is sampled like High, with no distance step,
and is priced at the most it can cost (`witnessCostAtMost`). From Minimal
that was one rung of 81 times the flight frame, which no card could be
shown to afford. The ladder now keeps the stone at the hold scale where
the tier flies with a distance step, and the top rung then only drops the
step: Minimal 0.125 -> 0.25 with its own sampling (4 times), then 0.25
without the step (20.25 times); Low 0.35 -> 0.5 (2.04), then 10.2. The
gate is the frame measured on the rung below times the rung's ratio
against `HOLD_MAX_FRAME_MS` (400 ms): on the Radeon, 19 ms x 4 = 76 ms and
76 x 20.25 = 1.5 s, so there the held view settles on the stone, sharper
than it flew and with the distance step; the last rung is reached only
where the frame on the stone is under 19.75 ms. A held frame in the live
loop is finished before the view moves on (all its bands are on the queue
within its animation frame; only an offline render stops at the next
band), so the 400 ms stands.

What draws with a distance step: the flight at Minimal and Low and those
stones. A still is Max's settings; a video took the tier's block as flown
and now takes it with lodDegrees 0 (`beginOffline`); the Python `witness`
command and `soar` never read the block.

`tier_error.py`'s arms inherit the tier's settings, so a reference arm now
has to say `lod_degrees=0` (the one-read numbers above were first taken
against a reference at 1.8 degrees, and redone).

Checked: on the Radeon `test_lightmarch.py`, `test_lightmarch_air.py`,
`test_witness_browser.py`, `tests/app` and `tests/lint` with a Chrome
required, 699 passed (one test added since: 700); `tint_check` 633 modules;
on the 5080 `test_lightmarch.py` and `test_witness_browser.py`, 81 passed.
Not run: the rest of `tests/renderer`, `tests/ui`, a flight in a window.
Not measured: any view but the opening one in the whole-frame flights; the
fade at Minimal's new scale; `witnessHoldsRate`.

## dc302ea and the hosts' last places on the 5080

Since dc302ea `test_a_light_from_a_file_is_drawn_the_same` failed for the
tiled case on the RTX 5080: 15 to 20 % of its pixels differ between Chrome
and Python in their last places where 1.7 % did, by at most 2.9e-6 of the
largest value, 3 pixels of a view over the test's 1e-6. Neither of that
case's views sets a step by angle; the one view that does, in another case,
differs by 3.1e-8. Three rewrites gave the identical numbers: the hop's
steps counted in products with no log or exp, the hop's count taken out of
its sum, and the step left as the near one at angle 0. On the Radeon, both
hosts on that card, the case passes at 1e-6 before and after. So it is how
one compiler builds the changed loop; which expression was not found. The
case has its own limit of 1e-5 (6cce869), written there with this.

## The sea's dark pixels in a single frame

In one frame at Minimal (DYCOMS, opening view) 1443 pixels of the sea are
under a fifth of their own mean, 1262 under a twentieth. A copy of the
shader that marks the rays `mc_sea_onward` gives no way on (the reflection
off the drawn facet goes below the mean plane or the horizon, so the ray
ends at the sea) marks 1415 pixels, and 1412 of the 1443 are among them:
those pixels keep the water's body and the glint and lose the reflected sky,
a median of 4 % of their mean. They are 5 % of the sea's pixels in a frame
(2 to 8 % by row), other pixels each frame. Under the deck the same rays are
2.7 % of the sea but are not dark there (median 27 % of the mean). No pixel
anywhere is zero, negative or not finite.

So the dots are the estimator's, and show in the frames after the hold is
reset. Removing them without moving the mean is lighting, not geometry: draw
the facet again on a rejection and weight the ray by the chance of
acceptance, which depends on the view's angle and the roughness only. Not
done; the sea's draw is `transport.wgsl`'s.

Done on 2026-12-20, in the march alone (`lm_meet_sea`; `transport.wgsl`
as it was): in air four facets are drawn (`LM_SEA_DRAWS`) and one of those
that give a way on is taken, each as likely, with their share of the four
as its weight. That is the mean of four of the tracer's draws with one ray
on. Without air the one draw as before, so the tests against the tracer
run the same code.

Radeon, Python host, Minimal (240 x 135 rays), 1024 frames each; the sea's
pixels are the cloud-free ones the change touches; the error is the
scatter of the per-pixel differences over root N (pixels draw
independently). One frame's pixels under a fifth / under a twentieth of
their own 1024-frame mean, and the change of the sea's mean:

| | sea pixels | under a fifth | under a twentieth | mean, after - before |
|---|---|---|---|---|
| DYCOMS, opening | 11119 | 568 -> 17 | 517 -> 1 | -0.004 % +- 0.013 |
| DYCOMS, down 30 | 29981 | 0 -> 0 | 0 -> 0 | -0.007 % +- 0.005 |
| congestus, down 30 | 29936 | 0 -> 0 | 0 -> 0 | -0.001 % +- 0.005 |
| stratified (sun 4.5 deg), opening | 6533 | 442 -> 224 | 232 -> 3 | +0.000 % +- 0.018 |
| stratified, down 30 | 29981 | 0 -> 0 | 0 -> 0 | +0.003 % +- 0.013 |

Congestus's opening view has no cloud-free sea. At the low sun half of
the pixels under a fifth remain; they are not the lost reflection (those
are the ones under a twentieth) and were not looked into.

A lean found on the way and taken out. With the share simply multiplied
into the ray's weight the sea was darker: DYCOMS -0.024 % +- 0.013 at the
opening and -0.019 % +- 0.005 looking down (a control, the new code with
one draw: +0.003 and -0.001). In the air a ray is given up when its weight
times its transmittance is under `lm.cutoff`, an absolute level, so a ray
of weight 1/4 to 3/4 was given up sooner. The share is now carried apart
(`LmCarry.share`) and left out of that one test, by Marigold's ruling; the
ray on goes as far as the old shader's did. Against the run with the share
counted, same random numbers: +0.0201 % +- 0.0002 and +0.0126 % +- 0.0001,
which is the lean.

The frame, witness at Minimal, 1920 x 1080, Radeon, Python host, ms,
before -> after, two sittings alike to 0.4 ms: DYCOMS 8.02 -> 8.19 and
8.53 -> 8.70 (opening, down 30); stratified 17.00 -> 17.21 and 25.36 ->
25.73; congestus 14.1 to 14.5 -> 14.1 to 14.4 and 25.8 to 26.1 -> 26.2.
So 1 to 2 %, the three more draws; leaving the share out of the test
costs nothing that shows (the version with it counted: 8.18, 8.70).

Checked on the Radeon: tests/renderer/test_lightmarch.py 65 passed;
test_witness_browser.py (the page against Python) 30 passed; tests/app and
tests/lint 663 passed, 1 skipped. Not checked: the 5080; Utah; the goldens
(the soar set already differs on this branch); other tiers than Minimal,
which draw the same code with more rays.

Open, and nobody has looked: what the 224 pixels under a fifth that remain
at stratified's low sun are. Not measured: Utah, and the frame's cost in
the page (the 1 to 2 % is the Python host's).

A test holds the picture (`test_the_sea_in_air_has_no_dark_pixels_in_a_
frame`): a small empty field in air, 3 degrees down toward the sun's side,
one frame at one ray a pixel, the sea's pixels under a fifth of their mean
(under a twentieth this scene shows none either way: its reflected sky is
a smaller part of the pixel than under DYCOMS's deck). Over 8 frames: 0 in
each with four draws against a bound of 4; 19 to 31 of 1792 with one draw,
which fails it. The mean is held by this record, not by a test.

`node tools/tint_check.mjs` in the Radeon's Chrome with the change: 633
modules, 0 failed.

## Notes for the automatic tier and the visitor's flight

- witness's automatic tier only climbs and re-tests on every switch. On this
  card a probe frame at Low is 1.3 s or more, near the limit above.
- Minimal has `autoExposure` false, and witness's automatic tier mostly
  settles there on a busy card, so under witness the exposure is whatever
  glimpse last metered. What metering costs under witness is not measured
  yet.
- "Soft and grey at low tiers": Minimal and Low draw 0.2 and 0.35 of the
  window. The distance step is what could pay for more pixels: at 0.6
  degrees Minimal's frame in Chrome is a sixth of today's.

### The held view when "Render scale, still" is raised (2026-12-20)

Found by Kestrel on 34b5616: with the hold scale above the preset's at
Minimal or Low, the stone stayed at the preset's scale, so the top rung
sharpened the picture and dropped the distance step at once (up to 81
times) and the hold's gate, whose clock is the time between frames and
never under 16.7 ms at 60 Hz, refused it on every card: asking for a
sharper still gave a worse one than the preset. Kestrel's fix, taken as
written: the stone is the hold scale at the tier's own sampling, whatever
the hold scale is, so the last rung only ever drops the step (20.25 times
at Minimal, 10.2 at Low), and the ladder is the flight alone where the hold
scale is no sharper than the flight's. Test:
`test_a_card_on_the_beat_gets_the_still_it_asked_for`, eleven slider
settings at each tier.

Known and not changed here (Kestrel's simulation with the real probe and
governor on the whole frames above): the Radeon tries Low twice about a
minute apart, 4 to 6 s each at 5 to 8 frames a second, on DYCOMS, stratified
and congestus, because Minimal is on the beat there; and on a 50 Hz screen
Minimal's held view never drops the step (20 ms x 20.25 > 400 ms), for the
same reason of the gate's clock.

### The grid's fill is held to a count of what it wrote (2026-12-20)

A job the driver ends at 2 s is reported to the host as done, so a grid of
the optical depth toward the sun with a slab missing would be drawn from
with no sign of it. `lm_tau` now adds one to a word of `lm_capped`
(`LM_WRITTEN`, the buffer grown from 4 words to 8) for each thread that
writes its pair of texels, every slab adding its own, and both hosts hold
the total against the grid's, ceil(nz / 2) x ny x nx, when the fill ends:
a short count raises (Python) or throws and gives the texture back (the
page). Test: `test_a_grid_with_a_slab_not_written_is_refused` leaves one
slab's job out. Radeon: lightmarch, air, browser parity, app and lint 700
passed before the test was added, the test passes; tint_check 633, 0
failed. Not checked: the page's throw with a slab left out (only that a
whole fill passes, by the parity tests); the 5080; a time for the fill
(one atomic add a thread). Not done: the bake. Its walk is already driven
by a count read back from the card (a round runs until `finished` reaches
its photons), but the pass that folds a round's counters into the sums
(`lb_fold`) and the even pass are single jobs with no count.

The Python march is one job a frame, so on the Radeon it loses the card on
views that take over 2 s (`tier_error.py`'s fine reference at Medium's
scale on congestus, view s4): references at that scale are taken on the
5080.

## Medium takes a small distance step (2026-12-20)

With Minimal and Low at 1.8 and 1.2 degrees and Medium at none, the step
from Low to Medium carried the whole cost of dropping the angle. Whole
frames in Chrome, opening view, 1920 x 1080 (`band_flight.mjs`, ms):

| Radeon 610M | Minimal | Low | Medium, no angle | Medium, 0.3 | High |
|---|---|---|---|---|---|
| DYCOMS | 19 | 134 | 3791 | 1008 | 8702 |
| stratified | 28 | 182 | 2659 | 1058 | 7117 |
| congestus | 30 | 124 | 711 | 615 | 1492 |
| Utah | 54 | 322 | 3179 | 1606 | 7253 |

Low to Medium was 28.2 / 14.6 / 5.7 / 9.9 and is 7.0 / 5.8 / 5.0 / 5.0;
Medium to High was about 2.3 and is 8.6 / 6.7 / 2.4 / 4.5. No device lost,
no ring timeout in these runs.

| RTX 5080 | Minimal | Low | Medium, 0.3 | High |
|---|---|---|---|---|
| DYCOMS | 2.4 | 2.4 | 9.7 | 66.6 |
| stratified | 2.4 | 3.4 | 14.3 | 82.3 |
| congestus | 2.3 | 2.3 | 7.6 | 18.1 |
| Utah | 2.8 | 4.5 | 14.3 | 53.8 |

Low to Medium 4.0 / 4.2 / 3.3 / 3.2, Medium to High 6.9 / 5.8 / 2.4 / 3.8.

The cliff is the field's and can only be shared out. What an angle saves,
samples at Low's scale on the Radeon in Chrome over three views (time with
no angle over time with it):

| | 0.1 | 0.2 | 0.3 | 0.6 | 1.2 |
|---|---|---|---|---|---|
| DYCOMS | 1.8-2.0 | 2.5-3.0 | 3.1-3.9 | 4.7-6.5 | 7.2-11.1 |
| stratified | 1.3-1.8 | 1.5-2.3 | 1.7-2.8 | 2.1-4.0 | 2.7-5.8 |
| Utah | 1.1-1.3 | 1.1-1.6 | 1.2-1.9 | 1.4-2.6 | 1.7-3.4 |
| congestus | 1.0-1.1 | 1.1-1.3 | 1.2-1.5 | 1.6-1.8 | 2.0-2.5 |

`WITNESS_LOD_SAVES` takes the largest: 3.9, 6.5, 11.1 (6.1 and 10.2 in the
earlier sitting).

What it costs at Medium, congestus, 16 seeds, against step 0.5 with no
angle, on the 5080 (`tier_error.py`; cover is the share of the picture in
cloud):

| view | cover, fine | no angle | 0.2 | 0.3 | opacity fine / 0.3 | summed depth, 0.3 |
|---|---|---|---|---|---|---|
| opening | 0.50711 | +0.00000 | +0.00000 | -0.00006 | 0.4367 / 0.4367 | 1.0000 |
| under | 0.42951 | +0.00001 | -0.00009 | -0.00014 | 0.4103 / 0.4098 | 0.9997 |
| down30 | 0.06767 | +0.00001 | -0.00007 | -0.00011 | 0.0642 / 0.0637 | 0.9988 |
| s2 | 0.56723 | +0.00000 | -0.00003 | -0.00004 | 0.4757 / 0.4754 | 1.0000 |
| s4 | 0.60539 | +0.00002 | -0.00010 | -0.00010 | 0.5367 / 0.5358 | 0.9999 |

Decided by Marigold: Medium at 0.3, Low as it is, High and Max at none. Confirmed by
Thomas on 2026-12-20 ("Yes on q1. Very worth it."), and the held view on a
weak card keeping the step with it ("Same for two, good choices."). A
held view at Medium now climbs flight, the hold scale with the angle, then
the angle dropped (2.78 and 3.9 times).

`WITNESS_COST_RATIO_TO_NEXT` is now 7.0 / 4.2 / 6.9: the Radeon's largest
for Minimal to Low, the 5080's largest for the other two; the reasons are
beside it in constants.js.

Checks: tests/app and tests/lint 606 passed, 1 skipped. No shader changed.
Not checked: tests/ui; views other than the opening for whole frames;
Medium's fade on a field other than congestus; the look, by eye.

### The page's refusal of a short grid, tested (2026-12-20)

`tools/witness_parity.mjs` now fills the grid once more with the second
slab's job left out, and `test_the_page_refuses_a_grid_with_a_slab_not_written`
holds that the page's fill throws by the count and the marcher keeps the
grid it had. Radeon, Chrome: `test_witness_browser.py` 21 passed.

### Whole frames from three views, Minimal and Low, Radeon (2026-12-20)

`band_flight.mjs --views` (new: the camera put at a named view of
`tier_views.json`). Chrome, 1920 x 1080, median of 5 frames, ms; Medium at
0.3 degrees in the tree but not flown here. No device lost.

| field, view | witness Minimal | glimpse Minimal | witness Low | glimpse Low |
|---|---|---|---|---|
| DYCOMS opening | 21 | 43 | 141 | 257 |
| DYCOMS under | 23 | 38 | 160 | 233 |
| DYCOMS down30 | 19 | 10 | 151 | 54 |
| stratified opening | 28 | 9 | 183 | 52 |
| stratified under | 35 | 12 | 249 | 66 |
| stratified down30 | 38 | 5 | 298 | 15 |
| congestus opening | 30 | 18 | 125 | 94 |
| congestus under | 54 | 19 | 508 | 122 |
| congestus down30 | 59 | 7 | 551 | 31 |
| Utah opening | 52 | 31 | 324 | 186 |
| Utah under | 70 | 23 | 366 | 148 |
| Utah down30 | 79 | 5 | 391 | 14 |

Witness at Minimal is within 41.7 ms (`WITNESS_HOLDS_RATE_MS`) in every
view of DYCOMS and stratified, at congestus's opening view only (54 and 59
under the cloud and looking down), and nowhere on Utah. The largest frame
at Low is 551 ms, in three bands: no tier's flight comes near the 2 s.

### The even term's light is held to a count too (2026-12-20)

The bake's two single jobs timed alone on the Radeon (Python, full grid):
`lb_fold` 0.0015 / 0.007 / 0.038 / 0.051 s on DYCOMS / stratified /
congestus / Utah; the even pass (`lm_even`) 0.12 / 0.73 / 0.13 / 0.16 s.
The even pass on stratified is a third of the way to the 2 s on the weakest
card expected, so `lm_even` now counts the cells it wrote in word
`LM_EVEN_WRITTEN` of `lm_capped`, and both hosts refuse an even light whose
count is short (Python raises; the page throws and gives the texture
back). It refuses; it does not let a slower card finish, which needs the
pass in slabs like the grid's fill (not done). `lb_fold` has no count yet.
Tests: `test_an_even_light_not_written_is_refused` (Python) and
`test_the_page_refuses_an_even_light_not_written` (Chrome), the job left
out. Radeon: lightmarch, air, browser parity, app and lint 709 passed;
tint_check 633, 0 failed. Not checked: the 5080.

### What the angle costs at Minimal's eighth (2026-12-20)

The tier block's costs were taken with Minimal at a fifth of the window.
Again at its eighth (240 x 135), congestus, 64 seeds, against step 0.5 with
no angle, Radeon (`tier_error.py`; "none" is the tier without its angle):

| view | cover, fine | none | tier (1.8) | opacity fine / tier | summed depth |
|---|---|---|---|---|---|
| opening | 0.52204 | +0.00000 | -0.00037 | 0.4367 / 0.4313 | 0.9998 |
| under | 0.43744 | -0.00006 | -0.00179 | 0.4103 / 0.4046 | 0.9980 |
| down30 | 0.07111 | -0.00009 | -0.00164 | 0.0642 / 0.0613 | 0.9938 |
| s2 | 0.57966 | -0.00028 | -0.00093 | 0.4756 / 0.4696 | 0.9997 |
| s4 | 0.62864 | -0.00009 | -0.00194 | 0.5368 / 0.5223 | 0.9987 |

Inside what constants.js says of 1.8 degrees (cover 0.003, opacity 0.015,
depth 1.4 %). Low at 1.2 in the same run, four views (the fifth lost the
card: the fine reference at Low's scale is over 2 s in the unbanded Python
march): cover down by at most 0.00057, opacity by 0.0033, depth 0.63 %.

### The even term's light in slabs (2026-12-20)

`lm_even` now takes a slab of the cells along x from `lm.row_base`, and
both hosts size the slabs from the last one's time (Python to
SUBMIT_BUDGET_S, the page by `tauSlabPlanes` to its BUDGET_S), as the
grid's fill does; the count is the sum over the slabs. So the pass that
was one job of 0.73 s on the Radeon on stratified is no longer one a slower
card can lose. Pictures: congestus at Minimal, three views, raw float,
before against after on the Radeon: every value the same. Radeon:
lightmarch, air, browser parity, app and lint 709 passed; tint_check 633,
0 failed. Not checked: the 5080; the pass's whole time in slabs (it adds a
wait a slab); a tab hidden during it.

## The brick atlas is slow to sample in Chrome: the texture's usage (2026-12-20)

Kestrel found High on the 5080 in Chrome 2.5 times dearer on congestus
stored as bricks than stored whole, in views that look across the field,
with every march commit since 12-17 alike. High's march, whole / bricks, ms:

| | opening | water | cruise |
|---|---|---|---|
| 5080, Python, 1560 x 888 | 7.7 / 8.2 | 31.6 / 32.9 | 24.4 / 25.6 |
| Radeon, Python, 390 x 222 | 99.6 / 98.1 | 269 / 198 | 272 / 222 |
| 5080, Chrome, 1560 x 888 | 12.7 / 13.8 | 38.1 / 94.8 | 32.7 / 62.2 |
| Radeon, Chrome, 384 x 216 | 158 / 125 | 280 / 388 | 340 / 415 |

(water: 0, 0, 300 m, azimuth 90, 30 down; cruise: the field's middle at
1500 m, azimuth 190, level.) Python does not have it, so the 12-17 brick
trial, timed there, never saw it.

Ruled out on the 5080 in Chrome at the water view, the pictures of the two
arms the same to five digits: the empty-space grid (the same 25.4 M cells
and reach in both arms); the index read (read twice, or once more far
away: no change); the atlas sample at the same place twice (no change);
the branch on an empty brick; `textureDimensions`; Dawn's robustness
(`--enable-dawn-features=disable_robustness`: no change); the atlas's
layout (the demo file's index is Python's `pack` entry for entry). One
more atlas sample far away costs 20 to 75 ms a frame: the cost is atlas
reads that miss the card's texture cache.

The cause: `web/soar/volumetexture.js` makes the texture with
`RENDER_ATTACHMENT` (so that Dawn's D3D12 backend zero-fills it by a
render-target clear and not from a staging buffer the size of the whole
texture, which a large field put over D3D12's 2 GiB cap). wgpu's has
`TEXTURE_BINDING | COPY_DST` only. With that usage alone removed, bricks:

| | opening | water | cruise |
|---|---|---|---|
| 5080, as it is | 13.8 | 94.8 | 62.2 |
| 5080, without | 13.8 | 41.2 | 35.9 |
| Radeon, as it is | 126 | 379 | 406 |
| Radeon, without | 97 | 300 | 317 |

The field stored whole is not slowed by it on the 5080 (38.1 / 32.7 with,
40.1 / 33.9 without). On the Radeon it is 1.3 times in every view, so
every Chrome time in this record from the Radeon carries it.

Not fixed here: the usage guards loading on Windows, not testable on this
box. Not checked: D3D12, Metal, the other demos, glimpse, whole frames
without the usage, why the whole field is spared.

### The usage by the texture's size (2026-12-20)

Decided by Marigold: `RENDER_ATTACHMENT` only where the zero-fill would
otherwise stage more than `VOLUME_CLEAR_STAGING_MAX_BYTES`, 1.5 GiB (three
quarters of D3D12's cap), for every volume texture the page makes. Staging
bytes of the draft set's atlases: Utah 1.455 GB (90 % of the line),
congestus 0.783, stratified 0.266, marine-congestus-coarse 0.185; the
fields stored whole at their own size (DYCOMS 0.21 GB: under). The line is
1.5 and not 1 GiB because of Utah.

Whole frames in Chrome on the Radeon, 1920 x 1080, median of 5, ms, before
-> after (`band_flight.mjs --views`; the same sitting as the table above
for "before"):

| field, view | witness Minimal | glimpse Minimal | witness Low | glimpse Low |
|---|---|---|---|---|
| DYCOMS opening | 21 -> 12 | 43 -> 13 | 141 -> 74 | 257 -> 52 |
| DYCOMS under | 23 -> 13 | 38 -> 12 | 160 -> 81 | 233 -> 45 |
| DYCOMS down30 | 19 -> 13 | 10 -> 6 | 151 -> 92 | 54 -> 18 |
| stratified opening | 28 -> 22 | 9 -> 6 | 183 -> 151 | 52 -> 31 |
| stratified under | 35 -> 29 | 12 -> 8 | 249 -> 216 | 66 -> 38 |
| stratified down30 | 38 -> 33 | 5 -> 4 | 298 -> 254 | 15 -> 13 |
| congestus opening | 30 -> 20 | 18 -> 12 | 125 -> 107 | 94 -> 51 |
| congestus under | 54 -> 31 | 19 -> 12 | 508 -> 276 | 122 -> 64 |
| congestus down30 | 59 -> 36 | 7 -> 7 | 551 -> 311 | 31 -> 24 |
| Utah opening | 52 -> 38 | 31 -> 22 | 324 -> 240 | 186 -> 116 |
| Utah under | 70 -> 44 | 23 -> 17 | 366 -> 287 | 148 -> 95 |
| Utah down30 | 79 -> 60 | 5 -> 4 | 391 -> 328 | 14 -> 13 |

A field stored whole is slowed by the usage on the Radeon too, and more
than a bricked one: DYCOMS (whole) is 1.5 to 1.9 times faster under witness
and up to 5 times under glimpse without it. No device lost, no ring
timeout. Witness at Minimal is now inside 41.7 ms in every view of DYCOMS,
stratified and congestus, and at Utah's opening (38); Utah under the cloud
is 44 and looking down 60.

So every Chrome time from the Radeon earlier in this record, and the
ratios and saves in constants.js taken from them, carry the usage:
`WITNESS_LOD_SAVES` and `WITNESS_COST_RATIO_TO_NEXT` are not re-measured
in this change. Minimal to Low at the opening views is now 6.2 / 6.9 /
5.4 / 6.3 (was 6.9 / 6.5 / 4.1 / 6.0; the table's 7.0 still the largest).

Not run on Windows (docs/deploy.md, "Before this ships"). Not known:
whether D3D12 or Metal has the reading cost at all. Not checked: the 5080's
whole frames with the rule; Medium and High; tests/ui.

### The cost table with the usage gone (2026-12-20)

Whole frames in Chrome at the opening views, 1920 x 1080, ms, with the
usage rule in. Radeon (median of 3), Minimal / Low / Medium / High:
DYCOMS 12 / 74 / 525 / 5055; stratified 24 / 151 / 771 / 4667; congestus
20 / 107 / 375 / 1036; Utah 33 / 230 / 1021 / 4300 (with the usage: 19 /
145 / 1008 / 8702; 28 / 184 / 1058 / 7117; 30 / 123 / 615 / 1492; 54 /
322 / 1606 / 7253). No device lost, no ring timeout.

The 5080 (median of 7), opening / under / down30:

| field | Minimal | Low | Medium | High |
|---|---|---|---|---|
| DYCOMS | 2.3 / 2.2 / 2.3 | 2.2 / 2.3 / 2.2 | 9.8 / 10.8 / 9.8 | 66.6 / 71.9 / 70.9 |
| stratified | 2.4 / 2.4 / 2.3 | 3.3 / 4.5 / 4.4 | 14.0 / 18.2 / 18.5 | 82.4 / 114 / 87.7 |
| congestus | 2.3 / 2.2 / 2.3 | 2.3 / 5.4 / 5.5 | 6.6 / 18.3 / 19.1 | 17.2 / 61.4 / 61.6 |
| Utah | 2.4 / 2.3 / 2.3 | 4.5 / 5.5 / 6.6 | 14.1 / 19.3 / 22.4 | 53.3 / 68.8 / 66.7 |

Its opening views are where they were with the usage (DYCOMS 2.4 / 2.4 /
9.7 / 66.6, Utah 2.8 / 4.5 / 14.3 / 53.8): on that card the usage cost
only in views across a bricked field. The under and down30 views of
Medium and High were not timed with the usage, so there is no before.

Each tier over the one below, DYCOMS / stratified / congestus / Utah:

| | Radeon | 5080 | table |
|---|---|---|---|
| minimal -> low | 6.2 / 6.4 / 5.5 / 6.9 | 1.0 / 1.4 / 1.0 / 1.9 | 7.0 |
| low -> medium | 7.1 / 5.1 / 3.5 / 4.4 | 4.5 / 4.2 / 2.9 / 3.1 | 4.2 |
| medium -> high | 9.6 / 6.0 / 2.8 / 4.2 | 6.8 / 5.9 / 2.6 / 3.8 | 6.9 |

`WITNESS_COST_RATIO_TO_NEXT` is left as it is. The one number over it on
the card it was taken from is the 5080's DYCOMS low -> medium at 4.5,
with Low's frame at 2.2 ms, the fence's floor (4.0 in the earlier sitting
at 2.4 ms).

What a distance step saves, Low's whole frame on the Radeon at 0 / 0.3 /
0.6 / 1.2 / 1.8 degrees: DYCOMS 743 / 191 / 115 / 74 / 58 ms, so 3.9, 6.5,
10.0 and 12.7 times; stratified 746 / 294 / 216 / 151 / 129, so 2.5, 3.5,
4.9 and 5.8. `WITNESS_LOD_SAVES` (3.9, 6.5, 11.1, 13.5) is a most and
stands.

Low is not a flight on the Radeon on any of the four (74 to 230 ms), and
by the table it is not tried from Minimal there: 12 ms x 7.0 is 84 against
the gate's 25.

Basic in a page on the Radeon, headless, 1920 x 1080, from the address
being opened (s): glimpse first drawn / glimpse's probe settled / "This
mode is drawn by witness." / witness's probe settled, and its frame:
DYCOMS 0.6 / 3.4 / 5.7 / 9.7, 13.2 ms; stratified 1.0 / 4.0 / 8.3 / 12.5,
23.7 ms; congestus 2.2 / 7.4 / 23.3 / 27.4, 20.6 ms; Utah 4.2 / 12.0 /
54.0 / 58.0, 34.2 ms. The demos are served from this machine, so no
download is in these times. On Utah the 42 s between the probe and
witness are the ice share (10 s) and "Preparing the lighting…" (32 s),
glimpse flying meanwhile.

### Utah in Basic on the Radeon, flown away from its opening (2026-12-20)

Not flown as a visitor would. The governor that sends a card back to
glimpse reads the time between animation frames, and headless Chrome does
not hold its loop to the card's pace (tools/witness_flight.mjs): with
forward held under Utah's cloud, where witness's frame is 60 ms, the
headless page read the beat as held and climbed, "testing Low", "testing
Medium" (35 s there), "testing High". That is the headless page's and says
nothing of a window; the flight needs a window on a screen, which was not
opened.

What the switch itself is, with witness refused by hand
(`refuseWitness`, the call the governor makes) 3 s after witness's probe
settled, three times: the page says "Preparing glimpse's stored sun
shadows…" and goes on drawing witness for 15 to 16 s, then "This mode is
drawn by glimpse.", and glimpse's probe settles 4 s later at Low, 8 to 9
ms. By the constants the governor would call it after 6 s of flight
missing the rate (`WITNESS_MISSES_RATE_SECONDS`), so about 22 s from
leaving the opening to glimpse, the last 16 of them witness at 44 to 60 ms
with a line of text up. Canvas pictures cannot be taken headless.

A thin margin, seen in all five loads of Utah: glimpse's probe reads 55 to
56 ms where its frame alone is 22, the lighting loading under it. The line
below which witness is tried is 66.7 (`WITNESS_TRIED_UNDER_GLIMPSE_MS`); a
slower disk or a real download could put the reading over it and leave on
glimpse a card that holds witness.

In one of those five loads the page ended at "Rendering stopped.
witness's parameters are not written: prepare first", some seconds after
the camera was put under the cloud. Not reproduced in four more tries, with
and without screenshots, nor by a screenshot or a resize on DYCOMS. By
reading: the one draw of witness's sample made across awaits is the cost
probe's (`_probeWitnessCost`), which writes the screen's block once and
then draws band after band; the screen forgets its block at any change of
settings; and the probe's own check compares keys, so settings changed and
changed back between two bands (a held view's rung taken and left) pass it
with nothing written. The probe now writes the block before every band
(`tests/app/test_witness_bands.py`, which fails without it). That this was
the path taken in the page is inferred, not shown.

The governor's miss at the floor, seen in a page (2026-12-20). Not in a
window: this desktop is driven by the 5080, a windowed Chrome on the
Radeon cannot make a swap chain on it (`vkCreateSwapchainKHR` failed), and
one composited by the 5080 with WebGPU forced to the Radeon
(`--use-webgpu-power-preference=force-low-power`) ran its animation frames
and never finished a frame of the page's. So the headless page, with its
`requestAnimationFrame` made to wait for the card to finish what was
submitted (`onSubmittedWorkDone`), which is what a window's swap chain
does to the loop and is not the same thing. One flight, Utah in Basic,
1920 x 1080, s from opening the address:

- 51.5 "This mode is drawn by witness." (probe 31.5 ms);
- 53.5 the camera put under the cloud looking down, forward held; the
  governor reads 50 ms a frame;
- 60.5 witness refused by the governor itself ("51 ms a frame in flight at
  the cheapest tier"), 7 s after the flight began; "Preparing glimpse's
  stored sun shadows…";
- 75.5 "This mode is drawn by glimpse.", 15 s later. No frame reached the
  governor in those 15 s; by Kestrel's reading of the loop the picture
  stands still through them (I read the renderer's kind, not the picture);
- glimpse at Low, 17 ms a frame in flight; "Auto quality: testing Medium."
  at 79.5 (50 ms) and back to Low a second later; again at 140.6 after the
  minute's cooldown, and back; after two refusals not again.

### The fold of a round is held to a count (2026-12-20)

`lb_fold` counts the cells it folds (a workgroup's count added once to
`lb_status.folded`, the status block's spare word, which is cleared with
the rest each round), and both hosts raise unless a round's count is every
cell. The job is 0.05 s at most on the Radeon (Utah), far from the
driver's 2 s, so this is a guard and not a cure. Tests: the Python bake
with half the fold's rows left out, and the page's bake with the fold's
jobs left out, each raising in round 0. Radeon: the three bake test files
37 passed; the page's parity tests 30 passed; tint_check 633 / 0 failed.
Not timed: the fold with the count against without (one workgroup atomic
a cell, one status atomic a workgroup).

### What keeping glimpse's sun cache under witness would cost (2026-12-20)

Numbers only; nothing is changed. The cache is rg16float at half the
field's resolution a side (`LIGHT_CACHE_DIVISOR` 2), so half a byte a
voxel whatever the field's storage; it is let go when witness takes over
and made again on the way back (15 to 16 s on Utah on the Radeon). On the
card, GB, the draft set, by the sizes in the code and not read from a
card: the field (the atlas where bricked), the ice share, the sun cache,
and witness's own textures and buffers (the sun-depth grid at the
tier's divisor, the even light, the majorants, the flux), at Minimal and
at the top tiers:

| demo | field | ice | sun cache | witness, Minimal | witness, top |
|---|---|---|---|---|---|
| utah-convection | 1.41 | 0.26 | 1.04 | 1.24 | 1.69 |
| congestus | 0.73 | 0.20 | 0.81 | 0.97 | 1.32 |
| twpice | 0.43 | 0.03 | 0.11 | 0.18 | 0.55 |
| stratified | 0.27 | 0.04 | 0.16 | 0.26 | 0.81 |
| marine-congestus-coarse | 0.15 | 0.03 | 0.10 | 0.17 | 0.52 |
| dycoms | 0.11 | 0.00 | 0.03 | 0.05 | 0.15 |
| the four smaller | <= 0.06 | 0.00 | <= 0.02 | <= 0.03 | <= 0.08 |

Utah under witness at Minimal is so about 2.9 GB without the cache and
3.9 GB with it; congestus 1.9 and 2.7; every other demo under 1 GB either
way. The cache is not small beside a bricked field because it is of the
whole box, empty air included. The two demos where the wait is long are
the two where keeping it costs most.

### The probe and the sun cache (2026-12-20)

At load glimpse's start-up probe times glimpse marching its shadows live.
The sun cache's bake is started and then held off for as long as a probe
runs (`lightBakePending && !this._probe` in viewer/loop.js; there since
the cache came in, 92cdae6 of 2026-08-19, when the cache was a toggle that
was off, with no reason stated anywhere), and every frame after the bake
reads the cache. Nothing of witness's loads under the probe.

A rule was written and tested, "the probe times the method that will be
flown": a probe of a tier that reads the cache counts no frame while the
cache is baked, and the bake goes on under it. Radeon, Basic, headless,
1920 x 1080, one sitting, before -> after:

| | glimpse's probe, ms (tier) | its verdict at, s | "drawn by witness" at, s |
|---|---|---|---|
| DYCOMS | 15.1 -> 15.2 (Minimal both) | 3.5 -> 4.2 | 5.8 -> 6.4 |
| stratified | 27.9 -> 7.9 (Minimal both) | 4.0 -> 10.5 | 8.8 -> 10.8 |
| congestus | 32.0 -> 17.4 (Minimal both) | 7.6 -> 16.7 | 22.7 -> 27.4 |
| Utah | 49 to 52 -> 14.3 (Minimal both) | 14.5 -> 32.4 | 70 to 72 -> 77.1 |

witness's own probe is the same either way (13 / 24 / 24 / 30 ms) and
Basic's outcome is witness on all four either way. The sitting was a busy
one: Utah's unchanged tree reached witness at 70 s where it had taken 51
to 55 earlier the same night (the older tree run again gave 70 too, so it
is the sitting and not the commits between).

Held back, by Marigold's ruling: on this card the rule moves no tier and
no outcome, and makes glimpse's verdict later by the bake (up to 18 s) and
witness's arrival by up to 7 s. It is on the local branch
`mc-probe-cached` (b9ddbec), with its tests; Kestrel's later work touches
the same two lines of loop.js. The line `WITNESS_TRIED_UNDER_GLIMPSE_MS`
is so read in the live march's units, which its comment now says.

Withdrawn: that Utah on the Radeon settles at Low with the cache, and so
that weak cards settle a tier low. That came from a probe taken from under
the cloud looking down (8 to 11 ms at Low), a far cheaper view than the
opening, where the cached reading is 14 ms at Minimal and Low is not
tried.

Seen by the way: in Basic on a card that gets witness, glimpse's cache is
baked (18 s of the card on Utah) and let go a minute later when witness
takes over; and the lighting is fetched only after glimpse's verdict. Both
are the order of loading, for the performance pass.

Not measured: the 5080; any card on which a tier does move.

### Exposure under witness at Minimal (2026-12-20)

Minimal has `autoExposure` false, and a card in Basic that gets witness at
Minimal has never metered: the page holds `DEFAULT_EXPOSURE`, 4.0, which
is also the top of the automatic range. What the meter would set
(`meterLuminance` under witness, then `autoExposureTarget`), Radeon,
Chrome, 1920 x 1080, the opening / under / down30 views of DYCOMS,
stratified, congestus and Utah: 4.0 in eleven of the twelve, and 3.61 at
stratified's opening (0.15 of a stop under, inside the 0.25 the meter
leaves alone once settled). The brightest thing in view is under the
level that would pull the exposure down everywhere else (highlight 0.14
to 2.1 against 3.4). So the picture at Minimal is exposed as the
automatic exposure would expose it, in these views at these suns.

One metering under witness at Minimal is 2.4 to 4.8 ms on the Radeon (64
x 36 rays in one job, the page's loop held off; a first pass with the
loop running read up to 135 ms and was the loop's own frames in the
queue). Against frames of 12 to 36 ms that is a tenth to a third of a
frame for each reading, so it stays off at Minimal. At Low the meter was
not timed on the bricked fields (the tier's change of grid was filling
under it); DYCOMS at Low 2.3 to 7.6 ms.

Not checked: a low sun or a view into the sun's glint, where the
highlight could pass 3.4 and the held 4.0 would then be over.

## What a weak card gets, start to end (2026-12-20, core 0c34835)

**Utah's row and the Utah flight here are superseded** by the section
after this one ("Why Utah on the Radeon moves between sittings"): they
were taken in a Chrome that had been up for hours, and in a fresh one
witness on Utah is refused. The other three rows stand.

Basic mode, the four demos, Chrome headless on the Radeon 610M at 1920 x
1080, the page as a visitor opens it. The frame loop is paced to the card
by hand (`requestAnimationFrame` made to wait for the queue's work), which
a headless page does not do of itself; with that the governor's frame
times mean what they would in a window. No window on this card was
possible on this box. Seconds from the page's opening; W held from the
opening view once witness's probe has settled.

| | glimpse drawn | glimpse settled (probe, ms) | "drawn by witness" | witness settled (probe, ms) | in flight |
|---|---|---|---|---|---|
| DYCOMS | 1 | 2, Minimal (15) | 5 | 6, Minimal (13) | 17 ms a frame, held |
| stratified | 1 | 3, Minimal (27) | 8 | 9, Minimal (24) | 24 ms, held |
| congestus | 2 | 4, Minimal (32) | 20 | 21, Minimal (22) | 19 to 38 ms, held |
| Utah | 4 | 6.5, Minimal (52) | 64 to 66 | 66 to 67, Minimal (33) | see below |

On the first three witness at Minimal is what the visitor flies. The
governor tries Low 2 s after the flight begins and again a minute on, and
steps back each time within 1 to 3 s (frames of 79 to 131 ms seen
meanwhile). None was refused.

Utah, with the camera then put under the cloud (25587, 25587, 300 m,
looking 30 degrees down) and W held, two flights:
- witness at Minimal there draws 18 to 21 frames a second (the governor's
  median 50 to 53 ms);
- 7 s on, the governor refuses witness ("53 ms a frame in flight at the
  cheapest tier") and the page says "Preparing glimpse's stored sun
  shadows…";
- for the next 32 s (both flights) witness goes on drawing and the camera
  goes on moving, at 6 to 8 frames a second;
- then "This mode is drawn by glimpse.", at Low, 60 frames a second
  (probe 8.9 ms), Medium tried at once and a minute on and stepped back.
So from the opening: 64 s of glimpse at Minimal while the lighting is made
ready, some seconds of witness, and for a visitor who flies under the
cloud, 7 s at 20 frames a second, 32 s at 7, then glimpse at 60.

Kestrel's 23.7 s for the same change was flown before the share was a
named constant; here it is 32 s at LIGHT_CACHE_SHARE 2. Utah's load to
witness is 64 s here where the same paced page took 51.5 s earlier in the
night and the unpaced one 70 to 77 s in between; the machine's load
average was under 2 at the end of these flights, so what moves it from
sitting to sitting is not known, and neither is how much of the 32 s is
the sitting.

### Why Utah on the Radeon moves between sittings: the age of the Chrome (2026-12-20)

Utah's numbers on the Radeon moved through the night with the machine
idle (to witness in 51.5 s, then 64 to 66, 70 to 77; the change to glimpse
23.7 s and 32 s). It is the Chrome they were taken in, and it changes
Utah's row of the table above.

The integrated card has 2048 MB it calls its own (`mem_info_vram_total`;
the board's setting) and takes the rest from the machine's memory (GTT).
The Chrome on port 9334 had been up 6.6 hours and held 1072 MB of the
card's own memory with every tab closed. Utah in the page takes about 3.7
GB of the card. Same page (core 0c34835), same paced loop, W held from the
opening view:

| Chrome | card's own / GTT with Utah loaded, MB | "drawn by witness" at, s | witness's probe, ms | then |
|---|---|---|---|---|
| up 6.6 h, 1072 MB held idle | 1833 / 2896 | 63.5 | 32.1 | witness at Minimal held from the opening |
| started fresh, 5 loads | 1976 to 2034 / 1586 to 1687 | 47.4 to 51.5 | 40.5, 40.6, 41.0, 44.6 | refused |

In the fresh Chrome the load is a quarter shorter and the frame a third
longer. The probe is at the line that says witness holds the rate (41.7
ms): three of the four readings passed under it, and in flight from the
opening view the governor then refused witness 8 s later; the fourth
(44.6) put the page back on glimpse without a flight. The change to
glimpse took 23 s each time, and glimpse then settled at Minimal, 17 to 18
ms. A visitor's browser is the fresh one.

The other three demos, in the same fresh Chrome, are as they were:
witness's probe 13.3 / 23.7 / 20.5 ms (DYCOMS, stratified, congestus), at
7 / 9 / 20 s. They fit in the card's own 2 GB; Utah does not.

Not shown, only fitting: that the longer frame is the kernel moving
Utah's textures in and out of the card's full 2 GB each frame, which the
old Chrome escaped because 1 GB of it was already taken and more of Utah
was put in GTT from the start. Seeing it needs the driver's eviction
counts, which need root. Ruled out: temperature (card 38 C, CPU 41 C
idle), the clock's governor (performance), the machine's memory (86 GB
free), other load (load average 1 to 4, nothing over 3 % of a core), and
the kernel's 2 s job limit (two ring timeouts tonight, at 01:10 and
02:03, none since).

What follows for other machines is not known: the card's own memory is a
setting of the board (often 512 MB on a laptop), and a field that fits in
2 GB here may not fit there.

### Basic with room under the line: ten loads on the Radeon (2026-12-20, core 33de19a)

`WITNESS_GIVEN_UNDER_SHARE` 0.85: in Basic witness at the cheapest tier is
kept only where its probe's frame is under 35.4 ms. Stratified and Utah,
five loads each, a Chrome started for each load (the card's own memory 18
MB before each), paced loop, 1920 x 1080, W held from the opening view.

Stratified, all five alike: glimpse settled at 3 s (26.6 to 26.9 ms),
"drawn by witness" at 8 s, witness's probe 23.5, 23.6, 23.6, 23.6, 24.0
ms, kept; in flight 24 ms a frame at Minimal, Low tried once and stepped
back. Witness every load.

Utah, all five alike: glimpse settled at 6.4 s (55.3 to 56.2 ms), "drawn
by witness" at 47.4 to 48.5 s, witness's probe 44.4, 44.6, 44.6, 44.7,
44.7 ms, not kept: "Preparing glimpse's stored sun shadows…" a second or
two after witness appears, "This mode is drawn by glimpse." at 72.4 to
72.6 s, glimpse at Minimal 11 to 12 ms by its probe (17 ms a frame in
flight; Low tried and stepped back). Glimpse every load.

So no outcome differs between loads on either. On a Chrome's first load
Utah's probe is 44.4 to 44.7 each time; the 40.5 to 41.0 of the section
above were second and later loads in one Chrome, so even a restarted
browser's first load and its later ones differ, and the margin covers
both.

What a visitor on this card sees on Utah is then: glimpse for 47 s,
witness for 25 s (the last 23 of them while glimpse's shadows are made,
at reduced frames), and glimpse from 72 s on. The lighting's 40 s of
preparation is spent for those 25 s.

### Witness is tried where glimpse holds the rate (2026-12-20, on core 4509408)

`WITNESS_TRIED_UNDER_GLIMPSE_MS` was twice the target, 66.7 ms; it is now
`WITNESS_HOLDS_RATE_MS`, 41.7, written as that relation (Marigold's
ruling). At 66.7 Utah on the Radeon (glimpse 55 ms) was tried, its
lighting made ready for 40 s, and witness then not kept at 44.6 ms.

Radeon, Basic, paced, 1920 x 1080, a Chrome started for each load:

| | glimpse's probe, ms | witness's probe, ms | outcome |
|---|---|---|---|
| Utah, three loads | 55.3, 55.2, 56.1 | not tried | glimpse throughout; the page says nothing of the lighting and fetches none; 1527 MB of the card where witness took 3.7 GB |
| DYCOMS | 15.2 | 13.1 | witness at 4 s, kept |
| stratified | 26.8 | 23.5 | witness at 8 s, kept |
| congestus | 20.9 | 21.5 | witness at 19 s, kept |

Congestus's glimpse reading is 20.9 here and was 21.5 in the other fresh
Chrome of tonight; the 32.0 to 32.3 of the earlier tables were in the
Chrome that had been up for hours. So its ratio of witness to glimpse,
fresh, is 1.0 and not the 0.64 that was first worked from (20.5 over 32,
one of each Chrome). With the fresh pairs (0.86 / 0.88 / 1.03 / 0.81)
witness would be kept under 35.4 ms up to a glimpse reading of 41.2 / 40.2
/ 34.4 / 43.7 ms: the new line gives up a card only between 41.7 and 43.7
on a field like Utah. By the mixed pair it would have been up to 55.3.
Arithmetic from one card either way. (Within the old sitting itself
congestus was witness 24 over glimpse 32, 0.75, and that sitting was a
busy one, so the Chrome's age may not be all of the 32; the comment in
constants.js gives the fresh pairs only.)

Tests: tests/app/test_renderer_by_mode.py, the glimpse cases of
`test_the_rate_is_what_the_tier_probe_found`: Minimal at 42, 66 and 67
replaced by Minimal at 30, at 0.99 and 1.01 of the line, at 55 and at 66,
with Low at 90 for the tier above (yes, yes, yes, no, no, no), and the
constant held equal to the line. Nothing in tests/ui has a glimpse
reading between the two levels. tests/app and tests/lint: 667 passed, 2
skipped. tests/ui not run by me.

Utah's glimpse tier on the Radeon, with witness no longer tried: glimpse's
start-up probe reads the live shadow march (55 ms at Minimal) and settles
at Minimal. In a fresh Chrome it was Minimal after the round trip through
witness too (probe 11 to 12 ms with the cache, and Low tried in flight and
stepped back at a median of 74 ms a frame), so the try line costs it no
tier. The Low it settled at earlier in the night (probe 8.9 ms) was in the
Chrome that had been up for hours. Not flown again.
