# The interface, 21 December 2026

Branch `claude/soar-interface-7d63e7`. Checked on the Fedora box: RTX 5080, Playwright's Chromium 1228, and the
installed Firefox 162 with `dom.webgpu.enabled` on (it is off by default there; the page says how).

## Changed, from Thomas's list

- **Pause menu, messages, start page** (items 5, 6): normal case, his rows and wordings. A message is at the top
  while a menu is open, and above the flight hint otherwise.
- **Glimpse without Max** (item 9): offered under Witness only. A session that had it starts at High.
- **Render image** (item 10): one row a choice, "Rays per pixel", no mono capitals. Questions for him are in the
  hand-over note.
- **Behold on every demo** (item 11): the refusal is deleted. A field without heights is asked about: "No z
  coordinates found. Assume constant dz?", with the value. A coordinate without units is asked about too, and is
  `--coord-units` in the commands. `tools/prebake_demos.py --levels-only` adds the heights to four demos' `meta.json`;
  it has been run on copies only.
- **Haze** (item 2, the interface's half): one slider in kilometres, the distance at the ground over which light falls
  to 1/e, in the quality panel, on Witness's screen and for Behold. Witness's screen opens at the haze Glimpse flies.
  Behold starts at the view's haze and has no humidity slider: one humidity for all the air only scales the haze.
  With Glimpse by day drawn by Witness's march: one default for every tier and both renderers (9.4 km), the slider's clear
  end at the molecules' own 86 km, and no height switch or level of detail where that march draws. Under Witness the
  quality panel states the lighting's haze; the slider it had there moved nothing.

## Found and fixed

Lost work, or a flight lost:

- Space (climb) straight after clicking a demo loaded the demo again: its button still had the focus. Tab with the
  menu open walked the covered start page, and Enter there loaded another demo. The start page is `inert` in flight.
- "Back to the start page" from a `?demo=` address loaded the demo again.
- Escape on "Flight recorded", or cancelling its video, threw the recording away. It is kept until discarded, with a
  row in the pause menu while there is one.
- "Back to the start page", or opening another file, dropped an unsaved Behold picture without asking.
- A file dropped on a flight was taken by the browser, which left the page. It is opened, in research mode.
- A file that is not NetCDF ended the flight it was opened from. It is said, and the flight goes on.

Firefox:

- It asks the card what has finished every 100 ms and at every submit. Batches sized by the time the last one took
  never grew, and the slabs of a grid, whose own time read as nothing, grew without bound. `gpu.js` (`hearAtOnce`)
  submits nothing every 4 ms while anything waits, where an empty queue takes over 20 ms to say it is done.
  Utah coarse, one run each, other sessions on the card:

  | | before | after |
  |---|---|---|
  | 10 M photons and the grid for a new sun | 1 % in 25 s | 13.5 s |
  | Behold, 64 samples, 1280 x 720 | "41 min left" | 7.7 s |
  | Witness from the ready-made light | 4.7 s | 0.3 s |

  Median frame in flight 17.1 ms both ways. Chromium does not take that path.
- Sliders had a white track and a grey knob.

Said wrongly or not at all:

- A just-started Chrome answers the first request for an adapter with nothing, and the page said there was no GPU.
  It asks up to four times.
- When the graphics card was lost, a raw error replaced the panel that says so and what to do. That panel is in plain
  words now, with "Reload the page" on it and the browser's own words in small print.
- A card that hangs stops the picture, and the browser says so late or never. The page asks the card once a second in
  flight; ten seconds without an answer put up a message with the way to reload, which goes if the card answers. "Back
  to the start page" waited for the card without end; it waits three seconds.
- A file that is not NetCDF gave "error - name not defined!".
- "Fields up to 16384 × 16384 × 16384 cells (4398.0 billion voxels)" on Firefox. It states the longest axis.
- "Recording…" stayed up after the recording had stopped, and "Zen mode. Z or Esc to leave." after zen. The video button never showed its note.
- Behold could be picked in cyberpunk, to say that it cannot and to point at a switch there is none of. It is greyed.
- A phone or tablet was not told that flying needs a keyboard and a mouse.

- On an integrated card the automatic quality was a matter of luck. The probe tries its clock by waiting for an empty
  queue; with Glimpse's light still being made behind the first frames, and then the sea's table, the queue is not empty
  (5 to 12 ms where 2 are allowed), and it went by the page's beat instead, which in headless Chrome holds at any load.
  Radeon 610M, 1440 x 820, one run each: Utah coarse got High, its queue up to 2 s behind, once with no answer in 4 s.
  The clock is tried once neither is being made: the queue, 5.7 ms at Minimal, and it stays there.
- The loading screen said "Ready." before Glimpse's light was made. A grid that could not be filled under Glimpse was
  told as Witness's.
- The city's first load sat on "Compiling the shader…" with the bar full. The loading screen counts: "(12 of 29)".

Input and layout:

- Ctrl, Cmd and Alt shortcuts were flight keys too: Ctrl+R started a recording, Ctrl+Shift+I read the ice.
- A demo's download could not be cancelled.
- A choice made from the keyboard dropped the focus, so the next Tab began at the panel's top. It stays on the choice.
- Back from a panel that was scrolled down opened the main menu scrolled down as far.
- The tutorial could not get past "Press Z for zen mode" where zen is refused (a Witness light for a field that is not
  periodic, as TWP-ICE's): Escape went back to its first prompt. The key press clears it now.
- In a small window the tutorial pointed at rows that were scrolled out of the menu, and the menu was squeezed to its
  first line. The menu moves up for the prompt, and the row is scrolled into view.
- The Fullscreen button lay over the minimap; it is at the top left. The quality panel was cut off in a small window.

## Checked

- `tests/app`, `library`, `lint`, `tooling`: pass at 9a587221 (monte-carlo-core d4236125 merged in).
- `tests/ui` without `test_every_demo`: 130 of 130 at c9335f8. `test_every_demo`: 20 of 20 at b7887fb, three small
  commits earlier.
- `tests/renderer`, in parts between b7887fb and c9335f8: all but the eight golden images, which await the new look.
- `tools/browser_smoke.mjs` (day and city) and `tools/tint_check.mjs` pass; before d4236125.
- Firefox 162 by script: mouse, keys, fullscreen, a still and a video at c9335f8; Witness, Behold and an own file earlier.

## An ordinary visit, walked at 23:30 to 23:55

The merged app (a5bfa9e with ff8071c's fixes), RTX 5080, 1440 x 820, files from a server on the same machine, the card
shared with other work. As a first-time visitor: the start page, each field by its button, W held, the menu, the
lighting screen, back to the start page. All ten demos, Basic's first button and the city in Chrome 149 and Firefox 162;
Basic's second button in Chrome only. No page threw, and none logged an error but
`/favicon.ico`, which the local server does not have.

| First picture after the click | Chrome | Firefox |
|---|---|---|
| Fields of 13 to 80 MB | 1.1 to 2.2 s | 1.6 to 2.9 s |
| TWP-ICE (199 MB) and congestus (267 MB) | 2.4 and 3.0 s | 3.1 and 3.8 s |
| Utah, large (585 MB) | 4.6 s | not flown |
| The city, driver's shader cache empty | 14.0 to 16.0 s | 37.8 and 38 to 41 s |

On a 50 Mbit/s line the 585 MB alone are a minute and a half.

- **The city's first visit in Firefox stops for some 30 s just after it opens.** The exposure meter asks for the
  city's surface programs a second time, without the tone map, and Firefox builds them one after another and draws
  nothing meanwhile. Chrome goes on at 60 frames a second. FRAME's 6efab88 has one set for both; measured on it the same
  way, one run: 28 programs asked for in place of 56, no stop, 60 frames a second about 5 s after the first picture.
  The wait before that picture stays (46 s in that run).
- With an empty cache the city took 20.7 s in Chrome before tonight.
- A field starts in the thick haze of the lowest tier and clears when its tier is chosen. The one day haze of the
  quick light's branch ends that.
- An own file (`TWPICE_subvolume_256x256_5km.nc`) dropped on the start page flies in both browsers, after the question
  which variable is ice; a light of 1 million photons took 8 to 11 s; a still was saved. A text file is refused by name.

## Walked again with Glimpse's new light, 22 December, 01:15 to 01:50

197c9c2 with this branch's changes, Chrome 149, 1440 x 820, one run each; the card was shared at times. Cold is a new
browser with an empty driver cache; "again" the same page after going back to the start page; "returning" a new browser
with the driver's cache kept.

| RTX 5080, first picture after the click | cold | again | returning | a new sun, until its light is whole |
|---|---|---|---|---|
| Utah coarse | 1.4 s | 1.0 s | 1.1 s | 0.7 s |
| Marine congestus coarse | 1.8 s | 1.4 s | 1.5 s | 2.2 s |
| RCE (CM1), RCE (DALES) | 1.6, 1.6 s | 1.1, 1.0 s | 1.2, 1.1 s | 2.2, 1.9 s |
| RCE (SAM) | 6.6 s | 1.0 s | 1.3 s | 14.9 s |
| DYCOMS | 1.8 s | 1.4 s | 1.4 s | 1.0 s |
| Stratified | 2.2 s | 2.3 s | 1.7 s | 11.3 s |

The three long ones have not been repeated on a quiet card. To Witness and back took 0.2 to 1.5 s, and the two pictures'
means are within 4 of 255 (Utah's was not measured). No page threw and the card was not lost.

Radeon 610M: Utah coarse 2.9 s and DYCOMS 3.2 s to the first picture, a new sun 17.1 and 9.0 s, Witness 7.5 and 2.3 s,
back 5.0 and 2.8 s. A file with a nest (made from the TWP-ICE test field): both questions, the flight on Glimpse's old
march, Witness greyed with the reason, another sun, ice detection and a still.

## And on the joined tree, 22 December, 02:23 to 03:15

8313cdb, with the grid toward the sun by lines, and this branch's fixes as they were made. The same walk, all ten demos,
then each demo once more with every frame it drew kept and compared (960 x 540): the opening, the sun dragged, the haze,
the four tiers, Witness and back, a still, and flight. Other jobs were on the card for much of it, `tests/ui` for one,
so the times are upper bounds.

| RTX 5080 | cold | again | returning | a new sun, until its light is whole |
|---|---|---|---|---|
| Utah coarse | 2.0 s | 1.0 s | 1.1 s | 1.0 s |
| Marine congestus coarse | 2.0 s | 1.3 s | 1.5 s | 1.8 s |
| RCE (CM1), RCE (DALES) | 1.8, 1.9 s | 1.0, 0.9 s | 1.0, 0.9 s | 1.2, 0.8 s |
| RCE (SAM) | 1.9 s | 1.1 s | 1.0 s | 1.1 s |
| DYCOMS | 1.6 s | 1.3 s | 1.7 s | 1.0 s |
| Stratified | 2.1 s | 1.8 s | 1.9 s | 4.8 s |
| TWP-ICE | 3.0 s | 3.8 s | 3.5 s | 1.2 s |
| Congestus | 3.6 s | 3.2 s | 3.4 s | 1.9 s |
| Utah | 5.5 s | 5.6 s | 5.4 s | 7.8 s |

Sixty frames a second right after every opening. No card lost and no Xid line over the ten. Glimpse's and Witness's
pictures at the demo's own sun are within 9 of 255 in the mean (TWP-ICE; the others within 4). Frames that stood alone,
unlike the one before and the one after, there were none.

Also walked, in Chrome: an own file tiled and not, with its light computed for Witness; a nested one; stills by the three
renderers and videos by Glimpse and Witness; the city and back; Basic, "Fly less" and "Fly more".

In Firefox, at 1440 x 820: Utah coarse and DYCOMS with all of the table's steps (first picture cold 3.7 and 4.0 s, again
1.3 and 1.6 s, a new sun 1.1 and 0.9 s); an own file tiled and not, its light for Witness, ice detection; and a still by
each of the three renderers, their mean colours within 1 of 255 of Chrome's. Tiling the own file took 8.2 s there and
1.6 s in Chrome: once each, not looked into. No video was made in Firefox on this tree.

Then 81f6792, which has the grid toward the sun faster again: Utah coarse, stratified, RCE (CM1) and congestus frame by
frame, no frame alone; RCE (SAM), TWP-ICE and Utah by the table's steps, cold 2.1, 2.4 and 5.5 s. `tests/ui` was on the
card all that time.

And 495bd5c, where the first frame of a view is softened by its own history (FRAME's), on RCE (SAM) and DYCOMS frame by frame:
no frame alone. The first frame of a flight and of the switch to Witness is a soft one now where it was a grainy one.

What it found:

- Under another sun or haze the last light's picture showed through the new one for some ten frames, as outlines round
  the clouds and dark patches on the sea, and as blocks for .3 s where the automatic quality was choosing meanwhile. The
  frame history held it. It starts again there now. The first frame's mean distance from the settled picture (High, of
  255): SAM RCE 11.8 before and 4.8 after, DYCOMS 14.4 and 1.4; on 495bd5c 1.9 and 1.5.
- Picking a tier put the exposure back to its default, too bright until it was metered again (stratified, 171 to 174 where
  158 is right). The metered one is kept.
- Leaving a flight while its light was being made logged an error.
- "Depth toward the sun: 0.00 GiB" for a small file: in MiB now.

## Frames waiting on the card

The flight gave the card a frame at every beat of the screen, whatever still waited there. Lou found it as the app's
"The graphics card does not answer." over a card that was at work: its question waited behind the frames. In flight in
Chrome without a window, W held, before and with a limit of two unfinished frames (`LIVE_FRAMES_OUT_MAX`, viewer/loop.js):

| | the last frame was finished after | with the limit |
|---|---|---|
| Radeon, DYCOMS, High picked by hand, 14 s, 1440 x 820 | 35 s, with the false message | 0.5 s, no message |
| Radeon, DYCOMS, automatic (Low), 18 s, 1920 x 1080 | 7.2 s | at once |
| 5080, RCE (CM1), automatic (High), 12 s, 1920 x 1080 | 7.6 s | at once |

- *The card's work is the same.* DYCOMS at High on the Radeon, its grid filled first: 40 frames finished in 10 s with no
  limit and with one, two and three. RCE at High on the 5080 at 1440 x 820: 318 in 6 s without and 303 with, 5 % fewer.
  A frame that holds the beat (5080 DYCOMS; Radeon DYCOMS at Low, 1440 x 820) is as it was.
- Without the limit a grid asked for by a new tier had not been filled on the Radeon after a minute; with it, in 21 s.
- Firefox holds its own frames back: the same with the limit and without.
- The frame's time by the screen's beat is what the frame costs now, also without a window. On automatic the tiers flown
  were the same with and without over DYCOMS and congestus on the Radeon and RCE, stratified and congestus on the 5080,
  reached up to three seconds apart.
- *Not known:* how far a visible Chrome fell behind, which may hold frames back by itself. All of this is without a window.

## Left

- **The graphics card was lost once with Glimpse by day drawn by Witness's march**: `test_every_demo` on the large Utah
  field, research mode, RTX 5080, 22:57. LIGHT found what hangs it, and its fix is a9d0445 (`quick-light.md`, "What hung
  the card"). `test_every_demo` has been run whole since, with the rest of `tests/ui`, and passed.
- **Glimpse's sea turns white as the field of view narrows** (opening view of Utah coarse, 30°); Witness's does not.
  By day this ends with the quick light's branch: FRAME measured the sea there within one level of Witness's. It stays
  for a visitor's own nested file, which Glimpse's old march draws.
- **A flight into the sun opens too bright.** Until the automatic quality has chosen, the exposure is the default 4.0; then
  it is metered and glides down. Marine congestus coarse: mean 176 of 255 for 1.2 s, then down to 112 in another 1.5 s.
  A still meters first (`_meterCaptureExposure`); the opening could too. It changes how every demo opens, so not done.
- **RCE (CM1) opens at Medium on the RTX 5080, though High would fit.** With nothing else on the card, 81f6792, 1440 x 820:
  Medium three loads of three, 7.5 to 8.3 ms by the app's probe; RCE (SAM) and Utah High three of three. The climb prices
  High at 3.6 times Medium (`WITNESS_COST_RATIO_TO_NEXT`, the dearest step seen on the 5080), which misses the budget. Let
  on to High by a smaller ratio, in the page only, the same probe read 19.5 to 20.7 ms over four loads: 2.5 times, and
  inside 1000/30 ms. The ratio holds for every field and card, so it was left alone.
- With other work on the card the automatic quality settles anywhere: RCE (SAM) at Minimal, Medium and High, Utah three times
  at Low, while `tests/ui` ran. It is what it is for, but no tier read in such an hour says anything.
- "Custom" under Render image has nothing to set there: it means the settings of the quality panel. Asked Thomas.
- Cyberpunk's menu says "Time of day" and "sun to the NW" for what is the moon. Asked Thomas; moving the moon is part of
  his Witness-over-the-city item.
- The nested file's walk under Glimpse's old march is Chrome's alone.
- Safari and Windows have not been tried. Firefox was driven by hand-written scripts, not by `tests/ui`.
