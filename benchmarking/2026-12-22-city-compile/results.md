# How long the night city takes to start (2026-12-22)

The wait of a visitor whose browser has never seen the shaders, from the click on
"fly" to the first picture. Each trial is a new headless Chromium 1228 with an empty
profile and the browser's, NVIDIA's and Mesa's shader caches off (`compile.mjs`,
rows in `times.jsonl`). The demo is served from this computer, so there is no
download in these numbers.

| | before (`d13d76a`) | after |
|---|---|---|
| RTX 5080 | 12.6 s (12.6, 12.6, 12.7) | 5.3 s (5.3, 5.3, 5.3) |
| Radeon (integrated, RDNA 2) | 17.6 s (17.1, 17.6, 17.6) | 2.9 s (2.8, 2.9, 3.1) |
| RTX 5080, browser held to 4 cores | 19.2 s | 6.2 s |
| Radeon, 4 cores | 20.2 s | 3.2 s |
| RTX 5080, one program at a time | 36.5 s | 13.1 s |
| Radeon, one program at a time | 35.9 s | 6.3 s |

The rows of three trials give the median; the others are one trial. "One program at
a time" makes each wait for the one before, as Firefox does, but in Chromium:
Firefox itself was not timed. Nor was a Mac, nor Chrome in a window.

## What it was

A graphics driver compiles all the code an entry point can reach, every call
written out in place, and does not see that a branch is dead because an argument is
constant. The fifteen programs that shade the city shared one function that was
told the class of surface by a constant, so each of them held the shading of every
class. One that shades nothing took 1.6 s by itself.

## What was done, in the order of what it saved

1. **A shading program holds its own class's code alone** (`city/shade.wgsl`,
   `passes.wgsl`). 12.6 to 7.1 s on the 5080 and 17.6 to about 5 s on the Radeon,
   timed to the end of the loading screen.
2. **Compiling starts at the click.** All the city's programs but one
   (`fs_city_mirror`, the wet street that sees the clouds) read nothing of the cloud
   field, so they no longer wait for it to download. Here that is about a second; on
   a real connection it is the length of the download.
3. **A program is given only the source it reaches** (`shader.js` `only`). The city's
   module is 1.15 MB, which the browser went through again for each program: 130 ms
   each. The largest is now 197 kB, the smallest under 1.
4. **A program is compiled once for all the settings it cannot tell apart**
   (`shader.js` `switchesRead`), and kept for the graphics device
   (`renderer/programs.js`), so another cloud field over the city compiles only what
   is new. 60 programs became 51.
5. **What the first picture does not need waits until there is one**: the
   neighbouring tiers' programs start when the field has loaded.

What is left on the 5080 is one program, the facade's relief (`fs_city_shade_relief`,
4.6 s among the others, 2.0 s alone). It is the shading of a whole facade.

## What did not help

Asking for the slowest programs first: no difference on either card, nor on 4 cores.

## That nothing else moved

- Stills, day and city, at all four tiers, in the browser: the same bytes
  (`tools/pinned_still.mjs`). The Python host's six city views at three tiers in raw
  float: identical (`tools/soar_shader_ab.py`).
- A city frame in flight costs what it did (`frame.mjs`, 1080p window, median of the
  runs, `frames.jsonl`):

| | High | Medium | Low | Minimal |
|---|---|---|---|---|
| RTX 5080, before / after (ms) | 5.8 / 5.8 | 2.7 / 2.7 | 2.4 / 2.4 | 1.5 / 1.5 |
| Radeon, before / after (ms) | 186 / 186 | 71 / 71 | 45 / 45 | 22 / 22 |
