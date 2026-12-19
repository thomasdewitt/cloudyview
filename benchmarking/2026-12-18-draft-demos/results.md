# A complete demo set for the draft

2026-12-18. The set is `cloudyview-mc/temp/draft-demos`, not in git: ten demos
and the cyberpunk backdrop, every file a file of its own. The site's set and
the draft's earlier one (`temp/witness-demos`) were read and not changed.

## What each demo holds

| demo | field | download, MB | ice, MB | levels | lighting |
|---|---|---|---|---|---|
| utah-convection | bricks | 559.8 | 19.43 | even | sun 65, 45.5 |
| utah-convection-coarse | whole | 8.9 | 0.59 | even, written | none |
| congestus | bricks | 239.8 | 0.28 | even | sun 100, 51.5 |
| marine-congestus-coarse | bricks | 36.1 | 0.05 | even, written | none |
| stratified | bricks | 65.8 | 0.88 | even | sun 277, 30 |
| twpice | whole | 186.4 | 1.59 | uneven, written | none |
| dycoms | whole | 63.6 | none in the run | even | sun 211, 30.5 |
| rce | whole | 14.7 | 0.16 | uneven, written | none |
| rce-sam | whole | 3.2 | 0.12 | uneven, written | none |
| rce-dales | bricks | 1.9 | 0.06 | uneven, written | none |

The download is the field's, as the index quotes it. A lighting is named by
its sun's azimuth and elevation.

## How it was made

- The four with lightings are copies from `temp/witness-demos`. Files that
  meta.json does not name were left out: the old `light_mc.*`, which nothing in
  the repository reads, and `volume.bin.gz` where the field is in bricks.
- The other six are copies from the site's set, then `prebake_demos.py
  --ice-only`, `--bricks-only` and `--index-only`, each with `--out` the set.
- **The ice is from the model output**, none of it from the old per-voxel
  files: STEAM's in `turbulon-model/demos/fields`, the others' in
  `cloudyview/data/demos`.
- **The levels' heights are added** to the six (`check_set.py
  --write-levels`). Asked for by nobody for this set; they follow Thomas's
  ruling of the levels read at their own heights, and a new bake writes them.
  Without them twpice, rce, rce-sam and rce-dales are drawn on even levels:
  the worst level of twpice, at 4023 m, is drawn at 5778 m.

## Held to the sources

`check_set.py`, all ten: no voxel of the extinction differs from the source's
or from the site's, no block of the ice from the source's, and the heights fit
the box. The same blocks made from the old per-voxel files would be within 1 of
255, but for 1767 blocks of twpice and 4813 of rce. That comparison shares none
of the new files' code but the block sums.

## In the browser

- **The suite** (`tests/ui`), run by Kestrel on d260a06 with this set: 121
  passed. Its closing list names the six without a lighting and nothing else.
- **Ice detection on every demo.** The suite asks each demo whether the ice row
  can be pressed, and presses it on one. `ice_flights.py` presses I on each:
  it came on in all nine that have ice, and the page logged no error. (Chrome
  with d260a06's `web/`.)
- The stills are red below and cyan aloft. TWP-ICE's is nearly all red. That is
  the run: along six sightlines through its source fields the cloud seen is at
  3.6 to 4.5 km and holds no ice, and the ice's share of the extinction passes
  half only at 10 km.

## What the heights change

`level_stills.py`, the demos' own stills, without the heights and with them:

| demo | mean change, of 255 | pixels changed by more than 10 |
|---|---|---|
| twpice | 24.8 | 67 % |
| rce | 25.2 | 55 % |
| rce-sam | 17.2 | 48 % |
| rce-dales | 11.4 | 25 % |

Low cloud comes down, so the opening views change. Most in rce, where the cloud
that stood beside the sun no longer does and a large one fills the left, and in
twpice, where the dark deck reaches lower. Those views were chosen by eye on
even levels.

## What it still lacks

- **Lightings on six.** They are to be made on this set: a lighting records its
  demo's levels and files, and is refused where they differ. A flight never
  opens under a sun below 30 degrees (`MIN_START_SUN_ELEVATION`), so
  marine-congestus-coarse, whose own is at 4.5, opens at 30 as stratified does.
- **Heights on the four with lightings.** All four are even, so they are drawn
  right without. Writing them would have their lightings refused.
- **The start page's pictures** of the four uneven demos were made on even
  levels, so a flight does not open on quite the picture that was clicked.
