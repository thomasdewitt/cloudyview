# A first visitor's flight through the draft set

2026-12-18, Kestrel Updraft (Claude Opus 5.5). Nothing here is fixed; this is the list.

Flown: core 76297a7 (before witness's faster march, 0f66de6) with the draft demos in
`cloudyview-mc/temp/witness-demos`, read only. All ten demos in research and basic mode, in glimpse
and, on the four that have lighting (utah-convection, congestus, stratified, dycoms), in witness.
Also the start page at three window sizes, the whole tutorial, the night city's small demo, my own
file (a 128 x 128 TWP-ICE piece), stills and recordings.

How: headless Chrome on the RTX 5080 at 1920 x 1080, with clicks and keys sent by script. The card
was shared, so times are what a visitor waited here and not measurements. Not tried: a real mouse
(looking around), fullscreen, rendering a video to the end, a behold still, flying on a phone or a
slower card, and the full-size congestus field over the city.

No page errors and no console errors anywhere. Every demo opened.

The pictures are in `/home/thomas/code-and-data/cloudyview-mc/temp/visitor-flight/`, which git
ignores: the sheets named below (`sunset.jpg` and so on) at the top, and every still in one folder a
demo, with a `log.txt` of every message shown.

## Breaks, or looks broken

1. **The Sunset button gives a nearly black picture in witness.** All four lit demos, research.
   The sun screen previews an orange sunset (glimpse's), and what comes after computing is almost
   black. Mean brightness of the stratified picture, 0 to 1: 0.41 in the preview, 0.08 in witness;
   dycoms 0.03, utah-convection 0.05, congestus 0.07. Exposure by hand at the slider's end (16)
   brings stratified to 0.18: a dusk, still dim. At 3° elevation it is a good sunset, so the
   trouble is between 3° and the button's 0.5°. Expected: something like the preview.
   (`sunset.jpg`)

2. **The picture's brightness in witness depends on when the quality dropped.** Auto quality mostly
   settles on Minimal for witness here, and Minimal has auto exposure off (`constants.js:677`), so
   the exposure stays wherever it had got to. On stratified it stayed at 1.06 with the sun at 10°,
   1.35 at 6° and 3.89 at 3°; the 10° picture is dull for that reason. The Quality panel's advanced
   part then says "Exposure (auto: off)", though the visitor turned nothing off.
   Expected: the exposure follows the picture at every quality.

3. **After saving a still, R records nothing.** Stratified, research, witness; not tried in
   glimpse. Saving leaves the flight paused with no panel open, waiting for a click. R then
   says "Recording the flight path" and shows the REC mark, W does not move, and the second R says
   "Too short to be a track — nothing recorded." Expected: R asks for the click first, or resumes.

4. **At sunset "Preparing the lighting…" takes most of the wait and shows no progress.** Congestus:
   7 s of photons with a percentage, then 53 s of "Preparing the lighting…". The message at the end
   says "computed in 7 s". Stratified: 16 s and 7 s. At midday congestus took 8 s in all. The
   panel's own estimate, "about 7 s", came before a stratified sunset that took 23 s.
   Expected: the estimate and the final message cover the whole wait.

5. **Messages cover each other.**
   - "Saved a 1920x1080 witness still." never shows: "Preparing witness's grid of the depth toward
     the sun at half resolution…" replaces it at once. The still took 59 s, so the visitor is
     waiting for exactly that message. (Twice out of two.)
   - Messages land on the panels' own controls. They hide the end of "For video: press R while
     flying to record a track." in the still panel, and two sliders in the Quality panel.
     Only the sun screen moves them out of the way. (`messages.jpg`)

## Reads oddly: words

6. **Ice colours.** The tutorial says "magenta for liquid, cyan for ice"; the menu says "liquid red,
   ice cyan", the message says "liquid burns red", and the picture is red.
7. **Basic mode has no Quality row**, but every flight there begins with "Auto quality: set to High —
   change any time in the menu."
8. **"Auto quality" speaks very often in witness**: on switching renderer, on opening and closing the
   sun screen, on ice detection, and as "testing Low", "testing Medium" while flying.
   "Preparing witness's grid of the depth toward the sun at a quarter of full resolution…" comes
   with most of them, and means nothing to a visitor.
9. **Witness in basic mode.** G works there, the menu has no row to go back with, and Time of day
   opens the research sun screen with aerosol extinction and photon counts. (Marigold has the first
   part for Thomas already.)
10. **The tutorial does not mention the Lighting model row** in its research part, nor G.
11. **The night city's menu says "Current: 77° zenith, sun to the NW"** with a moon in the sky.
12. **Files named differently from their titles.** "STEAM high-based convection", "Utah summer
    cumulus congestus", shows "demo_desert-convection.nc". The coarse marine demo and the full one
    both show "demo_marine-congestus.nc".
13. **The Utah coarse demo, which is Basic's first flight, opens with the sun due north** at 45°
    elevation ("sun to the N"). It never is there in Utah.
14. **The terminal command for stratified carries `--haze -0.038`**, a negative haze. It is the
    demo's own look from its meta.json; a reader of the command will wonder.
15. **The terminal panel offers glimpse and behold while witness is drawing.** The code says why;
    the panel does not.
16. **The still panel greys out "witness" while glimpse is drawing** and shows no reason.
    The Size buttons and the row under them touch. (`messages.jpg`)

## Reads oddly: pictures

17. **Witness beside glimpse is grey and soft.** The first G on each demo goes from blue sky and
    sharp cloud to a flat grey-blue sky and blurred cloud edges. Part is the haze it computes, part
    the low quality (a quarter of the window's resolution when parked) and the held exposure of
    number 2. At Medium, at midday, congestus looks good. (`openings.jpg`)
18. **Witness's sea is grey and speckled**, with black dots for a moment after flying, and has no
    wave shapes away from the sun's reflection. (`sea.jpg`)
19. **Coloured rings round the sun in witness**, on dycoms, utah-convection and my own file. I take
    them for the corona, which is meant; a visitor may take them for a fault. The post could say so.
20. **Glimpse, congestus opening: a faint straight line across the blue sky**, right of centre, a
    slightly darker blue below it. (`glimpse.jpg`, contrast raised)
21. **Glimpse, stratified opening: the cloud deck ends in an arc** well above the horizon, with a flat
    violet band under it. From above, the deck fades the same way and there is no horizon.
22. **Glimpse, dycoms at Sunset: the sun is a wide slab**, cut flat by the deck above and the sea
    below. Streaks fan out from a point on the horizon in the opening view: the 3.2 km field
    repeating.
23. **Glimpse, rce and rce-sam: square shadows on the sea** and square small clouds. They are the
    200 m cells; rce-dales hardly shows it.
24. **Glimpse, coarse marine congestus opening: two thin dark streaks** on the bright water at lower
    right. I take them for shadows of small clouds.
25. **Night city at Low: the tops of the far towers are smeared upward.** (`glimpse.jpg`)
26. **The start page's list of demos has a white scrollbar** on the dark page in research mode.

## If the code goes live before the data

The six demos with ice files in the old format: utah-convection-coarse, marine-congestus-coarse,
twpice, rce, rce-sam and rce-dales. All six fly normally in glimpse and say the same things:

| where | what it says |
| --- | --- |
| menu, Lighting model (research) | "witness needs this demo's ice file, which is in an older format. witness is unavailable here until it is updated." |
| G, both modes | "Not switched to witness: " and the same two sentences |
| menu, Ice detection, and I (research) | "This demo's ice file is in an older format, so ice detection is unavailable until it is updated." |

- **One of them, utah-convection-coarse, is the "Fly less detailed clouds" button** in basic and
  research mode, so a visitor who takes the modest choice cannot have witness until its ice file is
  written again.
- The research tutorial, replayed on one of them, explains ice detection while the row is greyed out.
- "until it is updated" reads as if the visitor could update something.
- **On the site's own data as it is today it is nine demos, not six**: every demo with ice there has
  the old format, and none has a lighting file (read from the meta.json files, not flown). Witness
  would be offered on dycoms alone, through the sun screen.

Before going live, then: new-format ice for every demo that has ice (the draft set has done
utah-convection, congestus and stratified), and a lighting file for every demo that should show
witness at once. Where there is none, the visitor computes it first; that path works (my own file:
5 s).

## What worked without remark

The tutorial from end to end; the Lighting model row and G doing the same thing; ice detection from
witness and back; Cancel from the sun screen and from a running computation, which brings back the
earlier lighting; leaving for another demo; opening a file and choosing "No ice"; recording a flight
under witness; the start page at phone width; the menu and the sun screen at 1280 x 720.
