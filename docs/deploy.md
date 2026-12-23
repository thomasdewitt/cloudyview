# Deploying soar to thomasddewitt.com

Soar is static, and it is one folder at the site root —
`thomasddewitt.com/soar/` (moved from `/thought-cloud/soar/` on 2026-08-18).
The folder is a single self-contained artifact, so the demo set lives
*inside* the app rather than beside it, and deploying is copying one
directory.

    uv run python tools/stage_deploy.py --clean

writes `dist/soar/` — ~1.2 GB, laid out exactly as it must sit on
the site. The repo tree matches the site tree: `web/soar/demos/` here is
`/soar/demos/` there — literally, since 2026-08-19: `web/soar/demos` is a
**symlink into the site repo** (`personal-webpage/soar/demos`), which is the
canonical home of the baked set (on the Fedora box it is a folder of its own,
below). Staging follows the link and copies the demos into `dist/` like any
other opaque asset.

Copy it into the site repo (the working directory is `personal-webpage`;
the R2 bucket it deploys to is named `personal-website`) with

    rsync -a --delete dist/soar/ ../personal-webpage/soar/

then deploy from the Mac with `scripts/sync-to-r2.sh` as usual.
`--delete` is what drops the previous build's fingerprinted names —
see "Stale fingerprints" below for why it must be rsync in place and
NOT a delete-then-copy of the folder. The result:

    https://thomasddewitt.com/soar/          the app
    https://thomasddewitt.com/soar/demos/    the baked fields

The canonical URL is already in `web/soar/index.html`, and the app finds its
demos at a plain relative `./demos` — no hostname is compiled in, so the same
folder works from a local `http.server` and from the site without a build-time
substitution.

## The demo set

A demo is a folder of `web/soar/demos`, and `meta.json` names every file in
it: the cloud field (`volume.bin.gz`, or `bricks.bin.gz` with
`brick-index.bin.gz` where at most half of its bricks hold cloud), the
ice's share of the extinction per block (`ice.bin.gz`), the minimap, the
still, and witness's ready-made lightings. `tools/prebake_demos.py` makes all
but the lightings from the model output in `data/demos`.

There is one format, and `meta.json` names it under `"schema"`. The app and the
Python tools refuse a demo of any other (`demovolume.py` `SCHEMA`,
`constants.js` `DEMO_SCHEMA`), so **the app and the demo set are published
together**. A change to what a demo's files mean changes the schema, which is
also in the address the app fetches them at, so no cache answers with an
earlier format's file.

A lighting is one file per sun, named under `"lights"`:

    uv run python tools/demo_light.py web/soar/demos/ID --sun AZ EL --out SCRATCH/ID

makes it at 100 million photons and prints the block to append to `"lights"`,
which says the sun and, where the field has ice, the crystals it was made
with (the default ones, `scattering.py`; the app offers a lighting under its own
crystals alone); the file is then copied beside the demo's others. The tool
writes nowhere else, by design. A lighting names its demo's field and ice files by size and
checksum and is refused when either has changed, so it is made last and made
again after a re-bake.

Since 2026-12-20 every demo has one lighting, at the sun the app opens it
with: its own sun, raised to 30 degrees where that is lower (`scene.js`
`startSun`). On the Fedora box `web/soar/demos` is a folder of its own that
holds this set; the site repo's copy there is the released app's, of an earlier
format, and is replaced when this app is published.

## Why fingerprinted filenames

Every module, overlay shader and stylesheet is emitted as `name.<hash8>.ext`,
with the hash covering the file *and its whole transitive dependency set*, so
changing `constants.js` renames every module that reaches it. The import graph is
rewritten to match. Edge caching and the zone's 4 h browser TTL then cannot
serve a stale mix: a changed file is a new URL, an unchanged one keeps its
name and stays cached.

`index.html` is deliberately **not** fingerprinted — it *is* the canonical
URL. It is the only file that must revalidate, and it is 2 kB.

Left alone for the same reason in reverse — never imported, fetched by
constructed paths, effectively immutable: `vendor/`, `ocean/`, `city/`,
`demos/`.

The renderer's shader (`shader/`) is fetched by constructed paths and does
change. Staging puts its files under a folder named by a hash of all of them,
`shader/<hash>/`, and writes that folder into `shader/manifest.json` as
`root`. The app fetches the manifest with revalidation on every load and the
files from under its root (`shader.js`), so a shader URL's content never
changes and the files of two builds cannot be joined. `rsync --delete`
removes the previous build's folder; a browser holding a manifest older than
that gets a 404 and says so, where a mixed module would have rendered
something wrong. This was checked by booting a staged build locally; it has
not yet been through Cloudflare, so the first deploy after 2026-11-11 is
worth one look at the Network tab.

The tool refuses to emit a tree it cannot vouch for. It fails on a reference
it cannot resolve, a renamed file still named somewhere by its old name, a
module that does not parse (`node --check`), an unexpected file extension, or
missing HDF5 filter plugins.

## Stale fingerprints

Fingerprinting means old builds leave files nothing references, and
`rclone sync` would keep uploading them until the bucket held every build
ever shipped — so the copy has to remove the previous build's names, not
merge over them.

This used to say "replace the folder wholesale". **Do not** — and do not
point `--out` at the site repo either. Since the demos symlink
(2026-08-19), `personal-webpage/soar/demos` IS the canonical demo store,
and `web/soar/demos` reaches it through the link: deleting the folder
first destroys the only local copy of 1.2 GB of baked fields before the
copy restores it (or doesn't, if it fails midway) — and `stage_deploy
--clean --out <site repo>` would rmtree it and then find its own source
gone. `rsync -a --delete` in place does the same cleanup with no such
moment: staging preserves mtimes, so the unchanged demos are skipped
outright and an app-only deploy touches ~500 kB of fingerprinted files.

## Before this ships: load it once on Windows

Not done as of 2026-12-20, and no machine of the project can do it.

Chrome and Edge on Windows zero-fill a texture before its first partial
write. One that is not made as a render target they fill from a single
buffer in memory, the size of the whole texture with its rows padded to 256
bytes, and Direct3D 12 allows no buffer over 2 GiB. Since 2026-12-20 a
cloud field's texture is a render target only where that buffer would be
over 1.5 GiB (`web/soar/volumetexture.js`, `VOLUME_CLEAR_STAGING_MAX_BYTES`),
because the usage makes it slow to read on the cards it was timed on.
Utah's bricks need 1.35 GiB, and are now filled from memory.

**How to load it.** WebGPU is only there on a page from https or from
`localhost`, so this box's address typed into a browser on the Windows
machine will not do. Either copy the staged `dist/soar/` there and serve the
folder that holds it on that machine's own `localhost`, or serve it here and
tunnel. Here:

    python3 tools/dev_server.py --demos DEMO_SET

and on the Windows machine, then opening http://localhost:8765/soar/ there:

    ssh -N -L 8765:localhost:8765 USER@THIS_BOX

The demo set must be the one that ships: `utah-convection/meta.json` has
`bricks` under `volume`. Stored whole, as on the site until now, Utah is
over the line and tests nothing new.

**Which machine.** Chrome or Edge, not Firefox, which is not built on the
same code. The one to worry about has integrated graphics, where that buffer
and the texture share one memory, or 8 GB in all.

**What to load**, in Research mode, where the menu has "Lighting model" and
"Quality". By their names in the list, and never the coarse ones: Utah is
"STEAM high-based convection", congestus "STEAM marine cumulus congestus",
stratified "STEAM stratified cirrus".

| | asks for | GiB in one buffer |
|---|---|---|
| Utah, to the end of its load | the bricks | 1.35 |
| Utah or congestus, flown under glimpse | glimpse's stored shadows | 1.00 |
| Utah or congestus under witness, Quality at Minimal, then Low | witness's grid, made again in flight | 0.50 |
| stratified under witness, Quality at Low, then Medium | the same | 0.75 |

Only the first is new. The others have never been a render target.

**What to expect if it fails.** "The graphics card ran out of memory.", the
tab lost, or a stall of many seconds: at the first part of the download for
the bricks, in flight for the grid. Not the message of September, "Buffer
size exceeds the max buffer size limit": every buffer here is under it.

**If the bricks fail,** lower `VOLUME_CLEAR_STAGING_MAX_BYTES` to 1 GiB. Of
the demos that makes Utah's bricks alone a render target again, and slow to
read as they were. It takes away the 1.35 GiB and none of the others:
glimpse still needs its 1.00 on Utah and on congestus. Two tests in
`tests/app/test_soar_volume_upload.py` then fail and are to be changed with
it: `test_the_render_target_usage_is_by_the_clear_s_staging_bytes`, which
holds the line's value, and
`test_the_demos_bricks_are_read_without_the_render_target_usage`, which
holds every bricked demo under it.

**How little is known:** one person's report that the coarse congestus,
about 0.5 GiB, loaded on Windows; nothing between that and 2 GiB. Whether
the usage slows reading on Windows or on a Mac is not known either: only
Linux (Vulkan) was timed.

**Worth doing first, with no setup:** open the site as it is now on that
machine and fly the fine congestus. It is still stored whole there and made
as a render target, so it says whether September's fix works
(`docs/soar-bugs.md`, 23). Once this ships no demo can say that.

## Before committing on the site repo

**The field data must never enter the site repo's history.** It is what
Thomas has asked for twice, and it is the one mistake here that cannot be
undone by a later commit.

That is now enforced rather than remembered. `personal-website/.gitignore`
ignores `*.gz` and `*.bin` globally, and un-ignores only `.json`, `.webp` and
`.so` under `soar/` — so the metadata, the stills and the HDF5
filter plugins are versioned and every volume is not. (An earlier version of
this file said `*.gz` was NOT ignored, which was true when it was written and
is why the rule exists.)

Checked on 2026-08-15, against the seven-demo build: a full `git add` there
stages **43 files, 1.8 MB, no `.gz` and no `.bin`** — the largest is a 250 kB
still. The largest blob in that repo's whole history is 4.2 MB of vendored
h5wasm. Worth re-running both checks after adding a demo, since it is the
`.gitignore` doing the work rather than anybody's care:

    git add -An soar | sed "s/^add '//;s/'$//" | grep -E '\.(gz|bin)$'
    git rev-list --objects --all \
      | git cat-file --batch-check='%(objecttype) %(objectsize) %(rest)' \
      | awk '$1=="blob" && $2>1e7 {print $2, $3}'

Both should print nothing.

Ignoring the volumes costs nothing at deploy time: `rclone` syncs the working
tree and never reads `.gitignore`, so the data still ships. cloudyview is the
source of truth for it either way — every byte under `demos/` is reproducible
from `tools/prebake_demos.py` and the source fields.

### The consequence, which is sharp

`sync-to-r2.sh` runs `rclone sync`, and **sync deletes bucket objects that are
not in the local tree.** Any tree that lacks `soar/` — a fresh
clone, or the Mac before you copy the folder across — will, on a routine
deploy for some unrelated essay, **silently delete soar and all 1.07 GB of
demos from the live site.**

That guard is now in `scripts/sync-to-r2.sh` (added 2026-08-28): it
refuses to sync unless `soar/demos/index.json` exists in the tree.

## Cloudflare

Since the 2026-08-18 move to the site root, the old URL
`/thought-cloud/soar/` no longer exists in the bucket. Anyone holding the
soft-launch link gets a 404 unless a Cloudflare redirect rule maps
`/thought-cloud/soar/*` → `/soar/$1` (301). Worth adding at the dashboard
when deploying this move.

Nothing to change, and one thing that got simpler: soar no longer probes for a
demo root, so there is no request whose 404 depended on your rewrite rules
behaving. There is one root, relative to the page.

`soar/demos/` needs no `index.html`. It is fetched only at paths carrying
extensions (`index.json`, `volume.bin.gz`, `still.webp`), so the
trailing-slash rewrite never fires on it. It is an asset directory, not a
"thing", and it sits inside a slug that does follow the convention.

### Check after the first upload

Two Content-Types, one `curl` each. Both are cheap to fix and miserable to
diagnose from a blank page:

```bash
curl -sI https://thomasddewitt.com/soar/main.<hash>.js | grep -i content-type
```

must be `text/javascript` or `application/javascript`. If R2 serves
`application/octet-stream`, Chrome's strict MIME check refuses the module and
the page renders nothing. (The staging tool already renames mediabunny's
`.mjs` to `.js` for exactly this reason — `.mjs` is missing from Go's builtin
MIME table, which is what rclone falls back to on macOS.)

```bash
curl -sI https://thomasddewitt.com/soar/demos/rce/volume.bin.gz | grep -i content
```

must **not** carry `Content-Encoding: gzip`. The volume is gzipped on purpose
and soar decompresses it itself with `DecompressionStream`. If the edge also
advertises it as gzip-encoded, the browser decompresses first and soar then
decompresses plaintext and fails. `Content-Type: application/gzip` is correct.

### Not listed yet

Soar is deliberately absent from `thought-cloud/data.js`, so it stays off the
hub list, the embedding map, and `sitemap.xml`. The URL works and is
shareable. Register it there when the blog post is ready; `build_seo.py` and
`embed_thought_cloud.py` pick it up on the next deploy.

Worth adding to `robots.txt` at that point:

    Disallow: /soar/demos/

so crawlers do not pull 1.07 GB of binaries.
