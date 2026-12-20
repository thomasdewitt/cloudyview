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
canonical home of the baked set. Staging follows the link and copies the
demos into `dist/` like any other opaque asset.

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

## Before this ships: load Utah once on Windows

Not done as of 2026-12-20, and no machine of the project can do it.

Open `utah-convection` in Chrome on a Windows machine and let it load to
the end. Its field is stored as bricks, and since 2026-12-20 the texture of
its bricks is made without the usage that let Chrome on Windows zero-fill a
texture as a render target (`web/soar/volumetexture.js`,
`VOLUME_CLEAR_STAGING_MAX_BYTES`): that usage made the bricks 1.3 to 2.3
times slower to read where it was measured (Vulkan on Linux). Without it,
the first write into the texture makes Chrome's D3D12 backend stage the
whole of it in one buffer, 1.46 GB for Utah, under D3D12's 2 GiB cap by
about a quarter. Fields under the cap loaded that way on Windows until
September 2026, but no bricked Utah ever has.

What to look for: the load ending with an error (the September one read
"Buffer size exceeds the max buffer size limit"), the tab lost, or a stall
of many seconds at the first part of the download.

If it fails: lower `VOLUME_CLEAR_STAGING_MAX_BYTES` from 1.5 GiB to 1 GiB.
That puts the usage back on Utah alone (the other bricked demos stage
0.78 GB or less), and Utah is then slow to read again as it was.

Not known either: whether the usage costs anything to read on D3D12 or on
Metal. Only Vulkan was timed.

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
