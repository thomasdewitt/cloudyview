# Soar — bug log

**Live work only.** A closed entry is deleted from this file rather than kept
here: `git log -p -- docs/soar-bugs.md` has every one of them in full, and
that is the archive (Thomas, 2026-08-15 — "if you want historical context,
the move is to commit and then remove the file. Not keep around endlessly
accumulating files").

Numbers are never reused, so a number that is not here is closed. The full
account of a closed one is a `git log -p` away.

Entries 1–10, 12, 16, 18 and 19 were removed on 2026-08-15, all closed. 11
and 13 survive as the one open item each of them still holds.

---

## 11. (coda) Back from the units panel returns to the file picker

**Status:** open, deliberately parked. The bug itself — cancelling the
group/units question reported a load failure — was fixed 2026-08-11
(`d6a4d17`); this is what was left behind.

Where "Back" goes from the *units* panel when the file also asked a group
question. Back to the group choice is the honest answer, not back to the file
picker — but that means the ask sequence needs to be re-enterable rather than
a straight-line `await` chain.

And `_ask`'s `done()` restores the loading overlay where `cancel()` does not:

```js
    const done = (value) => {
      this.ui.close();
      this.setLoadingVisible?.(true);
      resolve(value);
    };
```

That is fine while cancel ends in a failure panel. Once cancel returns to the
picker instead, the overlay state has to be put back deliberately or the next
attempt starts with stale chrome.

One adjacent facet was fixed 2026-08-18 (found by codex review): the landing
page's persistent file input was never reset, so after a Back from the
group/units question, re-picking the *same* file fired no `change` event and
silently did nothing. `main.js` now clears `fileInput.value` on every
selection. The Back-destination and overlay questions above remain open.

---

## 13. (item 3) Editable camera/view boxes in the terminal-render panel

**Status:** open, and worth scoping separately. The rest of 13 landed
2026-08-11 (`522f04f`) — the panel exists, offers witness and behold, and
prints the reproduction command.

Editable camera numbers that drive the live view means the panel becomes an
input surface rather than a printed command: parse, validate, clamp to the
domain, push into `Viewer.camera`, reset accumulation, and re-render the
command string on every change. Consider whether it wants to be its own panel
rather than more rows on this one.

One thing to resolve before starting, from the original report: *"the flight
video doesn't really make sense to be shown here."* There is no flight-video
control in the terminal panel today — video lives in `_panel_capture` and
`_panel_track` — so this may already be answered.

---

## 14. Firefox crashes while the tab is backgrounded

**Status:** open, and the one long-running thread here. Absorbs bugs 15, 17
and 18, which were four crash reports and their competing readings; the
reading below is what survived them.

**The trigger is occlusion plus a live GPU device**, stated forwards by
Thomas on 2026-08-14 rather than reconstructed from stacks:

> "still crashing, possibly less pften? Only when i am in another app."

That settles it against the teardown-ordering hypothesis the first reports
suggested: three of the four crashes had no teardown running at all, and the
"actions" recorded on the other two were simply the last thing before tabbing
away. The 2026-08-11 mitigations (`35453d3` — render targets pooled per rung
size, the probe verdict cached, `_releaseField`'s drain guarded) narrowed the
window teardown ordering opens, which is not the window that matters.

**"Possibly less often" is an impression, not a count**, and must not be
promoted into a measurement of that work. It is equally consistent with less
flying since the deploy.

**The fix to aim at: release the device when the page is hidden** —
`visibilitychange` → unconfigure the canvas, drop the device, rebuild on
return. soar then is not holding the object that dies. **Still not
implemented:** `grep -rn visibilitychange web/soar/*.js` finds one listener,
in `capture.js`, waiting for a save to finish.

**Caveat, binding:** re-uploading a multi-gigabyte volume on un-hide is not
acceptable — a device drop that costs a reload is worse than the crash. Keep
the field in host memory and rebuild only GPU resources. This composes with
the parked-loop work: a hidden tab is the limiting case of a view that is not
changing.

**The decisive experiment, outstanding since 2026-08-11 and still the
cheapest thing in this file:** open any unrelated WebGPU page — a browser
sample — background the window, and go do something else for half an hour. If
Firefox dies, the whole thing is upstream with four crash ids and two stack
variants, and soar's remaining job is only to stop holding the object that
dies.

---

## 22. Firefox+NVIDIA: compiling the CITY shader segfaults the driver

**Status:** open upstream; nothing wrong in soar. Found 2026-08-31, bisected
to a construct the same day; full evidence and a one-command repro harness in
`temp/firefox-city-crash/`.

Clicking either fly button in cyberpunk mode dies deterministically on
Firefox 154 + NVIDIA 595.80 + RTX 5080 (Fedora 44, Wayland):
`createRenderPipeline` on the CITY-specialized module SIGSEGVs inside
`libnvidia-gpucomp` (the driver's SPIR-V compiler), and because Firefox runs
WebGPU in its MAIN process on Linux, the whole browser goes. Reproduced
>10/10 with a compile-only page — no volume, no flying, fresh profile — and
at the city's first commit (4138575), so cyberpunk has been
crash-on-compile on this stack since it landed. **Not bug 14** (different
fingerprint, different trigger); the "crashing more" impression since late
August is this bug stacked on that one.

The bisected trigger: the euclidean wrap `(((a % n) + n) % n)` in
`city_cell`, with `n` from `textureDimensions()`, live, in a shader this
large (stubbing either big caller of `city_cell` also hides it — a minimal
standalone sample will likely not reproduce). The WGSL is valid; Chrome
(Dawn/Tint) compiles the identical source on the same driver, and native
wgpu always has — the differential is Firefox's naga-generated SPIR-V
meeting NVIDIA's compiler. A floor-div rewrite of the two wrap lines was
verified to compile (twice) as part of the bisection, but is exactly the
finely-tuned-for-one-driver workaround this codebase does not want
(Thomas, 2026-08-31: "I don't really want like some brittle or finely tuned
workaround for firefox specifically… The code should be the most 'correct'
in a general sense"). The move is the upstream report, with the full
specialized WGSL attached; the crash-report fields worth quoting are in the
repro kit's README.

**Upstream state (researched 2026-08-31).** Signed `%` on NVIDIA Vulkan is
known territory: wgpu #8191 (wrong values; closed) and #9578 (open) — naga
emitted `OpSRem`, which the Vulkan SPIR-V environment leaves *poison* for
negative operands without `VK_KHR_maintenance8`. Merged fix wgpu PR #9674
(2026-07-01) makes naga lower signed `%` unconditionally to a guarded
`a - b*(a/b)` (SDiv/IMul/ISub) wrapper — and that revision IS an ancestor
of Firefox 154's vendored wgpu (f7ebc07, verified in the vendored
writer.rs). So this crash is the driver's compiler segfaulting on the
*well-defined polyfill*, not on OpSRem poison: a pure NVIDIA robustness
bug on valid SPIR-V, unreported as far as searching shows. Mozilla
crash-stats has one matching wild signature (`<.text ELF section in
libnvidia-gpucomp.so.595.91.07>`, Firefox 154) — note 595.91.07, not this
box's pinned 595.80, so the box's driver-pin hybrid is not implicated and
the production-branch driver crashes too. File with NVIDIA (compiler
segfault, attach SPIR-V) and Mozilla (content must not kill a main-process
browser; maintenance8 + plain OpSRem may also sidestep — 595.80 exposes
it).

---

## 23. Edge or Chrome on Windows: a ≥2 GiB volume dies at the first slab upload

**Status:** open. Fixed 2026-09-13 (`dcabe7b`) by reasoning from Dawn's
source, and **never confirmed on a Windows machine**. The site as it stands
on 2026-12-20 can confirm it: its fine congestus is stored whole, at the
size that failed, with the fix in. Once the bricked demos ship, none is
large enough to; then it takes a dropped file that is stored whole and over
the line below. Close this entry when one such field has flown there.

Reported 2026-09-13, Windows, **Edge** (Chromium, so Dawn — the same
backend as Chrome), RTX 5060, cyberpunk "Fly more detailed
clouds": during "Downloading the cloud field…",

    Buffer size (4294967296) exceeds the max buffer size limit
    (2147483648). - While validating [BufferDescriptor
    "Dawn_DynamicUploaderStaging"] - While calling %s.WriteTexture(...)

surfaced through the uncaptured-error handler as "The GPU rejected a
command … a bug in cloudyview". The coarse member of the pair flew.

The number is the whole texture, not the write. Slabs are 64 MB
(`UPLOAD_DRAIN_BYTES`), but 2048 × 2048 × 512 fp16 is exactly 2³² bytes,
and Dawn zero-initialises a texture the first time a *partial* write
touches it. On D3D12 (`TextureD3D12.cpp`, `ClearTexture`) a texture whose
resource lacks `ALLOW_RENDER_TARGET` is cleared by copying zeros from one
staging buffer of `Align(rowBytes, 256) × height × depth` — the full
level, one `DynamicUploader` allocation — and D3D12's buffer cap is 2 GiB.
So on Windows any volume over 2 GiB by that count could never load, whatever
the card's memory; the same demos load on the Mac because Metal's buffer
limit is far larger and the same staging copy fits. Not an OOM: nothing
was allocated, the descriptor was refused at validation.

The fix is the other branch of that `if`: a texture with
`RENDER_ATTACHMENT` (never drawn into) is cleared by
`ClearRenderTargetView` over the depth slices, with no staging at all. Every
volume texture carried it until 2026-12-20. It is not free: on Vulkan it
makes the texture slower to read: witness's march up to 2.3 times on an RTX
5080, glimpse's frame up to 5 times on an integrated Radeon
(`benchmarking/2026-12-18-witness-perf/results.md`, "The usage by the
texture's size"). So `volumetexture.js` now asks for it only where the
staging would be over `VOLUME_CLEAR_STAGING_MAX_BYTES`, 1.5 GiB; a volume
under that is staged again as before September, which is itself untried on
Windows above about 0.5 GiB (`docs/deploy.md`, "Before this ships").

A refused `writeTexture` is captured at the slab (`streamWholeVolume`) and
reported with the planes, the volume's shape and its size, instead of as a
bug. Running out of memory is not captured there: it reaches the page's own
handler, which says "The graphics card ran out of memory."

Not known: whether the usage costs anything on Metal or on D3D12, and
whether Firefox on Windows — wgpu, not Dawn — was ever affected (its clear
path is different).
