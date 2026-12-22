// Renderer methods (targets). The textures a march writes: the sample and
// the two averages of a size, the motion guide, a traced surface's set.

"use strict";

import { guardAllocation, retireAfterSubmittedWork } from "../gpu.js";
import { GUIDE_FORMAT } from "../reproject.js";
import { SAMPLE_FORMAT, ACCUM_FORMAT, SURFACE_FORMAT,
         VEIL_FORMAT } from "./formats.js";

/**
 * Where each of `n` chained surface stages writes and what it reads:
 * [writes, reads] with "final" the surface the march reads and "a"/"b" the
 * two intermediates the chain alternates between (reads null: the first
 * stage). soar/surfaces.py surface_stage_plan is the twin.
 */
export function surfaceStagePlan(n) {
  const plan = [];
  for (let i = 0; i < n; i++) {
    plan.push([i === n - 1 ? "final" : "ab"[i % 2],
               i === 0 ? null : "ab"[(i - 1) % 2]]);
  }
  return plan;
}

export const targets = {
  /**
   * The render targets for one march size, POOLED per size rather than
   * destroyed and reallocated on every change.
   *
   * The hold ladder makes target-size changes routine — every rung climb is
   * one. Destroying and draining per change would cost a full
   * `onSubmittedWorkDone()` wait each time, which on
   * Firefox is a ~100 ms poll rather than a fence (see the probe-clock
   * notes in constants.js), so a single hold's climb would stall for most of
   * a second. Worse than slow: Firefox's WebGPU runs in its MAIN process on
   * this stack, and its queue lifetime tracking is assert-happy — "Queue[Id]
   * is no longer alive" takes down the whole browser (docs/soar-bugs.md 14).
   * Every drain-and-destroy is a spin of that wheel. A pool spins it only on
   * a genuine output resize.
   *
   * Cost: the ladder's sizes sum to ~1.33x of the full-size targets alone
   * (1 + 1/4 + 1/16 + ...), so the pool's ceiling is about a third more
   * memory than one size's targets, held instead of churned.
   */
  async _targetsFor(w, h) {
    if (this._targets && this._targets.w === w && this._targets.h === h) {
      return this._targets;
    }
    this._targetPool ??= new Map();
    const key = `${w}x${h}`;
    let targets = this._targetPool.get(key);
    if (!targets) {
      // A genuine new size. If the pool has grown past the ladder's worst
      // case, something is resizing repeatedly (a window drag) — drain once
      // and drop the lot rather than accumulating textures forever. This is
      // the ONLY path left with a queue wait on it.
      if (this._targetPool.size >= 6) {
        await this.device.queue.onSubmittedWorkDone();
        for (const old of this._targetPool.values()) {
          old.sample.destroy(); old.accumA.destroy(); old.accumB.destroy();
          old.live?.destroy(); old.guide?.destroy();
          for (const tex of old.surface?.textures ?? []) tex.destroy();
        }
        this._targetPool.clear();
      }
      // 8 bytes for the half-precision sample target, 16 each for the two
      // full-precision accumulators.
      const bytes = w * h * (8 + 16 + 16);
      const make = (label, format) => this.device.createTexture({
        label: `${label}-${key}`, size: [w, h], format,
        usage: GPUTextureUsage.RENDER_ATTACHMENT | GPUTextureUsage.TEXTURE_BINDING
             | GPUTextureUsage.COPY_SRC,
      });
      targets = await guardAllocation(
        this.device, `${key} render targets`, bytes, () => ({
          w, h,
          sample: make("soar-sample", SAMPLE_FORMAT),
          accumA: make("soar-accum-a", ACCUM_FORMAT),
          accumB: make("soar-accum-b", ACCUM_FORMAT),
        }));
      // The two accumulation bind groups, built once per target set rather
      // than once per frame. Index i is the group to use when _accumIndex is
      // i: it reads the sample target and the accumulator NOT being written
      // this frame. Ordered to match the outTex choice in drawFrame.
      targets.accumBindGroups = [targets.accumA, targets.accumB].map(
        (prevTex) => this.device.createBindGroup({
          layout: this.accumLayout,
          entries: [
            { binding: 0, resource: { buffer: this.accumUniformBuf } },
            { binding: 1, resource: targets.sample.createView() },
            { binding: 2, resource: prevTex.createView() },
          ],
        }));
      this._targetPool.set(key, targets);
    }
    this._targets = targets;
    // The last presented frame lives in some OTHER size's accumulator now.
    // It still exists (pooled, not destroyed), but presentLast sizes its
    // blit off _targets, so re-presenting it would upscale with the wrong
    // dimensions. Null it: the first frame at the new size is unjittered and
    // clean.
    this._lastPresented = null;
    // The history has its own size, and survives a change of the march's.
    this._resetAccumulation({ keepHistory: true });
    return this._targets;
  },

  /** The march's guide target for a target set, made on first need. */
  _ensureGuideTarget(targets) {
    targets.guide ??= this.device.createTexture({
      label: `soar-guide-${targets.w}x${targets.h}`,
      size: [targets.w, targets.h], format: GUIDE_FORMAT,
      usage: GPUTextureUsage.RENDER_ATTACHMENT | GPUTextureUsage.TEXTURE_BINDING,
    });
  },

  /**
   * Give a target set the surface targets the ACTIVE stage chain writes and
   * the march's group 1 over them: the final surface and the veil, and the
   * intermediates surfaceStagePlan alternates between (none for one stage,
   * one for two, both for more). A set is pooled by size. Grow-only: a set
   * that already holds enough keeps them. Allocated under the same
   * out-of-memory guard as the rest of the set. Awaited by every caller
   * BEFORE it resolves pipelines and encodes, so _encodeMarch only ever
   * reads it.
   */
  async _ensureSurfaceTarget(targets) {
    // A set covers a chain when it holds as many intermediates.
    const covers = (set, nMid) => set.nMid >= nMid;
    for (;;) {
      if (!this._hasSurfacePass()) return;
      const entries = this._stageEntries();
      const nMid = Math.min(Math.max(entries.length - 1, 0), 2);
      const old = targets.surface;
      if (old && covers(old, nMid)) return;
      // Grow-only: the new set keeps whatever the old one held.
      const made = await this._makeSurfaceSet(
        targets, Math.max(nMid, old?.nMid ?? 0));
      // Another caller may have grown the set during the await: keep the
      // one that covers the other, retire the other once the GPU is done
      // with any frame that still reads it. Then check again.
      const cur = targets.surface;
      const [keep, drop] = cur && covers(cur, made.nMid)
        ? [cur, made] : [made, cur];
      targets.surface = keep;
      if (drop) {
        for (const tex of drop.textures) {
          retireAfterSubmittedWork(this.device, tex);
        }
      }
    }
  },

  /** A surface set of `targets`' size with `nMid` intermediates. */
  async _makeSurfaceSet(targets, nMid) {
    const later = nMid >= 1;
    const both = nMid >= 2;
    const label = `soar-surface-${targets.w}x${targets.h}`;
    const count = 2 + (later ? 1 : 0) + (both ? 1 : 0);
    return guardAllocation(
      this.device, `${targets.w}x${targets.h} surface target`,
      targets.w * targets.h * 16 * count, () => {
        const make = (name, format) => this.device.createTexture({
          label: `${label}-${name}`, size: [targets.w, targets.h], format,
          usage: GPUTextureUsage.RENDER_ATTACHMENT
               | GPUTextureUsage.TEXTURE_BINDING,
        });
        const tex = make("final", SURFACE_FORMAT);
        const veil = make("veil", VEIL_FORMAT);
        const plain = later ? make("plain", SURFACE_FORMAT) : null;
        const mid = both ? make("mid", SURFACE_FORMAT) : null;
        const dummy = this._surfaceDummy.createView();
        const veilDummy = this._veilDummy.createView();
        const group1 = (final, prev, veilView) =>
          this.device.createBindGroup({
            label, layout: this.surfaceLayout,
            entries: [{ binding: 0, resource: final },
                      { binding: 1, resource: prev },
                      { binding: 2, resource: veilView }],
          });
        // A later stage's group: what it reads.
        const after = (prevTex) => group1(dummy, prevTex.createView(),
                                          veilDummy);
        return {
          nMid,
          tex,
          textures: [tex, veil, plain, mid].filter(Boolean),
          view: tex.createView(),
          veilView: veil.createView(),
          plainView: plain?.createView() ?? null,
          midView: mid?.createView() ?? null,
          // Group 1 for a stage reading the plain or the middle surface.
          afterPlain: plain ? after(plain) : null,
          afterMid: mid ? after(mid) : null,
          // The march reads the final surface and the veil.
          group: group1(tex.createView(), dummy, veil.createView()),
        };
      });
  },
};
