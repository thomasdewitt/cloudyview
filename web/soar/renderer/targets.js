// Renderer methods (targets). The textures a march writes: the sample and
// the two averages of a size, and the motion guide. What a frame over the
// night city writes besides is nightcity.js's.

"use strict";

import { guardAllocation } from "../gpu.js";
import { GUIDE_FORMAT } from "../reproject.js";
import { SAMPLE_FORMAT, ACCUM_FORMAT } from "./formats.js";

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
        this._releaseTargetPool();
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

  /** Let every size's targets go. Nothing submitted may still read them. */
  _releaseTargetPool() {
    for (const old of this._targetPool?.values() ?? []) {
      old.sample.destroy(); old.accumA.destroy(); old.accumB.destroy();
      old.live?.destroy(); old.guide?.destroy();
      old.clouds?.texture.destroy();
      for (const tex of old.surface?.textures ?? []) tex.destroy();
    }
    this._targetPool?.clear();
  },

  /** The march's guide target for a target set, made on first need. */
  _ensureGuideTarget(targets) {
    targets.guide ??= this.device.createTexture({
      label: `soar-guide-${targets.w}x${targets.h}`,
      size: [targets.w, targets.h], format: GUIDE_FORMAT,
      usage: GPUTextureUsage.RENDER_ATTACHMENT | GPUTextureUsage.TEXTURE_BINDING,
    });
  },
};
