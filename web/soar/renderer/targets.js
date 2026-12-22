// Renderer methods (targets). The textures a march writes: the sample and
// the two averages of a size, the motion guide, a traced surface's set.

"use strict";

import { guardAllocation, retireAfterSubmittedWork } from "../gpu.js";
import { GUIDE_FORMAT } from "../reproject.js";
import { SAMPLE_FORMAT, ACCUM_FORMAT, CLOUD_LAYER_FORMAT } from "./formats.js";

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

  /**
   * Give a target set the cloud layer of a frame that marches a ray every
   * `stride` pixels (city/cloudlayer.wgsl), and the group the picture is
   * drawn with: the traced surface, its veil and the layer. The set's surface
   * targets must be there (_ensureSurfaceTarget).
   */
  _ensureCloudLayer(targets, stride) {
    if (targets.clouds?.stride === stride) return;
    if (targets.clouds) {
      retireAfterSubmittedWork(this.device, targets.clouds.texture);
    }
    const size = [Math.ceil(targets.w / stride), Math.ceil(targets.h / stride)];
    const texture = this.device.createTexture({
      label: `soar-clouds-${size[0]}x${size[1]}`, size,
      format: CLOUD_LAYER_FORMAT,
      usage: GPUTextureUsage.RENDER_ATTACHMENT | GPUTextureUsage.TEXTURE_BINDING,
    });
    const view = texture.createView();
    const { views } = targets.surface;
    targets.clouds = {
      stride, texture, view,
      group: this.device.createBindGroup({
        label: "soar-over-clouds",
        layout: this._programs.city.overCloudsLayout,
        entries: [{ binding: 0, resource: views.surface },
                  { binding: 2, resource: views.veil },
                  { binding: 7, resource: view }],
      }),
    };
  },

  /**
   * Give a target set the textures the traced surface's passes write, and
   * the march's group 1 over them (`targets.surface.group`). A set is pooled
   * by size and made once. Allocated under the same out-of-memory guard as
   * the rest of the set. Awaited by every caller BEFORE it resolves
   * pipelines and encodes, so _encodeMarch only ever reads it.
   */
  async _ensureSurfaceTarget(targets) {
    if (!this.surfaceGraph || targets.surface) return;
    const { w, h } = targets;
    const made = await guardAllocation(
      this.device, `${w}x${h} surface target`,
      w * h * this.surfaceGraph.bytesPerPixel, () => {
        const set = this.surfaceGraph.makeTargets(w, h);
        // The march reads the surface and the veil.
        set.group = this.device.createBindGroup({
          label: `soar-surface-${w}x${h}`, layout: this.surfaceLayout,
          entries: [{ binding: 0, resource: set.views.surface },
                    { binding: 1, resource: this._surfaceDummy.createView() },
                    { binding: 2, resource: set.views.veil }],
        });
        return set;
      });
    // Another caller may have made the set during the await: keep the first,
    // retire this one once the GPU is done with any frame that reads it.
    if (targets.surface) {
      for (const tex of made.textures) {
        retireAfterSubmittedWork(this.device, tex);
      }
      return;
    }
    targets.surface = made;
  },
};
