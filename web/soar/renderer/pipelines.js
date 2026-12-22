// Renderer methods (pipelines). The march's shader variants, compiled when
// first asked for or ahead of need.

"use strict";

import * as K from "../constants.js";
import { specializeShader, shaderVariantKey } from "../shader.js";
import { GUIDE_FORMAT } from "../reproject.js";
import { CLOUD_LAYER_FORMAT, SAMPLE_FORMAT } from "./formats.js";

/** Whether a _pipeline answer is still a compile in flight. */
export function isPending(pipelineOrPromise) {
  return typeof pipelineOrPromise?.then === "function";
}

export const pipelines = {
  /**
   * Everything the shader is specialized on for a march from this renderer
   * now — specializeShader's argument. `lighting` is the method (see
   * `lighting`); the surface is a property of the scene, which every caller
   * inherits here rather than threading it; it is constant for a
   * renderer's whole life, and in every key.
   */
  _shaderSpec({ toneMap = true, lighting = this.lighting,
                motionGuide = this.reproject.on } = {}) {
    return {
      periodic: this.periodic,
      nested: Boolean(this.scene.nested),
      unevenLevels: this.scene.unevenLevels,
      fieldBricks: this.scene.store.bricks,
      toneMap,
      surface: this.scene.city ? "city" : "ocean",
      lightCache: lighting.lightCache,
      // The tier's, for a method that does not say (the bake's, the
      // meter's).
      aheadMarch: lighting.aheadMarch
        ?? K.QUALITY_PRESETS[this.qualityTier].aheadMarch,
      fineGradient: lighting.fineGradient
        ?? K.QUALITY_PRESETS[this.qualityTier].fineGradient,
      // With reprojection on, every march of the picture writes the guide,
      // parked or flying, so a session compiles one march and not two.
      motionGuide,
    };
  },

  _module(spec) {
    const key = shaderVariantKey(spec);
    let module = this._modules.get(key);
    if (!module) {
      module = this.device.createShaderModule({
        label: `raymarch(${key})`,
        code: specializeShader(this.shaders[spec.surface], spec),
      });
      this._modules.set(key, module);
    }
    return module;
  },

  /** The march pipeline for `lighting` at the current specialization. */
  _rayPipeline(targetFormat, lighting) {
    const spec = this._shaderSpec({ lighting });
    return this._pipeline(
      "fs_main", spec.motionGuide ? [targetFormat, GUIDE_FORMAT] : targetFormat,
      spec);
  },

  /** The two pipelines of a frame with a cloud layer (cloudStride): the one
   *  that marches the layer, and the one that draws the picture from it. */
  _cloudLayerPipelines(targetFormat, lighting) {
    const spec = this._shaderSpec({ lighting });
    return [
      this._pipeline("fs_clouds", CLOUD_LAYER_FORMAT, spec),
      this._pipeline(
        "fs_over_clouds",
        spec.motionGuide ? [targetFormat, GUIDE_FORMAT] : targetFormat, spec,
        { layout: this.overCloudsPipelineLayout }),
    ];
  },

  /**
   * The traced surface's pipelines, in the order its passes draw them
   * (PassGraph.draws), each the pipeline itself or a promise of it while it
   * compiles; none over the sea. Every caller, the frame and the meter, goes
   * through here. No lighting method reaches these passes, and whether the
   * picture is tone mapped they read from the block (u.tone_mapped), so one
   * set serves every tier and the meter. They are the city's longest compile,
   * and Firefox draws nothing while it makes them.
   */
  _surfacePipelines() {
    if (!this.surfaceGraph) return [];
    const spec = this._surfaceSpec();
    return this.surfaceGraph.draws.map(
      ({ entry, formats, layout, depthStencil }) =>
        this._pipeline(entry, formats, spec, { layout, depthStencil }));
  },

  _surfaceSpec() {
    return this._shaderSpec({
      motionGuide: false,
      lighting: { lightCache: false, aheadMarch: true, fineGradient: true } });
  },

  /**
   * A render pipeline of the shader — entry point `entryPoint` into
   * `targetFormat`, for the specialization `spec` — as the pipeline itself
   * once it is built, or a promise of it while it is compiling (isPending
   * tells which). Every shader pipeline that can be compiled while
   * flying goes through here, so they share one cache, one key and one
   * failure rule.
   *
   * Compiled with createRenderPipelineAsync, and asked for ahead of need
   * (prefetchPipelines), because the lighting method is a specialization: a
   * tier switch, a bake finishing, or a light-cache toggle can each need a
   * shader this session has not compiled yet, and a synchronous compile of
   * fs_main is a visible stall — long ones on Metal. The live loop never
   * waits on one (see drawFrame's waitForPipeline).
   *
   * A pipeline that fails to build is kept, per key, and THROWN by every
   * later request for that key — synchronously, so the frame that needs it
   * stops loudly — and never replaced by another pipeline: none would render
   * the same picture. A failure in a prefetch the session never uses is
   * logged when it happens and is otherwise harmless.
   *
   * Every compile is also a chance to meet a driver's compiler bugs: bug 22
   * (docs/soar-bugs.md) is Firefox+NVIDIA segfaulting on compiling a
   * specialization, and the lighting method multiplies the specializations a
   * session compiles. Prefetch is kept to the tiers a session can actually
   * reach next for that reason, not only for time.
   */
  _pipeline(entryPoint, targetFormat, spec,
            { layout = this.rayPipelineLayout, depthStencil } = {}) {
    // One format, or an array of them (which may be empty) for an entry
    // point with another number of outputs.
    const formats = [].concat(targetFormat);
    const key = `${entryPoint}|${formats.join("+")}|${shaderVariantKey(spec)}`;
    const ready = this._pipelines.get(key);
    if (ready) return ready;
    const failed = this._failedPipelines.get(key);
    if (failed) throw failed;
    let pending = this._pendingPipelines.get(key);
    if (!pending) {
      const module = this._module(spec);
      pending = this.device.createRenderPipelineAsync({
        label: `raymarch(${key})`,
        layout,
        vertex: { module, entryPoint: "vs_main" },
        fragment: { module, entryPoint,
                    targets: formats.map((format) => ({ format })) },
        depthStencil,
        primitive: { topology: "triangle-list" },
      }).then((pipeline) => {
        this._pipelines.set(key, pipeline);
        this._pendingPipelines.delete(key);
        return pipeline;
      }, (err) => {
        this._pendingPipelines.delete(key);
        const failure = new Error(
          `The raymarch shader (${key}) failed to build: ` +
          `${err?.message || err}`);
        this._failedPipelines.set(key, failure);
        console.error(`soar: ${failure.message}`);
        throw failure;
      });
      this._pendingPipelines.set(key, pending);
    }
    return pending;
  },

  /** How many of the march's pipelines are built, and how many were asked
   *  for: [done, all]. */
  get programs() {
    const done = this._pipelines.size;
    return [done, done + this._pendingPipelines.size];
  },

  /**
   * Start compiling, in the background, every march pipeline this session
   * can reach from here without a reload: the current tier and its two
   * neighbours in QUALITY_TIER_NAMES (the probe, the governor and a click
   * all move one rung at a time), each with its cache ready and with its
   * bake still in flight. Called on init and whenever the specialization
   * moves under the renderer (tier, periodicity, surface). Compiles already
   * done or in flight are not repeated.
   */
  prefetchPipelines() {
    // Not before init(): the constructor and the viewer's setup move the
    // tier, periodicity and nest before the first frame, and prefetching for
    // each passing state would compile variants no frame will use — each
    // compile a chance at bug 22.
    if (!this._prefetchArmed) return;
    // Nor where witness's march draws: glimpse's own is compiled when a frame
    // first asks for it (ice detection).
    if (this.glimpseIsQuick && !this.iceModeActive) return;
    // The current tier first: compiles run roughly in request order, and
    // the variant a frame is waiting on must not queue behind a neighbour's.
    const order = K.QUALITY_TIER_NAMES;
    const at = order.indexOf(this.qualityTier);
    const reachable = [this.qualityTier, order[at - 1], order[at + 1]]
      .filter(Boolean);
    for (const tier of reachable) {
      for (const cacheReady of [true, false]) {
        const lighting = this._lightingFor(tier, cacheReady);
        try {
          // A promise while compiling: its rejection is recorded (and
          // logged) by _rayPipeline itself, so the prefetch just lets go.
          const p = this._rayPipeline(SAMPLE_FORMAT, lighting);
          if (isPending(p)) p.catch(() => {});
          if (this.scene.city && this.reproject.on
              && K.QUALITY_PRESETS[tier].cityCloudStride > 0) {
            for (const cp of this._cloudLayerPipelines(SAMPLE_FORMAT,
                                                       lighting)) {
              if (isPending(cp)) cp.catch(() => {});
            }
          }
          for (const sp of this._surfacePipelines()) {
            if (isPending(sp)) sp.catch(() => {});
          }
          const lp = this._lensPipeline(lighting);
          if (isPending(lp)) lp.catch(() => {});
          if (this.scene.city) {
            const stp = this._steamPipeline(lighting);
            if (isPending(stp)) stp.catch(() => {});
          }
        } catch {
          // Already failed and recorded; thrown again if it is ever needed.
        }
      }
    }
    // The bake's one pipeline (see _bakePipeline): every tier bakes
    // on the first sun, and a sun change re-bakes.
    try {
      const bake = this._bakePipeline();
      if (isPending(bake)) bake.catch(() => {});
    } catch {
      // Recorded; thrown by the bake that needs it.
    }
  },
};
