// Renderer methods (pipelines). The march's shader variants, compiled when
// first asked for or ahead of need.

"use strict";

import * as K from "../constants.js";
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
        { layout: this._programs.city.overCloudsPipelineLayout }),
    ];
  },

  /**
   * The traced surface's pipelines, in the order its passes draw them
   * (Programs.cityPipelines); none over the sea. Every caller, the frame and
   * the meter, goes through here.
   */
  _surfacePipelines() {
    return this.surfaceGraph
      ? this._programs.cityPipelines(this._shaderSpec()) : [];
  },

  /** A pipeline of the shader (Programs.pipeline). */
  _pipeline(entryPoint, targetFormat, spec, options) {
    return this._programs.pipeline(entryPoint, targetFormat, spec, options);
  },

  /** All that a frame of glimpse's own march at `tier` can ask for, with its
   *  light cache ready or not. */
  _tierPipelines(tier, cacheReady) {
    const lighting = this._lightingFor(tier, cacheReady);
    const { city } = this.scene;
    return [
      this._rayPipeline(SAMPLE_FORMAT, lighting),
      ...(city && this.reproject.on
          && K.QUALITY_PRESETS[tier].cityCloudStride > 0
        ? this._cloudLayerPipelines(SAMPLE_FORMAT, lighting) : []),
      ...this._surfacePipelines(),
      this._lensPipeline(lighting),
      ...(city ? [this._steamPipeline(lighting)] : []),
    ];
  },

  /** How many of the shader's pipelines are built, and how many were asked
   *  for: [done, all]. */
  get programs() { return this._programs.counts; },

  /** Whether any is still compiling. */
  get compiling() { return this._programs.pending.size > 0; },

  /** The field has loaded: prefetch from here on. */
  startPrefetch() {
    this._prefetchArmed = true;
    this.prefetchPipelines();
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
    // Not before the field has loaded (startPrefetch): the constructor and
    // the viewer's setup move the tier, periodicity and nest before the first
    // frame, and prefetching for each passing state would compile variants no
    // frame will use — each compile a chance at bug 22 — and those the first
    // picture waits for would wait among them.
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
        this._ask(() => this._tierPipelines(tier, cacheReady));
      }
    }
    // The bake's one pipeline (see _bakePipeline): every tier bakes
    // on the first sun, and a sun change re-bakes.
    this._ask(() => [this._bakePipeline()]);
  },

  /** Ask for what `list` gives, and let go: a failure is recorded, and thrown
   *  by the frame or the bake that needs it. */
  _ask(list) {
    try {
      for (const p of list()) if (isPending(p)) p.catch(() => {});
    } catch {
      // Already failed and recorded.
    }
  },
};
