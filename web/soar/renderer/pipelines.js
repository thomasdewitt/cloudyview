// Renderer methods (pipelines). What a frame is drawn with: each a pipeline,
// or a promise of it while it compiles.

"use strict";

import { fieldForm } from "../lightbake.js";
import { GUIDE_FORMAT } from "../reproject.js";
import { ACCUM_FORMAT, SAMPLE_FORMAT } from "./formats.js";

/** Whether an answer below is still a compile in flight. */
export function isPending(pipelineOrPromise) {
  return typeof pipelineOrPromise?.then === "function";
}

/** The march on screen (LightMarcher.screenPipeline) as a frame draws it, with
 *  the motion guide beside it where `guide`, and as the meter reads it. */
export const FRAME_VARIANT = (guide) => ({
  toneMap: true, guide, formats: guide ? [SAMPLE_FORMAT, GUIDE_FORMAT] : [SAMPLE_FORMAT] });
export const METER_VARIANT = { toneMap: false, guide: false, formats: [ACCUM_FORMAT] };

export const pipelines = {
  /** What the programs that read the field are compiled for (fieldForm): the
   *  field `screen` draws, or before there is one the scene's as it tiles. */
  _form(screen = this.screen) {
    return screen ? fieldForm(screen.field) : fieldForm(this.scene, this.periodic);
  },

  /** What `screen`'s sample is drawn with as `variant` (FRAME_VARIANT, by
   *  default as the frame asks for it, or METER_VARIANT): witness's march, or
   *  over the night city all of Programs.cityPipelines. */
  _samplePipelines(screen, variant = FRAME_VARIANT(this.reproject.on)) {
    return this.scene.city ? this._programs.cityPipelines(this._form(screen), variant)
      : [screen.pipeline(variant)];
  },

  _lensAirPipeline() { return this._programs.lensAirPipeline(this._form()); },

  /** Compile what `screen` draws with, before it is asked for: the frame's
   *  pipelines and the meter's. */
  async prepareScreen(screen) {
    await Promise.all([...this._samplePipelines(screen),
                       ...this._samplePipelines(screen, METER_VARIANT)]);
  },

  /** How many of the renderer's own pipelines are built, and how many were
   *  asked for: [done, all]. */
  get programs() { return this._programs.counts; },

  /** Whether any is still compiling. */
  get compiling() { return this._programs.pending.size > 0; },
};
