// Renderer methods (accumulation). The average in place: what makes a parked
// camera converge to a clean still while a moving one stays smooth instead
// of boiling.

"use strict";

import * as K from "../constants.js";
import { sceneKey, keysEqual, SLOT, motionAlphaForDt } from "../uniforms.js";

export const ACCUM_SHADER = `
struct AccumUniforms {
    prev_weight: f32,
    sample_weight: f32,
    _pad0: f32,
    _pad1: f32,
};
@group(0) @binding(0) var<uniform> au: AccumUniforms;
@group(0) @binding(1) var sample_tex: texture_2d<f32>;
@group(0) @binding(2) var prev_tex: texture_2d<f32>;
@vertex
fn vs_main(@builtin(vertex_index) vi: u32) -> @builtin(position) vec4<f32> {
    let x = f32(i32(vi) / 2) * 4.0 - 1.0;
    let y = f32(i32(vi) & 1) * 4.0 - 1.0;
    return vec4<f32>(x, y, 0.0, 1.0);
}
@fragment
// Alpha is averaged like the colour: under the live view's steam it is the
// cloud's transmittance in front of the steam (raymarch.wgsl fs_main's
// t_front), which fs_steam_live composites with; elsewhere every sample's is 1.
fn fs_main(@builtin(position) frag_pos: vec4<f32>) -> @location(0) vec4<f32> {
    let xy = vec2<i32>(frag_pos.xy);
    let s = textureLoad(sample_tex, xy, 0);
    if (au.prev_weight <= 0.0) {
        return s;
    }
    let prev = textureLoad(prev_tex, xy, 0);
    return prev * au.prev_weight + s * au.sample_weight;
}
`;

// Two present paths: an exact texel copy when the render
// target is already the output size, and a bilinear upscale when it is not.
//
// The upscale is done by hand from four textureLoads rather than by a
// filtering sampler, because its source is the rgba32float accumulator and
// core WebGPU cannot filter that. Same taps, same weights, same result as the
// hardware's bilinear; it just costs three extra loads on a pass that runs
// once per frame.
//

export const accumulation = {
  /** Samples blended into the picture on screen. The stats readout's "spp". */
  get accumCount() { return this._accumCount; },

  _resetAccumulation({ keepHistory = false } = {}) {
    // Whatever restarts the average also ends the history's validity: it
    // holds frames of a scene that no longer applies. A change of sampling
    // alone (a hold rung, the march's size) keeps it, as something to begin
    // from: _reprojectionPlan then carries it in at a capped weight.
    if (this._history) {
      if (!keepHistory) this._history.valid = false;
      this._history.parked = false;
    }
    this._accumKey = null;
    this._accumCount = 0;
    this._accumIndex = 0;
    this._accumMotion = false;
    this._accumLastOrigin = null;
    this._accumLastForward = null;
    this.lastMotionReset = false;
  },

  resetAccumulation() { this._resetAccumulation(); },

  _motionDeltaExceedsReset(origin, forward) {
    if (!this._accumLastOrigin || !this._accumLastForward) return true;
    const d = [
      origin[0] - this._accumLastOrigin[0],
      origin[1] - this._accumLastOrigin[1],
      origin[2] - this._accumLastOrigin[2],
    ];
    const translation = Math.hypot(d[0], d[1], d[2]);
    let dot = 0;
    for (let i = 0; i < 3; i++) dot += forward[i] * this._accumLastForward[i];
    const angle = Math.acos(Math.min(1, Math.max(-1, dot))) * 180 / Math.PI;
    return translation > this.motionResetTranslationM
        || angle > K.DEFAULT_MOTION_RESET_ANGLE_DEGREES;
  },

  /**
   * Decide this frame's blend weights. Three cases, and the middle one is the
   * subtle one: when the camera stops, the smeared motion buffer is thrown
   * away rather than averaged into the still, otherwise the converged image
   * keeps a ghost of the approach.
   */
  _accumulationPlan(u, deltaSeconds) {
    const currentKey = sceneKey(u, this._outputW, this._outputH);
    const origin = [u[SLOT.CAM_ORIGIN], u[SLOT.CAM_ORIGIN + 1],
                    u[SLOT.CAM_ORIGIN + 2]];
    const forward = [u[SLOT.CAM_FORWARD], u[SLOT.CAM_FORWARD + 1],
                     u[SLOT.CAM_FORWARD + 2]];

    const prevCount = this._accumCount;
    let nextCount = prevCount + 1;
    let prevWeight = prevCount === 0 ? 0.0 : prevCount / nextCount;
    let sampleWeight = prevCount === 0 ? 1.0 : 1.0 / nextCount;
    let subpixel = prevCount >= 1;
    let jitterScale = 1.0;
    // Whether the view is held: nothing in the scene key moved, so this
    // frame is one more sample of the same picture.
    let still = true;
    this.lastMotionReset = false;

    if (this._accumKey === null) {
      this._accumKey = currentKey;
      this._accumMotion = false;
      subpixel = false;
    } else if (keysEqual(this._accumKey, currentKey)) {
      if (this._accumMotion) {
        this._accumCount = 0; this._accumIndex = 0; this._accumMotion = false;
        prevWeight = 0.0; sampleWeight = 1.0; nextCount = 1; subpixel = false;
      }
    } else {
      const alpha = motionAlphaForDt(
        this.motionBlendAlpha, K.DEFAULT_MOTION_BLEND_REFERENCE_FPS,
        deltaSeconds);
      const resetForJump = this._motionDeltaExceedsReset(origin, forward);
      still = false;
      this._accumKey = currentKey;
      if (alpha < 1.0 && !resetForJump) {
        prevWeight = 1.0 - alpha; sampleWeight = alpha; nextCount = 1;
        subpixel = true; jitterScale = K.DEFAULT_MOTION_JITTER_SCALE;
        this._accumMotion = true;
      } else {
        this._accumCount = 0; this._accumIndex = 0;
        prevWeight = 0.0; sampleWeight = 1.0; nextCount = 1;
        subpixel = false; this._accumMotion = false;
        this.lastMotionReset = true;
      }
    }

    this._accumLastOrigin = origin;
    this._accumLastForward = forward;
    return { prevWeight, sampleWeight, nextCount, subpixel, jitterScale,
             still };
  },

  /**
   * A further jittered sample of the SAME view inside one presented frame.
   *
   * Not _accumulationPlan: that one asks whether the scene changed, and
   * within a frame it has not — asked twice it would read the unchanged key
   * as "motion has just ended" and throw the samples already taken away.
   * This is the plain running average, continuing whatever the frame's first
   * sample decided (a motion blend, or a fresh start).
   */
  _extraSamplePlan(jitterScale) {
    const nextCount = this._accumCount + 1;
    return {
      prevWeight: this._accumCount / nextCount,
      sampleWeight: 1.0 / nextCount,
      nextCount, subpixel: true, jitterScale,
    };
  },
};
