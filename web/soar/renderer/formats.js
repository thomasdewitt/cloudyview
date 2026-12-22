// The texture formats of the frame's passes.

"use strict";

import * as K from "../constants.js";

// The march's output for one frame. Half precision is plenty for a single
// sample: its round-off is ~0.03 8-bit levels and it is averaged away.
export const SAMPLE_FORMAT = "rgba16float";

// The running mean. This one is a *feedback* buffer — this frame's output is
// next frame's input — so its round-off does not average away, it integrates.
// Measured on this box (NVIDIA/Vulkan), the f32 -> f16 render-target store
// truncates toward zero rather than rounding to nearest: mean error -0.469
// ulp, and the WebGPU spec does not pin the rounding mode, so no
// implementation is obliged to do better. Fed back through
// `prev*i/(i+1) + s/(i+1)` that half-ulp integrates into a systematic
// darkening that grows with frame count (~10 8-bit levels by 1024 frames; see
// the lighting journal, iter_012). Full precision removes it: an f32 store is
// exact for a value the pass just computed in f32.
//
// rgba32float is renderable but NOT filterable in core WebGPU, which is why
// the accumulate pass and the present pass both read it with
// textureLoad and declare `unfilterable-float`. Nothing here needs a
// filtering sampler, so no optional feature is involved.
export const ACCUM_FORMAT = "rgba32float";

// The surface pre-pass target: (radiance, t) of the traced city under each
// render pixel (passes.wgsl fs_surface). t runs to 1e30 on a
// miss, so it is float32; the march only textureLoad()s it.
export const SURFACE_FORMAT = "rgba32float";

// The veil the first and last surface stages write beside the surface
// (passes.wgsl veil_pack): half-float radiance and opacity and an f32
// depth, packed as uints so no float path touches the bits.
export const VEIL_FORMAT = "rgba32uint";

/** A surface stage's colour targets: the surface, and beside it the veil
 *  for a VEIL_STAGES entry. */
export function stageFormats(entry) {
  if (K.VEIL_STAGES.includes(entry)) return [SURFACE_FORMAT, VEIL_FORMAT];
  return SURFACE_FORMAT;
}

/** The light cache's texture format: red is the optical depth to the sun,
 *  green the optical depth of the cloud overhead. */
export const LIGHT_CACHE_FORMAT = "rg16float";
