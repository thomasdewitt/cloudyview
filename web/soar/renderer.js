// The render loop's GPU half: shader specialization, the three-pass march /
// accumulate / present chain, and the temporal accumulation state machine.
//
// The accumulation logic is the
// part worth reading twice — it is what makes a parked camera converge to a
// clean still while a moving one stays smooth instead of boiling.

"use strict";

import * as K from "./constants.js";
import { packUniforms, sceneKey, keysEqual, renderTargetSize, meterSize, SLOT,
         motionAlphaForDt, sceneClock } from "./uniforms.js";
import { guardAllocation, retireAfterSubmittedWork } from "./gpu.js";
import { specializeShader, shaderVariantKey } from "./shader.js";
import { GUIDE_FORMAT, HISTORY_AUX_FORMAT, RESOLVE_UNIFORM_FLOATS,
         resolveShader, cameraDelta, defaultReprojection,
         packResolveUniforms } from "./reproject.js";
import { GRID_FILL_SLAB_S, tauSlabPlanes } from "./lightmarch.js";
import { CAPPED_CHECK_FRAMES } from "./witnessscreen.js";
import { BAND_BUDGET_S, BAND_GROWTH, bandPairs, bandRuns, heldCost, nextBandPairs,
         pairOrder } from "./bands.js";

// Frame-index spacing between the samples of one frame. The index seeds the
// jitter and the dither, and the viewer's own index steps by 1 per frame, so
// a stride of 1 here would make sample s of this frame the twin of sample 0
// of the frame s later — correlated noise that averages to a pattern.
const SPP_FRAME_INDEX_STRIDE = 4096;

// The march's output for one frame. Half precision is plenty for a single
// sample: its round-off is ~0.03 8-bit levels and it is averaged away.
const SAMPLE_FORMAT = "rgba16float";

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
// the accumulate pass and the present pass below both read it with
// textureLoad and declare `unfilterable-float`. Nothing here needs a
// filtering sampler, so no optional feature is involved.
const ACCUM_FORMAT = "rgba32float";
// The surface pre-pass target: (radiance, t) of the traced city under each
// render pixel (passes.wgsl fs_surface). t runs to 1e30 on a
// miss, so it is float32; the march only textureLoad()s it.
const SURFACE_FORMAT = "rgba32float";
// The veil the first and last surface stages write beside the surface
// (passes.wgsl veil_pack): half-float radiance and opacity and an f32
// depth, packed as uints so no float path touches the bits.
const VEIL_FORMAT = "rgba32uint";

const ACCUM_SHADER = `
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
// This pass is also the ONLY place a float value in this renderer becomes an
// 8-bit one: the march writes float, accumulation averages float,
// and the canvas is a plain (non-srgb) unorm8 swapchain, so the hardware
// quantizes exactly what fs_main/fs_exact return. That makes it the one
// correct place for the dither — see `DITHER_WGSL`, and see
// cloudyview/image.py's quantize_uint8 for glimpse's matching encode.
// Anything dithered earlier would be averaged back out by accumulation.
const DITHER_WGSL = `
// TPDF dither, ~1 LSB, for the float -> unorm8 present.
//
// A smooth ramp (the low-sun sky above all, open water, a cloud flank)
// quantizes to its own iso-contours, because the rounding error is a
// deterministic function of the value: constant along a contour, jumping a
// level across it. That is Mach banding, and it is made here, not in the
// march. Adding zero-mean noise before the rounding decorrelates the error
// from the signal; drawing it TPDF (sum of two uniforms) makes the error's
// variance signal-independent too, so the ramp carries an even grain rather
// than a grain that pulses with the contours.
//
// The pattern is a pure function of pixel position and does not advance with
// time: it must be *static*, or the accumulated still would average it away
// (restoring the bands) and a parked camera would shimmer.
//
// Near the 0 and 1 rails the dither tapers to nothing so a clipped highlight
// or a true black stays exactly clipped. Clipping the dithered value instead
// would bias exactly where there is no quantization error to hide.
// Two independent uniforms per call, from pcg2d. The input here is an exact
// integer pixel coordinate, and the usual float sine/fract hashes are lattice
// sequences on integer input — measurably biased (the first version of this
// cost 0.03 LSB of mean brightness). An integer bit-mix has no such structure.
// The three channels are decorrelated by an offset in the input, so each
// stream keeps its own mean of 0.5: a shared stream would tint the noise.
fn dither_hash2(p: vec2<u32>) -> vec2<f32> {
    var v = p * 1664525u + vec2<u32>(1013904223u);
    v.x = v.x + v.y * 1664525u;
    v.y = v.y + v.x * 1664525u;
    v = v ^ (v >> vec2<u32>(16u));
    v.x = v.x + v.y * 1664525u;
    v.y = v.y + v.x * 1664525u;
    v = v ^ (v >> vec2<u32>(16u));
    return vec2<f32>(v) * (1.0 / 4294967296.0);
}

fn dither_present(rgb: vec3<f32>, frag_xy: vec2<f32>) -> vec3<f32> {
    let lsb = 1.0 / 255.0;
    let v = clamp(rgb, vec3<f32>(0.0), vec3<f32>(1.0));
    let taper = clamp(min(v, vec3<f32>(1.0) - v) / lsb, vec3<f32>(0.0),
                      vec3<f32>(1.0));
    let p = vec2<u32>(frag_xy);
    let hr = dither_hash2(p);
    let hg = dither_hash2(p + vec2<u32>(17u, 23u));
    let hb = dither_hash2(p + vec2<u32>(41u, 59u));
    let tpdf = vec3<f32>(hr.x + hr.y, hg.x + hg.y, hb.x + hb.y)
             - vec3<f32>(1.0);
    return v + tpdf * lsb * taper;
}
`;

// The present shader carries lens water (lens.wgsl, shared with the Python
// host's post pass): the accumulated image through the lens state at
// binding 1, before the dither. A dry state (every capture, the toggle off,
// the lens drained) returns the pixel untouched, bit for bit.
export const presentShader = (lensSource) => `
${DITHER_WGSL}
${lensSource}
@group(0) @binding(0) var src_tex: texture_2d<f32>;
@group(0) @binding(1) var lens_state_tex: texture_2d<f32>;
fn lens_src(uv: vec2<f32>) -> vec3<f32> { return lens_bilinear(src_tex, uv); }
fn lens_here(rgb: vec3<f32>, uv: vec2<f32>) -> vec3<f32> {
    let dims = vec2<f32>(textureDimensions(src_tex, 0));
    let st = textureLoad(lens_state_tex, vec2<i32>(0, 0), 0);
    return lens_apply(rgb, uv, dims.x / dims.y, vec2<f32>(1.0) / dims, st);
}

// Clamp-to-edge bilinear, by hand. Matches a linear sampler's texel space:
// the texel centre of texel i is at (i + 0.5) / size.
fn sample_bilinear(uv: vec2<f32>) -> vec3<f32> {
    let size = vec2<f32>(textureDimensions(src_tex, 0));
    let p = uv * size - vec2<f32>(0.5);
    let base = floor(p);
    let f = p - base;
    let hi = vec2<i32>(size) - vec2<i32>(1);
    let i0 = clamp(vec2<i32>(base), vec2<i32>(0), hi);
    let i1 = clamp(vec2<i32>(base) + vec2<i32>(1), vec2<i32>(0), hi);
    let c00 = textureLoad(src_tex, vec2<i32>(i0.x, i0.y), 0).rgb;
    let c10 = textureLoad(src_tex, vec2<i32>(i1.x, i0.y), 0).rgb;
    let c01 = textureLoad(src_tex, vec2<i32>(i0.x, i1.y), 0).rgb;
    let c11 = textureLoad(src_tex, vec2<i32>(i1.x, i1.y), 0).rgb;
    return mix(mix(c00, c10, f.x), mix(c01, c11, f.x), f.y);
}

struct VOut {
    @builtin(position) position: vec4<f32>,
    @location(0) uv: vec2<f32>,
};
@vertex
fn vs_main(@builtin(vertex_index) vi: u32) -> VOut {
    let x = f32(i32(vi) / 2) * 4.0 - 1.0;
    let y = f32(i32(vi) & 1) * 4.0 - 1.0;
    var out: VOut;
    out.position = vec4<f32>(x, y, 0.0, 1.0);
    out.uv = vec2<f32>(x * 0.5 + 0.5, 0.5 - y * 0.5);
    return out;
}
@fragment
fn fs_main(in: VOut) -> @location(0) vec4<f32> {
    let rgb = lens_here(sample_bilinear(in.uv), in.uv);
    return vec4<f32>(dither_present(rgb, floor(in.position.xy)), 1.0);
}
@fragment
fn fs_exact(@builtin(position) frag_pos: vec4<f32>) -> @location(0) vec4<f32> {
    let dims = vec2<f32>(textureDimensions(src_tex, 0));
    let rgb = lens_here(textureLoad(src_tex, vec2<i32>(frag_pos.xy), 0).rgb,
                        frag_pos.xy / dims);
    return vec4<f32>(dither_present(rgb, floor(frag_pos.xy)), 1.0);
}

// A held view on its way from the picture it stopped on to its own average:
// src_tex is the average, bridge_tex what it is carried over from, each read
// bilinearly at its own size, and bridge.x the average's share.
@group(0) @binding(2) var bridge_tex: texture_2d<f32>;
@group(0) @binding(3) var<uniform> bridge: vec4<f32>;
@fragment
fn fs_bridge(in: VOut) -> @location(0) vec4<f32> {
    let carried = lens_bilinear(bridge_tex, in.uv);
    let rgb = lens_here(mix(carried, sample_bilinear(in.uv), bridge.x), in.uv);
    return vec4<f32>(dither_present(rgb, floor(in.position.xy)), 1.0);
}
`;

/** The light cache's texture format: red is the optical depth to the sun,
 *  green the optical depth of the cloud overhead. */
const LIGHT_CACHE_FORMAT = "rg16float";
/** The lighting method the bake is compiled with; see _bakePipeline. */
const BAKE_LIGHTING = Object.freeze({ lightCache: false });

/** A history lifetime, a clamp width or a weight cap that never binds. */
const RESOLVE_NEVER = 1e9;

/** Whether a _pipeline answer is still a compile in flight. */
function isPending(pipelineOrPromise) {
  return typeof pipelineOrPromise?.then === "function";
}

/**
 * Run whatever wants to draw on top of the finished frame — the minimap, the
 * bird. Each is `(encoder, targetView, targetFormat)` and encodes its own
 * load-op-"load" pass; nulls are skipped so a caller can pass a fixed-shape
 * list of things that are individually on or off.
 *
 * Overlays are encoded into the SAME command buffer as the frame they sit
 * on, after the blit that put it on screen. A separate submit would work
 * but would let the compositor pick up the bare frame in between, which
 * reads as the minimap flickering.
 */
function encodeOverlays(overlays, encoder, targetView, targetFormat) {
  if (!overlays) return;
  for (const overlay of overlays) {
    overlay?.(encoder, targetView, targetFormat);
  }
}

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

/** A surface stage's colour targets: the surface, and beside it the veil
 *  for a VEIL_STAGES entry. */
function stageFormats(entry) {
  if (K.VEIL_STAGES.includes(entry)) return [SURFACE_FORMAT, VEIL_FORMAT];
  return SURFACE_FORMAT;
}

/** What `promise` gives, or `signal`'s reason thrown as soon as it is
 *  aborted: what is being waited for is then left to end by itself. */
function unlessAborted(promise, signal) {
  if (!signal) return promise;
  return new Promise((resolve, reject) => {
    const stop = () => reject(signal.reason);
    if (signal.aborted) return stop();
    signal.addEventListener("abort", stop, { once: true });
    promise.then(resolve, reject).finally(
      () => signal.removeEventListener("abort", stop));
  });
}

export class Renderer {
  /**
   * `scene` supplies the resident GPU resources and the field geometry:
   * {store, nestView, oceanView, bmin, bmax, minVoxelM,
   *  minVoxelNestM, nested, nestBmin, nestBmax, oceanFifDx, oceanTileExtent,
   *  surfacePeriod, clockPeriod, oceanMaxLod}. `store` is the cloud field
   *  as it is stored (fieldbricks.js FieldStore). oceanView is binding 3,
   *  the surface's tile (the ocean's normals, the city's density).
   */
  constructor(device, shaders, scene,
              { canvasFormat, lensSource, mathSource }) {
    if (typeof lensSource !== "string") {
      throw new Error("Renderer needs lensSource, lens.wgsl's text.");
    }
    if (typeof mathSource !== "string") {
      throw new Error("Renderer needs mathSource, math.wgsl's text.");
    }
    // Reprojected history (reproject.js): the settings, and the history
    // itself once a moving frame has needed it (_historyFor).
    this.reproject = defaultReprojection();
    this.historyScaleOverride = null;
    this._history = null;
    this.device = device;
    // Each surface's module source (shader.js loadShaders).
    this.shaders = shaders;
    this.scene = scene;
    // Which march makes the frame's sample: glimpse's, or witness's from a
    // lighting (witnessscreen.js) once one is held and chosen (setWitness,
    // setRendererKind). Set before the tier, whose rungs carry witness's
    // settings.
    this.witness = null;
    this._rendererKind = "glimpse";
    // Told what the checks of witness's capped loops find: (message).
    this.onWitnessProblem = null;
    // Told of witness's grid of the depth toward the sun being filled again
    // for a tier (_watchWitnessGrid): { state: "slow" | "done" | "failed",
    // divisor, error }.
    this.onWitnessGrid = null;
    // Whether witness's grid stays as it is for the tier the app last picked
    // itself (setQualityTier's holdGrid) until the viewer lets it be filled
    // (releaseWitnessGrid).
    this._witnessGridHeld = false;
    this.canvasFormat = canvasFormat;
    this.periodic = true;
    this.qualityTier = K.DEFAULT_QUALITY_TIER;
    this._flightRenderScale = this._tierFlightScale(this.qualityTier);
    this._holdRenderScale = K.QUALITY_PRESETS[this.qualityTier].holdRenderScale;
    this._cameraMoving = false;
    this._holdLadder = null;
    this._holdRung = 0;
    this._holdCapped = false;
    this._holdMode = K.DEFAULT_HOLD_MODE;
    this.renderScale = null;
    this.stepFactor = null;
    this.lightStepFactor = null;
    this._resetAccumulation();          // _applyRung resets it again; be defined first
    this._applyEffectiveQuality();

    this.motionBlendAlpha = K.DEFAULT_MOTION_BLEND_ALPHA;
    this.motionResetTranslationM = K.DEFAULT_MOTION_RESET_TRANSLATION_FRACTION *
      Math.min(scene.bmax[0] - scene.bmin[0], scene.bmax[1] - scene.bmin[1]);

    this._modules = new Map();
    this._pipelines = new Map();
    this._pendingPipelines = new Map();
    this._failedPipelines = new Map();
    this._prefetchArmed = false;          // see prefetchPipelines
    this._targets = null;
    // Scratch for the per-frame accumulation weights; see drawFrame.
    this._accumWeights = new Float32Array(4);
    this._resetAccumulation();
    // Offline renders cap the GPU queue at two marches; see _submit.
    this.boundedQueue = false;
    this._queueFences = [];
    // The live quality state an offline render put aside, or null when not
    // rendering offline; see beginOffline.
    this._offline = null;

    this.uniformBuf = device.createBuffer({
      label: "soar-uniforms",
      size: K.UNIFORM_NBYTES,
      usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST,
    });
    this.accumUniformBuf = device.createBuffer({
      label: "soar-accum-uniforms",
      size: 16,
      usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST,
    });

    this.volSampler = device.createSampler({
      addressModeU: "clamp-to-edge", addressModeV: "clamp-to-edge",
      addressModeW: "clamp-to-edge", magFilter: "linear", minFilter: "linear",
    });
    // The periodic read of the same volume. Texture axes: u indexes field z
    // (never periodic), v field y, w field x. Repeat on the two lateral axes
    // is what makes filtering exact across the wrap seam with no ghost
    // ring uploaded — see volume.wgsl sample_level.
    this.volWrapSampler = device.createSampler({
      addressModeU: "clamp-to-edge", addressModeV: "repeat",
      addressModeW: "repeat", magFilter: "linear", minFilter: "linear",
    });
    this.oceanSampler = device.createSampler({
      addressModeU: "repeat", addressModeV: "repeat",
      magFilter: "linear", minFilter: "linear", mipmapFilter: "linear",
    });
    const rayVis = GPUShaderStage.FRAGMENT;
    this.rayLayout = device.createBindGroupLayout({
      entries: [
        { binding: 0, visibility: rayVis, buffer: {} },
        { binding: 1, visibility: rayVis,
          texture: { sampleType: "float", viewDimension: "3d" } },
        { binding: 2, visibility: rayVis,
          sampler: { type: "filtering" } },
        { binding: 3, visibility: rayVis,
          texture: { sampleType: "float", viewDimension: "2d" } },
        { binding: 4, visibility: rayVis,
          sampler: { type: "filtering" } },
        { binding: 5, visibility: rayVis,
          texture: { sampleType: "float", viewDimension: "3d" } },
        { binding: 6, visibility: rayVis,
          sampler: { type: "filtering" } },
        { binding: 7, visibility: rayVis,
          texture: { sampleType: "float", viewDimension: "3d" } },
        { binding: 8, visibility: rayVis,
          texture: { sampleType: "float", viewDimension: "3d" } },
        // The levels' height tables (uniforms.wgsl), read with textureLoad.
        { binding: 9, visibility: rayVis,
          texture: { sampleType: "unfilterable-float", viewDimension: "2d" } },
        { binding: 10, visibility: rayVis,
          texture: { sampleType: "unfilterable-float", viewDimension: "2d" } },
        // Where the field's bricks are, when it is stored as bricks.
        { binding: 11, visibility: rayVis,
          texture: { sampleType: "uint", viewDimension: "3d" } },
      ],
    });
    // Group 1: the surface pre-pass's targets — the final surface, which
    // only the march reads; the stage before's, which each later stage
    // reads; and the veil, read by the march. Every raymarch pipeline shares this one
    // layout, so every pass sets group 1: stand-ins everywhere but those,
    // which bind that target size's own.
    this.surfaceLayout = device.createBindGroupLayout({
      label: "soar-surface-layout",
      entries: [
        { binding: 0, visibility: GPUShaderStage.FRAGMENT,
          texture: { sampleType: "unfilterable-float", viewDimension: "2d" } },
        { binding: 1, visibility: GPUShaderStage.FRAGMENT,
          texture: { sampleType: "unfilterable-float", viewDimension: "2d" } },
        // The veil (uniforms.wgsl veil_buf), read by the march.
        { binding: 2, visibility: GPUShaderStage.FRAGMENT,
          texture: { sampleType: "uint", viewDimension: "2d" } },
      ],
    });
    this.rayPipelineLayout = device.createPipelineLayout({
      bindGroupLayouts: [this.rayLayout, this.surfaceLayout],
    });
    this._surfaceDummy = device.createTexture({
      label: "soar-surface-dummy", size: [1, 1], format: SURFACE_FORMAT,
      usage: GPUTextureUsage.TEXTURE_BINDING,
    });
    this._veilDummy = device.createTexture({
      label: "soar-veil-dummy", size: [1, 1], format: VEIL_FORMAT,
      usage: GPUTextureUsage.TEXTURE_BINDING,
    });
    this.surfaceDummyGroup = device.createBindGroup({
      label: "soar-surface-dummy",
      layout: this.surfaceLayout,
      entries: [
        { binding: 0, resource: this._surfaceDummy.createView() },
        { binding: 1, resource: this._surfaceDummy.createView() },
        { binding: 2, resource: this._veilDummy.createView() },
      ],
    });
    // The light cache (binding 7) starts as a 1x1x1 zero stand-in, like the
    // nest's. Every march reads its green channel, the cloud overhead, for
    // the sky visibility. Whether the sun's optical depth is read from its
    // red channel is the tier's choice (QUALITY_PRESETS.lightCache), with
    // lightCacheMode as a whole-session override for A/B ("auto" follows
    // the tier; "on"/"off" force). The flag packed into the block is wanted
    // AND baked: while a bake for a new sun is unfinished the march goes to
    // the sun itself. The green channel does not depend on the sun, and a
    // re-bake rewrites the same texture, so it stays right through one.
    this._lightTauDummy = device.createTexture({
      label: "soar-light-tau-dummy", size: [1, 1, 1], dimension: "3d",
      format: LIGHT_CACHE_FORMAT,
      usage: GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.COPY_DST,
    });
    device.queue.writeTexture(
      { texture: this._lightTauDummy }, new Uint16Array([0, 0]),
      { bytesPerRow: 4, rowsPerImage: 1 }, [1, 1, 1]);
    // Binding 8 (ice-detection mode): the scene's ice-fraction
    // volume when it has one, this zero stand-in otherwise. The mode flag is
    // packed into u.ice_mode only when a real texture is bound.
    // r8unorm, the one format the ice fraction is stored in anywhere — the
    // demo bake writes it (tools/prebake_demos.py), the NetCDF ingest
    // quantizes to it (ingest/worker.js), and the real texture is created as
    // it. The binding takes either, since the layout only asks for a float
    // sample type; matching it anyway is so that "what format is the ice
    // fraction" has one answer rather than one answer and an exception.
    this._iceDummy = device.createTexture({
      label: "soar-ice-frac-dummy", size: [1, 1, 1], dimension: "3d",
      format: "r8unorm",
      usage: GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.COPY_DST,
    });
    device.queue.writeTexture(
      { texture: this._iceDummy }, new Uint8Array([0]),
      { bytesPerRow: 1, rowsPerImage: 1 }, [1, 1, 1]);
    this.iceMode = false;
    this._lightTauTex = null;
    this._lightBake = null;           // in-flight bake state, or null
    this.lightCacheMode = "auto";
    // Advanced-panel override for the parked sample count; null follows
    // the tier's parkedFrames.
    this.parkedSppOverride = null;
    this._lightCacheReady = false;
    this.refreshBindGroup();

    // One layout for both present entry points: a single unfilterable-float
    // texture and no sampler. `unfilterable-float` is the weaker requirement,
    // so it accepts the rgba16float sample target as well as the rgba32float
    // accumulator, and neither entry point filters any more.
    this.blitLayout = device.createBindGroupLayout({
      label: "present",
      entries: [{
        binding: 0, visibility: GPUShaderStage.FRAGMENT,
        texture: { sampleType: "unfilterable-float", viewDimension: "2d" },
      }, {
        // Lens water's state texel (passes.wgsl fs_lens_state).
        binding: 1, visibility: GPUShaderStage.FRAGMENT,
        texture: { sampleType: "unfilterable-float", viewDimension: "2d" },
      }],
    });
    // Lens water's state: two 1x1 texels ping-ponged by the state pass, and a
    // dry one (all zeros) that every capture and the toggle-off present.
    const lensTex = (usage) => device.createTexture({
      size: [1, 1, 1], format: SURFACE_FORMAT, usage,
    });
    const stateUsage = GPUTextureUsage.RENDER_ATTACHMENT
      | GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.COPY_DST
      | GPUTextureUsage.COPY_SRC;                // the wetness read-back
    this._lensState = [lensTex(stateUsage), lensTex(stateUsage)];
    this._lensDry = lensTex(GPUTextureUsage.TEXTURE_BINDING);   // zeros
    this._lensIndex = 0;
    this._lensGroups = null;
    this._lastLensTex = this._lensDry;
    // The wetness, read back to the CPU a frame or so late (never waited
    // on): all the viewer needs to know is whether the lens is still
    // changing, so the loop stays awake while it wets or dries and may sleep
    // once it has settled. `lensSettled` starts true (dry).
    this._lensReadBuf = device.createBuffer({
      size: 256, usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ,
    });
    this._lensReadQueued = false;
    this._lensReadBusy = false;
    this._lensReadW = 0.0;
    this.lensSettled = true;
    this.blitPipelineLayout = device.createPipelineLayout({
      bindGroupLayouts: [this.blitLayout],
    });
    // The bridge present (fs_bridge): the two above, the picture carried
    // over from, and the average's share.
    const presentTexture = (binding) => ({
      binding, visibility: GPUShaderStage.FRAGMENT,
      texture: { sampleType: "unfilterable-float", viewDimension: "2d" },
    });
    this.bridgeLayout = device.createBindGroupLayout({
      label: "present-bridge",
      entries: [presentTexture(0), presentTexture(1), presentTexture(2),
                { binding: 3, visibility: GPUShaderStage.FRAGMENT, buffer: {} }],
    });
    this.bridgeUniformBuf = device.createBuffer({
      label: "soar-bridge-uniforms", size: 16,
      usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST,
    });
    this._bridgePipelines = new Map();

    // Explicit, not `layout: "auto"`: auto would infer a filterable-float
    // entry for prev_tex, and the rgba32float accumulator cannot satisfy it.
    // WebGPU reports that asynchronously, so the symptom would be a black
    // canvas and one console line.
    this.accumLayout = device.createBindGroupLayout({
      label: "accumulate",
      entries: [
        { binding: 0, visibility: GPUShaderStage.FRAGMENT, buffer: {} },
        { binding: 1, visibility: GPUShaderStage.FRAGMENT,
          texture: { sampleType: "float", viewDimension: "2d" } },
        { binding: 2, visibility: GPUShaderStage.FRAGMENT,
          texture: { sampleType: "unfilterable-float", viewDimension: "2d" } },
      ],
    });

    // The reprojection pass (reproject.js): this frame's samples and guide,
    // and the previous history's two attachments.
    this.resolveUniformBuf = device.createBuffer({
      label: "soar-resolve-uniforms",
      size: RESOLVE_UNIFORM_FLOATS * 4,
      usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST,
    });
    this._resolveUniforms = new Float32Array(RESOLVE_UNIFORM_FLOATS);
    const unfilterable = (binding) => ({
      binding, visibility: GPUShaderStage.FRAGMENT,
      texture: { sampleType: "unfilterable-float", viewDimension: "2d" },
    });
    this.resolveLayout = device.createBindGroupLayout({
      label: "resolve",
      entries: [
        { binding: 0, visibility: GPUShaderStage.FRAGMENT, buffer: {} },
        unfilterable(1), unfilterable(2), unfilterable(3), unfilterable(4),
      ],
    });
    const resolveModule = device.createShaderModule({
      label: "resolve", code: resolveShader(mathSource),
    });
    this.resolvePipeline = device.createRenderPipeline({
      label: "resolve",
      layout: device.createPipelineLayout({
        bindGroupLayouts: [this.resolveLayout],
      }),
      vertex: { module: resolveModule, entryPoint: "vs_main" },
      fragment: { module: resolveModule, entryPoint: "fs_main",
                  targets: [{ format: ACCUM_FORMAT },
                            { format: HISTORY_AUX_FORMAT }] },
      primitive: { topology: "triangle-list" },
    });

    const accumModule = device.createShaderModule({ code: ACCUM_SHADER });
    const presentModule = device.createShaderModule({
      code: presentShader(lensSource),
    });
    this.presentModule = presentModule;
    this._shaderModules = [accumModule, presentModule, resolveModule];
    this.accumPipeline = device.createRenderPipeline({
      layout: device.createPipelineLayout({
        bindGroupLayouts: [this.accumLayout],
      }),
      vertex: { module: accumModule, entryPoint: "vs_main" },
      fragment: { module: accumModule, entryPoint: "fs_main",
                  targets: [{ format: ACCUM_FORMAT }] },
      primitive: { topology: "triangle-list" },
    });
    this._blitPipelines = new Map();
  }

  /**
   * Compile and validate before the first frame.
   *
   * WebGPU hands back a shader module and a pipeline whether or not they are
   * valid, and reports the failure asynchronously — so the default symptom of
   * a broken shader or a mismatched layout is a black canvas and a line in
   * the console. This asks the questions up front and throws with the WGSL
   * error text, which the failure panel then shows.
   */
  async init() {
    this._shaderModules.push(this._module(this._shaderSpec()));

    const problems = [];
    for (const module of this._shaderModules) {
      const info = await module.getCompilationInfo?.();
      for (const message of info?.messages ?? []) {
        if (message.type !== "error") continue;
        problems.push(
          `line ${message.lineNum}:${message.linePos} — ${message.message}`);
      }
    }
    if (problems.length) {
      throw new Error(`The shader did not compile.\n${problems.join("\n")}`);
    }

    // The march only ever targets the float intermediate now; everything
    // reaches the canvas through the (dithering) present pass. Awaited, so a
    // pipeline that fails to build rejects here with its own message — and
    // with it the scene's surface pre-pass, which every march needs.
    await this._rayPipeline(SAMPLE_FORMAT, this.lighting);
    for (const sp of this._stagePipelines(this.lighting)) await sp;
    // Lens water's state step runs every live frame while the switch is on
    // (the default): built here, not on the first frame that needs it.
    await this._lensPipeline(this.lighting);
    // Likewise the city's live steam, drawn on every live city frame.
    if (this.scene.city) await this._steamPipeline(this.lighting);
    this.device.pushErrorScope("validation");
    this._blitPipeline(this.canvasFormat, true);
    this._blitPipeline(this.canvasFormat, false);
    const error = await this.device.popErrorScope();
    if (error) {
      throw new Error(`Setting up the render pipelines failed: ${error.message}`);
    }
    this._prefetchArmed = true;
    this.prefetchPipelines();
  }

  /**
   * Rebuild the bind group against the scene's current textures. Must be
   * called whenever a nest is attached or removed — binding 5 otherwise still
   * points at the 1x1x1 stand-in and the nest renders as nothing at all.
   */
  refreshBindGroup() {
    // A nest attached or removed moves the NESTED specialization.
    this.prefetchPipelines();
    this.rayBindGroup = this._rayGroup("soar-raymarch", this.uniformBuf);
    // The live steam's own group over the same textures, rebuilt on need.
    this._steamRayGroup = null;
  }

  /**
   * Group 0 of a march, reading `uniformBuf`: the uniform block, the volume,
   * the surface tile, the nest, the sun-tau cache and the ice fraction. The
   * frame, the light bake and the exposure meter each bind one, with a
   * uniform buffer of their own.
   */
  _rayGroup(label, uniformBuf) {
    const scene = this.scene;
    const [levelZ, nestLevelZ] = scene.levelTableViews();
    return this.device.createBindGroup({
      label,
      layout: this.rayLayout,
      entries: [
        { binding: 0, resource: { buffer: uniformBuf } },
        { binding: 1, resource: scene.store.view },
        { binding: 2, resource: this.volSampler },
        { binding: 3, resource: scene.oceanView },
        { binding: 4, resource: this.oceanSampler },
        { binding: 5, resource: scene.nestView },
        { binding: 6, resource: this.volWrapSampler },
        { binding: 7, resource:
            (this._lightTauTex ?? this._lightTauDummy).createView() },
        { binding: 8, resource:
            scene.iceView ?? this._iceDummy.createView() },
        { binding: 9, resource: levelZ },
        { binding: 10, resource: nestLevelZ },
        { binding: 11, resource: scene.store.indexView },
      ],
    });
  }

  /** Whether this scene and tier draw the city's steam live (after the
   *  accumulation, at the live clock): a city, at a K.LIVE_STEAM_TIERS
   *  tier. Elsewhere the steam is marched, and its clock must stop while
   *  parked for the picture to converge (Viewer._frame). */
  get liveSteamActive() {
    return Boolean(this.scene.city)
      && K.LIVE_STEAM_TIERS.includes(this.qualityTier);
  }

  /** Ice mode actually reaches the shader only with a real ice texture. */
  get iceModeActive() {
    return Boolean(this.iceMode && this.scene.iceView);
  }

  // --- quality ------------------------------------------------------------

  get flightRenderScale() { return this._flightRenderScale; }

  /** The render scale `tier` flies at in this scene: under witness its
   *  witness's, else its own, or over the night city with the reprojected
   *  history on, its cityRenderScale. */
  _tierFlightScale(tier) {
    const preset = K.QUALITY_PRESETS[tier];
    if (this.witnessActive) return preset.witness.renderScale;
    return this.scene.city && this.reproject.on
      ? preset.cityRenderScale : preset.renderScale;
  }

  get holdRenderScale() { return this._holdRenderScale; }

  get qualityIsCustom() {
    return this._flightRenderScale
        !== this._tierFlightScale(this.qualityTier)
      || this._holdRenderScale
        !== K.QUALITY_PRESETS[this.qualityTier].holdRenderScale;
  }

  /**
   * Fly at `tier`. `holdGrid` is for a tier the app picks itself (the auto
   * tier's probe and governor): witness's grid of the depth toward the sun
   * stays as it is, the frames judged on the grid in hand, until the viewer
   * lets the tier's own be filled (releaseWitnessGrid, once the camera is
   * still). A tier picked by hand has its grid filled at once.
   */
  setQualityTier(tier, cameraMoving = null, { holdGrid = false } = {}) {
    if (!(tier in K.QUALITY_PRESETS)) {
      throw new Error(`unknown quality tier '${tier}'.`);
    }
    if (cameraMoving !== null) this._cameraMoving = Boolean(cameraMoving);
    this.qualityTier = tier;
    this._witnessGridHeld = Boolean(holdGrid);
    // Both scales come from the tier. A hand-set scale does not survive a
    // tier change, and never has — the tier is the coarser choice.
    this._flightRenderScale = this._tierFlightScale(tier);
    this._holdRenderScale = K.QUALITY_PRESETS[tier].holdRenderScale;
    this._applyEffectiveQuality();
    this.prefetchPipelines();
  }

  setRenderScale(scale) {
    renderTargetSize([1, 1], scale);   // validates, throws on a bad value
    this._flightRenderScale = Number(scale);
    this._applyEffectiveQuality();
  }

  /** What a held view climbs to. Below the flight scale it climbs nowhere. */
  setHoldRenderScale(scale) {
    renderTargetSize([1, 1], scale);
    this._holdRenderScale = Number(scale);
    this._applyEffectiveQuality();
  }

  /** Whether the camera moved this frame — the viewer's parked-vs-flying
   *  question (the parked city LOD reads it; see viewer._liveLodStrength). */
  get cameraMoving() { return this._cameraMoving; }

  setCameraMoving(moving) {
    moving = Boolean(moving);
    if (moving === this._cameraMoving) return;
    this._cameraMoving = moving;
    // Moving is always rung 0. Stopping does NOT jump up the ladder — it
    // starts at the flight rung and climbs from there, so the first held
    // frame costs exactly what the last flown one did.
    this._holdRung = 0;
    this._holdCapped = false;
    this._applyRung();
  }

  // --- the hold ladder ----------------------------------------------------

  /**
   * Build the rungs this tier can climb while the view is held.
   *
   * Rung 0 is the flight configuration — the tier's own sampling at whatever
   * render scale is in force, which is the preset's unless the Quality
   * panel's slider has overridden it. Above it come the tier's holdRungs'
   * stepping stones and then the hold scale itself, minus any that would not
   * actually be an improvement on the rung below. That last rule is what
   * makes both hand-set scales behave: raise the flight scale to the hold
   * scale, or lower the hold scale to the flight scale, and the ladder
   * collapses to a single rung — "hold just accumulates", which is exactly
   * right in either case.
   */
  _buildHoldLadder() {
    const preset = K.QUALITY_PRESETS[this.qualityTier];
    const rungs = [{
      scale: this._flightRenderScale,
      stepFactor: preset.stepFactor,
      lightStepFactor: preset.lightStepFactor,
      witness: preset.witness,
      costRatio: 1.0,
    }];
    const steps = [
      // Stepping stones only count while they are on the way. Dragging the
      // hold slider down to (or below) the flight scale must collapse the
      // ladder, and it would not if an intermediate rung were still allowed
      // to climb past the destination.
      ...preset.holdRungs.filter((step) => step.scale < this._holdRenderScale),
      // Under witness, where the tier flies with a distance step (lodDegrees)
      // that the top rung drops: the hold scale at the tier's own sampling,
      // whatever the hold scale is set to. The top rung then only drops the
      // step, which may cost many times the stone at the same scale, and a
      // card that cannot afford it settles on the stone, as sharp as was
      // asked for. Without the stone the top rung would sharpen and drop
      // the step at once, and be refused on every card.
      ...(this.witnessActive && this._holdRenderScale > this._flightRenderScale
          && preset.witness.lodDegrees > K.QUALITY_PRESETS.high.witness.lodDegrees
        ? [{ scale: this._holdRenderScale, sampling: this.qualityTier }] : []),
      // The top rung is the hold scale, sampled like High: whatever tier flew
      // you here, a settled picture is stepped and lit the same. A hold scale
      // at or below the flight scale simply drops it, which collapses the
      // ladder to "hold just accumulates" — the honest reading of asking for
      // a still no sharper than the flight.
      { scale: this._holdRenderScale, sampling: "high" },
      // Under witness the flight reads the sea's reflection from a table, and
      // a held view ends on real facets, in a rung of its own: at High too,
      // and with a hold scale no finer than the flight's, where nothing else
      // is left to refine.
      ...(this.witnessActive ? [this._holdRenderScale > this._flightRenderScale
        ? { scale: this._holdRenderScale, sampling: "high", facets: true }
        : { scale: this._flightRenderScale, sampling: this.qualityTier,
            facets: true }] : []),
    ];
    for (const step of steps) {
      const below = rungs[rungs.length - 1];
      const sampling = K.QUALITY_PRESETS[step.sampling];
      if (!sampling) {
        throw new Error(
          `hold ladder for '${this.qualityTier}' names an unknown sampling ` +
          `tier '${step.sampling}'.`);
      }
      // witness's march at the rung's sampling, on the tier's own grid: a
      // held view is not worth filling the grid again for.
      const witness = { ...sampling.witness, grid: preset.witness.grid };
      if (step.facets) witness.sea = K.WITNESS_HELD.sea;
      // A rung is sharper than the one below it, or under witness as sharp
      // with a shorter distance step, or with real facets where the one below
      // has the table's.
      const finer = this.witnessActive && step.scale === below.scale
        && ((this._holdRenderScale > this._flightRenderScale
             && witness.lodDegrees < below.witness.lodDegrees)
            || (step.facets && below.witness.sea !== witness.sea));
      if (!(step.scale > below.scale || finer)) continue;
      rungs.push({
        scale: step.scale,
        stepFactor: sampling.stepFactor,
        lightStepFactor: sampling.lightStepFactor,
        witness,
        // What this rung is expected to cost relative to the one below it.
        // Pixels go as the square of the scale. The view march takes a step
        // every stepFactor voxels, so halving the step factor doubles the
        // steps. Where the tier marches to the sun (Max), the light march
        // does the same and is about a third of the frame, hence the
        // third/two-thirds split. Where the sun is read from the cache
        // (every other tier) the light step is not in a cloud sample's cost
        // at all, and charging for it priced Low's climb at 6.5 times its
        // flight frame and Minimal's at 13, which a slow machine then could
        // not afford. Crude, and deliberately so: it is a gate, not a
        // model, and it only has to be right to within the factor of safety
        // in HOLD_MAX_FRAME_MS.
        // Under witness the most its march can cost, as the auto tier has it.
        costRatio: this.witnessActive
          ? K.witnessCostAtMost(below, { scale: step.scale, witness })
          : (step.scale / below.scale) ** 2
            * (preset.lightCache
               ? below.stepFactor / sampling.stepFactor
               : (2 / 3) * (below.stepFactor / sampling.stepFactor)
                 + (1 / 3) * (below.lightStepFactor
                              / sampling.lightStepFactor)),
      });
    }
    this._holdLadder = rungs;
    this._holdRung = 0;
    this._holdCapped = false;
  }

  _applyEffectiveQuality() {
    this._buildHoldLadder();
    this._applyRung();
  }

  /** Put the current rung's numbers in force, restarting accumulation if they moved. */
  _applyRung() {
    const rung = this._holdLadder[this._holdRung];
    const changed = rung.scale !== this.renderScale
      || rung.stepFactor !== this.stepFactor
      || rung.lightStepFactor !== this.lightStepFactor;
    this.renderScale = rung.scale;
    this.stepFactor = rung.stepFactor;
    this.lightStepFactor = rung.lightStepFactor;
    const witnessMoved = this.witness?.setSettings(
      rung.witness, { fillGrid: !this._witnessGridHeld }) ?? false;
    this._watchWitnessGrid();
    // A new rung is the same view sampled differently: the count starts
    // again, and a reprojected history is kept to begin from.
    if (changed || (witnessMoved && this.witnessActive)) {
      this._resetAccumulation({ keepHistory: true });
    }
  }

  /**
   * One live frame's worth of hold progress. The live loop calls this and
   * nothing else does — the offline capture paths drive drawFrame directly
   * and must never climb, because their output has to be reproducible.
   *
   * Climbing throws away the rung below rather than upscaling it into the new
   * accumulator. That is a deliberate choice and it is safe: the first frame
   * after a reset is drawn unjittered (subpixel = false, see
   * _accumulationPlan), which is a clean, complete image — the same frame the
   * view already shows every time a turn ends. So the switch reads as
   * coarse-then-sharp, never as a flash or a black frame. Seeding the new
   * accumulator from the old one would need a second, non-dithering upscale
   * pipeline and a reordering of _targetsFor's destroy-then-create, for a
   * transition that is already not visible as a regression.
   *
   * `lastMarchMs` is how long the previous marched frame took. The climb is
   * gated on it: a rung is only taken when the rung below it, measured,
   * predicts the new one will land inside HOLD_MAX_FRAME_MS. Nothing is ever
   * rendered at a cost that has not been justified from below — the same
   * invariant the startup tier probe runs on, and for the same reason.
   */
  holdTick(lastMarchMs = null) {
    if (this._holdMode === "live") return;   // what you flew on is what you keep
    if (this._cameraMoving || this._holdCapped) return;
    if (this._holdRung >= this._holdLadder.length - 1) return;
    if (this._accumCount < K.HOLD_RUNG_FRAMES) return;
    const next = this._holdLadder[this._holdRung + 1];
    if (lastMarchMs === null) return;     // no measurement yet: not next frame's problem
    if (lastMarchMs * next.costRatio > K.HOLD_MAX_FRAME_MS) {
      // This machine cannot afford the rest of the ladder. Stop here and let
      // the view converge where it stands rather than never converging (and
      // so never sleeping) on exactly the hardware that most needs the sleep.
      // A one-off stall can trip this spuriously; the cost is a still that
      // settles a rung low, and it clears the moment the camera moves again.
      this._holdCapped = true;
      return;
    }
    this._holdRung += 1;
    this._applyRung();
  }

  /** Which rung is in force, and how many there are. For the stats readout. */
  get holdRung() { return this._holdRung; }
  get holdRungCount() { return this._holdLadder.length; }
  /** True when the ladder stopped short because the next rung was too dear. */
  get holdCapped() { return this._holdCapped; }

  /**
   * The view is settled: as high up the ladder as this machine will go, no
   * motion blend left in the buffer, and enough samples that another march
   * would change nothing anyone can see. This is the live loop's signal to
   * stop marching.
   */
  get converged() {
    const atTop = this._holdMode === "live"
      || this._holdRung === this._holdLadder.length - 1
      || this._holdCapped;
    return !this._cameraMoving && atTop && !this._accumMotion
      && this._accumCount >= this.parkedAccumFrames;
  }

  /** Jittered marches per presented frame — 1 everywhere but Max (under
   *  witness, its rays a pixel). */
  get sppPerFrame() {
    const preset = K.QUALITY_PRESETS[this.qualityTier];
    if (this.witnessActive) return preset.witness.rays;
    return preset.sppPerFrame ?? 1;
  }

  /** Samples a held view settles at, which is a property of the tier. */
  get parkedAccumFrames() {
    // In live hold mode the point is to LOOK like flight, and flight is
    // sppPerFrame samples, not a converged average — accumulating further
    // would drop the resolution but then settle into a clean still anyway,
    // which is not what Live shows. Converge at the flight sample count; the
    // loop still sleeps, holding a frame that looks like the one you fly on.
    if (this._holdMode === "live") return this.sppPerFrame;
    return this.parkedSppOverride
      ?? K.QUALITY_PRESETS[this.qualityTier].parkedFrames;
  }

  get holdMode() { return this._holdMode; }

  /**
   * Live or still. Switching to live drops straight back to the flight rung —
   * the point of the mode is that nothing above it is ever rendered, and that
   * has to include the rung already in force when the switch is made.
   */
  setHoldMode(mode) {
    if (!K.HOLD_MODES.includes(mode)) {
      throw new Error(`unknown hold mode '${mode}'.`);
    }
    if (mode === this._holdMode) return;
    this._holdMode = mode;
    if (mode === "live") {
      this._holdRung = 0;
      this._holdCapped = false;
      this._applyRung();
      // Explicit, not only via _applyRung's changed-check: on a tier whose
      // flight and hold configurations coincide (High, Max) the rung numbers
      // do not move, and without this the converged still would survive into
      // a mode whose whole point is the un-converged flight look.
      this._resetAccumulation();
    }
  }

  /** Samples blended into the picture on screen. The stats readout's "spp". */
  get accumCount() { return this._accumCount; }

  /** Whether there is a finished frame to re-present without marching. */
  get canPresentLast() {
    return Boolean(this._lastPresented && this._targets);
  }

  setPeriodic(periodic) {
    periodic = Boolean(periodic);
    if (periodic === this.periodic) return;
    if (this.witnessActive) {
      throw new Error("witness's lighting is for this case " +
                      `${this.witness.periodic ? "tiled" : "untiled"}; ` +
                      "switch to glimpse to change the tiling");
    }
    this.periodic = periodic;
    // Nothing to re-upload: the wrap is a sampler and a shader branch, not
    // texels. Accumulation resets by itself — u.periodic_flag is in the
    // scene-identity key — and the specialized module is picked per frame.
    this.prefetchPipelines();
  }

  // --- which march makes the sample ---------------------------------------

  /** "glimpse", or "witness" once a lighting is held and chosen. */
  get rendererKind() { return this._rendererKind; }
  get witnessActive() { return this._rendererKind === "witness"; }

  /**
   * Hold `screen`, a WitnessScreen of this scene, giving back the one held
   * before; null holds none, which only glimpse may do.
   */
  setWitness(screen) {
    if (screen === this.witness) return;
    if (screen && screen.scene !== this.scene) {
      throw new Error("this witness is another scene's");
    }
    if (!screen && this.witnessActive) {
      throw new Error("witness is drawing: switch to glimpse before letting " +
                      "its lighting go");
    }
    this.witness?.destroy();
    this.witness = screen;
    screen?.setSettings(this._holdLadder[this._holdRung].witness,
                        { fillGrid: !this._witnessGridHeld });
    this._watchWitnessGrid();
    if (this.witnessActive) this._resetAccumulation();
  }

  /** Whether witness's grid is held for a tier the app picked
   *  (setQualityTier's holdGrid). */
  get witnessGridHeld() { return this._witnessGridHeld; }

  /** Let witness's grid be filled for the tier flown, where it was held:
   *  the viewer's, once the camera is still. */
  releaseWitnessGrid() {
    if (!this._witnessGridHeld) return;
    this._witnessGridHeld = false;
    this.witness?.setSettings(this._holdLadder[this._holdRung].witness);
    this._watchWitnessGrid();
  }

  /** The grid rule of witness's march as the tier flies: what a witness
   *  screen made now is made with (WitnessScreen.create's `grid`). */
  get witnessGridRule() {
    return K.QUALITY_PRESETS[this.qualityTier].witness.grid;
  }

  /**
   * Where witness's grid of the depth toward the sun is being filled again
   * (a tier, or a still, asks this field for another), tell onWitnessGrid:
   * "slow" when it takes longer than WITNESS_GRID_SLOW_MS (the frames go
   * on with the grid they had), then "done" or "failed" (the old grid
   * stays). Once a fill.
   */
  _watchWitnessGrid() {
    const w = this.witness;
    const wanted = w?.grid.wanted ?? null;
    if (wanted === null || this._witnessGridWatched === w.gridReady) return;
    const run = w.gridReady;
    this._witnessGridWatched = run;
    const timer = setTimeout(
      () => this.onWitnessGrid?.({ state: "slow", divisor: wanted }),
      K.WITNESS_GRID_SLOW_MS);
    run.then(() => {
      clearTimeout(timer);
      this.onWitnessGrid?.({ state: "done", divisor: w.tauDivisor });
    }, (err) => {
      clearTimeout(timer);
      console.error(`soar: filling witness's grid: ${err?.message || err}`);
      this.onWitnessGrid?.({ state: "failed", divisor: wanted, error: err });
    });
  }

  /** Make the sample with `kind`'s march: "glimpse", or "witness" where a
   *  lighting is held for this scene as it tiles now. */
  setRendererKind(kind) {
    if (!K.RENDERERS.includes(kind)) {
      throw new Error(`unknown renderer '${kind}': ${K.RENDERERS.join(", ")}`);
    }
    if (kind === this._rendererKind) return;
    // Every glimpse march reads the cache's green, the cloud overhead: it
    // is made again before glimpse draws after witness (releaseLightCache).
    if (kind === "glimpse" && !this._lightTauTex) {
      throw new Error("glimpse's stored sun shadows were let go while witness drew: " +
                      "make them again (allocateLightCache, startLightBake) first");
    }
    if (kind === "witness") {
      if (!this.witness) throw new Error("witness has no lighting for this scene");
      if (this.witness.periodic !== this.periodic) {
        throw new Error("witness's lighting is for this case " +
                        `${this.witness.periodic ? "tiled" : "untiled"}, ` +
                        `and it is drawn ${this.periodic ? "tiled" : "untiled"}`);
      }
    }
    // The tier's render scale is each renderer's own: a scale that was the
    // tier's goes over to the other's, and one set by hand stays.
    const tiers = this._flightRenderScale === this._tierFlightScale(this.qualityTier);
    this._rendererKind = kind;
    if (tiers) this._flightRenderScale = this._tierFlightScale(this.qualityTier);
    this._applyEffectiveQuality();
    this._resetAccumulation();
  }

  /** witness's pipeline for the frame's sample as the frame asks for it. */
  _witnessPipeline(witness) {
    return witness.pipeline({
      toneMap: true, guide: this.reproject.on,
      formats: this.reproject.on ? [SAMPLE_FORMAT, GUIDE_FORMAT] : [SAMPLE_FORMAT] });
  }

  /** Compile what witness draws with, before it is chosen: the frame's
   *  pipeline and the meter's. */
  async prepareWitness() {
    const w = this.witness;
    if (!w) throw new Error("witness has no lighting for this scene");
    await Promise.all([this._witnessPipeline(w),
                       w.pipeline({ toneMap: false, guide: false,
                                    formats: [ACCUM_FORMAT] })]);
  }

  /** Read witness's capped loops, without holding up the frame; whatever
   *  reached its cap goes to onWitnessProblem. */
  _checkWitnessCapped(witness) {
    witness.takeCapped().then((capped) => {
      const names = Object.entries(capped).map(([name, n]) => `${n} x ${name}`);
      if (!names.length) return;
      const message = "witness's march reached a loop's cap " +
        `(${names.join("; ")}): those pixels are wrong.`;
      console.error(`soar: ${message}`);
      this.onWitnessProblem?.(message);
    }, (err) => console.error(`soar: reading witness's capped loops: ${err?.message || err}`));
  }

  // The view march's step and the light march's are separate numbers; see
  // QUALITY_PRESETS for the measurements that separated them. They are equal
  // at High, and at every tier's top hold rung, which is High's sampling — so
  // a converged still is stepped identically whatever tier flew there.
  get dtView() { return this.scene.minVoxelM * this.stepFactor; }
  get dtLight() { return this.scene.minVoxelM * this.lightStepFactor; }
  get dtViewNest() {
    return (this.scene.minVoxelNestM ?? this.scene.minVoxelM) * this.stepFactor;
  }
  get dtLightNest() {
    return (this.scene.minVoxelNestM ?? this.scene.minVoxelM)
      * this.lightStepFactor;
  }

  // --- pipelines ----------------------------------------------------------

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
  }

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
  }

  /** The march pipeline for `lighting` at the current specialization. */
  _rayPipeline(targetFormat, lighting) {
    const spec = this._shaderSpec({ lighting });
    return this._pipeline(
      "fs_main", spec.motionGuide ? [targetFormat, GUIDE_FORMAT] : targetFormat,
      spec);
  }

  /** Whether this scene's opaque surface is traced by the pre-pass. */
  _hasSurfacePass() {
    return Boolean(this.scene.city);
  }

  /**
   * The surface stages this scene runs, in order (SURFACE_STAGES), as
   * shader entry points; none over the sea.
   */
  _stageEntries() {
    if (!this._hasSurfacePass()) return [];
    return K.SURFACE_STAGES.city;
  }

  /**
   * Each stage's pipeline for `lighting`, in order, on the same
   * specialization as the march (same module, so no extra compile) — the
   * pipeline itself, or a promise of it while it compiles.
   */
  _stagePipelines(lighting) {
    const spec = this._shaderSpec({ lighting });
    return this._stageEntries().map((entry) => this._stagePipeline(entry, spec));
  }

  /** One surface stage's pipeline for `spec`. Every caller — the frame and
   *  the meter — goes through here. */
  _stagePipeline(entry, spec) {
    return this._pipeline(entry, stageFormats(entry), spec);
  }

  /** Whether the stages include a refinement (fs_surface_refine): the
   *  city's facade shell. */
  _hasRefineStage() {
    return this._stageEntries().includes("fs_surface_refine");
  }

  /** Whether the stages include the city's street (fs_surface_street). */
  _hasStreetStage() {
    return this._stageEntries().includes("fs_surface_street");
  }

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
  _pipeline(entryPoint, targetFormat, spec) {
    // One format, or an array of them for an entry point with several
    // outputs (the surface stages that write the veil).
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
        layout: this.rayPipelineLayout,
        vertex: { module, entryPoint: "vs_main" },
        fragment: { module, entryPoint,
                    targets: formats.map((format) => ({ format })) },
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
  }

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
          for (const sp of this._stagePipelines(lighting)) {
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
    // The bake's one pipeline (see _bakePipeline): every tier but Max bakes
    // on the first sun, and a sun change re-bakes.
    try {
      const bake = this._bakePipeline();
      if (isPending(bake)) bake.catch(() => {});
    } catch {
      // Recorded; thrown by the bake that needs it.
    }
  }

  /**
   * The present pass, in two flavours: an exact texel copy when the render
   * target is already the output size, and a bilinear upscale when it is not.
   *
   * Both share one explicit layout — one unfilterable-float texture, no
   * sampler. Explicit rather than `layout: "auto"` because auto derives the
   * layout from the bindings an entry point actually uses and infers
   * filterable float for a plain `texture_2d<f32>`, which the rgba32float
   * accumulator cannot satisfy; WebGPU reports that asynchronously, so the
   * only symptom would be a black canvas and a console line.
   */
  _blitPipeline(targetFormat, exact) {
    const key = `${targetFormat}|${exact}`;
    let pipeline = this._blitPipelines.get(key);
    if (!pipeline) {
      pipeline = this.device.createRenderPipeline({
        label: `present(${key})`,
        layout: this.blitPipelineLayout,
        vertex: { module: this.presentModule, entryPoint: "vs_main" },
        fragment: { module: this.presentModule,
                    entryPoint: exact ? "fs_exact" : "fs_main",
                    targets: [{ format: targetFormat }] },
        primitive: { topology: "triangle-list" },
      });
      this._blitPipelines.set(key, pipeline);
    }
    return pipeline;
  }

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
  }

  // --- accumulation -------------------------------------------------------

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
  }

  resetAccumulation() { this._resetAccumulation(); }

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
  }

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
  }

  // --- reprojected history (reproject.js) ---------------------------------

  /** The history's size for an output and a march size: the tier's
   *  historyScale of the output, never smaller than the march. */
  historySize(outputSize, renderSize) {
    // Never below what a held view climbs to, so the history is one size
    // from flight to the top of the hold ladder.
    const preset = K.QUALITY_PRESETS[this.qualityTier];
    const scale = this.historyScaleOverride
      ?? Math.max(this.scene.city ? preset.cityHistoryScale
                                  : preset.historyScale,
                  this._holdRenderScale);
    const size = renderTargetSize(outputSize, Math.min(1.0, scale));
    return [Math.max(size[0], renderSize[0]), Math.max(size[1], renderSize[1])];
  }

  /** The march's guide target for a target set, made on first need. */
  _ensureGuideTarget(targets) {
    targets.guide ??= this.device.createTexture({
      label: `soar-guide-${targets.w}x${targets.h}`,
      size: [targets.w, targets.h], format: GUIDE_FORMAT,
      usage: GPUTextureUsage.RENDER_ATTACHMENT | GPUTextureUsage.TEXTURE_BINDING,
    });
  }

  /**
   * The history for a size: two colour textures and two aux textures,
   * ping-ponged. One size is kept; a different one replaces it (an output
   * resize, a tier change), which is rare enough to wait out the queue for,
   * as _targetsFor does before it destroys.
   */
  _historyFor(w, h) {
    const old = this._history;
    if (old && old.w === w && old.h === h) return old;
    if (old) {
      const dead = [...old.color, ...old.aux, old.live].filter(Boolean);
      this.device.queue.onSubmittedWorkDone().then(() => {
        for (const tex of dead) tex.destroy();
      });
    }
    const make = (label, format) => this.device.createTexture({
      label: `${label}-${w}x${h}`, size: [w, h], format,
      usage: GPUTextureUsage.RENDER_ATTACHMENT | GPUTextureUsage.TEXTURE_BINDING
           | GPUTextureUsage.COPY_SRC,
    });
    this._history = {
      w, h, index: 0, valid: false,
      // The scene key of the last frame resolved into it.
      key: null,
      // Whether the last frame resolved into it was a parked one.
      parked: false,
      color: [make("soar-history-a", ACCUM_FORMAT),
              make("soar-history-b", ACCUM_FORMAT)],
      aux: [make("soar-history-aux-a", HISTORY_AUX_FORMAT),
            make("soar-history-aux-b", HISTORY_AUX_FORMAT)],
      // The previous frame's camera rows (rows 0-3 of its block).
      camera: new Float32Array(16),
    };
    return this._history;
  }

  /**
   * Fill the resolve's block for a live frame, from this frame's camera and
   * the previous one's, and return the history it resolves into. `sampling`
   * is the frame's jitter (its plan's subpixel and jitterScale), which the
   * resolve needs to know where each sample's ray went. The history keeps
   * its own scene key: the in-place average's state is _accumulationPlan's
   * and is not touched here. Three cases:
   *
   *   parked   nothing in the scene key moved. The history is exactly where
   *            it was, so it is neither decayed, clamped nor filled: the
   *            pass is a running average on the history's grid. On the
   *            first such frame what the history holds (a flight's picture,
   *            or another rung's) is carried in at REPROJECT_PARK_CARRY, to
   *            begin from and then be outweighed. A held view is not shown
   *            from this for long (drawFrame's bridge): it keeps the history
   *            current for the frames that are, and for the next move.
   *   glide    the key moved under a still camera (exposure, haze, the sun).
   *            The place is exact and the content is not: a short life.
   *   moving   the camera moved: the tier's lifetime, and whatever less each
   *            pixel's own depth spread allows.
   */
  _reprojectionPlan(u, deltaSeconds, outputSize, renderSize, sampling) {
    const [hw, hh] = this.historySize(outputSize, renderSize);
    const history = this._historyFor(hw, hh);
    const origin = [u[SLOT.CAM_ORIGIN], u[SLOT.CAM_ORIGIN + 1],
                    u[SLOT.CAM_ORIGIN + 2]];
    const forward = [u[SLOT.CAM_FORWARD], u[SLOT.CAM_FORWARD + 1],
                     u[SLOT.CAM_FORWARD + 2]];
    const prev = history.camera;
    const key = sceneKey(u, this._outputW, this._outputH);
    const parked = history.valid && keysEqual(history.key, key);
    let deltaM = [0, 0, 0];
    let sameCamera = history.valid;
    if (history.valid && !parked) {
      deltaM = cameraDelta(origin, prev, this.periodic,
                           this.scene.bmin, this.scene.bmax);
      // The camera rows but for their fourth columns' exposure and jitter
      // switch (rows 2 and 3), which are not the camera's.
      for (let i = 0; i < 15 && sameCamera; i++) {
        if (i !== 11 && u[i] !== prev[i]) sameCamera = false;
      }
      // A jump (a map click, a reset) is not a motion to follow.
      let dot = 0;
      for (let i = 0; i < 3; i++) dot += forward[i] * prev[4 + i];
      const angle = Math.acos(Math.min(1, Math.max(-1, dot))) * 180 / Math.PI;
      if (Math.hypot(...deltaM) > this.motionResetTranslationM
          || angle > K.DEFAULT_MOTION_RESET_ANGLE_DEGREES) {
        history.valid = false;
      }
    }
    const dt = deltaSeconds > 0
      ? deltaSeconds : 1.0 / K.DEFAULT_MOTION_BLEND_REFERENCE_FPS;
    let lifeFrames = this.reproject.lifetimeS / dt;
    let params = this.reproject;
    let countCap = RESOLVE_NEVER;
    if (parked) {
      lifeFrames = RESOLVE_NEVER;
      params = { ...params, clampGamma: RESOLVE_NEVER, fillWeight: 0.0 };
      if (!history.parked) countCap = this.reproject.parkCarry;
    } else if (sameCamera) {
      lifeFrames = K.REPROJECT_GLIDE_FRAMES;
    }
    packResolveUniforms(this._resolveUniforms, u, prev, deltaM, {
      frameIndex: u[SLOT.FRAME_INDEX],
      jitterScale: sampling.jitterScale,
      subpixel: sampling.subpixel,
      historyValid: history.valid,
      lifeFrames, renderSize, historySize: [hw, hh], params, countCap,
    });
    this.device.queue.writeBuffer(this.resolveUniformBuf, 0,
                                  this._resolveUniforms);
    prev.set(u.subarray(0, 16));
    history.key = key;
    history.valid = true;
    history.parked = parked;
    return history;
  }

  /**
   * How much of a held view's picture is its own in-place average after
   * `count` samples of it: all of it once there are REPROJECT_BRIDGE_FRAMES,
   * and before that the rest is the history the view is carried over from,
   * so that stopping, or climbing a hold rung, does not put a one-sample
   * picture on screen. With no history to come from it is the average
   * alone. In live hold mode the held picture is the flight's, so it stays
   * the history.
   */
  _bridgeWeight(count, hadHistory) {
    if (!hadHistory) return 1.0;
    if (this._holdMode === "live") return 0.0;
    return Math.min(1.0, count / this.reproject.bridgeFrames);
  }

  /** The resolve pass: this frame's march into the history. Returns the
   *  history colour texture it wrote, which is what the frame presents. */
  _encodeResolve(encoder, targets, history) {
    const read = history.index;
    const write = 1 - read;
    const group = this.device.createBindGroup({
      label: "soar-resolve", layout: this.resolveLayout, entries: [
        { binding: 0, resource: { buffer: this.resolveUniformBuf } },
        { binding: 1, resource: targets.sample.createView() },
        { binding: 2, resource: targets.guide.createView() },
        { binding: 3, resource: history.color[read].createView() },
        { binding: 4, resource: history.aux[read].createView() },
      ],
    });
    const p = encoder.beginRenderPass({
      colorAttachments: [history.color[write], history.aux[write]].map(
        (tex) => ({ view: tex.createView(), loadOp: "clear", storeOp: "store",
                    clearValue: { r: 0, g: 0, b: 0, a: 0 } })),
    });
    p.setPipeline(this.resolvePipeline);
    p.setBindGroup(0, group);
    p.draw(3);
    p.end();
    history.index = write;
    return history.color[write];
  }

  // --- the frame ----------------------------------------------------------

  /**
   * March, accumulate, present. `view` is everything packUniforms takes bar
   * the sampling flags, which this method owns.
   *
   * `target` may be a texture view or a function returning one, and for the
   * canvas it MUST be the function. A swapchain texture is only valid until
   * the end of the animation-frame callback that asked for it, and this
   * method awaits the render targets first — an await that goes to the GPU
   * and back whenever the canvas has just been resized. Taking the view
   * before that await meant drawing into a texture the compositor had
   * already reclaimed, which is not an exception, it is a crashed browser.
   *
   * `view` may be a function too, and for a live view it must be: what it
   * says is read after that same await, with the renderer it is drawn by. A
   * sun taken before it can be another renderer's: witness is given back in
   * one step, with its sun, and refuses any other (requireSun).
   *
   * Resolves true when it marched. With `waitForPipeline: false` (the live
   * loop) it resolves false instead of waiting when the shader variant this
   * frame needs is still compiling, or when what witness's march costs is
   * still being found (_probeWitnessCost) — nothing marched, nothing
   * presented, no state touched.
   */
  async drawFrame(target, targetFormat, outputSize, view,
                  { deltaSeconds = null,
                    overlays = null, waitForPipeline = true,
                    lens = null, liveSteam = false,
                    onBand = null, signal = null } = {}) {
    // `onBand` and `signal`, an offline render's: onBand({ done, total })
    // says how many rows of the sample being drawn are submitted, after
    // each of witness's bands (_marchWitnessWaited) and, for either
    // renderer, when the sample is whole; `signal` aborted rejects with its
    // reason before the next sample or band, nothing more drawn or shown.
    if ((onBand || signal) && !this.boundedQueue) {
      throw new Error("drawFrame: onBand and signal are an offline render's " +
                      "(beginOffline)");
    }

    // `lens`: null draws a dry lens (captures, stills, the switch off);
    // { dt } steps lens water's state by dt seconds before the present draws
    // it — the live view's wall-clock frame time, a video's resampled frame
    // interval (see passes.wgsl fs_lens_state).
    if (lens !== null && !(Number.isFinite(lens.dt) && lens.dt >= 0)) {
      throw new Error(`drawFrame: lens.dt must be a finite dt >= 0; got ${lens.dt}.`);
    }
    // `liveSteam` (the live loop's): the city's steam is drawn after the
    // accumulation at the view's clock (passes.wgsl fs_steam_live), and
    // the clock leaves the scene key, so it runs over a parked picture that
    // goes on converging. Only the live loop asks for it; every other
    // caller marches the steam, exact.
    const steamLive = liveSteam && this.liveSteamActive;
    const [outputW, outputH] = outputSize;
    this._outputW = outputW;
    this._outputH = outputH;
    // The march pipeline, the surface pipelines (pre-pass, refine, street) and
    // the render targets for the state as it stands after the LAST await:
    // from the end of this loop to the first submit nothing awaits, so the
    // specialization, the lighting method, the targets and the uniforms
    // below all describe one moment. The method is read once — it picks the
    // pipelines and it is what the block packs — or a bake finishing between
    // two reads would march one method under the other's scene key. The
    // pair resolves together, so a frame never encodes one without the
    // other. A variant still compiling is waited out only when the caller
    // asks (offline renders, which own the renderer); the live loop gets
    // `false` back, marches nothing, keeps its last picture and asks again
    // next frame, so no frame of it is ever suspended on a compile while the
    // field or a capture changes under it. Fetching the targets can itself
    // await (a resize drains the pool; the surface target is made on first
    // need), so the loop only exits once the variant, the method and the
    // render size it chose are still the renderer's after those awaits.
    let lighting;
    let rayPipeline;
    let surfacePipelines;
    let lensPipeline = null;
    let steamPipeline = null;
    let renderSize;
    let targets;
    // witness's march, where it makes the sample: no surface stages (it has
    // no land), and its own pipeline.
    let witness;
    for (;;) {
      lighting = this.lighting;
      witness = this.witnessActive ? this.witness : null;
      const p = witness ? this._witnessPipeline(witness)
        : this._rayPipeline(SAMPLE_FORMAT, lighting);
      const entries = witness ? [] : this._stageEntries();
      const sps = witness ? [] : this._stagePipelines(lighting);
      const lp = lens ? this._lensPipeline(lighting) : null;
      const stp = steamLive ? this._steamPipeline(lighting) : null;
      const pending = [p, ...sps, lp, stp].filter((q) => q && isPending(q));
      if (pending.length > 0) {
        if (!waitForPipeline) {
          // Recorded; thrown when next requested.
          for (const q of pending) q.catch(() => {});
          return false;
        }
        await Promise.all(pending);
        continue;
      }
      const variant = shaderVariantKey(this._shaderSpec({ lighting }));
      renderSize = renderTargetSize(outputSize, this.renderScale);
      targets = await this._targetsFor(renderSize[0], renderSize[1]);
      // A scene with a traced surface needs the set's surface target(s),
      // made on first need.
      await this._ensureSurfaceTarget(targets);
      if (steamLive) await this._ensureLiveTarget(targets);
      const lightingNow = this.lighting;
      const sizeNow = renderTargetSize(outputSize, this.renderScale);
      const witnessNow = this.witnessActive ? this.witness : null;
      if (lightingNow.lightCache === lighting.lightCache
          && witnessNow === witness
          && shaderVariantKey(this._shaderSpec({ lighting })) === variant
          && sizeNow[0] === renderSize[0] && sizeNow[1] === renderSize[1]) {
        // witness's march is cut into bands by what it costs (bands.js),
        // and where that is not measured it is found first, off the frame:
        // like a pipeline still compiling, waited out only when the caller
        // asks, and the state looked at again after.
        if (witness && this._witnessProbeError) {
          const err = this._witnessProbeError;
          this._witnessProbeError = null;
          throw err;
        }
        if (witness && this._witnessPixelCost(witness) === null) {
          const probe = this._probeWitnessCost(
            targets, witness, p, typeof view === "function" ? view() : view,
            outputSize);
          if (!waitForPipeline) return false;
          await probe;
          continue;
        }
        rayPipeline = p;
        surfacePipelines = entries.map((entry, k) => [entry, sps[k]]);
        lensPipeline = lp;
        steamPipeline = stp;
        break;
      }
    }
    const targetView = typeof target === "function" ? target() : target;
    if (typeof view === "function") view = view();

    // Pack ONCE, learn the scene key from it, then write the sampling flags
    // the plan chose straight into their two slots. Those slots are
    // excluded from the key precisely so this is safe — the flags are outputs
    // of the decision that produced them and cannot change it. Nothing else
    // in the block depends on subpixel or jitterScale, so the block is not
    // packed a second time.
    const state = this._sceneState();
    // The effective flags, not the wishes: a wanted-but-unbaked cache reads
    // the live march. The method is in the scene key, so a bake completing, a
    // rung switching methods or an override is a scene change: never
    // averaged with the old method, and with a parked camera a clean
    // restart (see methodKey below).
    // The live view keeps a reprojected history, where that is on. A moving
    // frame is shown from it. A held view is averaged in place, exactly as a
    // capture is, and the history is only what the picture is carried over
    // from while that average builds (see the present below).
    // A tier that takes several samples a frame (Max, as shipped) has no
    // use for it: eight fresh samples blended in place are closer to the
    // converged picture in flight than one history is (measured, congestus
    // cruise: 1.9 against 2.6 of 255 RMS), because the history's own error
    // is then larger than the noise it removes.
    const samples = Math.max(1, this.sppPerFrame);
    const historyOn = this.reproject.on && !this._offline && samples === 1;
    // While moving, the surfaces filter over the history's pixel, not the
    // march's. A held view's average is on the march's own grid.
    const filterFootprint = historyOn && this._cameraMoving
      ? renderSize[0] / this.historySize(outputSize, renderSize)[0] : 1.0;
    // witness's block is its field's (the floor at z = 0, nothing of
    // glimpse's surfaces), under the same view; its sun must be the
    // lighting's.
    if (witness) {
      witness.requireSun(view);
      witness.prepare({ ...view, renderSize });
    }
    const u = witness
      ? packUniforms(witness.sceneState(), {
        ...view, outputSize, renderSize, filterFootprint })
      : packUniforms(state, {
        ...view, outputSize, renderSize,
        ...lighting,
        iceMode: this.iceModeActive,
        liveSteam: steamLive,
        filterFootprint,
      });
    // A change of lighting method under a parked camera restarts the
    // average instead of blending into it. Any scene-key change with a
    // still camera takes the one-frame motion blend (_accumulationPlan),
    // which suits a value that glides — exposure, haze — but a method switch
    // is a step: a bake finishing, a tier changing methods or a K toggle
    // replaces one lighting model with another, and the blend would hold a
    // ~42% ghost of the old one for a frame before the average restarted.
    // In flight the key changes every frame anyway, and the motion blend is
    // the point, so a moving camera is left to it.
    const methodKey = witness
      ? `witness|${this._witnessMarchKey(witness)}|${witness.seaRevision}`
      : `${lighting.lightCache}|${lighting.aheadMarch}|${lighting.fineGradient}`;
    if (this._accumMethod !== undefined && methodKey !== this._accumMethod
        && !this._cameraMoving) {
      // witness's march at another sampling or on another grid (a hold rung,
      // a grid filled) draws the same picture: the average starts again, and
      // the history is kept for it to be carried over from. Let go, the
      // first sample after it would be on screen alone.
      this._resetAccumulation({ keepHistory: Boolean(witness) });
    }
    this._accumMethod = methodKey;
    // The live steam's clock is kept out of the key, as the sampling flags
    // are: written back once the plan is made (the march does not read it;
    // fs_steam_live does).
    const steamClock = u[SLOT.SCENE_CLOCK];
    if (steamLive) u[SLOT.SCENE_CLOCK] = 0.0;
    const plan = this._accumulationPlan(u, deltaSeconds);
    let history = null;
    // Whether the history held a picture before this frame: what a held
    // view can be carried over from.
    let hadHistory = false;
    if (historyOn) {
      // With a history to average over, a moving frame takes the whole
      // jitter (the in-place blend holds it back; see _accumulationPlan).
      if (!plan.still) {
        plan.subpixel = true;
        plan.jitterScale = this.reproject.jitterScale;
      }
      hadHistory = Boolean(this._history?.valid);
      history = this._reprojectionPlan(u, deltaSeconds, outputSize,
                                       renderSize, plan);
    } else if (this._history) {
      this._history.valid = false;
    }
    if (this.reproject.on) this._ensureGuideTarget(targets);
    u[SLOT.SCENE_CLOCK] = steamClock;
    u[SLOT.SUBPIXEL_JITTER] = plan.subpixel ? 1.0 : 0.0;
    u[SLOT.JITTER_SCALE] = plan.jitterScale;
    // u.lens_dt: lens water's dt for the state pass, which reads nothing
    // else of this frame but the camera. Written after the plan, like the
    // sampling flags, so it is never part of the scene key.
    u[SLOT.LENS_DT] = lens ? lens.dt : 0.0;
    // witness's march reads its own copy of the block; the passes after it
    // (the lens's state) read the renderer's.
    const writeU = () => {
      this.device.queue.writeBuffer(this.uniformBuf, 0, u);
      if (witness) this.device.queue.writeBuffer(witness.frameUniformBuf, 0, u);
    };
    writeU();

    const encoder = this.device.createCommandEncoder();

    // How many jittered marches go into this one presented frame. Every tier
    // but Max takes a single one; see QUALITY_PRESETS.
    //
    // They are separate submissions rather than one long pass, and that is the
    // safety property, not an implementation detail: each command buffer is
    // exactly one ordinary frame's worth of work, so eight samples cost eight
    // frames of GPU time and never one pass eight times longer. Metal's
    // watchdog kills a pass by duration, so the loop is what lets a tier this
    // dear exist at all without risking the device. (It also means the
    // uniform buffer can be rewritten between samples, which is what
    // decorrelates their jitter.)
    let outTex = null;
    for (let s = 0; s < samples; s++) {
      const sampleIndex = (view.frameIndex ?? 0) + s * SPP_FRAME_INDEX_STRIDE;
      const step = s === 0 ? plan : this._extraSamplePlan(plan.jitterScale);
      if (s > 0) {
        // Only the three components that differ between samples of one view,
        // for the reason the full repack is avoided above. None of them is in
        // the scene key, so the key computed once still describes all of them.
        u[SLOT.FRAME_INDEX] = sampleIndex;
        u[SLOT.SUBPIXEL_JITTER] = step.subpixel ? 1.0 : 0.0;
        u[SLOT.JITTER_SCALE] = step.jitterScale;
        writeU();
      }
      // One scratch array for the blend weights, refilled rather than rebuilt.
      // writeBuffer copies out of it synchronously, so reusing it is safe.
      this._accumWeights[0] = step.prevWeight;
      this._accumWeights[1] = step.sampleWeight;
      this.device.queue.writeBuffer(this.accumUniformBuf, 0, this._accumWeights);

      const enc = s === 0 ? encoder : this.device.createCommandEncoder();
      const sPass = (viewRef) => enc.beginRenderPass({
        colorAttachments: [{
          view: viewRef, loadOp: "clear", storeOp: "store",
          clearValue: { r: 0, g: 0, b: 0, a: 1 },
        }],
      });

      // The surface pass runs per SAMPLE, after this sample's uniform
      // rewrite: its ray is this sample's ray.
      signal?.throwIfAborted();
      let marchTimed = null;
      if (witness) {
        marchTimed = this._timeWitnessMarch(targets, witness);
        if (this.boundedQueue) {
          await this._marchWitnessWaited(
            enc, targets, witness, rayPipeline, this.reproject.on,
            { onBand, signal });
        } else {
          this._marchWitnessNow(enc, targets, witness, rayPipeline,
                                this.reproject.on);
        }
      } else {
        this._encodeMarch(enc, targets, this.rayBindGroup, rayPipeline,
                          surfacePipelines, this.reproject.on);
      }

      // The in-place average, wherever it is what the picture is or is
      // becoming: without a history, and for a held view.
      const inPlace = !historyOn || plan.still;
      let accTex = null;
      if (inPlace) {
        // The accumulator ping-pongs between two textures, so there are
        // exactly two bind groups for the whole life of a target set. They
        // are built when the render target is allocated, not every frame.
        accTex = this._accumIndex === 0 ? targets.accumB : targets.accumA;
        const p = sPass(accTex.createView());
        p.setPipeline(this.accumPipeline);
        p.setBindGroup(0, targets.accumBindGroups[this._accumIndex]);
        p.draw(3);
        p.end();
      }
      // The history takes every live frame, held ones too: it is what a
      // held view is carried over from, and what the next moving frame
      // continues.
      const histTex = historyOn
        ? this._encodeResolve(enc, targets, history) : null;
      outTex = accTex ?? histTex;

      // Only the last sample reaches the screen: the ones before it are the
      // picture being built, and presenting each would be a strobe.
      if (s === samples - 1) {
        // The live steam goes over whichever image is shown: the in-place
        // average, on the march's grid, or the history, on its own.
        const overAccum = () => (steamLive
          ? this._encodeSteam(enc, targets, accTex, steamPipeline) : accTex);
        const overHistory = () => (steamLive
          ? this._encodeSteamOnHistory(enc, targets, history, u, steamPipeline)
          : histTex);
        const lensTex = this._encodeLensState(enc, lens, lensPipeline);
        // How much of a held view's picture is its own average yet (1: all
        // of it), the rest being the history it is carried over from.
        const own = !historyOn ? 1.0
          : !inPlace ? 0.0
          : this._bridgeWeight(step.nextCount, hadHistory);
        const exact = (tex) => tex.width === outputW && tex.height === outputH;
        if (own >= 1.0) {
          outTex = accTex;
          const shown = overAccum();
          this._encodeBlit(enc, shown, targetView, targetFormat, exact(shown),
                           lensTex);
        } else if (own <= 0.0) {
          outTex = histTex;
          const shown = overHistory();
          this._encodeBlit(enc, shown, targetView, targetFormat, exact(shown),
                           lensTex);
        } else {
          outTex = accTex;
          this._encodeBridge(enc, overHistory(), overAccum(), own, targetView,
                             targetFormat, lensTex);
        }
        this._lastSteamOnHistory = steamLive && outTex === histTex;
        encodeOverlays(overlays, enc, targetView, targetFormat);
      }
      await this._submit(enc.finish());
      marchTimed?.();
      onBand?.({ done: targets.h, total: targets.h });
      if (s === samples - 1) this._startLensRead();   // the one with the copy

      this._accumIndex = 1 - this._accumIndex;
      this._accumCount = step.nextCount;
      if (witness && ++witness.frames % CAPPED_CHECK_FRAMES === 0) {
        this._checkWitnessCapped(witness);
      }
    }
    this._lastPresented = outTex;
    this._lastSteamLive = steamLive;
    return true;
  }

  /**
   * Submit one march — and, for an offline render, never let more than two
   * sit in the GPU's queue.
   *
   * The compositor shares the GPU, and it is not patient. Chrome on Linux
   * with Vulkan compositing gives vkAcquireNextImageKHR two seconds
   * (ui/ozone/platform/x11/vulkan_surface_x11.cc, a workaround for an X
   * server vblank bug); a present that sits behind more than that much
   * queued work times out, Chrome calls the swapchain hung, and it
   * restarts the GPU process — which loses every WebGPU device with "A
   * valid external Instance reference no longer exists". A video loop that
   * queues a whole video frame's marches before the read-back syncs puts
   * 32 of them in the queue at Max, 1.5–2.5 s at 1080p on a 5080, so a
   * heavier frame crosses the line and the render dies minutes in.
   * Metal's command-buffer watchdog is the same shape of limit.
   *
   * Two in flight rather than one: the GPU always has the next march ready
   * when the current one ends, so this costs no bubble — the CPU just
   * waits for the march before last instead of racing ahead. The queue is
   * then at most two marches deep, and a single march is the unit nothing
   * here can split; one longer than a second would need tiling, which
   * this does not do. onSubmittedWorkDone promises resolve in submission
   * order, so the oldest fence is always the one to wait on.
   *
   * Offline only. The live loop draws into a swapchain texture that is
   * valid until the end of its animation-frame callback, and an await in
   * the middle of that frame is exactly the crash drawFrame's doc
   * describes; the live loop bounds its depth by drawing once per frame.
   */
  async _submit(commandBuffer) {
    if (!this.boundedQueue) {
      this.device.queue.submit([commandBuffer]);
      return;
    }
    while (this._queueFences.length >= 2) await this._queueFences.shift();
    this.device.queue.submit([commandBuffer]);
    this._queueFences.push(this.device.queue.onSubmittedWorkDone());
  }

  /**
   * Configure the renderer for an offline render (a still, a video) at
   * `tier`; endOffline puts the live state back. A capture at tier T marches
   * what a PARKED T view converges to: T's lighting
   * method and parked spp, but the hold ladder's TOP-rung sampling — High's
   * step factors for every tier — never the flight stepping. The offline
   * paths drive drawFrame directly and never climb the ladder, so without
   * the explicit override here a minimal capture would march at minimal's
   * flight step (4.0/12.0) while a parked minimal view marches at High's
   * 2.0/2.0.
   * Pure preset, no session overrides — which is also what keeps a capture
   * reproducible from the CLI: glimpse --quality applies the same recipe
   * with nothing invisible mixed in.
   *
   * The one deviation from "parked, full stop": render scale is 1.0 at the
   * capture's explicit pixel size, not the tier's hold-scale cap
   * (the tier's holdRenderScale). Those caps are interactivity
   * concessions — a frame someone is waiting to fly out of — and a capture
   * has no frame to protect.
   *
   * `signal` aborted throws its reason with the live state back: at once
   * while witness's grid is being filled for the capture, which then ends at
   * its next slab unless the live tier asks for the same (WitnessScreen
   * _wantGrid).
   */
  async beginOffline(tier = "high", { witness = null, signal = null } = {}) {
    if (this._offline) {
      throw new Error("beginOffline: an offline render is already running.");
    }
    if (witness && !this.witnessActive) {
      throw new Error("beginOffline: witness's settings are given and witness " +
                      "is not drawing");
    }
    this._offline = { scale: this.flightRenderScale,
                      tier: this.qualityTier,
                      lightCacheMode: this.lightCacheMode,
                      parkedSppOverride: this.parkedSppOverride };
    this.setQualityTier(tier);
    this.lightCacheMode = "auto";
    this.parkedSppOverride = null;
    this.setRenderScale(1.0);
    // Parked sampling, applied after setRenderScale (whose rung rebuild resets
    // the step factors to the tier's flight numbers). endOffline's
    // setQualityTier rebuilds the rungs again, which is what restores these.
    const parked = K.QUALITY_PRESETS.high;
    this.stepFactor = parked.stepFactor;
    this.lightStepFactor = parked.lightStepFactor;
    // witness's march for the capture (a still's K.WITNESS_STILL) in place
    // of the tier's; endOffline's setQualityTier puts the tier's back.
    // With none given (a video), the tier's without its distance step
    // (lodDegrees) and with real facets on the sea: those two are for a flight
    // to hold its rate, and a saved picture is marched at the same step at
    // every distance.
    if (witness) {
      this.witness.setSettings(witness);
      this._watchWitnessGrid();
    } else if (this.witnessActive) {
      this.witness.setSettings({ ...K.QUALITY_PRESETS[tier].witness, lodDegrees: 0,
                                 sea: K.WITNESS_HELD.sea });
    }
    // Most tiers read the sun-tau cache, and a capture must not race a
    // half-done bake: the frames before completion would light differently
    // from the frames after. Finish it here — the capture owns the GPU. The
    // bake's pipeline may still be compiling (a periodicity toggle, say, moves
    // its specialization), and a compile can only finish if this yields to
    // the event loop, so it is awaited rather than spun on; a failed compile
    // throws, and the session is put back the way it was before rethrowing.
    try {
      if (this.witnessActive) {
        await unlessAborted(this.witness.gridReady, signal);
        await unlessAborted(this.witness.seaReady, signal);
        // A capture is drawn on the grid its march's rule asks of the field,
        // from its first frame, or not at all: a still's metadata says
        // which, and a video's would change under it.
        const { grid } = witness ?? K.QUALITY_PRESETS[tier].witness;
        const want = K.witnessGridDivisor(grid, this.witness.voxels);
        if (this.witness.tauDivisor !== want) {
          throw new Error(`witness's grid of the depth toward the sun could not be ` +
                          `filled at ${K.witnessGridName(want)} for this`);
        }
      }
      await this.finishLightBake();
      signal?.throwIfAborted();
    } catch (err) {
      this.endOffline();
      throw err;
    }
    this.resetAccumulation();
    // Never more than two marches queued: the compositor shares the GPU and
    // Chrome gives its swapchain acquire two seconds (_submit).
    this.boundedQueue = true;
  }

  /** Back to the live quality state beginOffline put aside. */
  endOffline() {
    const saved = this._offline;
    if (!saved) throw new Error("endOffline: no offline render is running.");
    this._offline = null;
    this.boundedQueue = false;
    this._queueFences = [];
    this.setQualityTier(saved.tier);
    this.setRenderScale(saved.scale);
    this.lightCacheMode = saved.lightCacheMode;
    this.parkedSppOverride = saved.parkedSppOverride;
    this.resetAccumulation();
    // Every still is checked for witness's capped loops.
    if (this.witnessActive) this._checkWitnessCapped(this.witness);
  }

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
  }

  /**
   * One march into `targets.sample`, preceded — in a scene with a traced
   * surface — by its surface stages (K.SURFACE_STAGES: the first,
   * fs_surface, then the later ones, each reading the one before) into `targets.surface`, which the
   * march then reads at group 1. `surfaces` is the stages as [entry,
   * pipeline] in order (_stageEntries), empty over the sea. They use the
   * same uniforms, so the stages trace exactly the rays the march
   * composites. Every march in the renderer goes through here or through
   * the meter, which mirrors it on its own targets.
   */
  _encodeMarch(encoder, targets, rayBindGroup, rayPipeline, surfaces,
               guide = false) {
    let marchGroup = this.surfaceDummyGroup;
    if (surfaces.length > 0) {
      const surface = targets.surface;
      // The stages this frame runs, chained by surfaceStagePlan: each later
      // stage reads the one before at group 1 through the two
      // intermediates, the last writes the surface the march reads, and a
      // VEIL_STAGES entry writes the veil beside it. No stage binds what it
      // writes.
      const slot = {
        final: [surface.view, null],
        a: [surface.plainView, surface.afterPlain],
        b: [surface.midView, surface.afterMid],
      };
      const plan = surfaceStagePlan(surfaces.length);
      const stages = surfaces.map(([entry, pipeline], k) => {
        const [writes, reads] = plan[k];
        const views = [slot[writes][0]];
        if (K.VEIL_STAGES.includes(entry)) views.push(surface.veilView);
        return [pipeline, reads === null ? null : slot[reads][1], views];
      });
      for (const [pipeline, group1, views] of stages) {
        const sp = encoder.beginRenderPass({
          colorAttachments: views.map((view, k) => ({
            view, loadOp: "clear", storeOp: "store",
            clearValue: k === 0 ? { r: 0, g: 0, b: 0, a: 1e30 }
                                : { r: 0, g: 0, b: 0, a: 0 },
          })),
        });
        sp.setPipeline(pipeline);
        sp.setBindGroup(0, rayBindGroup);
        sp.setBindGroup(1, group1 ?? this.surfaceDummyGroup);
        sp.draw(3);
        sp.end();
      }
      marchGroup = surface.group;
    }
    const colorAttachments = [{
      view: targets.sample.createView(), loadOp: "clear", storeOp: "store",
      clearValue: { r: 0, g: 0, b: 0, a: 1 },
    }];
    // The motion guide beside the sample, for a march compiled to write it
    // (MOTION_GUIDE).
    if (guide) {
      colorAttachments.push({
        view: targets.guide.createView(), loadOp: "clear", storeOp: "store",
        clearValue: { r: 0, g: 0, b: 0, a: 0 },
      });
    }
    const p = encoder.beginRenderPass({ colorAttachments });
    p.setPipeline(rayPipeline);
    p.setBindGroup(0, rayBindGroup);
    p.setBindGroup(1, marchGroup);
    p.draw(3);
    p.end();
  }

  /** witness's sample into `targets.sample`, and with `guide` its motion
   *  guide into `targets.guide`: what _encodeMarch writes for glimpse.
   *  `runs` (bands.js bandRuns) draws those rows alone, over what the bands
   *  before drew; `first` says the attachments are to be cleared, as the
   *  whole picture's pass and a sample's first band do. */
  _encodeWitness(encoder, targets, witness, pipeline, guide,
                 { runs = null, first = true } = {}) {
    const loadOp = first ? "clear" : "load";
    const colorAttachments = [{
      view: targets.sample.createView(), loadOp, storeOp: "store",
      clearValue: { r: 0, g: 0, b: 0, a: 1 },
    }];
    if (guide) {
      colorAttachments.push({
        view: targets.guide.createView(), loadOp, storeOp: "store",
        clearValue: { r: 0, g: 0, b: 0, a: 0 },
      });
    }
    witness.encode(encoder, colorAttachments, pipeline,
                   { band: runs && { width: targets.w, runs } });
  }

  /** What a pixel of `witness`'s march is taken to cost (s), from the
   *  marches before with its settings and grid (_timeWitnessMarch), or
   *  from the search for it (_probeWitnessCost); null with neither. */
  _witnessPixelCost(witness) {
    const c = this._witnessCost;
    return c && c.screen === witness && c.key === this._witnessMarchKey(witness)
      ? c.perPixelS : null;
  }

  /** What a pixel's cost rests on besides the view: the march's settings
   *  and the grid in hand. */
  _witnessMarchKey(witness) {
    return `${witness.settingsKey}|${witness.tauDivisor}`;
  }

  /** The pairs of rows of a picture `h` rows high in the order its bands
   *  take them (bands.js pairOrder), kept for the height in hand. */
  _pairOrder(h) {
    if (this._pairOrderHeld?.h !== h) this._pairOrderHeld = { h, order: pairOrder(h) };
    return this._pairOrderHeld.order;
  }

  /**
   * The bands of witness's sample (bands.js), as [{ runs, first }] in the
   * order they are drawn: sized from what a pixel of the marches before
   * cost (_witnessPixelCost), which the frame has seen to (drawFrame). A
   * march that fits one band is the one pass it always was (runs null).
   */
  _witnessBands(targets, witness) {
    const cost = this._witnessPixelCost(witness);
    if (cost === null) {
      throw new Error("witness's march has no cost to be cut into bands by");
    }
    const { w, h } = targets;
    const order = this._pairOrder(h);
    const pairs = bandPairs(w, cost);
    if (pairs >= order.length) return [{ runs: null, first: true }];
    const bands = [];
    for (let from = 0; from < order.length; from += pairs) {
      bands.push({ first: from === 0, runs: bandRuns(
        order, from, Math.min(pairs, order.length - from), h) });
    }
    return bands;
  }

  /**
   * The live loop's witness sample, in bands: every band but the last in a
   * submit of its own, made here and now, the last encoded into `enc` with
   * the sample's other passes, so that no job on the card is longer than a
   * band. Nothing is waited for: a live frame is drawn within its animation
   * frame (_submit).
   */
  _marchWitnessNow(enc, targets, witness, pipeline, guide) {
    const bands = this._witnessBands(targets, witness);
    for (const band of bands.slice(0, -1)) {
      const own = this.device.createCommandEncoder();
      this._encodeWitness(own, targets, witness, pipeline, guide, band);
      this.device.queue.submit([own.finish()]);
    }
    this._encodeWitness(enc, targets, witness, pipeline, guide, bands.at(-1));
  }

  /**
   * An offline render's witness sample, in bands as the live loop's, each
   * submitted behind the queue's fences (_submit). `onBand({ done, total })`
   * after each band but the last, in rows of the sample; `signal` aborted
   * throws its reason before the next band, and the sample is then not
   * averaged in.
   */
  async _marchWitnessWaited(enc, targets, witness, pipeline, guide,
                            { onBand = null, signal = null } = {}) {
    const bands = this._witnessBands(targets, witness);
    let done = 0;
    for (const band of bands.slice(0, -1)) {
      signal?.throwIfAborted();
      const own = this.device.createCommandEncoder();
      this._encodeWitness(own, targets, witness, pipeline, guide, band);
      await this._submit(own.finish());
      for (const run of band.runs) done += run.rows;
      onBand?.({ done, total: targets.h });
    }
    signal?.throwIfAborted();
    this._encodeWitness(enc, targets, witness, pipeline, guide, bands.at(-1));
  }

  /**
   * Find what a pixel of witness's march costs in `view`, where nothing is
   * measured for its settings and grid: bands of the picture as a frame
   * draws them, from FIRST_BAND_PIXELS, each waited for and the next up to
   * BAND_GROWTH times it, until one has taken enough of the budget to say
   * what fills it, or the picture is drawn. A band is spread over the whole
   * picture, so its pixels cost what the picture's do.
   *
   * The bands go into the sample's own targets, which hold nothing between
   * frames (a sample's first band clears them), and read the frame's
   * uniform block and parameters, written here for `view`. One probe at a
   * time: a second call is given the first's promise. A probe that finds
   * the targets, the screen or its settings changed under it ends with
   * nothing measured, and the frame that asks next starts another. What it
   * throws is kept for that frame (_witnessProbeError).
   */
  _probeWitnessCost(targets, witness, pipeline, view, outputSize) {
    if (this._witnessProbe) return this._witnessProbe;
    const guide = this.reproject.on;
    if (guide) this._ensureGuideTarget(targets);
    const { w, h } = targets;
    witness.requireSun(view);
    witness.prepare({ ...view, renderSize: [w, h] });
    this.device.queue.writeBuffer(witness.frameUniformBuf, 0, packUniforms(
      witness.sceneState(),
      { ...view, outputSize, renderSize: [w, h], filterFootprint: 1.0 }));
    const key = this._witnessMarchKey(witness);
    const same = () => this._targets === targets && this.witness === witness
      && this._witnessMarchKey(witness) === key;
    const run = async () => {
      // The first band's time is to be its own, not the queue's before it.
      await this.device.queue.onSubmittedWorkDone();
      const order = this._pairOrder(h);
      let pairs = bandPairs(w, null);
      // The largest band so far says the most: a small one's time is mostly
      // the wait for it.
      let most = { rows: 0, seconds: 0 };
      for (let from = 0; same();) {
        const count = Math.min(pairs, order.length - from);
        const runs = bandRuns(order, from, count, h);
        const own = this.device.createCommandEncoder();
        // Settings changed and changed back between two bands have the
        // same key and nothing written (the screen forgets its block at
        // any change): written again here, which is nothing where it is.
        witness.prepare({ ...view, renderSize: [w, h] });
        this._encodeWitness(own, targets, witness, pipeline, guide, { runs });
        const t0 = performance.now();
        this.device.queue.submit([own.finish()]);
        await this.device.queue.onSubmittedWorkDone();
        const seconds = (performance.now() - t0) / 1000;
        const rows = runs.reduce((n, r) => n + r.rows, 0);
        if (rows > most.rows) most = { rows, seconds };
        from += count;
        if (from >= order.length || seconds * BAND_GROWTH >= BAND_BUDGET_S) {
          this._witnessCost = { screen: witness, key,
                                perPixelS: most.seconds / (most.rows * w) };
          return;
        }
        pairs = nextBandPairs({ pairs: count, seconds });
      }
    };
    this._witnessProbe = run().then(
      () => { this._witnessProbe = null; },
      (err) => { this._witnessProbe = null; this._witnessProbeError = err; });
    return this._witnessProbe;
  }

  /**
   * Time a sample of witness's on the card, for the bands of the marches
   * after it (bands.js heldCost). Called before the sample's first submit,
   * it returns what is to be called after its last. The time runs from when
   * the card has finished what was submitted before the sample, not from
   * when the sample was submitted: the live loop may be frames ahead of the
   * card, and a wait in the queue read as the march's cost would cut the
   * next frames into more bands, which take longer still.
   */
  _timeWitnessMarch(targets, witness) {
    const key = this._witnessMarchKey(witness);
    const pixels = targets.w * targets.h;
    const queue = this.device.queue;
    let began = performance.now();
    queue.onSubmittedWorkDone().then(
      () => { began = Math.max(began, performance.now()); }, () => {});
    return () => queue.onSubmittedWorkDone().then(() => {
      const measured = (performance.now() - began) / 1000 / pixels;
      const c = this._witnessCost;
      const held = c && c.screen === witness && c.key === key ? c.perPixelS : null;
      this._witnessCost = { screen: witness, key,
                            perPixelS: heldCost(measured, held) };
    }, () => {});
  }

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
  }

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
  }

  /** Lens water's state-step pipeline for a lighting method. */
  _lensPipeline(lighting) {
    return this._pipeline("fs_lens_state", SURFACE_FORMAT,
                          this._shaderSpec({ lighting }));
  }

  /**
   * Lens water's state step, once per presented frame: fs_lens_state reads
   * the previous texel and the camera's extinction and writes the other
   * (u.lens_dt carries the dt). Returns the texel the present should draw
   * through — the dry one when `lens` is null, which also leaves the state
   * untouched (a capture does not wet or dry the live lens).
   */
  _encodeLensState(encoder, lens, pipeline) {
    if (!lens) return this._lensDry;
    if (!this._lensGroups) {
      this._lensGroups = this._lensState.map((tex) =>
        this.device.createBindGroup({
          layout: this.surfaceLayout, entries: [
            { binding: 0, resource: this._surfaceDummy.createView() },
            { binding: 1, resource: tex.createView() },
            { binding: 2, resource: this._veilDummy.createView() },
          ],
        }));
    }
    const next = 1 - this._lensIndex;
    const p = encoder.beginRenderPass({
      colorAttachments: [{
        view: this._lensState[next].createView(), loadOp: "clear",
        storeOp: "store", clearValue: { r: 0, g: 0, b: 0, a: 0 },
      }],
    });
    p.setPipeline(pipeline);
    p.setBindGroup(0, this.rayBindGroup);
    p.setBindGroup(1, this._lensGroups[this._lensIndex]);
    p.draw(3);
    p.end();
    if (!this._lensReadBusy && !this._lensReadQueued) {
      encoder.copyTextureToBuffer({ texture: this._lensState[next] },
                                  { buffer: this._lensReadBuf, bytesPerRow: 256 },
                                  [1, 1, 1]);
      this._lensReadQueued = true;
    }
    this._lensIndex = next;
    this._lastLensTex = this._lensState[next];
    return this._lastLensTex;
  }

  /**
   * Map the state copied by the last state step — called right after the
   * submit that carries that copy — and note whether the lens has settled:
   * exactly dry, or within 1e-3 of w*, the level it is heading for (the
   * texel's y), whatever the frame rate. Never awaited by the frame.
   */
  _startLensRead() {
    if (!this._lensReadQueued || this._lensReadBusy) return;
    this._lensReadQueued = false;
    this._lensReadBusy = true;
    this._lensReadBuf.mapAsync(GPUMapMode.READ).then(() => {
      const [w, wStar] = new Float32Array(
        this._lensReadBuf.getMappedRange(0, 8));
      this._lensReadBuf.unmap();
      this.lensSettled = w === 0 || Math.abs(w - wStar) < 1e-3;
      this._lensReadW = w;
      this._lensReadBusy = false;
    }, () => {
      this._lensReadBusy = false;
    });
  }

  /** A dry lens: the start of a video, or the toggle switched off. */
  resetLens() {
    const zero = new Float32Array(4);
    for (const tex of this._lensState) {
      this.device.queue.writeTexture({ texture: tex }, zero,
                                     { bytesPerRow: 16 }, [1, 1, 1]);
    }
    this._lensIndex = 0;
    this._lastLensTex = this._lensDry;
    this._lensReadW = 0.0;
    this.lensSettled = true;
  }

  /** The city's live steam pipeline for a lighting method. */
  _steamPipeline(lighting) {
    return this._pipeline("fs_steam_live", ACCUM_FORMAT,
                          this._shaderSpec({ lighting }));
  }

  /** Give a target set the live image the steam is composited into (the
   *  accumulator's format, so a pixel with no steam passes bit for bit). */
  async _ensureLiveTarget(targets) {
    if (targets.live) return;
    const live = await guardAllocation(
      this.device, `${targets.w}x${targets.h} live steam target`,
      targets.w * targets.h * 16, () => this.device.createTexture({
        label: `soar-live-${targets.w}x${targets.h}`,
        size: [targets.w, targets.h], format: ACCUM_FORMAT,
        usage: GPUTextureUsage.RENDER_ATTACHMENT
             | GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.COPY_SRC,
      }));
    if (targets.live) live.destroy();       // another caller got there first
    else targets.live = live;
  }

  /**
   * The live steam over the accumulated image `accTex`, into the set's live
   * target, which the present then draws (passes.wgsl fs_steam_live): the
   * steam at the clock in u.scene_clock, along the last march's rays, to its
   * surface. Returns the live target.
   */
  _encodeSteam(encoder, targets, accTex, pipeline) {
    const group = this.device.createBindGroup({
      label: "soar-live-steam", layout: this.surfaceLayout, entries: [
        { binding: 0, resource: targets.surface.view },
        { binding: 1, resource: accTex.createView() },
        { binding: 2, resource: this._veilDummy.createView() },
      ],
    });
    const p = encoder.beginRenderPass({
      colorAttachments: [{
        view: targets.live.createView(), loadOp: "clear", storeOp: "store",
        clearValue: { r: 0, g: 0, b: 0, a: 1 },
      }],
    });
    p.setPipeline(pipeline);
    p.setBindGroup(0, this.rayBindGroup);
    p.setBindGroup(1, group);
    p.draw(3);
    p.end();
    return targets.live;
  }

  /**
   * The live steam over the reprojected history (see _encodeSteam), on the
   * history's grid. The pass takes its rays from the uniform block's image
   * size, which is the march's, so it is given a copy of the block with the
   * history's size and no sub-pixel jitter: the steam is drawn along the
   * ray through each history pixel's centre, to the surface depth of the
   * march pixel under it (fs_steam_live). `u` is this frame's block;
   * null redraws with the copy as it stands but for the scene clock
   * (presentLast). Returns the history's live target.
   */
  _encodeSteamOnHistory(encoder, targets, history, u, pipeline,
                        sceneClock = null) {
    this._steamUniformBuf ??= this.device.createBuffer({
      label: "soar-steam-uniforms", size: K.UNIFORM_NBYTES,
      usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST,
    });
    this._steamRayGroup ??= this._rayGroup("soar-steam", this._steamUniformBuf);
    if (u) {
      const su = this._steamUniforms ??= new Float32Array(u.length);
      su.set(u);
      su[SLOT.IMAGE_WIDTH] = history.w;
      su[SLOT.IMAGE_WIDTH + 1] = history.h;
      su[SLOT.SUBPIXEL_JITTER] = 0.0;
      this.device.queue.writeBuffer(this._steamUniformBuf, 0, su);
    } else {
      this.device.queue.writeBuffer(
        this._steamUniformBuf, SLOT.SCENE_CLOCK * 4,
        new Float32Array([sceneClock]));
    }
    history.live ??= this.device.createTexture({
      label: `soar-history-live-${history.w}x${history.h}`,
      size: [history.w, history.h], format: ACCUM_FORMAT,
      usage: GPUTextureUsage.RENDER_ATTACHMENT | GPUTextureUsage.TEXTURE_BINDING
           | GPUTextureUsage.COPY_SRC,
    });
    const group = this.device.createBindGroup({
      label: "soar-live-steam-history", layout: this.surfaceLayout, entries: [
        { binding: 0, resource: targets.surface.view },
        { binding: 1, resource: history.color[history.index].createView() },
        { binding: 2, resource: this._veilDummy.createView() },
      ],
    });
    const p = encoder.beginRenderPass({
      colorAttachments: [{
        view: history.live.createView(), loadOp: "clear", storeOp: "store",
        clearValue: { r: 0, g: 0, b: 0, a: 1 },
      }],
    });
    p.setPipeline(pipeline);
    p.setBindGroup(0, this._steamRayGroup);
    p.setBindGroup(1, group);
    p.draw(3);
    p.end();
    return history.live;
  }

  /** The bridge present: `toTex` (a held view's average) at share `own`
   *  over `fromTex` (the picture it is carried over from). */
  _encodeBridge(encoder, fromTex, toTex, own, targetView, targetFormat,
                lensTex = this._lensDry) {
    let pipeline = this._bridgePipelines.get(targetFormat);
    if (!pipeline) {
      pipeline = this.device.createRenderPipeline({
        label: `present-bridge(${targetFormat})`,
        layout: this.device.createPipelineLayout({
          bindGroupLayouts: [this.bridgeLayout],
        }),
        vertex: { module: this.presentModule, entryPoint: "vs_main" },
        fragment: { module: this.presentModule, entryPoint: "fs_bridge",
                    targets: [{ format: targetFormat }] },
        primitive: { topology: "triangle-list" },
      });
      this._bridgePipelines.set(targetFormat, pipeline);
    }
    this.device.queue.writeBuffer(this.bridgeUniformBuf, 0,
                                  new Float32Array([own, 0, 0, 0]));
    const p = encoder.beginRenderPass({
      colorAttachments: [{
        view: targetView, loadOp: "clear", storeOp: "store",
        clearValue: { r: 0, g: 0, b: 0, a: 1 },
      }],
    });
    p.setPipeline(pipeline);
    p.setBindGroup(0, this.device.createBindGroup({
      layout: this.bridgeLayout, entries: [
        { binding: 0, resource: toTex.createView() },
        { binding: 1, resource: lensTex.createView() },
        { binding: 2, resource: fromTex.createView() },
        { binding: 3, resource: { buffer: this.bridgeUniformBuf } },
      ],
    }));
    p.draw(3);
    p.end();
  }

  _encodeBlit(encoder, srcTex, targetView, targetFormat, exact,
              lensTex = this._lensDry) {
    const entries = [{ binding: 0, resource: srcTex.createView() },
                     { binding: 1, resource: lensTex.createView() }];
    const p = encoder.beginRenderPass({
      colorAttachments: [{
        view: targetView, loadOp: "clear", storeOp: "store",
        clearValue: { r: 0, g: 0, b: 0, a: 1 },
      }],
    });
    p.setPipeline(this._blitPipeline(targetFormat, exact));
    p.setBindGroup(0, this.device.createBindGroup({
      layout: this.blitLayout, entries,
    }));
    p.draw(3);
    p.end();
  }

  /**
   * Re-present the last accumulated frame without marching again, drawing
   * `overlays` over it as drawFrame would.
   *
   * This is the cheap half of the live loop once the view has converged: the
   * volume is not traversed at all, and the frame costs one full-screen blit
   * plus whatever the overlays are. The bird is why the loop still runs at
   * all in that state — it flies whether or not the camera does.
   */
  presentLast(targetView, targetFormat, outputSize, overlays = null,
              lens = null, steam = null) {
    if (!this.canPresentLast) return false;
    const encoder = this.device.createCommandEncoder();
    // The live steam keeps the view's clock on a converged view (`steam`:
    // { sceneTime }), over the last march's accumulated image, rays and
    // surface: only u.scene_clock is rewritten. Its pipeline built the last
    // march's frame, so it is ready; a lighting change since (which marches
    // again next frame anyway) skips the steam for this one present.
    let shown = this._lastPresented;
    if (steam && this._lastSteamLive) {
      let pipeline = null;
      try {
        pipeline = this._steamPipeline(this.lighting);
      } catch {
        // Failed and recorded; the march that needs it throws it.
      }
      if (pipeline && isPending(pipeline)) pipeline.catch(() => {});
      if (pipeline && !isPending(pipeline)) {
        const clock = sceneClock(steam.sceneTime, this.scene.clockPeriod);
        if (this._lastSteamOnHistory && this._history?.valid) {
          shown = this._encodeSteamOnHistory(encoder, this._targets,
                                             this._history, null, pipeline,
                                             clock);
        } else {
          this.device.queue.writeBuffer(
            this.uniformBuf, SLOT.SCENE_CLOCK * 4, new Float32Array([clock]));
          shown = this._encodeSteam(encoder, this._targets,
                                    this._lastPresented, pipeline);
        }
      }
    }
    // Lens water keeps its own time on a converged view: step it here too,
    // with only u.lens_dt rewritten (the rest of the block is still the last
    // march's, and the camera has not moved). A state pipeline still
    // compiling skips the step and keeps the last texel.
    let lensTex = this._lastLensTex;
    if (lens) {
      let pipeline = null;
      try {
        pipeline = this._lensPipeline(this.lighting);
      } catch {
        // Failed and recorded; the march that needs it throws it.
      }
      if (pipeline && isPending(pipeline)) pipeline.catch(() => {});
      if (pipeline && !isPending(pipeline)) {
        this.device.queue.writeBuffer(this.uniformBuf, SLOT.LENS_DT * 4,
                                      new Float32Array([lens.dt]));
        lensTex = this._encodeLensState(encoder, lens, pipeline);
      }
    }
    this._encodeBlit(
      encoder, shown, targetView, targetFormat,
      shown.width === outputSize[0] && shown.height === outputSize[1],
      lensTex);
    encodeOverlays(overlays, encoder, targetView, targetFormat);
    this.device.queue.submit([encoder.finish()]);
    this._startLensRead();
    return true;
  }

  // --- the light cache -------------------------------------------------------
  //
  // A 3D texture over the outer box, baked one field-x plane per draw
  // (fs_bake_light, shader/passes.wgsl). Red is the optical depth to the sun,
  // which the cloud march reads instead of marching to the sun at each sample
  // while lighting.lightCache; green is the optical depth of the cloud
  // overhead, which every march reads for the sky visibility. The bake
  // spreads across frames (the viewer calls stepLightBake with a slice
  // budget), and the packed light-cache flag stays off until the last slice
  // lands, so a sun channel half baked for a new sun is never read. A sun
  // change invalidates, and the viewer starts a fresh bake.

  get lightBakePending() { return this._lightBake !== null; }

  get lightCacheReady() { return this._lightCacheReady; }

  /** Whether the cache's texture is held (allocateLightCache), baked or not. */
  get lightCacheHeld() { return this._lightTauTex !== null; }

  /**
   * The lighting method a march from this renderer runs now: the flag
   * packUniforms writes into the block AND the switch the march module is
   * compiled with (LIGHT_CACHE), from this one getter so the two can never
   * disagree.
   *
   * What this frame actually does: hand override, else the SELECTED tier's
   * preset, never the hold ladder's sampling tier. Parking sharpens the
   * sampling toward High's step factors, but it must not switch the
   * lighting method underneath: Max's parked march stays live. A wanted
   * cache is read only once its bake has finished.
   */
  get lighting() {
    return this._lightingFor(this.qualityTier, this._lightCacheReady);
  }

  /** The method `tier` runs with the cache ready or not — see `lighting`. */
  _lightingFor(tier, cacheReady) {
    const preset = K.QUALITY_PRESETS[tier];
    const wanted = this.lightCacheMode === "auto"
      ? preset.lightCache
      : this.lightCacheMode === "on";
    return { lightCache: Boolean(wanted && cacheReady),
             aheadMarch: preset.aheadMarch,
             fineGradient: preset.fineGradient };
  }

  invalidateLightCache() {
    // The abandoned bake's slice texture, not just the reference to it: a
    // sun drag invalidates once per event, and each orphaned slice would hold
    // its cz*cy texels until the tab closed. Fenced — the bake's last copy
    // into the cache may still be in flight.
    if (this._lightBake) {
      retireAfterSubmittedWork(this.device, this._lightBake.sliceTex);
    }
    this._lightBake = null;
    this._lightCacheReady = false;
  }

  /**
   * Let the cache go: witness draws without it (its march and the passes
   * drawn with it read none of glimpse's group 0 but the lens's density),
   * and on Utah's field it is 992 MiB. The march's group goes back on the
   * 1x1x1 stand-in; glimpse cannot be drawn again until the cache is
   * allocated and baked anew (setRendererKind says so).
   */
  releaseLightCache() {
    this.invalidateLightCache();
    if (!this._lightTauTex) return;
    retireAfterSubmittedWork(this.device, this._lightTauTex);
    this._lightTauTex = null;
    this._lightCacheDims = null;
    this.refreshBindGroup();
  }

  /**
   * Allocate the cache texture, with the allocation itself as the memory
   * probe: WebGPU exposes no free-VRAM query, so the only honest test for
   * "does the cache fit next to this volume" is to ask for it and listen on
   * an out-of-memory error scope. Throws a plain-language error when it
   * does not fit — the loader treats that like any other GPU-OOM and
   * rejects the field, rather than silently degrading.
   * Same-size reallocation is skipped, so sun re-bakes never re-probe.
   */
  async allocateLightCache(divisor = K.LIGHT_CACHE_DIVISOR) {
    const shape = this.scene.shape;          // [nx, ny, nz], field axes
    if (!shape) {
      throw new Error("the scene carries no shape; cannot size the cache.");
    }
    const [nx, ny, nz] = shape;
    const cx = Math.max(1, Math.ceil(nx / divisor));
    const cy = Math.max(1, Math.ceil(ny / divisor));
    const cz = Math.max(1, Math.ceil(nz / divisor));
    const d = this._lightCacheDims;
    if (this._lightTauTex && d && d.cx === cx && d.cy === cy && d.cz === cz) {
      return;
    }
    this.device.pushErrorScope("out-of-memory");
    const tex = this.device.createTexture({
      label: "soar-light-tau", size: [cz, cy, cx], dimension: "3d",
      format: LIGHT_CACHE_FORMAT,
      usage: GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.COPY_DST,
    });
    const oom = await this.device.popErrorScope();
    if (oom) {
      tex.destroy();
      const mb = (cx * cy * cz * 4 / 2 ** 20).toFixed(0);
      const err = new Error(
        `This GPU cannot hold the sun-shadow cache (${mb} MB at 1/` +
        `${divisor} resolution) alongside the volume.`);
      err.advice = "Try a field with a smaller grid size, or close other " +
        "GPU-heavy tabs and applications.";
      throw err;
    }
    this._lightCacheReady = false;
    // The outgoing cache may still be read by frames already submitted.
    retireAfterSubmittedWork(this.device, this._lightTauTex);
    this._lightTauTex = tex;
    this._lightCacheDims = { cx, cy, cz };
    this.refreshBindGroup();
  }

  startLightBake(view) {
    if (!this._lightTauTex || !this._lightCacheDims) {
      throw new Error("allocateLightCache() must succeed before the sun's " +
                      "shadows are stored.");
    }
    const { cx, cy, cz } = this._lightCacheDims;
    this._lightCacheReady = false;
    this._bakeUniformBuf ??= this.device.createBuffer({
      label: "soar-bake-uniforms", size: K.UNIFORM_NBYTES,
      usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST,
    });
    const sliceTex = this.device.createTexture({
      label: "soar-light-tau-slice", size: [cz, cy],
      format: LIGHT_CACHE_FORMAT,
      usage: GPUTextureUsage.RENDER_ATTACHMENT | GPUTextureUsage.COPY_SRC,
    });
    const u = packUniforms(this._sceneState(), {
      ...view, outputSize: [cz, cy], renderSize: [cz, cy],
      subpixel: false, jitterScale: 1.0,
    });
    // Bake at High's light step whatever tier is flying (u.dt_light is the
    // step the bake's marches take). The bake is paid once, so it takes the
    // finest quadrature any tier would use — which also makes the cache
    // tier-independent: governor climbs, hold-ladder rungs and tier clicks
    // never stale it. Only the sun does.
    // The bake steps at High's light step in both levels, whatever tier is
    // flying, so the cache does not depend on when it was baked.
    const lightStep = K.QUALITY_PRESETS.high.lightStepFactor;
    u[SLOT.DT_LIGHT] = this.scene.minVoxelM * lightStep;
    if (this.scene.nested) {
      u[SLOT.NEST_DT_LIGHT] = this.scene.minVoxelNestM * lightStep;
    }
    this._lightBake = {
      next: 0, cx, cy, cz, sliceTex, u,
      bindGroup: this._rayGroup("soar-light-bake", this._bakeUniformBuf),
    };
  }

  /**
   * The bake pipeline's compile while it is still in flight, else null — for
   * a caller that must finish a bake synchronously-in-spirit (a capture) and
   * so has to yield until the pipeline exists. Throws a failed compile.
   */
  bakePipelinePending() {
    const pipeline = this._bakePipeline();
    return isPending(pipeline) ? pipeline : null;
  }

  /**
   * Finish a bake that is in flight, now. A capture, and the metering of
   * its exposure, must not read a cache that is half baked.
   */
  async finishLightBake() {
    while (this.lightBakePending) {
      const compiling = this.bakePipelinePending();
      if (compiling) {
        await compiling;
        continue;
      }
      this.stepLightBake(64);
    }
  }

  /**
   * Finish a bake that is in flight while the frames go on: some planes at a
   * time, each lot waited for and sized by the one before to take the card
   * LIGHT_CACHE_SHARE times as long as the frames queued ahead of it did, and
   * GRID_FILL_SLAB_S at the least (tauSlabPlanes). On an integrated Radeon
   * the work is 15 s of Utah's, too long to hold the picture still for.
   * onProgress(share) after each lot; what it throws ends the fill, the bake
   * still pending.
   */
  async shareLightBake({ onProgress = null } = {}) {
    const done = () => this.device.queue.onSubmittedWorkDone()
      .then(() => performance.now());
    let planes = 1;
    let from = performance.now();
    while (this.lightBakePending) {
      const compiling = this.bakePipelinePending();
      if (compiling) {
        await compiling;
        continue;
      }
      const ahead = done();
      this.stepLightBake(planes);
      const [began, ended] = await Promise.all([ahead, done()]);
      const waitS = (began - from) / 1000;
      planes = tauSlabPlanes({ n: planes, ownS: (ended - began) / 1000, waitS, rest: 0,
                               elapsedS: 0,
                               slabS: Math.max(GRID_FILL_SLAB_S, K.LIGHT_CACHE_SHARE * waitS) });
      from = ended;
      onProgress?.(this._lightBake ? this._lightBake.next / this._lightBake.cx : 1);
    }
  }

  /** Bake up to `slices` planes; true when the cache became complete. */
  stepLightBake(slices = K.LIGHT_CACHE_BAKE_SLICES_PER_FRAME) {
    const b = this._lightBake;
    if (!b) return false;
    // Still compiling: no slices this frame. The frames keep marching live
    // (the cache is not ready) and the bake resumes when the pipeline is.
    const pipeline = this._bakePipeline();
    if (isPending(pipeline)) {
      pipeline.catch(() => {});    // recorded; thrown when next requested
      return false;
    }
    const sliceView = b.sliceTex.createView();
    const end = Math.min(b.next + Math.max(1, slices), b.cx);
    for (let ix = b.next; ix < end; ix++) {
      b.u[SLOT.BAKE_SLICE] = ix;
      this.device.queue.writeBuffer(this._bakeUniformBuf, 0, b.u);
      const encoder = this.device.createCommandEncoder();
      const p = encoder.beginRenderPass({
        colorAttachments: [{
          view: sliceView, loadOp: "clear", storeOp: "store",
          clearValue: { r: 0, g: 0, b: 0, a: 1 },
        }],
      });
      p.setPipeline(pipeline);
      p.setBindGroup(0, b.bindGroup);
      p.setBindGroup(1, this.surfaceDummyGroup);
      p.draw(3);
      p.end();
      encoder.copyTextureToTexture(
        { texture: b.sliceTex, origin: [0, 0, 0] },
        { texture: this._lightTauTex, origin: [0, 0, ix] },
        [b.cz, b.cy, 1]);
      this.device.queue.submit([encoder.finish()]);
    }
    b.next = end;
    if (b.next >= b.cx) {
      // Fenced, not destroyed outright: the copy of the last slice into the
      // cache was submitted a moment ago and may still reference it.
      retireAfterSubmittedWork(this.device, b.sliceTex);
      this._lightBake = null;
      this._lightCacheReady = true;
      // Frames averaged while the cache was filling read a sky visibility
      // that was not all there yet (and, after a nest was removed or the
      // domain's wrap changed, one baked for the field as it was). A tier
      // that reads the sun from the cache restarts its average anyway when
      // the method changes; Max never changes method, so restart here.
      this._resetAccumulation();
      return true;
    }
    return false;
  }

  /**
   * The light cache's bake pipeline, through the same async cache as the
   * march. fs_bake_light does not read the lighting switch, so it is built
   * on one fixed method rather than on flight's: keyed on flight's, a tier
   * change mid-bake would compile a second bake pipeline identical to the
   * first.
   */
  _bakePipeline() {
    return this._pipeline("fs_bake_light", LIGHT_CACHE_FORMAT,
                          this._shaderSpec({ lighting: BAKE_LIGHTING }));
  }


  // --- the auto-exposure meter ---------------------------------------------

  /**
   * One tiny linear-radiance render of `view`, read back and reduced to the
   * luminance at AUTO_EXPOSURE_PERCENTILE. Returns null when a previous
   * meter's readback is still in flight (one is ever allowed), or while its
   * pipelines are still compiling: either way the AE loop just tries again
   * next interval.
   *
   * The march is the real shader with TONE_MAP compiled out, on meterSize's
   * grid — the output's shape at ~2.3k rays (the same footprint-per-cost
   * trade renderScale makes) against ~1M for a frame. It gets its own
   * uniform buffer and target: the main frame's buffer is rewritten inside
   * drawFrame's multi-sample loop, and sharing it would race the meter's
   * submit against those rewrites.
   *
   * `view` may be a function, read after the last await, as drawFrame's.
   */
  async meterLuminance(outputSize, view) {
    if (this._meterBusy) return null;
    this._meterBusy = true;
    try {
      const [mw, mh] = meterSize(outputSize);
      // The grid follows the window's shape, so a resize can change it; the
      // old size's target, readback and surface set go. No reading is in
      // flight (this is the only meter, and its last readback was unmapped).
      if (this._meterTex && (this._meterTex.width !== mw
                             || this._meterTex.height !== mh)) {
        this._releaseMeterTargets();
      }
      this._meterUniformBuf ??= this.device.createBuffer({
        label: "soar-meter-uniforms",
        size: K.UNIFORM_NBYTES,
        usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST,
      });
      if (!this._meterTex) {
        this._meterTex = this.device.createTexture({
          label: "soar-meter", size: [mw, mh], format: ACCUM_FORMAT,
          usage: GPUTextureUsage.RENDER_ATTACHMENT | GPUTextureUsage.COPY_SRC,
        });
        // 16 bytes per rgba32float texel, each row padded to the 256 bytes
        // a texture-to-buffer copy aligns rows to.
        this._meterRowBytes = Math.ceil(mw * 16 / 256) * 256;
        this._meterReadBuf = this.device.createBuffer({
          label: "soar-meter-read", size: this._meterRowBytes * mh,
          usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ,
        });
      }
      // The meter's lighting is the live march with the probe — what its
      // packUniforms call below has always packed (no lighting flags given,
      // so the defaults). Named here so the module is specialized on the
      // same method the row carries.
      // Its targets first: this is the meter's last await, so the
      // specialization, pipelines and uniforms below all describe one moment.
      this._meterTargets ??= { w: mw, h: mh, sample: this._meterTex };
      await this._ensureSurfaceTarget(this._meterTargets);
      if (typeof view === "function") view = view();
      const witness = this.witnessActive ? this.witness : null;
      if (witness) {
        // witness's linear radiance, one unjittered ray a meter pixel.
        const pipeline = witness.pipeline({ toneMap: false, guide: false,
                                            formats: [ACCUM_FORMAT] });
        if (isPending(pipeline)) {
          pipeline.catch(() => {});
          return null;
        }
        witness.requireSun(view);
        witness.prepare({ ...view, renderSize: [mw, mh] }, { meter: true });
        const u = packUniforms(witness.sceneState(), {
          ...view, outputSize, renderSize: [mw, mh],
          subpixel: false, jitterScale: 1.0,
        });
        this.device.queue.writeBuffer(witness.meterUniformBuf, 0, u);
        const encoder = this.device.createCommandEncoder();
        witness.encode(encoder, [{
          view: this._meterTex.createView(), loadOp: "clear", storeOp: "store",
          clearValue: { r: 0, g: 0, b: 0, a: 1 },
        }], pipeline, { meter: true });
        encoder.copyTextureToBuffer(
          { texture: this._meterTex },
          { buffer: this._meterReadBuf, bytesPerRow: this._meterRowBytes },
          [mw, mh]);
        this.device.queue.submit([encoder.finish()]);
        return await this._meterReading(mw, mh);
      }
      const lighting = { lightCache: false };
      const spec = this._shaderSpec({ toneMap: false, lighting,
                                      motionGuide: false });
      // Its march and its surface pre-pass (the city's), on that
      // specialization, through the same async cache as the frame's: a
      // first meter in a city scene would otherwise compile the whole city
      // trace on the main thread, right after load, on the live AE path.
      // While either is still compiling this interval has no answer; the
      // next one asks again, and a pipeline that failed throws from here.
      const pipeline = this._pipeline("fs_main", ACCUM_FORMAT, spec);
      const surfaces = this._stageEntries().map(
        (entry) => [entry, this._stagePipeline(entry, spec)]);
      const compiling = [pipeline, ...surfaces.map(([, sp]) => sp)]
        .filter((q) => q && isPending(q));
      if (compiling.length > 0) {
        for (const q of compiling) q.catch(() => {});
        return null;
      }
      // Real outputSize for the aspect, meter size for the ray grid — the
      // same split renderScale relies on. One deterministic sample.
      const u = packUniforms(this._sceneState(), {
        ...view, outputSize, renderSize: [mw, mh],
        subpixel: false, jitterScale: 1.0, ...lighting,
      });
      this.device.queue.writeBuffer(this._meterUniformBuf, 0, u);
      const bindGroup = this._rayGroup("soar-meter", this._meterUniformBuf);
      const encoder = this.device.createCommandEncoder();
      this._encodeMarch(encoder, this._meterTargets, bindGroup, pipeline,
                        surfaces);
      encoder.copyTextureToBuffer(
        { texture: this._meterTex },
        { buffer: this._meterReadBuf, bytesPerRow: this._meterRowBytes },
        [mw, mh]);
      this.device.queue.submit([encoder.finish()]);
      return await this._meterReading(mw, mh);
    } finally {
      // Errors are the caller's: null means only "not now" (a reading in
      // flight, or its pipelines compiling — both end). A failed meter that
      // returned null too would leave a capture waiting for a reading
      // asking again forever.
      this._meterBusy = false;
    }
  }

  /** The meter's highlight statistic from its target, once read back. */
  async _meterReading(mw, mh) {
    await this._meterReadBuf.mapAsync(GPUMapMode.READ);
    const data = new Float32Array(this._meterReadBuf.getMappedRange());
    const lums = new Float32Array(mw * mh);
    const rowFloats = this._meterRowBytes / 4;
    for (let y = 0; y < mh; y++) {
      for (let x = 0; x < mw; x++) {
        const t = y * rowFloats + x * 4;
        lums[y * mw + x] = 0.2126 * data[t] + 0.7152 * data[t + 1]
                         + 0.0722 * data[t + 2];
      }
    }
    this._meterReadBuf.unmap();
    lums.sort();
    // The highlight statistic: mean of everything above the rank. See
    // AUTO_EXPOSURE_PERCENTILE for why the mean and not the percentile.
    const rank = Math.min(
      lums.length - 1,
      Math.floor(K.AUTO_EXPOSURE_PERCENTILE * lums.length));
    let sum = 0.0;
    for (let i = rank; i < lums.length; i++) sum += lums[i];
    return sum / (lums.length - rank);
  }

  /** The meter's size-bound resources: its target, surface set, readback. */
  _releaseMeterTargets() {
    this._meterTex?.destroy();
    for (const tex of this._meterTargets?.surface?.textures ?? []) {
      tex.destroy();
    }
    this._meterReadBuf?.destroy();
    this._meterTex = this._meterReadBuf = this._meterTargets = null;
  }

  /** Release the render targets. Pipelines and modules go with the object. */
  destroy() {
    for (const tex of [...(this._lensState ?? []), this._lensDry]) {
      tex?.destroy();
    }
    this._lensReadBuf?.destroy();
    this._releaseMeterTargets();
    this._meterUniformBuf?.destroy();
    this._meterUniformBuf = null;
    this._surfaceDummy?.destroy();
    for (const targets of this._targetPool?.values() ?? []) {
      targets.sample.destroy();
      targets.accumA.destroy();
      targets.accumB.destroy();
      targets.live?.destroy();
      for (const tex of targets.surface?.textures ?? []) tex.destroy();
    }
    this._targetPool?.clear();
    this._targets = null;
    this._lastPresented = null;
    this.uniformBuf?.destroy();
    this.accumUniformBuf?.destroy();
    this._iceDummy?.destroy();
    this._veilDummy?.destroy();
    // The sun-tau cache is volume/8 bytes — hundreds of MB on a large field
    // — and none of these were released here before: every change of field
    // leaked the lot. Fenced, because a frame or a bake submitted just
    // before teardown may still reference them.
    retireAfterSubmittedWork(
      this.device, this._lightTauTex, this._lightTauDummy,
      this._bakeUniformBuf, this._lightBake?.sliceTex);
    this._lightTauTex = this._lightTauDummy = this._bakeUniformBuf = null;
    this._lightBake = null;
    this._lightCacheReady = false;
    this.witness?.destroy();
    this.witness = null;
    this._rendererKind = "glimpse";
  }

  _sceneState() {
    const s = this.scene;
    return {
      bmin: s.bmin, bmax: s.bmax,
      dtView: this.dtView, dtLight: this.dtLight,
      periodic: this.periodic,
      oceanZ: 0.0,
      oceanReflectance: K.DEFAULT_OCEAN_REFLECTANCE,
      oceanFifDx: s.oceanFifDx,
      oceanTileExtent: s.oceanTileExtent,
      surfacePeriodM: s.surfacePeriod,
      clockPeriodS: s.clockPeriod,
      oceanEnabled: true,
      oceanMaxLod: s.oceanMaxLod,
      nested: s.nested,
      nestBmin: s.nestBmin,
      nestBmax: s.nestBmax,
      dtViewNest: this.dtViewNest,
      dtLightNest: this.dtLightNest,
      city: Boolean(s.city),
      cityOffsetM: s.cityOffsetM ?? [0.0, 0.0],
      fieldShape: s.store.shape,
    };
  }
}
