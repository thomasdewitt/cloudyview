// Renderer methods (present). The picture on screen: the dithered blit, the
// bridge from the history to a held view's average, the last frame again.

"use strict";

import { SLOT, sceneClock } from "../uniforms.js";
import { isPending } from "./pipelines.js";

// This pass, and what is drawn over it, is also the ONLY place a float value in this renderer becomes an
// 8-bit one: the march writes float, accumulation averages float,
// and the canvas is a plain (non-srgb) unorm8 swapchain, so the hardware
// quantizes exactly what fs_main/fs_exact return. That makes it the one
// correct place for the dither — see `DITHER_WGSL`, and see
// cloudyview/image.py's quantize_uint8 for glimpse's matching encode.
// Anything dithered earlier would be averaged back out by accumulation.
export const DITHER_WGSL = `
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
// The noise is one pcg2d hash of the pixel: its 64 bits hold two uniforms of
// ten bits for each of three channels. The input is an exact integer pixel
// coordinate, and the usual float sine/fract hashes are lattice sequences on
// integer input, measurably biased (the first version of this cost 0.03 LSB of
// mean brightness). An integer bit-mix has no such structure. The hash is most
// of what the dither costs on an integrated card, so it is drawn once: a hash
// a channel, the same one at an offset, made the pass a third longer and
// left pixels a few apart correlated by up to 4 %
// (benchmarking/2026-12-21-overnight/sea-and-tiers.md).
fn dither_tpdf(p: vec2<u32>) -> vec3<f32> {
    var v = p * 1664525u + vec2<u32>(1013904223u);
    v.x = v.x + v.y * 1664525u;
    v.y = v.y + v.x * 1664525u;
    v = v ^ (v >> vec2<u32>(16u));
    v.x = v.x + v.y * 1664525u;
    v.y = v.y + v.x * 1664525u;
    v = v ^ (v >> vec2<u32>(16u));
    let fields = vec3<u32>(0u, 10u, 20u);
    let sum = ((vec3<u32>(v.x) >> fields) & vec3<u32>(1023u))
            + ((vec3<u32>(v.y) >> fields) & vec3<u32>(1023u));
    // The mean of the two fields' sum is 1023.
    return (vec3<f32>(sum) - vec3<f32>(1023.0)) * (1.0 / 1024.0);
}

fn dither_present(rgb: vec3<f32>, frag_xy: vec2<f32>) -> vec3<f32> {
    let lsb = 1.0 / 255.0;
    let v = clamp(rgb, vec3<f32>(0.0), vec3<f32>(1.0));
    let taper = clamp(min(v, vec3<f32>(1.0) - v) / lsb, vec3<f32>(0.0),
                      vec3<f32>(1.0));
    return v + dither_tpdf(vec2<u32>(frag_xy)) * lsb * taper;
}
`;

export const PRESENT_SHADER = `
${DITHER_WGSL}
@group(0) @binding(0) var src_tex: texture_2d<f32>;

// Clamp-to-edge bilinear, by hand. Matches a linear sampler's texel space:
// the texel centre of texel i is at (i + 0.5) / size.
fn sample_bilinear(tex: texture_2d<f32>, uv: vec2<f32>) -> vec3<f32> {
    let size = vec2<f32>(textureDimensions(tex, 0));
    let p = uv * size - vec2<f32>(0.5);
    let base = floor(p);
    let f = p - base;
    let hi = vec2<i32>(size) - vec2<i32>(1);
    let i0 = clamp(vec2<i32>(base), vec2<i32>(0), hi);
    let i1 = clamp(vec2<i32>(base) + vec2<i32>(1), vec2<i32>(0), hi);
    let c00 = textureLoad(tex, vec2<i32>(i0.x, i0.y), 0).rgb;
    let c10 = textureLoad(tex, vec2<i32>(i1.x, i0.y), 0).rgb;
    let c01 = textureLoad(tex, vec2<i32>(i0.x, i1.y), 0).rgb;
    let c11 = textureLoad(tex, vec2<i32>(i1.x, i1.y), 0).rgb;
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
    let rgb = sample_bilinear(src_tex, in.uv);
    return vec4<f32>(dither_present(rgb, floor(in.position.xy)), 1.0);
}
@fragment
fn fs_exact(@builtin(position) frag_pos: vec4<f32>) -> @location(0) vec4<f32> {
    let rgb = textureLoad(src_tex, vec2<i32>(frag_pos.xy), 0).rgb;
    return vec4<f32>(dither_present(rgb, floor(frag_pos.xy)), 1.0);
}

// A held view on its way from the picture it stopped on to its own average:
// src_tex is the average, bridge_tex what it is carried over from, each read
// bilinearly at its own size, and bridge.x the average's share.
@group(0) @binding(1) var bridge_tex: texture_2d<f32>;
@group(0) @binding(2) var<uniform> bridge: vec4<f32>;
@fragment
fn fs_bridge(in: VOut) -> @location(0) vec4<f32> {
    let rgb = mix(sample_bilinear(bridge_tex, in.uv), sample_bilinear(src_tex, in.uv),
                  bridge.x);
    return vec4<f32>(dither_present(rgb, floor(in.position.xy)), 1.0);
}
`;

/**
 * Run whatever wants to draw on top of the finished frame: what flies in it,
 * then, over the lens's water, the minimap. Each is `(encoder, targetView, targetFormat)` and encodes its own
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

export const present = {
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
  },

  /** The bridge present: `toTex` (a held view's average) at share `own`
   *  over `fromTex` (the picture it is carried over from). */
  _encodeBridge(encoder, fromTex, toTex, own, targetView, targetFormat) {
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
        { binding: 1, resource: fromTex.createView() },
        { binding: 2, resource: { buffer: this.bridgeUniformBuf } },
      ],
    }));
    p.draw(3);
    p.end();
  },

  _encodeBlit(encoder, srcTex, targetView, targetFormat, exact) {
    const entries = [{ binding: 0, resource: srcTex.createView() }];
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
  },

  /** What goes over the picture `shown` once it is in `targetView`: what flies
   *  in it, the water on the lens, and what is laid over both. A live lens that
   *  was dry a moment ago (LensWater.dry) has nothing to draw. */
  _encodeOver(encoder, shown, targetView, targetFormat, { flyers, overlays, lens }) {
    encodeOverlays(flyers, encoder, targetView, targetFormat);
    if (lens && (this._offline || !this.water.dry)) {
      this.water.encodeDrops(encoder, shown, targetView, targetFormat);
    }
    encodeOverlays(overlays, encoder, targetView, targetFormat);
  },

  /** Whether there is a finished frame to re-present without marching. */
  get canPresentLast() {
    return Boolean(this._lastPresented && this._targets);
  },

  /**
   * Re-present the last accumulated frame without marching again, drawing
   * `flyers`, the lens's water and `overlays` over it as drawFrame would.
   *
   * This is the cheap half of the live loop once the view has converged: the
   * volume is not traversed at all, and the frame costs one full-screen blit
   * plus whatever the overlays are. The bird is why the loop still runs at
   * all in that state — it flies whether or not the camera does.
   */
  presentLast(targetView, targetFormat, outputSize,
              { flyers = null, overlays = null, lens = null, steam = null } = {}) {
    if (!this.canPresentLast) return false;
    const encoder = this.device.createCommandEncoder();
    // The steps below read the last march's uniform block, which is in the
    // buffer of the light it was drawn in: with another since (which marches
    // again next frame anyway) they are skipped for this one present.
    const { screen } = this;
    const same = screen === this._lastScreen;
    const rewrite = (slot, value) => this.device.queue.writeBuffer(
      screen.frameUniformBuf, slot * 4, new Float32Array([value]));
    // The live steam keeps the view's clock on a converged view (`steam`:
    // { sceneTime }), over the last march's accumulated image, rays and
    // surface: only u.scene_clock is rewritten. Its pipeline built the last
    // march's frame, so it is ready.
    let shown = this._lastPresented;
    if (steam && this._lastSteamLive && same) {
      const pipeline = this._programs.steamPipeline();
      const clock = sceneClock(steam.sceneTime, this.scene.clockPeriod);
      if (this._lastSteamOnHistory && this._history?.valid) {
        shown = this._encodeSteamOnHistory(encoder, this._targets,
                                           this._history, null, pipeline, clock);
      } else {
        rewrite(SLOT.SCENE_CLOCK, clock);
        shown = this._encodeSteam(encoder, this._targets,
                                  this._lastPresented, pipeline);
      }
    }
    // Lens water keeps its own time on a converged view: step it here too, the
    // camera where the last march left it. A program still compiling skips the
    // step.
    if (lens && same) {
      const airPipeline = this._lensAirPipeline();
      if (isPending(airPipeline)) {
        airPipeline.catch(() => {});
      } else {
        this.water.encodeStep(encoder, {
          dt: lens.dt, airPipeline, sceneGroup: screen.frameScene,
          u: this._lastBlock, height: outputSize[1] });
      }
    }
    this._encodeBlit(
      encoder, shown, targetView, targetFormat,
      shown.width === outputSize[0] && shown.height === outputSize[1]);
    this._encodeOver(encoder, shown, targetView, targetFormat, { flyers, overlays, lens });
    this.device.queue.submit([encoder.finish()]);
    this.water.startRead();
    return true;
  },
};
