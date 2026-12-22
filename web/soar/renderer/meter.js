// Renderer methods (meter). The auto-exposure meter: a small linear march of
// the view and its luminance.

"use strict";

import * as K from "../constants.js";
import { packUniforms, meterSize } from "../uniforms.js";
import { ACCUM_FORMAT } from "./formats.js";
import { isPending } from "./pipelines.js";

export const meter = {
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
  },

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
  },

  /** The meter's size-bound resources: its target, surface set, readback. */
  _releaseMeterTargets() {
    this._meterTex?.destroy();
    for (const tex of this._meterTargets?.surface?.textures ?? []) {
      tex.destroy();
    }
    this._meterReadBuf?.destroy();
    this._meterTex = this._meterReadBuf = this._meterTargets = null;
  },
};
