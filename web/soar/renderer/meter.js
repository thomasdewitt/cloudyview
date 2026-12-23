// Renderer methods (meter). The auto-exposure meter: a small linear march of
// the view and its luminance.

"use strict";

import { highlight } from "../highlight.js";
import { packUniforms, meterSize } from "../uniforms.js";
import { ACCUM_FORMAT } from "./formats.js";
import { isPending, METER_VARIANT } from "./pipelines.js";

export const meter = {
  /**
   * One tiny linear-radiance render of `view`, read back and reduced to what
   * the automatic exposure goes by (highlight.js). Returns null when a previous
   * meter's readback is still in flight (one is ever allowed), or while its
   * pipelines are still compiling: either way the AE loop just tries again
   * next interval.
   *
   * The picture is the frame's own with TONE_MAP compiled out, on meterSize's
   * grid — the output's shape at ~2.3k rays (the same footprint-per-cost
   * trade renderScale makes) against ~1M for a frame — one unjittered ray a
   * pixel, from the screen's own uniform block for it.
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
      // Its targets first: this is the meter's last await, so the screen,
      // pipelines and uniforms below all describe one moment.
      const targets = this._meterTargets ??= { w: mw, h: mh };
      await this._ensureCityTargets(targets, 1);
      if (typeof view === "function") view = view();
      const { screen } = this;
      if (!screen) return null;          // its light is being made
      // While any is still compiling this interval has no answer; the next
      // one asks again, and a pipeline that failed throws from here.
      const pipelines = this._samplePipelines(screen, METER_VARIANT);
      const compiling = pipelines.filter(isPending);
      if (compiling.length > 0) {
        for (const q of compiling) q.catch(() => {});
        return null;
      }
      view = screen.under(view);
      screen.prepare({ ...view, renderSize: [mw, mh] }, { meter: true });
      // Real outputSize for the aspect, meter size for the ray grid — the
      // same split renderScale relies on.
      this.device.queue.writeBuffer(screen.meterUniformBuf, 0, packUniforms(
        screen.sceneState(), {
          ...view, outputSize, renderSize: [mw, mh],
          subpixel: false, jitterScale: 1.0, toneMapped: false, cloudStride: 1 }));
      const encoder = this.device.createCommandEncoder();
      const colorAttachments = [{
        view: this._meterTex.createView(), loadOp: "clear", storeOp: "store",
        clearValue: { r: 0, g: 0, b: 0, a: 1 },
      }];
      if (this.scene.city) {
        this._encodeCity(encoder, targets, screen, pipelines, colorAttachments, { meter: true });
      } else {
        screen.encode(encoder, colorAttachments, pipelines[0], { meter: true });
      }
      encoder.copyTextureToBuffer(
        { texture: this._meterTex },
        { buffer: this._meterReadBuf, bytesPerRow: this._meterRowBytes },
        [mw, mh]);
      this.device.queue.submit([encoder.finish()]);
      return await this._meterReading(mw);
    } finally {
      // Errors are the caller's: null means only "not now" (a reading in
      // flight, or its pipelines compiling — both end). A failed meter that
      // returned null too would leave a capture waiting for a reading
      // asking again forever.
      this._meterBusy = false;
    }
  },

  /** What the automatic exposure goes by (highlight.js), of the meter's
   *  target once it is read back. */
  async _meterReading(mw) {
    await this._meterReadBuf.mapAsync(GPUMapMode.READ);
    const highest = highlight(
      new Float32Array(this._meterReadBuf.getMappedRange()),
      { stride: 4, width: mw, row: this._meterRowBytes / 4 });
    this._meterReadBuf.unmap();
    return highest;
  },

  /** The meter's size-bound resources: its target, what a picture of the city
   *  writes on the way to it, its readback. */
  _releaseMeterTargets() {
    this._meterTex?.destroy();
    this._meterTargets?.clouds?.texture.destroy();
    for (const tex of this._meterTargets?.surface?.textures ?? []) {
      tex.destroy();
    }
    this._meterReadBuf?.destroy();
    this._meterTex = this._meterReadBuf = this._meterTargets = null;
  },
};
