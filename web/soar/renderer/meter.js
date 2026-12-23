// Renderer methods (meter). The automatic exposure's meter: a small linear
// march of the view by day (autoexposure.js).

"use strict";

import { autoExposure, meterSize } from "../autoexposure.js";
import { packUniforms } from "../uniforms.js";
import { ACCUM_FORMAT } from "./formats.js";
import { isPending, METER_VARIANT } from "./pipelines.js";

export const meter = {
  /**
   * The automatic exposure of `view` at `outputSize`: one tiny linear-radiance
   * render of it, read back. null when the last reading is still in flight
   * (one is ever allowed), or while there is no light yet or the pipeline is
   * compiling: whoever asks tries again.
   *
   * The picture is the frame's own with TONE_MAP compiled out, on meterSize's
   * grid, one unjittered ray a pixel, from the screen's own uniform block for
   * it. Always the same frame of the march's noise, so a view reads the same
   * each time.
   */
  async meterExposure(outputSize, view) {
    const { screen } = this;
    if (this._meterBusy || !screen) return null;
    this._meterBusy = true;
    try {
      const pipeline = screen.pipeline(METER_VARIANT);
      if (isPending(pipeline)) {
        pipeline.catch(() => {});        // one that failed throws when asked again
        return null;
      }
      const size = meterSize(outputSize);
      const { texture, buffer, rowBytes } = this._meterTarget(size);
      view = { ...screen.under(view), frameIndex: 0 };
      screen.prepare({ ...view, renderSize: size }, { meter: true });
      // Real outputSize for the aspect, meter size for the ray grid — the
      // same split renderScale relies on.
      this.device.queue.writeBuffer(screen.meterUniformBuf, 0, packUniforms(
        screen.sceneState(), {
          ...view, outputSize, renderSize: size,
          subpixel: false, jitterScale: 1.0, toneMapped: false, cloudStride: 1 }));
      const encoder = this.device.createCommandEncoder();
      screen.encode(encoder, [{
        view: texture.createView(), loadOp: "clear", storeOp: "store",
        clearValue: { r: 0, g: 0, b: 0, a: 1 },
      }], pipeline, { meter: true });
      encoder.copyTextureToBuffer({ texture }, { buffer, bytesPerRow: rowBytes }, size);
      this.device.queue.submit([encoder.finish()]);
      await buffer.mapAsync(GPUMapMode.READ);
      const exposure = autoExposure(new Float32Array(buffer.getMappedRange()),
                                    { size, stride: 4, row: rowBytes / 4 });
      buffer.unmap();
      return exposure;
    } finally {
      // Errors are the caller's: null means only "not now". A failed meter
      // that returned null too would leave a capture asking again forever.
      this._meterBusy = false;
    }
  },

  /** The meter's target of `size` and what it is read back through. The grid
   *  follows the window's shape, so a resize can change it: the old one goes,
   *  as no reading is in flight. */
  _meterTarget([w, h]) {
    const held = this._meter;
    if (held?.texture.width === w && held.texture.height === h) return held;
    this._releaseMeterTarget();
    // 16 bytes per rgba32float texel, each row padded to the 256 bytes
    // a texture-to-buffer copy aligns rows to.
    const rowBytes = Math.ceil(w * 16 / 256) * 256;
    this._meter = {
      rowBytes,
      texture: this.device.createTexture({
        label: "soar-meter", size: [w, h], format: ACCUM_FORMAT,
        usage: GPUTextureUsage.RENDER_ATTACHMENT | GPUTextureUsage.COPY_SRC,
      }),
      buffer: this.device.createBuffer({
        label: "soar-meter-read", size: rowBytes * h,
        usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ,
      }),
    };
    return this._meter;
  },

  _releaseMeterTarget() {
    this._meter?.texture.destroy();
    this._meter?.buffer.destroy();
    this._meter = null;
  },
};
