// Renderer methods (lens). Lens water's state, stepped on the card a frame at
// a time, and its wetness read back.

"use strict";

import { SURFACE_FORMAT } from "./formats.js";

export const lens = {
  /** Lens water's state-step pipeline for a lighting method. */
  _lensPipeline(lighting) {
    return this._pipeline("fs_lens_state", SURFACE_FORMAT,
                          this._shaderSpec({ lighting }));
  },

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
  },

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
  },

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
  },
};
