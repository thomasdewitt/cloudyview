// Renderer methods (history). The reprojected history of the live view
// (reproject.js): its textures, how much of it each frame may keep, the
// resolve pass, and what a held view carries over from it.

"use strict";

import * as K from "../constants.js";
import { sceneKey, keysEqual, renderTargetSize, SLOT } from "../uniforms.js";
import { HISTORY_AUX_FORMAT, cameraDelta,
         packResolveUniforms } from "../reproject.js";
import { ACCUM_FORMAT } from "./formats.js";

/** A history lifetime, a clamp width or a weight cap that never binds. */
const RESOLVE_NEVER = 1e9;

export const history = {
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
  },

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
  },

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
  },

  /**
   * How much of a held view's picture is its own in-place average after
   * `count` samples of it: all of it once there are REPROJECT_BRIDGE_FRAMES,
   * and before that the rest is the history the view is carried over from,
   * so that stopping, or climbing a hold rung, does not put a one-sample
   * picture on screen. A history begun with this very frame serves as well:
   * the resolve draws it softer than the sample alone is. In live hold mode
   * the held picture is the flight's, so it stays the history.
   */
  _bridgeWeight(count) {
    if (this._holdMode === "live") return 0.0;
    return Math.min(1.0, count / this.reproject.bridgeFrames);
  },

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
  },
};
