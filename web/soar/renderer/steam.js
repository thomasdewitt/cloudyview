// Renderer methods (steam). The city's steam drawn live over the finished
// picture, at the clock of the frame.

"use strict";

import * as K from "../constants.js";
import { SLOT, sceneClock } from "../uniforms.js";
import { guardAllocation } from "../gpu.js";
import { ACCUM_FORMAT } from "./formats.js";

export const steam = {
  /** Whether this scene and tier draw the city's steam live (after the
   *  accumulation, at the live clock): a city, at a K.LIVE_STEAM_TIERS
   *  tier. Elsewhere the steam is marched, and its clock must stop while
   *  parked for the picture to converge (Viewer._frame). */
  get liveSteamActive() {
    return Boolean(this.scene.city)
      && K.LIVE_STEAM_TIERS.includes(this.qualityTier);
  },

  /** The city's live steam pipeline for a lighting method. */
  _steamPipeline(lighting) {
    return this._pipeline("fs_steam_live", ACCUM_FORMAT,
                          this._shaderSpec({ lighting }),
                          { layout: this._programs.city.steamPipelineLayout });
  },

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
  },

  /**
   * The live steam over the accumulated image `accTex`, into the set's live
   * target, which the present then draws (passes.wgsl fs_steam_live): the
   * steam at the clock in u.scene_clock, along the last march's rays, to its
   * surface. Returns the live target.
   */
  _encodeSteam(encoder, targets, accTex, pipeline) {
    const group = this.device.createBindGroup({
      label: "soar-live-steam", layout: this.surfaceLayout, entries: [
        { binding: 0, resource: targets.surface.views.surface },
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
    p.setBindGroup(2, this.blockTable.group);
    p.draw(3);
    p.end();
    return targets.live;
  },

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
        { binding: 0, resource: targets.surface.views.surface },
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
    p.setBindGroup(2, this.blockTable.group);
    p.draw(3);
    p.end();
    return history.live;
  },
};
