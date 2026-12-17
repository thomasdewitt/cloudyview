// witness on screen: the sample of renderer.js's frame made by witness's
// march (lightmarch.wgsl lm_screen) from a lighting, in place of glimpse's
// march. It writes what glimpse's march writes, the tone-mapped sample and
// the motion guide, so the accumulation, the reprojected history, auto
// exposure and everything drawn over the frame go on as they do for glimpse.
//
// One per scene and lighting. Building it computes the grid of the optical
// depth toward the sun and the even term's flux (LightMarcher.create), which
// are not shipped in the lighting's file.
//
// The floor is black, and there is no land: the night city stays glimpse's.

"use strict";

import * as K from "./constants.js";
import { FieldOnDevice, loadWitnessSources } from "./lightbake.js";
import { CAPPED, LightMarcher, TAU_DIVISOR } from "./lightmarch.js";
import { loadPhasePackage } from "./pathtracer.js";
import { retireAfterSubmittedWork } from "./gpu.js";

/** In flight, the loops that reached their caps are read every this many
 *  frames (and on every still). */
export const CAPPED_CHECK_FRAMES = 120;

/** Why witness cannot draw `scene`, or null when it can. */
export function witnessProblem(scene) {
  if (scene.city) {
    return "witness has no land surface: the night city is drawn by glimpse.";
  }
  if (scene.nested) {
    return "witness draws one field, and this scene has a nest.";
  }
  return null;
}

export class WitnessScreen {
  /**
   * witness on `scene` (a Scene) lit by `light` (lightfile.js parseLight's,
   * or lightmarch.js marchLightOf's), tiled as `periodic`. The ice
   * fraction must be on the scene already where the light has ice.
   */
  static async create(device, scene, light, { periodic }) {
    const problem = witnessProblem(scene);
    if (problem) throw new Error(problem);
    if (light.hasIce && !scene.iceTexture) {
      throw new Error("this lighting has ice, and the scene's ice fraction " +
                      "has not been read");
    }
    const w = new WitnessScreen();
    w.device = device;
    w.scene = scene;
    w.light = light;
    w.field = new FieldOnDevice(device, {
      volumeView: scene.volumeView, shape: scene.shape, bmin: scene.bmin,
      bmax: scene.bmax, periodic, zLevels: scene.zLevels,
      iceView: light.hasIce ? scene.iceView : null });
    try {
      const base = new URL("./shader/", import.meta.url);
      const [sources, phase] = await Promise.all([
        loadWitnessSources(base),
        loadPhasePackage(new URL("./phase/default.json", import.meta.url).href)]);
      w.marcher = await LightMarcher.create(w.field, light, sources, phase,
                                            { tauDivisor: TAU_DIVISOR });
    } catch (err) {
      w.field.destroy();
      throw err;
    }
    const uniform = (label) => device.createBuffer({
      label, size: K.UNIFORM_NBYTES,
      usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
    // The frame's uniform block and the exposure meter's: the meter packs
    // its own view between frames.
    w.frameUniformBuf = uniform("witness-frame-uniforms");
    w.meterUniformBuf = uniform("witness-meter-uniforms");
    const tau = w.marcher.tauTex.createView();
    w.frameScene = w.field.sceneGroup(tau, w.frameUniformBuf);
    w.meterScene = w.field.sceneGroup(tau, w.meterUniformBuf);
    w.paramsBuf = device.createBuffer({
      label: "witness-screen-params", size: w.marcher.paramsBuf.size,
      usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
    w.group = w.marcher.screenGroup(w.paramsBuf);
    w.settings = null;
    w.frames = 0;
    return w;
  }

  get sunAzimuth() { return this.light.sunAzimuth; }
  get sunElevation() { return this.light.sunElevation; }
  get periodic() { return this.field.periodic; }

  /** The uniform block's field rows: the floor at z = 0, no sea drawn. */
  sceneState() { return this.field.sceneState(); }

  /**
   * The march's settings, a tier's QUALITY_PRESETS[tier].witness:
   * { stepVoxels, nearVoxels }. Returns whether they changed, which is a
   * change of the picture.
   */
  setSettings(settings) {
    const key = `${settings.stepVoxels}|${settings.nearVoxels}`;
    if (this.settings && this.settingsKey === key) return false;
    this.settings = { ...settings };
    this.settingsKey = key;
    this.device.queue.writeBuffer(this.paramsBuf, 0, this.marcher.screenParams({
      stepVoxels: settings.stepVoxels, nearVoxels: settings.nearVoxels }));
    return true;
  }

  /** Raise unless `view`'s sun is the lighting's: the sun is changed by
   *  choosing another lighting, never under one. */
  requireSun(view) {
    if (Math.abs(view.sunAzimuth - this.sunAzimuth) > 1e-6 ||
        Math.abs(view.sunElevation - this.sunElevation) > 1e-6) {
      throw new Error(`witness is lit by the sun at azimuth ${this.sunAzimuth} ` +
                      `deg, elevation ${this.sunElevation} deg; the view's is ` +
                      `${view.sunAzimuth}, ${view.sunElevation}`);
    }
  }

  /** The pipeline for the frame's sample (`guide`: with the motion guide)
   *  or the meter's linear radiance; see LightMarcher.screenPipeline. */
  pipeline({ toneMap, guide, formats }) {
    return this.marcher.screenPipeline({ toneMap, guide, formats });
  }

  /** Draw the sample into `colorAttachments` with `pipeline`, reading the
   *  frame's uniform block, or the meter's when `meter`. */
  encode(encoder, colorAttachments, pipeline, { meter = false } = {}) {
    if (!this.settings) throw new Error("witness has no settings yet: setSettings first");
    const pass = encoder.beginRenderPass({ label: "witness", colorAttachments });
    pass.setPipeline(pipeline);
    pass.setBindGroup(0, meter ? this.meterScene : this.frameScene);
    pass.setBindGroup(1, this.field.layouts.emptyGroup);
    pass.setBindGroup(2, this.group);
    pass.draw(3);
    pass.end();
  }

  /**
   * The loops that reached their caps since the last check, by name: {}
   * when none did. Called on every still and every CAPPED_CHECK_FRAMES
   * frames in flight. The counts are never cleared under the frames, so
   * none is lost between a read and a clear.
   */
  async takeCapped() {
    const counts = await this.marcher.cappedCounts();
    const seen = this._seenCapped ?? new Uint32Array(counts.length);
    this._seenCapped = counts;
    return Object.fromEntries(CAPPED.map((name, k) => [name, counts[k] - seen[k]])
      .filter(([, n]) => n > 0));
  }

  destroy() {
    this.marcher.destroy();
    this.field.destroy();
    retireAfterSubmittedWork(this.device, this.frameUniformBuf, this.meterUniformBuf,
                             this.paramsBuf);
  }
}
