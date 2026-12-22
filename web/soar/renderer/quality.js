// Renderer methods (quality). The tier flown and what it sets: the render
// scale in flight and held, the marches a frame, the steps of the march.

"use strict";

import * as K from "../constants.js";
import { renderTargetSize } from "../uniforms.js";

export const quality = {
  get flightRenderScale() { return this._flightRenderScale; },

  /** The render scale `tier` flies at in this scene: where witness's march
   *  draws its witness's, else its own, or over the night city with the reprojected
   *  history on, its cityRenderScale. */
  _tierFlightScale(tier) {
    const preset = K.QUALITY_PRESETS[tier];
    if (this.screen) return preset.witness.renderScale;
    return this.scene.city && this.reproject.on
      ? preset.cityRenderScale : preset.renderScale;
  },

  /**
   * How many pixels apart, each way, the night city's clouds are marched
   * (city/cloudlayer.wgsl), or 0 where the march draws every pixel itself:
   * by day, at the tiers that can (cityCloudStride 0), in a capture, and in
   * a held view from its second rung on.
   */
  get cloudStride() {
    if (!this.scene.city || !this.reproject.on || this._offline
        || this._holdRung > 0) return 0;
    return K.QUALITY_PRESETS[this.qualityTier].cityCloudStride;
  },

  /** What a view held at `tier` climbs to in this scene. */
  _tierHoldScale(tier) {
    const preset = K.QUALITY_PRESETS[tier];
    if (this.witnessActive) return preset.holdRenderScale;
    return this.scene.city && this.reproject.on
      ? preset.cityHoldRenderScale : preset.holdRenderScale;
  },

  get holdRenderScale() { return this._holdRenderScale; },

  get qualityIsCustom() {
    return this._flightRenderScale
        !== this._tierFlightScale(this.qualityTier)
      || this._holdRenderScale
        !== this._tierHoldScale(this.qualityTier);
  },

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
    this._holdRenderScale = this._tierHoldScale(tier);
    this._applyEffectiveQuality();
    this.prefetchPipelines();
  },

  setRenderScale(scale) {
    renderTargetSize([1, 1], scale);   // validates, throws on a bad value
    this._flightRenderScale = Number(scale);
    this._applyEffectiveQuality();
  },

  /** What a held view climbs to. Below the flight scale it climbs nowhere. */
  setHoldRenderScale(scale) {
    renderTargetSize([1, 1], scale);
    this._holdRenderScale = Number(scale);
    this._applyEffectiveQuality();
  },

  /** Whether the camera moved this frame — the viewer's parked-vs-flying
   *  question (the parked city LOD reads it; see viewer._liveLodStrength). */
  get cameraMoving() { return this._cameraMoving; },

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
  },

  _applyEffectiveQuality() {
    this._buildHoldLadder();
    this._applyRung();
  },

  /** Jittered marches per presented frame — 1 everywhere but Max (where
   *  witness's march draws, its rays a pixel). */
  get sppPerFrame() {
    const preset = K.QUALITY_PRESETS[this.qualityTier];
    if (this.screen) return preset.witness.rays;
    return preset.sppPerFrame ?? 1;
  },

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
  },

  // The view march's step and the light march's are separate numbers; see
  // QUALITY_PRESETS for the measurements that separated them. They are equal
  // at High, and at every tier's top hold rung, which is High's sampling — so
  // a converged still is stepped identically whatever tier flew there.
  get dtView() { return this.scene.minVoxelM * this.stepFactor; },

  get dtLight() { return this.scene.minVoxelM * this.lightStepFactor; },

  get dtViewNest() {
    return (this.scene.minVoxelNestM ?? this.scene.minVoxelM) * this.stepFactor;
  },

  get dtLightNest() {
    return (this.scene.minVoxelNestM ?? this.scene.minVoxelM)
      * this.lightStepFactor;
  },
};
