// Renderer methods (quality). The tier flown and what it sets: the render
// scale in flight and held, and how many samples a held view takes.

"use strict";

import * as K from "../constants.js";
import { renderTargetSize } from "../uniforms.js";

export const quality = {
  get flightRenderScale() { return this._flightRenderScale; },

  /** Whether the night city's own scales are the tier's: where the reprojected
   *  history is there to build its picture. */
  get _cityScales() { return Boolean(this.scene.city) && this.reproject.on; },

  /** The render scale `tier` flies at in this scene: its march's, or its
   *  cityRenderScale. */
  _tierFlightScale(tier) {
    const preset = this.flownTier(tier);
    return this._cityScales ? preset.cityRenderScale : preset.witness.renderScale;
  },

  /** What a view held at `tier` climbs to in this scene. */
  _tierHoldScale(tier) {
    const preset = K.QUALITY_PRESETS[tier];
    return this._cityScales ? preset.cityHoldRenderScale : preset.holdRenderScale;
  },

  /**
   * How many pixels apart, each way, the clouds over the night city are
   * marched (city/cloudlayer.wgsl): the rung's, 1 in a capture. 0 by day,
   * where the march draws every pixel itself.
   */
  get cloudStride() {
    if (!this.scene.city) return 0;
    return this._offline ? 1 : this._rungCloudStride;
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
   * still). A tier picked by hand has its grid filled at once. `trying` is for
   * one the probe only passes through: glimpse's coarse copies of the field are
   * neither made for it nor let go, until keepTier.
   */
  setQualityTier(tier, cameraMoving = null, { holdGrid = false, trying = false } = {}) {
    if (!(tier in K.QUALITY_PRESETS)) {
      throw new Error(`unknown quality tier '${tier}'.`);
    }
    if (cameraMoving !== null) this._cameraMoving = Boolean(cameraMoving);
    this.qualityTier = tier;
    this._witnessGridHeld = Boolean(holdGrid);
    this._tryingTier = Boolean(trying);
    // Both scales come from the tier. A hand-set scale does not survive a
    // tier change, and never has — the tier is the coarser choice.
    this._flightRenderScale = this._tierFlightScale(tier);
    this._flightScaleByHand = false;
    this._holdRenderScale = this._tierHoldScale(tier);
    this._applyEffectiveQuality();
    this._settleFarCopy();
  },

  /** Stay at the tier last set, where it was only being tried. */
  keepTier() {
    this._tryingTier = false;
    this._settleFarCopy();
  },

  setRenderScale(scale) {
    renderTargetSize([1, 1], scale);   // validates, throws on a bad value
    this._flightRenderScale = Number(scale);
    this._flightScaleByHand = true;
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

  /** Samples a held view settles at, which is a property of the tier. */
  get parkedAccumFrames() {
    // In live hold mode the point is to LOOK like flight, and flight is
    // one sample a frame, not a converged average — accumulating further
    // would drop the resolution but then settle into a clean still anyway,
    // which is not what Live shows. Converge at that one; the
    // loop still sleeps, holding a frame that looks like the one you fly on.
    if (this._holdMode === "live") return 1;
    return this.parkedSppOverride
      ?? K.QUALITY_PRESETS[this.qualityTier].parkedFrames;
  },
};
