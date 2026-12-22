// Viewer methods (settings). The look and quality setters the menu and the
// keys call: sun, tone map, haze, LOD, hold mode, tier, render scale, lens
// water, periodic domain.

"use strict";

import * as K from "../constants.js";
import { DAY_HAZE } from "../hazescale.js";
import { mod360, hazeFromEFoldingKm, HAZE_MIN } from "../spectral.js";

// Lens water's setting, per browser: default on. Storage can be missing or
// refuse (a private window); the setting then simply is not remembered.
const LENS_WATER_KEY = "soar.lensWater";
export function readLensWater() {
  try {
    return localStorage.getItem(LENS_WATER_KEY) !== "off";
  } catch {
    return true;
  }
}
function writeLensWater(on) {
  try {
    localStorage.setItem(LENS_WATER_KEY, on ? "on" : "off");
  } catch {
    // Not remembered; the switch still works for this session.
  }
}

export const settings = {
  setSun({ azimuth, elevation, zenith }) {
    const sun = { ...this.aimedSun };
    if (azimuth != null) sun.azimuth = mod360(azimuth);
    if (zenith != null) elevation = 90.0 - zenith;
    if (elevation != null) {
      sun.elevation = Math.min(
        90.0, Math.max(K.MIN_SUN_ELEVATION_DEG, elevation));
    }
    // witness is lit by its lighting's sun, which never moves under it: the
    // lighting screen keeps the sun chosen, and glimpse shows it
    // (viewer/sunscreen.js).
    if (this.renderer?.witnessActive) {
      this._aimSunScreen(sun);
      return;
    }
    this.sunAzimuth = sun.azimuth;
    this.sunElevation = sun.elevation;
    // By day glimpse's light follows the view, the one in hand drawn with
    // until the next is made (quickscreen.js). Where glimpse's own march
    // draws, its stored sun shadows are baked again, and the march goes to
    // the sun itself until they are, so dragging the sun is correct
    // throughout and merely slower. The texture is reused, so this never
    // re-risks the load-time memory probe.
    this.renderer.rebakeLightCache(this._viewKwargs());
    this._wake("sun");
  },

  setToneMapGamma(gamma) {
    const [lo, hi] = K.TONE_MAP_GAMMA_LIMITS;
    if (!(gamma >= lo && gamma <= hi)) {
      throw new Error(`tone_map_gamma must be in [${lo}, ${hi}]; got ${gamma}.`);
    }
    this.toneMapGamma = gamma;
    this.renderer.resetAccumulation();
    this._wake("tone-map gamma");
  },

  setToneMapWhitePoint(whitePoint) {
    const [lo, hi] = K.TONE_MAP_WHITE_POINT_LIMITS;
    if (!(whitePoint >= lo && whitePoint <= hi)) {
      throw new Error(
        `tone_map_white_point must be in [${lo}, ${hi}]; got ${whitePoint}.`);
    }
    this.toneMapWhitePoint = whitePoint;
    this.renderer.resetAccumulation();
    this._wake("tone-map white point");
  },

  setContrast(contrast) {
    const [lo, hi] = K.CONTRAST_LIMITS;
    if (!(contrast >= lo && contrast <= hi)) {
      throw new Error(`contrast must be in [${lo}, ${hi}]; got ${contrast}.`);
    }
    this.contrast = contrast;
    this.renderer.resetAccumulation();
    this._wake("contrast");
  },

  /**
   * How much aerosol is in the air, 0 to 1. Unlike the gamma above this is
   * not a display choice — it changes what the march computes, so the frames
   * already averaged are of a different sky and cannot be kept.
   */
  setHaze(haze, { byHand = true } = {}) {
    if (!(haze >= HAZE_MIN && haze <= K.HAZE_MAX)) {
      throw new Error(`haze must be in [${HAZE_MIN}, ${K.HAZE_MAX}]; got ${haze}.`);
    }
    if (byHand) this._byHand.add("haze");
    this.haze = haze;
    this.renderer.resetAccumulation();
    this._wake("haze");
  },

  /** Glimpse's haze by its distance at the ground (hazescale.js), held to
   *  what glimpse draws. */
  setHazeKm(km, options) {
    this.setHaze(Math.min(K.HAZE_MAX, Math.max(HAZE_MIN, hazeFromEFoldingKm(km))),
                 options);
  },

  /**
   * Whether that aerosol thins with height.
   *
   * Off is uniform haze — the sea-level extinction at every altitude, which
   * is unphysical and is the cheapest range lever in the renderer: an
   * exponential atmosphere at a 1.5 km scale height lets an upward ray leave
   * the haze without ever reaching the cutoff optical depth, so only the
   * range ceiling bounds it. Changes what the march computes, so the
   * accumulated frames are of a different sky and cannot be kept.
   */
  setHazeHeightDependent(on, { byHand = true } = {}) {
    if (byHand) this._byHand.add("hazeHeightDependent");
    this.hazeHeightDependent = Boolean(on);
    this.renderer.resetAccumulation();
    this._wake("haze profile");
  },

  /**
   * How coarsely the far field is stepped, as a multiple of the tuned angular
   * LOD. Cheap distance, and it degrades along the grain of the look.
   */
  setLodStrength(strength, { byHand = true } = {}) {
    const [lo, hi] = K.LOD_STRENGTH_LIMITS;
    if (!(strength >= lo && strength <= hi)) {
      throw new Error(`LOD strength must be in [${lo}, ${hi}]; got ${strength}.`);
    }
    if (byHand) this._byHand.add("lod");
    this.lodStrength = strength;
    this.renderer.resetAccumulation();
    this._wake("level of detail");
  },

  /**
   * Live or still: what a held view settles to. See HOLD_MODES.
   *
   * Held on the viewer as well as on the renderer, because there are windows
   * with no renderer in them: _releaseField nulls it, and the panels that go
   * up during a load — which group? which units? — drive this from the UI on
   * their way up; without a renderer that call would throw and turn a
   * three-group file into "Could not open this field". Remembering it here
   * rather than skipping the call means the mode survives the gap instead of
   * depending on an argument about which panels can be open while a field
   * loads.
   */
  setHoldMode(mode) {
    this._holdMode = mode;
    this.renderer?.setHoldMode(mode);
    this._wake("hold mode");
  },

  /** The mode a renderer built from now on should start in. */
  get holdMode() { return this._holdMode ?? K.DEFAULT_HOLD_MODE; },

  /**
   * The tier's own defaults for the three settings that have them, skipping
   * any the user has set by hand. Motion smoothing is carried across in
   * SMOOTHING units rather than alpha, so a tier change moves the floor
   * without moving where the slider sits.
   */
  _applyTierDefaults(tier) {
    if (!this._byHand.has("haze")) {
      this.setHaze(this.tierHaze(tier), { byHand: false });
    }
    if (!this._byHand.has("autoExposure")) {
      this.setAutoExposure(K.QUALITY_PRESETS[tier].autoExposure ?? false,
                           { byHand: false });
    }
    if (!this._byHand.has("lod")) {
      this.setLodStrength(
        K.tierLodStrength(tier, this.scene?.city), { byHand: false });
    }
    const smoothing = this._byHand.has("smoothing")
      ? this.motionSmoothing
      : K.QUALITY_PRESETS[tier].motionSmoothing;
    this.setMotionSmoothing(smoothing, { byHand: false });
  },

  /** The haze `tier` flies in where none is set by hand. By day one air at
   *  every tier, the one witness and behold have by default, so that nothing
   *  changes with the model or the machine; where glimpse's own march draws
   *  the tier's, as a thick haze is what lets that march end early. */
  tierHaze(tier, renderer = this.renderer) {
    return renderer.glimpseIsQuick ? DAY_HAZE : K.QUALITY_PRESETS[tier].haze;
  },

  /** Where the motion-smoothing slider sits, in its own units. */
  get motionSmoothing() {
    return K.motionSmoothingForAlpha(
      this.renderer.motionBlendAlpha, this.renderer.qualityTier);
  },

  /**
   * The Quality panel's Auto button: hand the choice back to measurement
   * after a manual pick ended it. Re-runs the startup probe's walk from the
   * floor rather than trusting the hand-picked tier — the probe is the only
   * mechanism that can move DOWN (the governor climbs), and its walk is the
   * one path already proven never to render an unaffordable frame.
   */
  enableAutoTier() {
    if (this._autoTier && !this.qualityCustom) return;
    this._autoTier = true;
    this._resetQualityOverrides();
    this._applyTierDefaults(this.qualityTier ?? K.DEFAULT_QUALITY_TIER);
    this._beginAutoTier();
    this._wake("auto tier");
  },

  /**
   * The Quality panel's tier buttons. Choosing by hand ends the automatic
   * choice for the session — including on the next field loaded, because
   * having the app overrule a deliberate choice a minute later is worse than
   * carrying a stale one.
   */
  setQualityTier(tier) {
    this._tierChosen = tier;
    this._autoTier = false;
    this._probe = null;
    this._governor = null;
    clearTimeout(this._confirmTimer);
    this._confirmTimer = null;
    this.qualityTier = tier;
    this._resetQualityOverrides();
    this.renderer.setQualityTier(tier);
    this._applyTierDefaults(tier);
    this._wake("quality tier");
  },

  /** The tier chosen by hand, as far as the renderer now drawing has it:
   *  under Max witness's glimpse draws at High, and witness at Max again. */
  _keepTierChosen() {
    const tier = K.tierFor(this.renderer.rendererKind, this._tierChosen);
    if (tier === this.qualityTier) return;
    this.qualityTier = tier;
    this.renderer.setQualityTier(tier);
    this._applyTierDefaults(tier);
  },

  /**
   * Clicking a preset (or Auto) means the preset, whole: every Advanced
   * setting returns to its default — the per-tier ones through
   * _applyTierDefaults after the byHand marks are cleared here, the global
   * ones directly — and the Custom chip goes away.
   */
  _resetQualityOverrides() {
    this._byHand.clear();
    const r = this.renderer;
    r.parkedSppOverride = null;
    this.setToneMapGamma(K.DEFAULT_TONE_MAP_GAMMA);
    this.setToneMapWhitePoint(K.DEFAULT_TONE_MAP_WHITE_POINT);
    this.setContrast(K.DEFAULT_CONTRAST);
    this.setHazeHeightDependent(K.DEFAULT_HAZE_HEIGHT_DEPENDENT);
    // Directly, not through setExposure — that setter reads a drag on the
    // slider and turns auto-exposure off, which the tier default about to be
    // applied may immediately turn back on.
    this.exposure = K.DEFAULT_EXPOSURE;
    this.qualityCustom = false;
  },

  /** Any hand-change in the Advanced panel lands here. */
  markQualityCustom() {
    this.qualityCustom = true;
  },

  get parkedSpp() {
    return this.renderer.parkedSppOverride
      ?? K.QUALITY_PRESETS[this.renderer.qualityTier].parkedFrames;
  },

  setParkedSpp(spp) {
    this.renderer.parkedSppOverride = spp;
    this._marchPending = true;
    this._wake("parked spp");
  },

  /** The Quality panel's render-scale sliders, by hand: what the march runs
   *  at while the camera moves, and what a held view climbs to. */
  setRenderScale(scale) {
    this.renderer.setRenderScale(scale);
    this._wake("render scale");
  },

  setHoldRenderScale(scale) {
    this.renderer.setHoldRenderScale(scale);
    this._wake("hold render scale");
  },

  /**
   * The Quality panel's motion-smoothing slider, in smoothing units: 0 is
   * none, 1 is as deep as this tier allows. The renderer still holds an
   * alpha, which runs the other way — see motionAlphaForSmoothing. With the
   * reprojected history on, the same slider, once moved by hand, is how
   * long that history is believed (REPROJECT_LIFETIME_MAX_S at 1); until
   * then every tier's is REPROJECT_LIFETIME_S.
   */
  setMotionSmoothing(smoothing, { byHand = true } = {}) {
    if (byHand) this._byHand.add("smoothing");
    this.renderer.motionBlendAlpha = K.motionAlphaForSmoothing(
      smoothing, this.renderer.qualityTier);
    this.renderer.reproject.lifetimeS = this._byHand.has("smoothing")
      ? Math.max(0, Math.min(1, Number(smoothing))) * K.REPROJECT_LIFETIME_MAX_S
      : K.REPROJECT_LIFETIME_S;
    this._wake("motion smoothing");
  },

  /** The field-of-view slider, which is a camera change like any other. */
  setFov(fov) {
    this.camera.setFov(fov);
    this._wake("field of view");
  },

  /** Lens water on or off; off dries the lens at once. */
  setLensWater(on) {
    this.lensWater = Boolean(on);
    writeLensWater(this.lensWater);
    if (!this.lensWater) this.renderer?.resetLens();
    // Switched on while parked in cloud, the lens has wetting to do before
    // any read-back can say so: keep the loop up until one does.
    else if (this.renderer) this.renderer.lensSettled = false;
    this._wake("lens water");
  },

  /**
   * The menu's tiling switch. Under witness the other tiling is another
   * lighting, so the sun screen opens with the field tiled the other way,
   * to compute it (Cancel puts the tiling back). Returns whether the sun
   * screen took the switch over: its panel is then up.
   */
  togglePeriodic() {
    if (this.renderer.witnessActive) {
      this.openSunScreen({ periodic: !this.renderer.periodic });
      return true;
    }
    this._setPeriodic(!this.renderer.periodic);
    this.ui.say(`Periodic domain ${this.renderer.periodic ? "on" : "off"}.`);
    return false;
  },

  /** Wrap the field laterally, or stop wrapping it: renderer and camera. */
  _setPeriodic(on) {
    this.renderer.setPeriodic(on);
    this.camera.periodic = this.renderer.periodic;
    this.camera.constrain();
    // The baked sun-tau cache marched its shadows under the OLD wrap: baked
    // non-periodic, the sun ray tapers into zero at the domain wall, and
    // reading that cache in a periodic fly paints a lighting seam on every
    // lateral face. Same recovery as setSun: live march while the fresh
    // bake lands. (The renderer sees to glimpse's light by day.)
    this.renderer.rebakeLightCache(this._viewKwargs());
    this._wake("periodic");
  },
};
