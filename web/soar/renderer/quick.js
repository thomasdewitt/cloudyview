// Renderer methods (quick). Which march makes the frame's sample. A witness
// screen is witness's march with its light: witness's own (witness.js), or
// glimpse's by day, lit without photons (quickscreen.js) and held here. Where
// neither is, glimpse's own march draws (raymarch.wgsl): over the night city,
// where a field has a nest, and in ice detection's false colour.

"use strict";

import { QuickScreen } from "../quickscreen.js";
import { witnessProblem } from "../witnessscreen.js";

export const quick = {
  /** The screen that makes the frame's sample, witness's or glimpse's by day;
   *  null where glimpse's own march does. */
  get screen() {
    if (this.witnessActive) return this.witness;
    return this.iceModeActive ? null : this.quick;
  },

  /** Whether glimpse draws this scene by day as witness does, from a quick
   *  light. */
  get glimpseIsQuick() { return witnessProblem(this.scene) === null; },

  /** Whether glimpse has what it draws with: its quick light by day, else its
   *  stored sun shadows. */
  get glimpseReady() {
    return this.glimpseIsQuick ? this.quick !== null : this.lightCacheHeld;
  },

  /**
   * Make glimpse's quick light for `view`'s sun, haze and ice crystals, the
   * field tiled as it is, and hold it; the scene's ice must have been read where it has any.
   * `floor` is what is drawn below the field, `sharing` whether frames are
   * drawn meanwhile. onProgress(share); what it throws ends the making.
   */
  async lightGlimpse(view, { floor, sharing = false, onProgress = null }) {
    for (;;) {
      const { periodic } = this;
      const screen = await QuickScreen.create(this.device, this.scene, view, {
        periodic, floor, sharing, onProgress });
      await this.prepareScreen(screen);
      if (this._destroyed) {
        screen.destroy();
        return;
      }
      if (this.periodic === periodic) {
        this.setQuick(screen);
        return;
      }
      screen.destroy();
    }
  },

  /** Hold `screen` (null: none) as glimpse's by day, giving back the one held
   *  before. */
  setQuick(screen) {
    this._changeMarch(() => {
      this.quick?.destroy();
      this.quick = screen;
      if (!screen) return;
      screen.onLight = (err) => this.onGlimpseLight?.(err);
      screen.setSettings(this._holdLadder[this._holdRung].witness,
                         { fillGrid: !this._witnessGridHeld });
    });
  },

  /**
   * Another march may draw after `change`, or the same one another light: the
   * tier's sampling is put in force for it, and the average begins again. The
   * tier's render scale is each march's own: a scale that was the tier's goes
   * over to the other's, and one set by hand stays.
   */
  _changeMarch(change) {
    const tiers = this._flightRenderScale === this._tierFlightScale(this.qualityTier);
    change();
    if (tiers) this._flightRenderScale = this._tierFlightScale(this.qualityTier);
    this._applyEffectiveQuality();
    this._resetAccumulation();
  },

  /** glimpse's quick light made again for the field as it tiles now, the one
   *  held drawing meanwhile, tiled as it was. */
  _retile() {
    const held = this.quick;
    if (!held || held.periodic === this.periodic || this._retiling) return;
    this._retiling = this.lightGlimpse(held.asked, { floor: held.floor, sharing: true }).then(
      () => this.onGlimpseLight?.(null),
      (err) => { if (!this._destroyed) this.onGlimpseLight?.(err); })
      .finally(() => {
        this._retiling = null;
        this._retile();
      });
  },

  /** Whether the frames share the card with the making of what they are drawn
   *  with. */
  get cardShared() {
    return Boolean(this.screen?.gridFilling || this.screen?.seaFilling || this._retiling);
  },

  /** Whether the light drawn with is `view`'s, in the field as it tiles, with
   *  nothing of it still in the making. */
  litFor(view) {
    if (this._retiling) return false;
    return this.screen ? this.screen.litFor(view) : !this.lightBakePending;
  },

  /** Settled once the light drawn with is `view`'s, in the field as it tiles:
   *  a still or a video waits for it before it is metered or drawn. */
  async lightReady(view) {
    while (this._retiling) await this._retiling;
    if (this.screen) await this.screen.lightFor(view);
    else await this.finishLightBake();
  },
};
