// Renderer methods (quick). Which light the frame's sample is drawn in. A
// screen is witness's march with its light: witness's own (witness.js), or
// glimpse's, made without photons (quickscreen.js) and held here.

"use strict";

import { QuickScreen } from "../quickscreen.js";
import { NOT_WANTED } from "../witnessscreen.js";

export const quick = {
  /** The screen that makes the frame's sample, witness's or glimpse's. */
  get screen() { return this.witnessActive ? this.witness : this.quick; },

  /**
   * Make glimpse's quick light for `view`'s sun, haze and ice crystals, the
   * field tiled as it is, and hold it; the scene's ice must have been read
   * where it has any. `floor` is what is drawn below the field, `sharing`
   * whether frames are drawn meanwhile. onProgress(share); what it throws ends
   * the making, and so does the end of this renderer, quietly.
   */
  async lightGlimpse(view, { floor, sharing = false, onProgress = null }) {
    for (;;) {
      const { periodic, scene, scene: { nest } } = this;
      const going = (share) => {
        if (this._destroyed) throw NOT_WANTED;
        onProgress?.(share);
      };
      let screen;
      try {
        screen = await scene.readBy(QuickScreen.create(this.device, scene, view, {
          periodic, floor, sharing, onProgress: going }));
      } catch (err) {
        if (err === NOT_WANTED) return;
        throw err;
      }
      await this.prepareScreen(screen);
      if (this._destroyed) {
        screen.destroy();
        return;
      }
      if (this.periodic === periodic && this.scene.nest === nest) {
        this.setQuick(screen);
        return;
      }
      screen.destroy();
    }
  },

  /** Hold `screen` (null: none) as glimpse's, giving back the one held before. */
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

  /** Another march may draw after `change`, or the same one another light: the
   *  tier's sampling is put in force for it, and the average begins again. */
  _changeMarch(change) {
    change();
    this._applyEffectiveQuality();
    this._resetAccumulation();
  },

  /** Whether glimpse's light in hand is of the field as it is now. */
  get quickFits() {
    const { quick } = this;
    return !quick || (quick.periodic === this.periodic
                      && quick.field.nest === this.scene.nest);
  },

  /** glimpse's quick light made again for the field as it is now, tiled or
   *  not and with its nest or without, the one held drawing meanwhile as it
   *  was; settled once that is done. */
  async refit() {
    while (this._refitting) await this._refitting;
    if (this.quickFits) return;
    const held = this.quick;
    this._refitting = this.lightGlimpse(held.asked, { floor: held.floor, sharing: true }).then(
      () => this.onGlimpseLight?.(null),
      (err) => { if (!this._destroyed) this.onGlimpseLight?.(err); })
      .finally(() => { this._refitting = null; });
    await this._refitting;
  },

  /** Whether the frames share the card with the making of what they are drawn
   *  with. */
  get cardShared() {
    return Boolean(this.screen?.gridFilling || this.screen?.seaFilling || this._refitting);
  },

  /** Whether the light drawn with is `view`'s, in the field as it is, with
   *  nothing of it still in the making. */
  litFor(view) {
    return !this._refitting && this.quickFits && Boolean(this.screen?.litFor(view));
  },

  /** Settled once the light drawn with is `view`'s, in the field as it is: a
   *  still or a video waits for it before it is metered or drawn. */
  async lightReady(view) {
    while (this._refitting) await this._refitting;
    if (!this.quickFits) {
      throw new Error("glimpse's light for the field as it is could not be made");
    }
    await this.screen.lightFor(view);
  },
};
