// Viewer methods (exposure). Exposure by hand, and the auto-exposure loop.

"use strict";

import * as K from "../constants.js";

export const exposure = {
  /**
   * The automatic exposure on or off (constants.js AUTO_EXPOSURE_*). On, the
   * meter drives `exposure` (see _aeTick); off, it stays wherever the meter
   * left it, as on a camera, and is the hand's.
   */
  setAutoExposure(on, { byHand = true } = {}) {
    if (byHand) this._byHand.add("autoExposure");
    this.autoExposure = Boolean(on);
    this._aeSettled = false;
    if (this.autoExposure) this._wake("auto exposure");
  },

  /** The hand slider. Moving it is choosing manual, as on a camera body. */
  setExposure(exposure) {
    const [lo, hi] = K.EXPOSURE_LIMITS;
    if (!(exposure >= lo && exposure <= hi)) {
      throw new Error(`exposure must be in [${lo}, ${hi}]; got ${exposure}.`);
    }
    if (this.autoExposure) this.setAutoExposure(false);
    this.exposure = exposure;
    this.renderer.resetAccumulation();
    this._wake("exposure");
  },

  /**
   * One step of the automatic exposure a frame: the view is metered, where the
   * last reading is back, and the exposure glides toward what it says. Skipped
   * while the startup probe is timing frames (its queue drains must not measure
   * meter work); captures never reach here, since _frame short-circuits on
   * them.
   */
  _aeTick(outputSize) {
    if (!this.autoExposure || this._probe) return;
    if (this.scene.city) {
      this._aeToward(K.DEFAULT_EXPOSURE);
      return;
    }
    const renderer = this.renderer;
    renderer.meterExposure(outputSize, this._viewKwargs()).then((target) => {
      // A measurement of a renderer since replaced (another field loaded
      // while it was in flight) says nothing about this one's exposure.
      if (target !== null && !this._disposed && this.autoExposure
          && this.renderer === renderer) this._aeToward(target);
    }).catch((err) => {
      // A readback abandoned because its renderer was torn down (a field
      // change, leaving the viewer) is not a failure of anything live.
      // Anything else is, and stops rendering as loudly as a draw would.
      if (!this._disposed && this.renderer === renderer) this._failRendering(err);
    });
  },

  /**
   * Glide toward `target`, by a fixed time constant over MEASURED elapsed
   * time, so the feel does not depend on the frame rate. It stops inside the
   * stop band and does not go on until the target leaves the (wider) start
   * band: every exposure step restarts a parked view's accumulation, so
   * without the hysteresis it would chase metering noise forever instead of
   * converging.
   */
  _aeToward(target) {
    const err = Math.abs(Math.log2(target / this.exposure));
    if (this._aeSettled) {
      if (err < K.AUTO_EXPOSURE_DEADBAND_START_LOG2) return;
      this._aeSettled = false;
    } else if (err < K.AUTO_EXPOSURE_DEADBAND_STOP_LOG2) {
      this._aeSettled = true;
      return;
    }
    // Elapsed time is measured between APPLIED steps — readbacks can
    // skip frames under load, and the glide should not slow with them.
    const now = performance.now();
    const elapsedS = Math.min(
      0.25, Math.max(0.001, (now - (this._aeLastApplyMs ?? now - 16.7)) / 1000));
    this._aeLastApplyMs = now;
    const alpha = 1 - Math.exp(-elapsedS / K.AUTO_EXPOSURE_TIME_CONSTANT_S);
    this.exposure *= Math.pow(target / this.exposure, alpha);
    this.ui?.refreshExposure?.(this.exposure);
    // The new exposure reaches the shader through _viewKwargs on the
    // next frame; it is in the scene key, so accumulation restarts by
    // itself. A sleeping loop needs the nudge.
    this._wake("auto exposure");
  },
};
