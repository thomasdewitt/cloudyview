// Renderer methods (holding). A held view's climb from the tier's flight
// sampling to the finest it can afford: the ladder's rungs, when the next is
// taken, and when the picture is settled.

"use strict";

import * as K from "../constants.js";

export const holding = {
  /**
   * Build the rungs this tier can climb while the view is held, one
   * refinement each: { scale, witness (the march's settings), cloudStride,
   * costRatio }.
   *
   * Rung 0 is the flight configuration: the tier's own march at whatever
   * render scale is in force, which is the tier's unless the Quality panel's
   * slider has overridden it. Then the same march at the tier's stepping
   * stones and at the scale the view is held at, the hold scale or the
   * flight's where that is finer, over the night city with a ray through the
   * clouds for every pixel. At that scale the march a held view ends on
   * (K.WITNESS_HELD: High's steps, the same at every distance), the sea still
   * read from its table, by way of the same with a short distance step
   * (K.WITNESS_HELD_LOD_DEGREES) where the tier flew with a longer one; and
   * then, where there is a sea, real facets on it. So a card that cannot
   * afford the last settles as sharp as was asked for, and every tier that can
   * ends on the real picture, High and one held no sharper than it flew too.
   * All on the tier's own grid: a held view is not worth filling it again for.
   * A rung is priced at the most its march can cost over the one below, as the
   * auto tier's climbs are. A hand-set scale of either kind only drops the
   * rungs that would not be finer.
   */
  _buildHoldLadder() {
    const preset = K.QUALITY_PRESETS[this.qualityTier];
    const own = preset.witness;
    const { city } = this.scene;
    const flight = this._flightRenderScale;
    const flown = !city ? 0 : this._cityScales ? preset.cityCloudStride : 1;
    const scale = Math.max(flight, this._holdRenderScale);
    const held = { ...K.WITNESS_HELD, grid: own.grid };
    const steps = [
      ...preset.holdRungs.filter((s) => s > flight && s < scale)
        .map((s) => ({ scale: s, witness: own })),
      ...(scale > flight || flown > 1 ? [{ scale, witness: own }] : []),
      ...(own.lodDegrees > K.WITNESS_HELD_LOD_DEGREES
        ? [{ scale, witness: { ...held, sea: own.sea,
                               lodDegrees: K.WITNESS_HELD_LOD_DEGREES } }] : []),
      { scale, witness: { ...held, sea: own.sea } },
      ...(city ? [] : [{ scale, witness: held }]),
    ];
    this._holdLadder = [{ scale: flight, witness: own, cloudStride: flown, costRatio: 1.0 }];
    for (const at of steps) {
      const below = this._holdLadder.at(-1);
      this._holdLadder.push({
        ...at, cloudStride: city ? 1 : 0,
        // Over a flight that marches one cloud in stride squared this one
        // marches them all: they are about half of such a flight's frame.
        costRatio: K.witnessCostAtMost(below, at)
          * (below.cloudStride > 1 ? (1 + below.cloudStride ** 2) / 2 : 1) });
    }
    this._holdRung = 0;
    this._holdCapped = false;
  },

  /** Put the current rung's numbers in force, restarting accumulation if they moved. */
  _applyRung() {
    const rung = this._holdLadder[this._holdRung];
    const changed = rung.scale !== this.renderScale
      || rung.cloudStride !== this._rungCloudStride;
    this.renderScale = rung.scale;
    this._rungCloudStride = rung.cloudStride;
    let marchMoved = false;
    for (const screen of [this.witness, this.quick]) {
      const moved = screen?.setSettings(rung.witness, { fillGrid: !this._witnessGridHeld });
      if (moved && screen === this.screen) marchMoved = true;
    }
    this._watchWitnessGrid();
    // A new rung is the same view sampled differently: the count starts
    // again, and a reprojected history is kept to begin from.
    if (changed || marchMoved) {
      this._resetAccumulation({ keepHistory: true });
    }
  },

  /**
   * One live frame's worth of hold progress. The live loop calls this and
   * nothing else does — the offline capture paths drive drawFrame directly
   * and must never climb, because their output has to be reproducible.
   *
   * Climbing throws away the rung below rather than upscaling it into the new
   * accumulator. That is a deliberate choice and it is safe: the first frame
   * after a reset is drawn unjittered (subpixel = false, see
   * _accumulationPlan), which is a clean, complete image — the same frame the
   * view already shows every time a turn ends. So the switch reads as
   * coarse-then-sharp, never as a flash or a black frame. Seeding the new
   * accumulator from the old one would need a second, non-dithering upscale
   * pipeline and a reordering of _targetsFor's destroy-then-create, for a
   * transition that is already not visible as a regression.
   *
   * `lastMarchMs` is how long the previous marched frame took. The climb is
   * gated on it: a rung is only taken when the rung below it, measured,
   * predicts the new one will land inside HOLD_MAX_FRAME_MS. Nothing is ever
   * rendered at a cost that has not been justified from below — the same
   * invariant the startup tier probe runs on, and for the same reason.
   */
  holdTick(lastMarchMs = null) {
    if (this._holdMode === "live") return;   // what you flew on is what you keep
    if (this._cameraMoving || this._holdCapped) return;
    if (this._holdRung >= this._holdLadder.length - 1) return;
    if (this._accumCount < K.HOLD_RUNG_FRAMES) return;
    const next = this._holdLadder[this._holdRung + 1];
    if (lastMarchMs === null) return;     // no measurement yet: not next frame's problem
    if (lastMarchMs * next.costRatio > K.HOLD_MAX_FRAME_MS) {
      // This machine cannot afford the rest of the ladder. Stop here and let
      // the view converge where it stands rather than never converging (and
      // so never sleeping) on exactly the hardware that most needs the sleep.
      // A one-off stall can trip this spuriously; the cost is a still that
      // settles a rung low, and it clears the moment the camera moves again.
      this._holdCapped = true;
      return;
    }
    this._holdRung += 1;
    this._applyRung();
  },

  /** Which rung is in force, and how many there are. For the stats readout. */
  get holdRung() { return this._holdRung; },

  get holdRungCount() { return this._holdLadder.length; },

  /** True when the ladder stopped short because the next rung was too dear. */
  get holdCapped() { return this._holdCapped; },

  /**
   * The view is settled: as high up the ladder as this machine will go, no
   * motion blend left in the buffer, and enough samples that another march
   * would change nothing anyone can see. This is the live loop's signal to
   * stop marching.
   */
  get converged() {
    const atTop = this._holdMode === "live"
      || this._holdRung === this._holdLadder.length - 1
      || this._holdCapped;
    return !this._cameraMoving && atTop && !this._accumMotion
      && this._accumCount >= this.parkedAccumFrames;
  },

  get holdMode() { return this._holdMode; },

  /**
   * Live or still. Switching to live drops straight back to the flight rung —
   * the point of the mode is that nothing above it is ever rendered, and that
   * has to include the rung already in force when the switch is made.
   */
  setHoldMode(mode) {
    if (!K.HOLD_MODES.includes(mode)) {
      throw new Error(`unknown hold mode '${mode}'.`);
    }
    if (mode === this._holdMode) return;
    this._holdMode = mode;
    if (mode === "live") {
      this._holdRung = 0;
      this._holdCapped = false;
      this._applyRung();
      // Explicit, not only via _applyRung's changed-check: on a tier whose
      // flight and hold configurations coincide (High) the rung numbers
      // do not move, and without this the converged still would survive into
      // a mode whose whole point is the un-converged flight look.
      this._resetAccumulation();
    }
  },
};
