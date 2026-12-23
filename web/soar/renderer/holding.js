// Renderer methods (holding). A held view's climb from the tier's flight
// sampling to the finest it can afford: the ladder's rungs, when the next is
// taken, and when the picture is settled.

"use strict";

import * as K from "../constants.js";

export const holding = {
  /**
   * Build the rungs this tier can climb while the view is held.
   *
   * Rung 0 is the flight configuration — the tier's own sampling at whatever
   * render scale is in force, which is the preset's unless the Quality
   * panel's slider has overridden it. Above it come the tier's holdRungs'
   * stepping stones and then the hold scale itself, minus any that would not
   * actually be an improvement on the rung below. That last rule is what
   * makes both hand-set scales behave: raise the flight scale to the hold
   * scale, or lower the hold scale to the flight scale, and the ladder
   * collapses to a single rung — "hold just accumulates", which is exactly
   * right in either case. Under witness the last rungs refine more than the
   * scale and stay (_witnessRungs).
   */
  _buildHoldLadder() {
    const preset = K.QUALITY_PRESETS[this.qualityTier];
    this._holdLadder = this.screen ? this._witnessRungs(preset)
                                   : this._glimpseRungs(preset);
    this._holdRung = 0;
    this._holdCapped = false;
  },

  /**
   * Witness's rungs, one refinement each: the tier's own march at its
   * stepping stones and then at the scale it is held at, the hold scale or
   * the flight's where that is finer; at that scale the march a held view
   * ends on (K.WITNESS_HELD: High's steps, the same at every distance), the
   * sea still read from its table, by way of the same with a short distance
   * step (K.WITNESS_HELD_LOD_DEGREES) where the tier flew with a longer one;
   * and then real facets on the sea. So a card that cannot afford the last
   * settles as sharp as was asked for, and
   * every tier that can ends on the real picture, High and one held no
   * sharper than it flew too. All on the tier's own grid: a held view is not
   * worth filling it again for. A rung is priced at the most its march can
   * cost over the one below, as the auto tier's climbs are.
   */
  _witnessRungs(preset) {
    const own = preset.witness;
    const flight = this._flightRenderScale;
    const scale = Math.max(flight, this._holdRenderScale);
    const held = { ...K.WITNESS_HELD, grid: own.grid };
    const steps = [
      ...preset.holdRungs.filter((s) => s.scale > flight && s.scale < scale)
        .map((s) => ({ scale: s.scale, witness: own })),
      ...(scale > flight ? [{ scale, witness: own }] : []),
      ...(own.lodDegrees > K.WITNESS_HELD_LOD_DEGREES
        ? [{ scale, witness: { ...held, sea: own.sea,
                               lodDegrees: K.WITNESS_HELD_LOD_DEGREES } }] : []),
      { scale, witness: { ...held, sea: own.sea } },
      { scale, witness: held },
    ];
    const rung = (at, costRatio) => ({
      ...at, stepFactor: preset.stepFactor, lightStepFactor: preset.lightStepFactor,
      cloudStride: 0, costRatio });
    const rungs = [rung({ scale: flight, witness: own }, 1.0)];
    for (const at of steps) {
      rungs.push(rung(at, K.witnessCostAtMost(rungs.at(-1), at)));
    }
    return rungs;
  },

  /** Glimpse's. Each carries the tier's witness march, which a lighting held
   *  while glimpse draws keeps its grid by. */
  _glimpseRungs(preset) {
    const { witness } = preset;
    const flight = this._flightRenderScale;
    const cloudStride = this.scene.city && this.reproject.on ? preset.cityCloudStride : 0;
    const rungs = [{
      scale: flight,
      stepFactor: preset.stepFactor,
      lightStepFactor: preset.lightStepFactor,
      witness, cloudStride, costRatio: 1.0,
    }];
    const steps = [
      // Stepping stones only count while they are on the way. Dragging the
      // hold slider down to (or below) the flight scale must collapse the
      // ladder, and it would not if an intermediate rung were still allowed
      // to climb past the destination.
      ...preset.holdRungs.filter((step) => step.scale < this._holdRenderScale),
      // The top rung is the hold scale, sampled like High: whatever tier flew
      // you here, a settled picture is stepped and lit the same. A hold scale
      // at or below the flight scale simply drops it, which collapses the
      // ladder to "hold just accumulates" — the honest reading of asking for
      // a still no sharper than the flight. Not where the flight skips
      // clouds: a held view marches them all, at the flight's scale then.
      { scale: cloudStride ? Math.max(flight, this._holdRenderScale)
                           : this._holdRenderScale, sampling: "high" },
    ];
    for (const step of steps) {
      const below = rungs[rungs.length - 1];
      const sampling = K.QUALITY_PRESETS[step.sampling];
      if (!sampling) {
        throw new Error(
          `hold ladder for '${this.qualityTier}' names an unknown sampling ` +
          `tier '${step.sampling}'.`);
      }
      const finer = step.scale > below.scale
        || (step.scale === below.scale && below.cloudStride > 0);
      if (!finer) continue;
      rungs.push({
        scale: step.scale,
        stepFactor: sampling.stepFactor,
        lightStepFactor: sampling.lightStepFactor,
        witness, cloudStride: 0,
        // What this rung is expected to cost relative to the one below it.
        // Pixels go as the square of the scale. The view march takes a step
        // every stepFactor voxels, so halving the step factor doubles the
        // steps. The sun is read from the cache, so the light step is not in
        // a cloud sample's cost at all, and charging for it priced Low's
        // climb at 6.5 times its flight frame and Minimal's at 13, which a
        // slow machine then could not afford. Crude, and deliberately so: it
        // is a gate, not a model, and it only has to be right to within the
        // factor of safety in HOLD_MAX_FRAME_MS. Over a flight that marches
        // one cloud in stride squared, this rung marches them all: they are
        // about half of such a flight's frame.
        costRatio: (below.cloudStride ? (1 + below.cloudStride ** 2) / 2 : 1)
          * (step.scale / below.scale) ** 2
          * below.stepFactor / sampling.stepFactor,
      });
    }
    return rungs;
  },

  /** Put the current rung's numbers in force, restarting accumulation if they moved. */
  _applyRung() {
    const rung = this._holdLadder[this._holdRung];
    const changed = rung.scale !== this.renderScale
      || rung.stepFactor !== this.stepFactor
      || rung.lightStepFactor !== this.lightStepFactor
      || rung.cloudStride !== this._rungCloudStride;
    this.renderScale = rung.scale;
    this.stepFactor = rung.stepFactor;
    this.lightStepFactor = rung.lightStepFactor;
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
