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
   * right in either case.
   */
  _buildHoldLadder() {
    const preset = K.QUALITY_PRESETS[this.qualityTier];
    const rungs = [{
      scale: this._flightRenderScale,
      stepFactor: preset.stepFactor,
      lightStepFactor: preset.lightStepFactor,
      witness: preset.witness,
      costRatio: 1.0,
      // The rung above marches every cloud the flight marches one in stride
      // squared of (cloudStride). At the tiers that skip any, the clouds are
      // then about half of a flight frame.
      cloudsNext: !this.witnessActive && this.scene.city && this.reproject.on
          && preset.cityCloudStride > 1
        ? (1 + preset.cityCloudStride ** 2) / 2 : 1,
    }];
    const steps = [
      // Stepping stones only count while they are on the way. Dragging the
      // hold slider down to (or below) the flight scale must collapse the
      // ladder, and it would not if an intermediate rung were still allowed
      // to climb past the destination.
      ...preset.holdRungs.filter((step) => step.scale < this._holdRenderScale),
      // Under witness's march, where the tier flies with a distance step (lodDegrees)
      // that the top rung drops: the hold scale at the tier's own sampling,
      // whatever the hold scale is set to. The top rung then only drops the
      // step, which may cost many times the stone at the same scale, and a
      // card that cannot afford it settles on the stone, as sharp as was
      // asked for. Without the stone the top rung would sharpen and drop
      // the step at once, and be refused on every card.
      ...(this.screen && this._holdRenderScale > this._flightRenderScale
          && preset.witness.lodDegrees > K.QUALITY_PRESETS.high.witness.lodDegrees
        ? [{ scale: this._holdRenderScale, sampling: this.qualityTier }] : []),
      // The top rung is the hold scale, sampled like High: whatever tier flew
      // you here, a settled picture is stepped and lit the same. A hold scale
      // at or below the flight scale simply drops it, which collapses the
      // ladder to "hold just accumulates" — the honest reading of asking for
      // a still no sharper than the flight.
      { scale: this._holdRenderScale, sampling: "high" },
      // Under witness's march the flight reads the sea's reflection from a table, and
      // a held view ends on real facets, in a rung of its own: at High too,
      // and with a hold scale no finer than the flight's, where nothing else
      // is left to refine.
      ...(this.screen ? [this._holdRenderScale > this._flightRenderScale
        ? { scale: this._holdRenderScale, sampling: "high", facets: true }
        : { scale: this._flightRenderScale, sampling: this.qualityTier,
            facets: true }] : []),
    ];
    for (const step of steps) {
      const below = rungs[rungs.length - 1];
      const sampling = K.QUALITY_PRESETS[step.sampling];
      if (!sampling) {
        throw new Error(
          `hold ladder for '${this.qualityTier}' names an unknown sampling ` +
          `tier '${step.sampling}'.`);
      }
      // witness's march at the rung's sampling, on the tier's own grid: a
      // held view is not worth filling the grid again for.
      const witness = { ...sampling.witness, grid: preset.witness.grid };
      if (step.facets) witness.sea = K.WITNESS_HELD.sea;
      // A rung is sharper than the one below it, or under witness as sharp
      // with a shorter distance step, or with real facets where the one below
      // has the table's.
      const finer = this.screen && step.scale === below.scale
        && ((this._holdRenderScale > this._flightRenderScale
             && witness.lodDegrees < below.witness.lodDegrees)
            || (step.facets && below.witness.sea !== witness.sea));
      if (!(step.scale > below.scale || finer)) continue;
      rungs.push({
        scale: step.scale,
        stepFactor: sampling.stepFactor,
        lightStepFactor: sampling.lightStepFactor,
        witness,
        // What this rung is expected to cost relative to the one below it.
        // Pixels go as the square of the scale. The view march takes a step
        // every stepFactor voxels, so halving the step factor doubles the
        // steps. Where the tier marches to the sun (Max), the light march
        // does the same and is about a third of the frame, hence the
        // third/two-thirds split. Where the sun is read from the cache
        // (every other tier) the light step is not in a cloud sample's cost
        // at all, and charging for it priced Low's climb at 6.5 times its
        // flight frame and Minimal's at 13, which a slow machine then could
        // not afford. Crude, and deliberately so: it is a gate, not a
        // model, and it only has to be right to within the factor of safety
        // in HOLD_MAX_FRAME_MS.
        // Under witness's the most that march can cost, as the auto tier has it.
        costRatio: this.screen
          ? K.witnessCostAtMost(below, { scale: step.scale, witness })
          : (below.cloudsNext ?? 1) * (step.scale / below.scale) ** 2
            * (preset.lightCache
               ? below.stepFactor / sampling.stepFactor
               : (2 / 3) * (below.stepFactor / sampling.stepFactor)
                 + (1 / 3) * (below.lightStepFactor
                              / sampling.lightStepFactor)),
      });
    }
    this._holdLadder = rungs;
    this._holdRung = 0;
    this._holdCapped = false;
  },

  /** Put the current rung's numbers in force, restarting accumulation if they moved. */
  _applyRung() {
    const rung = this._holdLadder[this._holdRung];
    const changed = rung.scale !== this.renderScale
      || rung.stepFactor !== this.stepFactor
      || rung.lightStepFactor !== this.lightStepFactor;
    this.renderScale = rung.scale;
    this.stepFactor = rung.stepFactor;
    this.lightStepFactor = rung.lightStepFactor;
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
      // flight and hold configurations coincide (High, Max) the rung numbers
      // do not move, and without this the converged still would survive into
      // a mode whose whole point is the un-converged flight look.
      this._resetAccumulation();
    }
  },
};
