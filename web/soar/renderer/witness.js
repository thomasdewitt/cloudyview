// Renderer methods (witness). Which march makes the frame's sample, and
// witness's side of it: its lighting held, its grid, its pipelines and pass.

"use strict";

import * as K from "../constants.js";
import { GUIDE_FORMAT } from "../reproject.js";
import { SAMPLE_FORMAT, ACCUM_FORMAT } from "./formats.js";

export const witness = {
  /** "glimpse", or "witness" once a lighting is held and chosen. */
  get rendererKind() { return this._rendererKind; },

  get witnessActive() { return this._rendererKind === "witness"; },

  /**
   * Hold `screen`, a WitnessScreen of this scene, giving back the one held
   * before; null holds none, which only glimpse may do.
   */
  setWitness(screen) {
    if (screen === this.witness) return;
    if (screen && screen.scene !== this.scene) {
      throw new Error("this witness is another scene's");
    }
    if (!screen && this.witnessActive) {
      throw new Error("witness is drawing: switch to glimpse before letting " +
                      "its lighting go");
    }
    this.witness?.destroy();
    this.witness = screen;
    screen?.setSettings(this._holdLadder[this._holdRung].witness,
                        { fillGrid: !this._witnessGridHeld });
    this._watchWitnessGrid();
    if (this.witnessActive) this._resetAccumulation();
  },

  /** Whether witness's grid is held for a tier the app picked
   *  (setQualityTier's holdGrid). */
  get witnessGridHeld() { return this._witnessGridHeld; },

  /** Let witness's grid be filled for the tier flown, where it was held:
   *  the viewer's, once the camera is still. */
  releaseWitnessGrid() {
    if (!this._witnessGridHeld) return;
    this._witnessGridHeld = false;
    this.witness?.setSettings(this._holdLadder[this._holdRung].witness);
    this._watchWitnessGrid();
  },

  /** The grid rule of witness's march as the tier flies: what a witness
   *  screen made now is made with (WitnessScreen.create's `grid`). */
  get witnessGridRule() {
    return K.QUALITY_PRESETS[this.qualityTier].witness.grid;
  },

  /**
   * Where witness's grid of the depth toward the sun is being filled again
   * (a tier, or a still, asks this field for another), tell onWitnessGrid:
   * "slow" when it takes longer than WITNESS_GRID_SLOW_MS (the frames go
   * on with the grid they had), then "done" or "failed" (the old grid
   * stays). Once a fill.
   */
  _watchWitnessGrid() {
    const w = this.witness;
    const wanted = w?.grid.wanted ?? null;
    if (wanted === null || this._witnessGridWatched === w.gridReady) return;
    const run = w.gridReady;
    this._witnessGridWatched = run;
    const timer = setTimeout(
      () => this.onWitnessGrid?.({ state: "slow", divisor: wanted }),
      K.WITNESS_GRID_SLOW_MS);
    run.then(() => {
      clearTimeout(timer);
      this.onWitnessGrid?.({ state: "done", divisor: w.tauDivisor });
    }, (err) => {
      clearTimeout(timer);
      console.error(`soar: filling witness's grid: ${err?.message || err}`);
      this.onWitnessGrid?.({ state: "failed", divisor: wanted, error: err });
    });
  },

  /** Make the sample with `kind`'s march: "glimpse", or "witness" where a
   *  lighting is held for this scene as it tiles now. */
  setRendererKind(kind) {
    if (!K.RENDERERS.includes(kind)) {
      throw new Error(`unknown renderer '${kind}': ${K.RENDERERS.join(", ")}`);
    }
    if (kind === this._rendererKind) return;
    // Every glimpse march reads the cache's green, the cloud overhead: it
    // is made again before glimpse draws after witness (releaseLightCache).
    if (kind === "glimpse" && !this._lightTauTex) {
      throw new Error("glimpse's stored sun shadows were let go while witness drew: " +
                      "make them again (allocateLightCache, startLightBake) first");
    }
    if (kind === "witness") {
      if (!this.witness) throw new Error("witness has no lighting for this scene");
      if (this.witness.periodic !== this.periodic) {
        throw new Error("witness's lighting is for this case " +
                        `${this.witness.periodic ? "tiled" : "untiled"}, ` +
                        `and it is drawn ${this.periodic ? "tiled" : "untiled"}`);
      }
    }
    // The tier's render scale is each renderer's own: a scale that was the
    // tier's goes over to the other's, and one set by hand stays.
    const tiers = this._flightRenderScale === this._tierFlightScale(this.qualityTier);
    this._rendererKind = kind;
    if (tiers) this._flightRenderScale = this._tierFlightScale(this.qualityTier);
    this._applyEffectiveQuality();
    this._resetAccumulation();
  },

  /** witness's pipeline for the frame's sample as the frame asks for it. */
  _witnessPipeline(witness) {
    return witness.pipeline({
      toneMap: true, guide: this.reproject.on,
      formats: this.reproject.on ? [SAMPLE_FORMAT, GUIDE_FORMAT] : [SAMPLE_FORMAT] });
  },

  /** Compile what witness draws with, before it is chosen: the frame's
   *  pipeline and the meter's. */
  async prepareWitness() {
    const w = this.witness;
    if (!w) throw new Error("witness has no lighting for this scene");
    await Promise.all([this._witnessPipeline(w),
                       w.pipeline({ toneMap: false, guide: false,
                                    formats: [ACCUM_FORMAT] })]);
  },

  /** Read witness's capped loops, without holding up the frame; whatever
   *  reached its cap goes to onWitnessProblem. */
  _checkWitnessCapped(witness) {
    witness.takeCapped().then((capped) => {
      const names = Object.entries(capped).map(([name, n]) => `${n} x ${name}`);
      if (!names.length) return;
      const message = `Witness hit an internal limit (${names.join("; ")}), so the ` +
        "picture may be incorrect.";
      console.error(`soar: ${message}`);
      this.onWitnessProblem?.(message);
    }, (err) => console.error(`soar: reading witness's capped loops: ${err?.message || err}`));
  },

  /** witness's sample into `targets.sample`, and with `guide` its motion
   *  guide into `targets.guide`: what _encodeMarch writes for glimpse.
   *  `runs` (bands.js bandRuns) draws those rows alone, over what the bands
   *  before drew; `first` says the attachments are to be cleared, as the
   *  whole picture's pass and a sample's first band do. */
  _encodeWitness(encoder, targets, witness, pipeline, guide,
                 { runs = null, first = true } = {}) {
    const loadOp = first ? "clear" : "load";
    const colorAttachments = [{
      view: targets.sample.createView(), loadOp, storeOp: "store",
      clearValue: { r: 0, g: 0, b: 0, a: 1 },
    }];
    if (guide) {
      colorAttachments.push({
        view: targets.guide.createView(), loadOp, storeOp: "store",
        clearValue: { r: 0, g: 0, b: 0, a: 0 },
      });
    }
    witness.encode(encoder, colorAttachments, pipeline,
                   { band: runs && { width: targets.w, runs } });
  },
};
