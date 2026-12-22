// Renderer methods (witnessbands). Witness's march cut into bands of rows by
// what a pixel is measured to cost, so that no job on the card is long
// (bands.js), and the search for that cost.

"use strict";

import { packUniforms } from "../uniforms.js";
import { BAND_BUDGET_S, BAND_GROWTH, bandPairs, bandRuns, heldCost,
         nextBandPairs, pairOrder } from "../bands.js";

export const witnessbands = {
  /** What a pixel of `witness`'s march is taken to cost (s), from the
   *  marches before with its settings and grid (_timeWitnessMarch), or
   *  from the search for it (_probeWitnessCost); null with neither. */
  _witnessPixelCost(witness) {
    const c = this._witnessCost;
    return c && c.screen === witness && c.key === this._witnessMarchKey(witness)
      ? c.perPixelS : null;
  },

  /** What a frame at the size and settings in hand is taken to cost on the
   *  card, ms, by the marches before it; null before one was timed. */
  witnessFrameMs() {
    const cost = this.witnessActive ? this._witnessPixelCost(this.witness) : null;
    const t = this._targets;
    return cost === null || !t ? null : cost * t.w * t.h * 1000;
  },

  /** What a pixel's cost rests on besides the view: the march's settings
   *  and the grid in hand. */
  _witnessMarchKey(witness) {
    return `${witness.settingsKey}|${witness.tauDivisor}`;
  },

  /** The pairs of rows of a picture `h` rows high in the order its bands
   *  take them (bands.js pairOrder), kept for the height in hand. */
  _pairOrder(h) {
    if (this._pairOrderHeld?.h !== h) this._pairOrderHeld = { h, order: pairOrder(h) };
    return this._pairOrderHeld.order;
  },

  /**
   * The bands of witness's sample (bands.js), as [{ runs, first }] in the
   * order they are drawn: sized from what a pixel of the marches before
   * cost (_witnessPixelCost), which the frame has seen to (drawFrame). A
   * march that fits one band is the one pass it always was (runs null).
   */
  _witnessBands(targets, witness) {
    const cost = this._witnessPixelCost(witness);
    if (cost === null) {
      throw new Error("witness's march has no cost to be cut into bands by");
    }
    const { w, h } = targets;
    const order = this._pairOrder(h);
    const pairs = bandPairs(w, cost);
    if (pairs >= order.length) return [{ runs: null, first: true }];
    const bands = [];
    for (let from = 0; from < order.length; from += pairs) {
      bands.push({ first: from === 0, runs: bandRuns(
        order, from, Math.min(pairs, order.length - from), h) });
    }
    return bands;
  },

  /**
   * The live loop's witness sample, in bands: every band but the last in a
   * submit of its own, made here and now, the last encoded into `enc` with
   * the sample's other passes, so that no job on the card is longer than a
   * band. Nothing is waited for: a live frame is drawn within its animation
   * frame (_submit).
   */
  _marchWitnessNow(enc, targets, witness, pipeline, guide) {
    const bands = this._witnessBands(targets, witness);
    for (const band of bands.slice(0, -1)) {
      const own = this.device.createCommandEncoder();
      this._encodeWitness(own, targets, witness, pipeline, guide, band);
      this.device.queue.submit([own.finish()]);
    }
    this._encodeWitness(enc, targets, witness, pipeline, guide, bands.at(-1));
  },

  /**
   * An offline render's witness sample, in bands as the live loop's, each
   * submitted behind the queue's fences (_submit). `onBand({ done, total })`
   * after each band but the last, in rows of the sample; `signal` aborted
   * throws its reason before the next band, and the sample is then not
   * averaged in.
   */
  async _marchWitnessWaited(enc, targets, witness, pipeline, guide,
                            { onBand = null, signal = null } = {}) {
    const bands = this._witnessBands(targets, witness);
    let done = 0;
    for (const band of bands.slice(0, -1)) {
      signal?.throwIfAborted();
      const own = this.device.createCommandEncoder();
      this._encodeWitness(own, targets, witness, pipeline, guide, band);
      await this._submit(own.finish());
      for (const run of band.runs) done += run.rows;
      onBand?.({ done, total: targets.h });
    }
    signal?.throwIfAborted();
    this._encodeWitness(enc, targets, witness, pipeline, guide, bands.at(-1));
  },

  /**
   * Find what a pixel of witness's march costs in `view`, where nothing is
   * measured for its settings and grid: bands of the picture as a frame
   * draws them, from FIRST_BAND_PIXELS, each waited for and the next up to
   * BAND_GROWTH times it, until one has taken enough of the budget to say
   * what fills it, or the picture is drawn. A band is spread over the whole
   * picture, so its pixels cost what the picture's do.
   *
   * The bands go into the sample's own targets, which hold nothing between
   * frames (a sample's first band clears them), and read the frame's
   * uniform block and parameters, written here for `view`. One probe at a
   * time: a second call is given the first's promise. A probe that finds
   * the targets, the screen or its settings changed under it ends with
   * nothing measured, and the frame that asks next starts another. What it
   * throws is kept for that frame (_witnessProbeError).
   */
  _probeWitnessCost(targets, witness, pipeline, view, outputSize) {
    if (this._witnessProbe) return this._witnessProbe;
    const guide = this.reproject.on;
    if (guide) this._ensureGuideTarget(targets);
    const { w, h } = targets;
    witness.requireSun(view);
    witness.prepare({ ...view, renderSize: [w, h] });
    this.device.queue.writeBuffer(witness.frameUniformBuf, 0, packUniforms(
      witness.sceneState(),
      { ...view, outputSize, renderSize: [w, h], filterFootprint: 1.0 }));
    const key = this._witnessMarchKey(witness);
    const same = () => this._targets === targets && this.witness === witness
      && this._witnessMarchKey(witness) === key;
    const run = async () => {
      // The first band's time is to be its own, not the queue's before it.
      await this.device.queue.onSubmittedWorkDone();
      const order = this._pairOrder(h);
      let pairs = bandPairs(w, null);
      // The largest band so far says the most: a small one's time is mostly
      // the wait for it.
      let most = { rows: 0, seconds: 0 };
      for (let from = 0; same();) {
        const count = Math.min(pairs, order.length - from);
        const runs = bandRuns(order, from, count, h);
        const own = this.device.createCommandEncoder();
        // Settings changed and changed back between two bands have the
        // same key and nothing written (the screen forgets its block at
        // any change): written again here, which is nothing where it is.
        witness.prepare({ ...view, renderSize: [w, h] });
        this._encodeWitness(own, targets, witness, pipeline, guide, { runs });
        const t0 = performance.now();
        this.device.queue.submit([own.finish()]);
        await this.device.queue.onSubmittedWorkDone();
        const seconds = (performance.now() - t0) / 1000;
        const rows = runs.reduce((n, r) => n + r.rows, 0);
        if (rows > most.rows) most = { rows, seconds };
        from += count;
        if (from >= order.length || seconds * BAND_GROWTH >= BAND_BUDGET_S) {
          this._witnessCost = { screen: witness, key,
                                perPixelS: most.seconds / (most.rows * w) };
          return;
        }
        pairs = nextBandPairs({ pairs: count, seconds });
      }
    };
    this._witnessProbe = run().then(
      () => { this._witnessProbe = null; },
      (err) => { this._witnessProbe = null; this._witnessProbeError = err; });
    return this._witnessProbe;
  },

  /**
   * Time a sample of witness's on the card, for the bands of the marches
   * after it (bands.js heldCost). Called before the sample's first submit,
   * it returns what is to be called after its last. The time runs from when
   * the card has finished what was submitted before the sample, not from
   * when the sample was submitted: the live loop may be frames ahead of the
   * card, and a wait in the queue read as the march's cost would cut the
   * next frames into more bands, which take longer still.
   */
  _timeWitnessMarch(targets, witness) {
    const key = this._witnessMarchKey(witness);
    const pixels = targets.w * targets.h;
    const queue = this.device.queue;
    let began = performance.now();
    queue.onSubmittedWorkDone().then(
      () => { began = Math.max(began, performance.now()); }, () => {});
    return () => queue.onSubmittedWorkDone().then(() => {
      const measured = (performance.now() - began) / 1000 / pixels;
      const c = this._witnessCost;
      const held = c && c.screen === witness && c.key === key ? c.perPixelS : null;
      this._witnessCost = { screen: witness, key,
                            perPixelS: heldCost(measured, held) };
    }, () => {});
  },
};
