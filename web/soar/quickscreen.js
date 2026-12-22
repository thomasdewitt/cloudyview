// glimpse by day: witness's screen (witnessscreen.js), drawn by the same march
// in the same frame, but lit by a light made in a moment without photons
// (quicklight.js) in place of a photon density. So its sky, haze, sea and
// cloud are witness's but for what the quick light is out by, and there is no
// lighting to choose first: the light is the view's, and follows it.
//
// A view asks for a sun and a haze (under). Where the light in hand is of
// another, the frames go on with it while the asked-for one is made beside
// it, in jobs small enough to share the card with them, and it is swapped in
// whole. One is made at a time and each to its end, so that a sun being
// dragged is seen moving; then the newest one asked for. A still or a video
// waits for its own (lightFor).
//
// Another tiling is another field for the march, and so another screen
// (renderer/quick.js).
//
// Which scenes: those witness can draw (witnessProblem). The night city, a
// field with a nest and a demo with an ice file of the old format have
// glimpse's own march (raymarch.wgsl), as does ice detection's false colour.

"use strict";

import * as K from "./constants.js";
import { DEFAULT_RELATIVE_HUMIDITY } from "./behold.js";
import { dryOfHaze } from "./hazescale.js";
import { witnessAir } from "./lightbake.js";
import { GRID_FILL_PLAN_S, GRID_FILL_SLAB_S, LightMarcher } from "./lightmarch.js";
import { QuickLight } from "./quicklight.js";
import { NOT_WANTED, WitnessScreen, loadMarch, witnessProblem } from "./witnessscreen.js";

/** What of a view its light is made for: the sun, and glimpse's haze. */
const askedBy = ({ sunAzimuth, sunElevation, haze }) => ({ sunAzimuth, sunElevation, haze });
const same = (a, b) => a.sunAzimuth === b.sunAzimuth && a.haze === b.haze
  && a.sunElevation === b.sunElevation;

export class QuickScreen extends WitnessScreen {
  /**
   * glimpse's march on `scene`, tiled as `periodic`, over `floor`, lit for
   * `view`'s sun and haze ({ sunAzimuth, sunElevation, haze }), its grid of
   * the depth toward the sun made as `grid` asks: WitnessScreen.create's
   * arguments. The ice fraction must be on the scene already where it has one.
   */
  static async create(device, scene, view,
                      { periodic, floor = "sea", grid, onProgress = null }) {
    const problem = witnessProblem(scene);
    if (problem) throw new Error(problem);
    const w = new QuickScreen();
    w._stand(device, scene, { periodic, floor, hasIce: scene.hasIce });
    const progress = (share) => onProgress?.(share);
    try {
      const [sources, phase] = await loadMarch();
      w.quick = await QuickLight.create(w.field, sources, phase);
      const asked = askedBy(view);
      const light = w._outline(asked);
      const marcher = await LightMarcher.create(w.field, light, sources, phase, {
        tauDivisor: K.witnessGridDivisor(grid, w.voxels), lit: false,
        majorantBuf: w.quick.majorantBuf, onProgress: (share) => progress(share / 2) });
      w.marcher = marcher;
      await w._fill(marcher, light, { onJob: (share) => progress((1 + share) / 2) });
      w._took(marcher, asked);
    } catch (err) {
      w.marcher?.destroy();
      w.quick?.destroy();
      w.field.destroy();
      throw err;
    }
    w._asked = w._lit;
    w._failed = null;
    w._open();
    return w;
  }

  /** The light to make for `asked`: over the floor drawn, and about an open
   *  field as much clear air as the box's top casts its shadow over, as a
   *  baked one's (witnessscreen.js lightingRecipe). */
  _outline({ sunAzimuth, sunElevation, haze }) {
    const f = this.field;
    return this.quick.outline({
      sunAzimuth, sunElevation, windSpeed: this.windSpeed,
      air: witnessAir({ hazeDry: dryOfHaze(haze),
                        relativeHumidity: DEFAULT_RELATIVE_HUMIDITY }),
      margin: f.periodic ? 0.0 : f.bmax[2] / Math.tan(sunElevation * Math.PI / 180) });
  }

  /** Make `light`'s light on `marcher`, whose grid of the depth toward its
   *  sun stands: in jobs of `budgetS`, each told to onJob. */
  async _fill(marcher, light, { onJob, ...pace }) {
    await marcher.take(await this.quick.fill(light, marcher.tauTex, { onJob, ...pace }));
    await this._firstSea(marcher, () => onJob(1));
  }

  /** Draw with `marcher`, lit for `asked`, from here on. */
  _took(marcher, asked) {
    this.marcher = marcher;
    this.light = marcher.light;
    this._lit = asked;
    this._seenCapped = null;              // its counts begin at none
  }

  /** What the last view asked for: { sunAzimuth, sunElevation, haze }. */
  get asked() { return this._asked; }

  under(view) {
    this._ask(view);
    return { ...view, ...this._lit };
  }

  litFor(view) {
    this._ask(view);
    return same(this._lit, askedBy(view));
  }

  async lightFor(view) {
    const asked = askedBy(view);
    while (!this.litFor(view)) {
      await this._gridRun;
      if (this._failed && same(this._failed, asked)) {
        throw new Error("the light for this sun and haze could not be made");
      }
    }
    await this.seaReady;
  }

  _ask(view) {
    const asked = askedBy(view);
    if (same(asked, this._asked)) return;
    this._asked = asked;
    this._work();
  }

  // --- the work behind the frames: one light or one grid at a time ----------

  _wantGrid(divisor) {
    this._gridWanted = divisor;
    return this._work();
  }

  get _lightDue() {
    return !same(this._asked, this._lit) &&
      !(this._failed && same(this._asked, this._failed));
  }

  get _gridDue() {
    return this._gridWanted !== this.tauDivisor && this._gridWanted !== this._gridFailed;
  }

  /** Set about what is due; the promise of it all done, or null where nothing
   *  is. It rejects with the first failure, which is not tried again. */
  _work() {
    if (this._gridRun) return this._gridRun;
    if (!this._lightDue && !this._gridDue) return null;
    const run = (async () => {
      try {
        while (!this._destroyed && (this._lightDue || this._gridDue)) {
          // A light is made with the grid wanted, so it comes first.
          if (this._lightDue) await this._relight();
          else await this._regrid();
        }
      } finally {
        this._gridRun = null;
      }
    })();
    this._gridRun = run;
    // Where nobody waits for it, onLight has said it.
    run.catch(() => {});
    return run;
  }

  async _relight() {
    const asked = this._asked;
    const go = () => { if (this._destroyed) throw NOT_WANTED; };
    let next = null;
    try {
      const light = this._outline(asked);
      next = await this.marcher.beside(light, {
        tauDivisor: this._gridWanted, lit: false, onProgress: go,
        slabS: GRID_FILL_SLAB_S, planS: GRID_FILL_PLAN_S });
      await this._fill(next, light, { onJob: go, budgetS: GRID_FILL_SLAB_S });
      go();
    } catch (err) {
      next?.destroy({ field: false });
      if (err === NOT_WANTED) return;
      this._failed = asked;
      this.onLight?.(err);
      throw err;
    }
    const old = this.marcher;
    const sea = this._seaRun;
    this._took(next, asked);
    this._bindGrid();
    this._fillSea();
    // The old one's table of the sea may be in the filling: it stops at its
    // next slab.
    Promise.resolve(sea).then(() => old.destroy({ field: false }));
    this.onLight?.(null);
  }

  async _regrid() {
    const divisor = this._gridWanted;
    const stop = () => {
      if (this._destroyed || this._gridWanted !== divisor || this._lightDue) throw NOT_WANTED;
    };
    try {
      await this.marcher.setTauDivisor(divisor, { onProgress: stop });
    } catch (err) {
      if (err === NOT_WANTED) return;
      this._gridFailed = divisor;
      throw err;
    }
    if (!this._destroyed) this._bindGrid();
  }

  destroy() {
    super.destroy();
    Promise.allSettled([this._gridRun, this._seaRun]).then(() => this.quick.destroy());
  }
}
