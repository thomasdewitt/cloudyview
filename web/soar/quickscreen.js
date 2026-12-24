// glimpse: witness's screen (witnessscreen.js), drawn by the same march
// in the same frame, but lit by a light made in a moment without photons
// (quicklight.js) in place of a photon density. So its sky, haze, sea and
// cloud are witness's but for what the quick light is out by, and there is no
// lighting to choose first: the light is the view's, and follows it. It draws
// what witness does not, too: the clouds over the night city, in the light of
// the moon, the sky and the streets.
//
// A view asks for a sun (at night the moon), a haze and the kind of its ice
// crystals (under). Where the light in hand is of another, the frames go on
// with it while the asked-for one is made beside it, in jobs small enough to
// share the card with them, and it is swapped in whole. The night's haze lies
// between the clouds and the eye alone, so it is the frame's and asks for no
// other light. One is made at a time and each to its end, so that a sun being
// dragged is seen moving; then the newest one asked for. A still or a video
// waits for its own (lightFor).
//
// The first light of a sun is a draft: made and drawn with the coarsest grid of
// the depth toward the sun, a texel a cell, and gathered from a third of the
// directions (DRAFT_DIRECTIONS), as the tier's grid and the gather are most of
// the work. That grid, and the light again from it and from all directions, are
// made behind the frames once no newer light is due. They sharpen the shadows,
// and bring a light to what cv.glimpse makes: a draft's light at the cloud is
// from 4 % less to 10 % more than that in the mean, by field and sun
// (benchmarking/2026-12-21-overnight/quick-light.md, "The draft").
//
// Another tiling is another field for the march, and so another screen
// (renderer/quick.js).

"use strict";

import { DEFAULT_RELATIVE_HUMIDITY } from "./behold.js";
import { requireCrystals, sameCrystals } from "./crystals.js";
import { farCopy } from "./farcopy.js";
import { retireAfterSubmittedWork } from "./gpu.js";
import { kmOfHaze } from "./hazescale.js";
import { witnessAir } from "./lightbake.js";
import { GRID_FILL_PLAN_S, GRID_FILL_SLAB_S, LightMarcher } from "./lightmarch.js";
import { DIRECTIONS, QuickLight } from "./quicklight.js";
import { NOT_WANTED, WitnessScreen, loadPhase, loadMarchShaders } from "./witnessscreen.js";

/** The bands and azimuths a draft's cells look in (quicklight.js DIRECTIONS). */
export const DRAFT_DIRECTIONS = [4, 4];

/** The extinction (m^-1) of the night's haze as thick as the day's `hazeDry`:
 *  of one colour, and the same at every height the city's lights reach. */
export const nightHaze = (hazeDry) => 1e-3 / kmOfHaze(hazeDry);
const sameSun = (a, b) => a.sunAzimuth === b.sunAzimuth
  && a.sunElevation === b.sunElevation;
const same = (a, b) => sameSun(a, b) && a.haze === b.haze
  && sameCrystals(a.crystals, b.crystals);

export class QuickScreen extends WitnessScreen {
  /**
   * glimpse's march on `scene`, tiled as `periodic`, over `floor` (or the
   * city, where the scene has one), lit for `view`'s sun, haze and crystals
   * (_askedBy); `sharing` where frames are drawn meanwhile. The shares of ice
   * and rain must be on the scene already where it has any.
   */
  static async create(device, scene, view, { periodic, floor = "sea", sharing = false,
                                             onProgress = null }) {
    const w = new QuickScreen();
    w._farWanted = false;
    w._farRun = null;
    w.farFailed = false;
    w._stand(device, scene, { periodic, floor });
    const progress = (share) => onProgress?.(share);
    try {
      const sources = await loadMarchShaders();
      w.quick = await QuickLight.create(w.field, sources, { night: w.night });
      const asked = w._askedBy(view);
      const { light, phase } = await w._outline(asked);
      const marcher = await LightMarcher.create(w.field, light, sources, phase, {
        tauDivisor: light.cellVoxels, lit: false, majorantBuf: w.quick.majorantBuf,
        sharing, onProgress: (share) => progress(share / 4) });
      w.marcher = marcher;
      await w._light(marcher, light, {
        draft: true, sharing, onJob: (share) => progress((1 + 3 * share) / 4) });
      w._took(marcher, asked, true);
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

  /** Whether it is the night city's light. */
  get night() { return this.floor === "city"; }

  /** What of a view its light is made for: the sun, the dry haze (null by
   *  night), and the ice crystals (null for a field with none). */
  _askedBy({ sunAzimuth, sunElevation, haze, crystals }) {
    return { sunAzimuth, sunElevation, haze: this.night ? null : haze, crystals };
  }

  /** The light to make for `asked`, and the phase package it is made with:
   *  over the floor drawn, and about an open field as much clear air as the
   *  box's top casts its shadow over, as a baked one's (witnessscreen.js
   *  lightingRecipe). */
  async _outline({ sunAzimuth, sunElevation, haze, crystals }) {
    const f = this.field;
    const phase = await loadPhase(f.shares.ice ? requireCrystals(crystals) : null,
                                  f.shares.rain);
    if (this.night) {
      const light = await this.quick.nightOutline({
        moonAzimuth: sunAzimuth, moonElevation: sunElevation, phase });
      return { light, phase };
    }
    const light = await this.quick.outline({
      sunAzimuth, sunElevation, windSpeed: this.windSpeed, phase,
      air: witnessAir({ hazeDry: haze, relativeHumidity: DEFAULT_RELATIVE_HUMIDITY }),
      margin: f.periodic ? 0.0 : f.bmax[2] / Math.tan(sunElevation * Math.PI / 180) });
    return { light, phase };
  }

  /** Make the light `marcher` was begun for, a draft or not, and light it.
   *  `sharing` and onJob are QuickLight.fill's. */
  async _light(marcher, outline, { draft, sharing, onJob }) {
    const directions = draft ? DRAFT_DIRECTIONS : DIRECTIONS;
    await marcher.take(await this.quick.fill(outline, marcher,
                                             { directions, sharing, onJob }));
    await this._firstSea(marcher, () => onJob(1));
  }

  /** Draw with `marcher`, lit for `asked` by a draft or not, from here on. */
  _took(marcher, asked, draft) {
    this.marcher = marcher;
    this.light = marcher.light;
    this._lit = asked;
    this._draft = draft;
    this._seenCapped = null;              // its counts begin at none
  }

  /** Whose light the frames are drawn in: a finer grid's is the same one. */
  get lightKey() {
    const { sunAzimuth, sunElevation, haze, crystals } = this._lit;
    return `${sunAzimuth}|${sunElevation}|${haze}|${crystals?.habit}|${crystals?.roughness}`;
  }

  /** What the last view asked for (_askedBy). */
  get asked() { return this._asked; }

  under(view) {
    this._ask(view);
    return { ...view, ...this._lit, haze: this.night ? nightHaze(view.haze) : 0.0 };
  }

  /** Whether the light drawn with is `view`'s, and no draft. */
  litFor(view) {
    this._ask(view);
    return same(this._lit, this._askedBy(view)) && !this._betterDue;
  }

  async lightFor(view) {
    const asked = this._askedBy(view);
    while (!this.litFor(view)) {
      if (this._failed && same(this._failed, asked)) {
        throw new Error("the light for this view could not be made");
      }
      await this._gridRun;
    }
    await this.seaReady;
  }

  _ask(view) {
    const asked = this._askedBy(view);
    if (same(asked, this._asked)) return;
    this._asked = asked;
    this._work();
  }

  // --- the coarse copies of the field --------------------------------------

  /**
   * Hold the coarse copies of the field that far cloud is read from
   * (farcopy.js), or with `wanted` false let go of them. They are made in the
   * background and read from the frame after they are whole; until then the
   * field is. The promise of their making, or null where there is none to do;
   * it rejects where they could not be made, which is not tried again.
   */
  holdFarCopy(wanted) {
    this._farWanted = wanted;
    if (!wanted) this._setFar(null);
    if (this._farRun || !wanted || this.field.far || this.farFailed) return null;
    const run = (async () => {
      try {
        while (this._farWanted && !this.field.far && !this._destroyed) {
          try {
            const far = await farCopy(this.device, this.field.store, { onJob: () => {
              if (this._destroyed || !this._farWanted) throw NOT_WANTED;
            } });
            if (this._farWanted && !this._destroyed) this._setFar(far);
            else retireAfterSubmittedWork(this.device, far.tex);
          } catch (err) {
            if (err === NOT_WANTED || this._destroyed) continue;
            this.farFailed = true;
            throw err;
          }
        }
      } finally {
        this._farRun = null;
      }
    })();
    this._farRun = this.scene.readBy(run);
    return run;
  }

  /** Whether they are being made: a frame drawn meanwhile shares the card with
   *  that. */
  get farMaking() { return this._farRun !== null; }
  /** Settled once they are, or could not be. */
  get farReady() { return Promise.resolve(this._farRun).catch(() => {}); }

  _setFar(far) {
    const was = this.field.far;
    if (was === far) return;
    this.field.far = far;
    this._bindGrid();
    if (was) retireAfterSubmittedWork(this.device, was.tex);
  }

  // --- the work behind the frames: one light at a time ---------------------

  _wantGrid(divisor) {
    this._gridWanted = divisor;
    return this._work();
  }

  get _lightDue() {
    return !same(this._asked, this._lit) &&
      !(this._failed && same(this._asked, this._failed));
  }

  /** Whether the light drawn with is a draft, or from another grid than the
   *  one wanted. */
  get _betterDue() {
    return (this._draft || this._gridWanted !== this.tauDivisor)
      && this._gridWanted !== this._gridFailed;
  }

  /** Set about what is due; the promise of it all done, or null where nothing
   *  is. It rejects with the first failure, which is not tried again. */
  _work() {
    if (this._gridRun) return this._gridRun;
    if (!this._lightDue && !this._betterDue) return null;
    const run = (async () => {
      try {
        while (!this._destroyed && (this._lightDue || this._betterDue)) {
          if (this._lightDue) await this._follow();
          else await this._refine();
        }
      } finally {
        this._gridRun = null;
      }
    })();
    this._gridRun = this.scene.readBy(run);
    // Where nobody waits for it, onLight has said it.
    run.catch(() => {});
    return run;
  }

  /** The light the newest view asks for: under another sun a draft, else from
   *  the grid in hand, no better than the light it follows. */
  async _follow() {
    const asked = this._asked;
    const sameTau = sameSun(asked, this._lit);
    try {
      await this._relight(asked, {
        sameTau, draft: !sameTau || this._draft,
        tauDivisor: this.marcher.geom.cellVoxels, sharing: true });
    } catch (err) {
      this._failed = asked;
      this.onLight?.(err);
      throw err;
    }
  }

  /** The light in hand made again from the grid wanted; left where another
   *  light or grid is, meanwhile. */
  async _refine() {
    const tauDivisor = this._gridWanted;
    try {
      await this._relight(this._lit, {
        sameTau: tauDivisor === this.tauDivisor, draft: false,
        tauDivisor, slabS: GRID_FILL_SLAB_S, planS: GRID_FILL_PLAN_S,
        wanted: () => this._gridWanted === tauDivisor && !this._lightDue });
    } catch (err) {
      this._gridFailed = tauDivisor;
      throw err;
    }
  }

  /** Make the light for `asked`, a `draft` or not, beside the one drawn with,
   *  and draw with it from then on: from the grid in hand (`sameTau`), or one of
   *  `tauDivisor` filled at LightMarcher.beside's pace. Left once `wanted` says
   *  no. */
  async _relight(asked, { sameTau, draft, wanted = () => true, ...grid }) {
    const go = () => { if (this._destroyed || !wanted()) throw NOT_WANTED; };
    const old = this.marcher;
    let next = null;
    try {
      const { light, phase } = await this._outline(asked);
      go();
      next = await old.beside(light, phase, { ...grid, sameTau, lit: false, onProgress: go });
      await this._light(next, light, { draft, sharing: true, onJob: go });
      go();
    } catch (err) {
      next?.destroy({ field: false, tau: !sameTau });
      // A screen let go takes its buffers from under the work.
      if (err === NOT_WANTED || this._destroyed) return;
      throw err;
    }
    const sea = this._seaRun;
    this._took(next, asked, draft);
    this._bindGrid();
    this._fillSea();
    // The old one's table of the sea may be in the filling: it stops at its
    // next slab.
    Promise.resolve(sea).then(() => old.destroy({ field: false, tau: !sameTau }));
    this.onLight?.(null);
  }

  destroy() {
    super.destroy();
    Promise.allSettled([this._gridRun, this._seaRun]).then(() => this.quick.destroy());
  }
}
