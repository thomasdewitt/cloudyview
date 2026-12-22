// Viewer methods (sunscreen): the lighting screen as witness has it, where
// its sun, air and photons are chosen. witness is lit by its lighting's sun,
// so another sun is another lighting: one of the case's ready-made ones,
// held at once, or one whose photon density is computed here
// (witnessscreen.js computeLighting) for a sun aimed with glimpse's picture
// as the preview.
//
// A lighting is for the field as it tiles, so the other tiling is another
// lighting too: the tiling switch under witness opens this screen with the
// field tiled the other way (settings.js togglePeriodic), and picking
// witness (witnessing.js pickRenderer) does where the lighting there is is
// for the other tiling.
//
// The screen is two menu panels (panels/light.js): witnessSun, where all of
// that is chosen, and witnessComputing, the progress with its Cancel. Opened
// over witness it leaves witness drawing until something it cannot draw is
// chosen: the first move of the sun or the haze brings glimpse's picture
// (_previewSunScreen), and the panel then says whose it is. glimpse draws it
// in a haze about as thick as the air chosen (sunScreenPreview), thinning
// with height as witness's does. The screen opens at the haze of the view, and
// a haze chosen on it is glimpse's too once it is left with a lighting or for
// glimpse, so that both draw in one haze.
// Nothing is computed unasked. Leaving the screen any way but with a
// lighting or the other renderer (Cancel, Esc, Back, a resume) puts back the
// sun, the tiling, the renderer and the lighting there were; a computation
// in flight stops after its batch.

"use strict";

import {
  PHOTON_CHOICES, computeLighting, glimpsePreviewHaze, lightingHumidity,
  lightingRecipe, lightingWait, witnessWind,
} from "../witnessscreen.js";
import { DEFAULT_RELATIVE_HUMIDITY } from "../behold.js";
import { hazeDryOfKm } from "../hazescale.js";
import { hazeEFoldingKm, mod360 } from "../spectral.js";
import { witnessAir } from "../lightbake.js";
import { wantedWitnessFloor } from "./witnessing.js";

/** The menu panels of the sun screen. */
export const SUN_SCREEN_PANELS = Object.freeze(["witnessSun", "witnessComputing"]);

/** A wait in words. */
const spell = (s) => (s < 90 ? `${Math.max(1, Math.round(s))} s`
                             : `${Math.round(s / 60)} min`);

export const sunscreen = {
  /** The open sun screen, or null: { before: { kind, azimuth, elevation,
   *  periodic }, aim, hazeDry, computing: null or { abort, stage, share,
   *  recipe }, error }. hazeDry is the air's dry haze at the ground the
   *  screen would compute in (m^-1): the view's on opening (flownAir).
   *  hazeKm is its distance once the slider chose one, else null. aim is a sun chosen while witness still draws
   *  (aimedSun), else null. */
  get sunScreen() { return this._sunScreen ?? null; },

  /** The sun being chosen, { azimuth, elevation }: the one the picture is
   *  under, but where witness draws and the screen's sun has been moved,
   *  which the picture follows once glimpse draws it. */
  get aimedSun() {
    return this._sunScreen?.aim
      ?? { azimuth: this.sunAzimuth, elevation: this.sunElevation };
  },

  /** Whether the screen has something to put back when it is left: another
   *  sun, haze, tiling or renderer than it opened with. */
  get sunScreenChanged() {
    const s = this._sunScreen;
    if (!s) return false;
    const { azimuth, elevation } = this.aimedSun;
    return azimuth !== s.before.azimuth || elevation !== s.before.elevation
      || s.hazeDry !== s.before.hazeDry
      || this.renderer.periodic !== s.before.periodic
      || this.renderer.rendererKind !== s.before.kind;
  },

  /** The air the sun screen would compute in (witnessAir's): its dry haze,
   *  at the humidity of the lighting held, else behold's. null with the
   *  screen shut. */
  get sunScreenAir() {
    const s = this._sunScreen;
    if (!s) return null;
    return witnessAir({ hazeDry: s.hazeDry,
                        relativeHumidity: lightingHumidity(this.renderer.witness?.light ?? null) });
  },

  /** glimpse's haze for the sun screen's air (glimpsePreviewHaze of
   *  sunScreenAir), which _viewKwargs draws glimpse with in place of the
   *  flyer's own, thinning with height; null with the screen shut. */
  get sunScreenPreview() {
    const air = this.sunScreenAir;
    return air ? glimpsePreviewHaze(air) : null;
  },

  /** The air the view is drawn in, as witness and behold take one: witness's
   *  own where it draws, else glimpse's haze at its distance (hazescale.js)
   *  and the humidity a lighting would be made at.
   *  { hazeDry, relativeHumidity } */
  get flownAir() {
    const held = this.renderer.witness?.light ?? null;
    if (this.renderer.witnessActive) {
      return { hazeDry: held.air.haze_dry,
               relativeHumidity: held.air.relative_humidity };
    }
    const relativeHumidity = lightingHumidity(held);
    return { hazeDry: hazeDryOfKm(hazeEFoldingKm(this.haze), relativeHumidity),
             relativeHumidity };
  },

  /** Choose the sun screen's haze by its distance (km), as its slider does.
   *  It is the flyer's choice of haze: glimpse keeps it on leaving, unless
   *  by Cancel or for a ready-made lighting (_keepHaze). */
  setSunScreenHazeKm(km) {
    const air = this.sunScreenAir;
    if (!air) throw new Error("the air's haze is chosen on the sun screen, which is not open");
    this._sunScreen.hazeKm = km;
    this.setSunScreenHaze(hazeDryOfKm(km, air.relative_humidity));
  },

  /** What the slider of the sun screen `s` chose is glimpse's haze too. */
  _keepHaze(s) {
    if (s.hazeKm !== null) this.setHazeKm(s.hazeKm);
  },

  /** Choose the dry haze at the ground (m^-1) the sun screen computes in;
   *  the preview follows. */
  setSunScreenHaze(hazeDry) {
    const s = this._sunScreen;
    if (!s) throw new Error("the air's haze is chosen on the sun screen, which is not open");
    if (!(Number.isFinite(hazeDry) && hazeDry >= 0)) {
      throw new Error(`the dry haze is an extinction, 0 or more (m^-1); got ${hazeDry}`);
    }
    s.hazeDry = hazeDry;
    if (this.renderer.witnessActive) {
      this._previewOrSay();
      return;
    }
    this.renderer.resetAccumulation();
    this._wake("sun screen's haze");
  },

  /** A sun chosen on the screen while witness draws (settings.js setSun):
   *  kept, and glimpse's picture brought to show it. */
  _aimSunScreen(aim) {
    if (!this._sunScreen) {
      throw new Error("witness is lit by its lighting's sun: another is chosen " +
                      "on the lighting screen, which is not open");
    }
    this._sunScreen.aim = aim;
    this._previewOrSay();
  },

  /**
   * Bring glimpse's picture in witness's place, under the sun aimed and in
   * the air chosen: once an opening of the screen, and witness draws until
   * glimpse can. Not while a lighting is computed, which has the card. A
   * second call waits for the first; throws what stops it.
   */
  async _previewSunScreen() {
    const s = this._sunScreen;
    if (!s || !this.renderer.witnessActive) return;
    s.preview ??= (async () => {
      try {
        await this._showGlimpse(() => this._sunScreen === s && !s.computing);
        if (this._sunScreen !== s || this.renderer.witnessActive) return;
        if (s.aim) {
          const aim = s.aim;
          s.aim = null;
          this.setSun(aim);
        }
        this.ui.refreshSunScreen();
      } finally {
        s.preview = null;
      }
    })();
    await s.preview;
  },

  /** _previewSunScreen for a slider, which has nobody to throw to. */
  _previewOrSay() {
    this._previewSunScreen().catch((err) => {
      console.error(err);
      this.ui.say(`Glimpse could not draw the preview: ${err.message}`, 8);
    });
  },

  /**
   * Open the sun screen under the sun as it is, tiled as `periodic` says
   * (null: as it is). From flight, it pauses first (the panel needs the
   * mouse).
   */
  openSunScreen({ periodic = null } = {}) {
    const why = this.witnessUnavailable;
    if (why) {
      this.ui.say(`Witness cannot draw this field: ${why}`, 6);
      return;
    }
    if (!this._sunScreen) {
      const { hazeDry } = this.flownAir;
      this._sunScreen = {
        before: { kind: this.renderer.rendererKind, azimuth: this.sunAzimuth,
                  elevation: this.sunElevation, periodic: this.renderer.periodic,
                  hazeDry },
        aim: null, hazeDry, hazeKm: null, computing: null, error: null,
        preview: null,
      };
      if (!this.renderer.witnessActive) {
        // glimpse draws in the screen's air from here on (sunScreenPreview).
        this.renderer.resetAccumulation();
        this._wake("sun screen's haze");
      }
    }
    if (this.renderer.witnessActive && periodic !== null
        && periodic !== this.renderer.periodic) {
      // Tiled the other way it is glimpse's to draw: the screen opens then.
      const s = this._sunScreen;
      this._previewSunScreen().then(() => {
        if (this._sunScreen !== s) return;
        // Another field loaded meanwhile: no screen for this one.
        if (this.renderer.witnessActive) this._sunScreen = null;
        else this._openSunScreenPanel(periodic);
      }, (err) => {
        console.error(err);
        if (this._sunScreen === s) this._sunScreen = null;
        this.ui.say(`Could not open the lighting screen: ${err.message}`, 8);
      });
      return;
    }
    this._openSunScreenPanel(periodic);
  },

  /** The rest of openSunScreen; glimpse draws where the tiling is another. */
  _openSunScreenPanel(periodic) {
    if (periodic !== null && periodic !== this.renderer.periodic) {
      this._setPeriodic(periodic);
    }
    if (this.paused) this.ui.open("witnessSun");
    else this.pause("witnessSun");
  },

  /** Whether the case's ready-made lightings are for the field as it tiles
   *  now: they are made for its own tiling (tools/demo_light.py). */
  get readyMadeFitsTiling() {
    return this.renderer.periodic === (this.scene?.periodicDefault ?? true);
  },

  /** Why the sun screen is computing for this tiling, in a sentence, or
   *  null where the tiling is not why. */
  sunScreenTilingNote() {
    const s = this._sunScreen;
    const tiled = (on) => (on ? "tiled" : "untiled");
    const now = this.renderer.periodic;
    const held = this.renderer.witness;
    if (s && s.before.periodic !== now) {
      return `The field is ${tiled(now)} now, and Witness's light is computed ` +
             "for the field as it tiles: this tiling needs its own photon " +
             "density. Cancel puts the tiling back.";
    }
    if (held && held.periodic !== now) {
      return `Witness's lighting is for the field ${tiled(held.periodic)}, and ` +
             `it is ${tiled(now)} now: this tiling needs its own photon density.`;
    }
    if (!held && this.sceneLightings.length && !this.readyMadeFitsTiling) {
      return "The case's ready-made lightings are for the field " +
             `${tiled(!now)}, and it is ${tiled(now)} now: this tiling needs ` +
             "its own photon density.";
    }
    return null;
  },

  /** The computations of this case here that say how long one takes for
   *  the sun as it is now: { runs, elevation }, those for the sun nearest it
   *  in height, as a low sun's light is longer in the preparing (on
   *  congestus, 8 s in all at 51 degrees and 59 s at the sunset's 4). null
   *  before the first. */
  get sunScreenTimed() {
    const all = this.scene?.lightingRuns ?? [];
    if (!all.length) return null;
    const off = (r) => Math.abs(r.sunElevation - this.aimedSun.elevation);
    const { sunElevation: elevation } = all.reduce((a, b) => (off(b) < off(a) ? b : a));
    return { runs: all.filter((r) => r.sunElevation === elevation), elevation };
  },

  /** How long a lighting of `photons` takes on this machine for this case,
   *  Compute to witness drawing, in words ("about 12 s"), or null before a
   *  computation for this case has said how long one takes here
   *  (sunScreenTimed, lightingWait). */
  sunScreenWait(photons) {
    let wait;
    try {
      wait = lightingWait(this.sunScreenTimed?.runs ?? [], photons);
    } catch (err) {
      // A label, not worth the sun screen: said in the console, not shown.
      console.error(`soar: the lighting's wait: ${err.message}`);
      return null;
    }
    return wait && `${wait.kind} ${spell(wait.seconds)}`;
  },

  /** Choose the photons the sun screen computes with (PHOTON_CHOICES). */
  setLightingPhotons(photons) {
    if (!PHOTON_CHOICES.includes(photons)) {
      throw new Error(`a lighting takes ${PHOTON_CHOICES.join(", ")} photons; ` +
                      `got ${photons}`);
    }
    this.lightingPhotons = photons;
  },

  /** What the screen would compute for the sun as it is now and the haze
   *  chosen (lightingRecipe): over the floor witness draws, like the
   *  lighting held where there is one. Throws for a sun it cannot light. */
  sunScreenRecipe() {
    const s = this._sunScreen;
    if (!s) throw new Error("a lighting is computed from the sun screen, which is not open");
    return lightingRecipe({
      sun: this.aimedSun,
      periodic: this.renderer.periodic, bmax: this.scene.bmax,
      windSpeed: witnessWind(wantedWitnessFloor()),
      photons: this.lightingPhotons, hazeDry: s.hazeDry,
      like: this.renderer.witness?.light ?? null });
  },

  /** Leave the sun screen with `screen`, a WitnessScreen of this scene:
   *  witness draws with it, and the sun is its lighting's in the same step. */
  async _leaveSunScreenWith(screen) {
    this._keepHaze(this._sunScreen);
    this._sunScreen = null;
    this.sunAzimuth = mod360(screen.sunAzimuth);
    this.sunElevation = screen.sunElevation;
    await this._holdScreen(screen);
    if (!this.renderer.witnessActive) this._showRenderer("witness");
    this._wake("another lighting");
    this.ui.open("main");
  },

  /** Leave the sun screen for glimpse, under the sun aimed and tiled as it
   *  is now, in the haze chosen or else the flyer's own: what was chosen is
   *  kept but the lighting. Throws where glimpse cannot draw, the screen still open. */
  async _leaveSunScreenForGlimpse() {
    const s = this._sunScreen;
    if (!s || s.computing) return;
    await this._previewSunScreen();
    if (this._sunScreen !== s || this.renderer.witnessActive) return;
    this._keepHaze(s);
    this._sunScreen = null;
    this.renderer.resetAccumulation();
    this._wake("sun screen left");
  },

  /** Take the case's ready-made lighting `index` (sceneLightings), in the
   *  sun and the air it was made in: where glimpse draws, the sun and the
   *  haze move to its before witness draws with it. */
  async useLighting(index) {
    const s = this._sunScreen;
    if (!s || s.computing) return;
    const scene = this.scene;
    s.error = null;
    const say = (message, share) => this._sayShare(message, share);
    let screen = null;
    try {
      if (this.renderer.witness?.lightingIndex === index) {
        // The lighting held: nothing to load, and the sun goes back with it.
        this.ui.open("main");
        return;
      }
      screen = await this._readyMadeScreen(scene, index, say);
      if (this._sunScreen !== s || this.scene !== scene) {
        screen.destroy();
        return;
      }
      if (screen.periodic !== this.renderer.periodic) {
        throw new Error("this lighting is for the case " +
                        `${screen.periodic ? "tiled" : "untiled"}; set the ` +
                        "tiling back to take it");
      }
      if (!this.renderer.witnessActive) {
        this.setSun({ azimuth: screen.sunAzimuth, elevation: screen.sunElevation });
        this.setSunScreenHaze(screen.light.air.haze_dry);
      }
      s.hazeKm = null;                   // its own haze, not the slider's
      const held = screen;
      screen = null;
      await this._leaveSunScreenWith(held);
      this.ui.say("Lighting model set to Witness.", 5);
    } catch (err) {
      screen?.destroy();
      if (this._sunScreen !== s) return;
      console.error(err);
      s.error = err.message;
      this.ui.open("witnessSun");
    }
  },

  /**
   * Compute witness's lighting for the sun as it is now, with the photons
   * chosen (lightingPhotons) and the air and levels of the lighting held
   * (sunScreenRecipe), and
   * fly witness with it. The progress panel says how far it is; its
   * Cancel stops it.
   */
  async computeSunLighting() {
    const s = this._sunScreen;
    if (!s || s.computing) return;
    const scene = this.scene;
    s.error = null;
    let recipe;
    try {
      recipe = this.sunScreenRecipe();
    } catch (err) {
      s.error = err.message;
      this.ui.open("witnessSun");
      return;
    }
    const abort = new AbortController();
    s.computing = { abort, stage: "Computing photon density", share: 0, recipe };
    this.ui.open("witnessComputing");
    const progress = (stage, share) => {
      if (this._sunScreen !== s || !s.computing) return;
      s.computing.stage = stage;
      s.computing.share = share;
      this.ui.refreshSunScreen();
    };
    const t0 = performance.now();
    let screen = null;
    try {
      if (scene.hasIce && !scene.iceTexture) {
        await this.readIceFraction(scene, (message, share) => progress(message, share));
      }
      abort.signal.throwIfAborted();
      // The wait from here on is the one a next sun for this case waits:
      // the ice is read once.
      const t1 = performance.now();
      progress("Computing photon density", 0);
      const made = await computeLighting(this.device, scene, recipe, {
        periodic: this.renderer.periodic, signal: abort.signal,
        // From the last batch on, what is left is the lighting's
        // preparation, seconds to a minute of it: a bar of its own.
        // A page that has stopped on a failure of the GPU (main.js) stops
        // the walk too.
        onProgress: (share) => {
          if (this.stop) {
            abort.abort(new Error("the page stopped on a failure of the graphics card"));
          }
          return share < 1 ? progress("Computing photon density", share)
                           : progress("Preparing the lighting…", null);
        } });
      abort.signal.throwIfAborted();
      // A Cancel ends the preparing too, at its next step.
      screen = await this._screenFor(scene, made.light, (stage, share) => {
        abort.signal.throwIfAborted();
        progress(stage, share);
      });
      if (this._sunScreen !== s || this.scene !== scene) {
        screen.destroy();
        return;
      }
      // Kept for whoever asks how long it took (tools/witness_flight.mjs).
      this.lastLighting = {
        sun: { azimuth: recipe.sunAzimuth, elevation: recipe.sunElevation },
        photons: recipe.photons, walkSeconds: made.seconds,
        seconds: (performance.now() - t0) / 1000, stats: made.stats };
      const held = screen;
      screen = null;
      await this._leaveSunScreenWith(held);
      // What the next lighting's wait will be (sunScreenWait). Kept on the
      // case, not the viewer: a photon's walk costs what the case's cloud
      // makes it, and the fixed part is the case's size.
      const now = performance.now();
      (scene.lightingRuns ??= []).push({
        photons: recipe.photons, sunElevation: recipe.sunElevation,
        seconds: (now - t1) / 1000, walkSeconds: made.stats.seconds });
      this.ui.say("Witness photon density finished.", 6);
    } catch (err) {
      screen?.destroy();
      // Cancelled: the screen was left, and put everything back, already.
      if (this._sunScreen !== s) return;
      console.error(err);
      s.computing = null;
      s.error = err.message;
      this.ui.open("witnessSun");
      // A sun aimed while witness drew is shown now that the card is free.
      if (s.aim) this._previewOrSay();
    }
  },

  /**
   * Leave the sun screen without a new lighting: stop what is being
   * computed, and where glimpse draws put the sun and the tiling back under
   * it, then witness with the lighting it had where it was drawing. Where
   * witness still draws, nothing was moved. Called by the UI whenever one of
   * SUN_SCREEN_PANELS is left for anything else.
   */
  cancelSunScreen() {
    const s = this._sunScreen;
    if (!s) return;
    this._sunScreen = null;
    this._wake("sun screen left");
    s.computing?.abort.abort(new DOMException(
      "computing the photon density was stopped", "AbortError"));
    if (this.renderer.witnessActive) return;
    // glimpse draws with the flyer's own haze again.
    this.renderer.resetAccumulation();
    this.setSun({ azimuth: s.before.azimuth, elevation: s.before.elevation });
    if (this.renderer.periodic !== s.before.periodic) this._setPeriodic(s.before.periodic);
    if (s.before.kind === "witness" && this.renderer.witness) {
      this._showRenderer("witness");
    }
  },
};
