// Viewer methods (sunscreen): the lighting screen, where the sun is aimed and
// the model that draws it chosen. glimpse draws any sun as it is aimed.
// witness is lit by its lighting's sun, so another sun is another lighting:
// one of the case's ready-made ones, held at once, or one whose photon
// density is computed here (witnessscreen.js computeLighting) for a sun aimed
// with glimpse's picture as the preview.
//
// A lighting is for the field as it tiles, so the other tiling is another
// lighting too: the tiling switch under witness opens this screen with the
// field tiled the other way (settings.js togglePeriodic).
//
// The screen is two menu panels (panels/light.js): lighting, where all of
// that is chosen, and witnessComputing, the progress with its Cancel. Opened
// over witness it leaves witness drawing until something it cannot draw is
// chosen: the first move of the sun, the haze or the ice crystals brings
// glimpse's picture (_previewSunScreen), in what is chosen (sunScreenPreview),
// and the panel says whose it is. The screen opens at the haze and the
// crystals of the view, and those chosen on it are glimpse's too when it is
// left or a lighting is computed, so that both draw in the same.
// Nothing is computed unasked. A model taken leaves the screen open over it,
// and leaving the screen keeps what is drawn as it is. A computation in flight
// stops after its batch, by its Cancel or by leaving.

"use strict";

import {
  PHOTON_CHOICES, computeLighting, glimpsePreviewHaze, lightingHumidity,
  lightingRecipe, lightingWait, witnessWind,
} from "../witnessscreen.js";
import { crystalsOf, requireCrystals, sameCrystals } from "../crystals.js";
import { hazeDryOfKm } from "../hazescale.js";
import { keepRun, runsFor } from "../lightingtimes.js";
import { hazeEFoldingKm, mod360 } from "../spectral.js";
import { witnessAir } from "../lightbake.js";
import { wantedWitnessFloor } from "./witnessing.js";

/** The menu panels of the sun screen. */
export const SUN_SCREEN_PANELS = Object.freeze(["lighting", "witnessComputing"]);

/** A wait in words. */
const spell = (s) => (s < 90 ? `${Math.max(1, Math.round(s))} s`
                             : `${Math.round(s / 60)} min`);

/** The most the lightings computed for a case may take in memory. */
const COMPUTED_LIGHTS_MAX_BYTES = 2 ** 28;

/** A sun as the screen's sliders tell it from another, for a map's key. */
export const sunKey = ({ azimuth, elevation }) =>
  `${Math.round(2 * elevation)} ${Math.round(azimuth) % 360}`;

export const sunscreen = {
  /** The open sun screen, or null: { aim, hazeDry, hazeKm, crystals, computing: null or
   *  { abort, stage, share, recipe }, error, preview }. hazeDry is the air's
   *  dry haze at the ground the screen would compute in (m^-1): the view's on
   *  opening (flownAir). hazeKm is the distance glimpse is to keep: the
   *  slider's, or that of witness's air once glimpse draws in its place;
   *  else null. crystals are the ice crystals chosen. aim is a sun chosen while witness still draws (aimedSun),
   *  else null. preview is the wait for glimpse's picture, else null. */
  get sunScreen() { return this._sunScreen ?? null; },

  /** The sun being chosen, { azimuth, elevation }: the one the picture is
   *  under, but where witness draws and the screen's sun has been moved,
   *  which the picture follows once glimpse draws it. */
  get aimedSun() {
    return this._sunScreen?.aim
      ?? { azimuth: this.sunAzimuth, elevation: this.sunElevation };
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
   *  sunScreenAir) and the crystals chosen, which _viewKwargs draws glimpse
   *  with in place of the flyer's own, the haze thinning with height; null
   *  with the screen shut. */
  get sunScreenPreview() {
    const air = this.sunScreenAir;
    return air ? { ...glimpsePreviewHaze(air), crystals: this._sunScreen.crystals } : null;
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
   *  It is the flyer's choice of haze: glimpse keeps it, unless for a lighting
   *  there was already (_keepHaze). */
  setSunScreenHazeKm(km) {
    const air = this.sunScreenAir;
    if (!air) throw new Error("the air's haze is chosen on the sun screen, which is not open");
    this._sunScreen.hazeKm = km;
    this.setSunScreenHaze(hazeDryOfKm(km, air.relative_humidity));
  },

  /** The haze chosen on the sun screen `s` is glimpse's own, and chosen by
   *  hand where it is another than glimpse has. */
  _keepHaze(s) {
    if (s.hazeKm === null) return;
    if (Math.abs(hazeEFoldingKm(this.haze) / s.hazeKm - 1) > 1e-3) {
      this.setHazeKm(s.hazeKm);
    }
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
    this._sunScreenMoved();
  },

  /** Choose the ice crystals (crystals.js) the sun screen computes with; the
   *  preview follows. */
  setSunScreenCrystals(crystals) {
    const s = this._sunScreen;
    if (!s) throw new Error("the ice crystals are chosen on the sun screen, which is not open");
    s.crystals = requireCrystals(crystals);
    this._sunScreenMoved();
  },

  /** The air or the crystals of the screen are others: glimpse draws in them,
   *  or is brought to. */
  _sunScreenMoved() {
    if (this.renderer.witnessActive) {
      this._previewOrSay();
      return;
    }
    this.renderer.resetAccumulation();
    this._wake("sun screen's air or ice");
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
        s.hazeKm ??= this.sunScreenPreview.eFoldingKm;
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
   * mouse). Where witness cannot draw the field the panel moves glimpse's sun
   * and there is nothing else to choose: no sun screen is held.
   */
  openSunScreen({ periodic = null } = {}) {
    if (this.witnessUnavailable) {
      this._openSunScreenPanel(null);
      return;
    }
    if (!this._sunScreen) {
      this._sunScreen = {
        aim: null, hazeDry: this.flownAir.hazeDry, hazeKm: null, crystals: this.crystals,
        computing: null, error: null, preview: null,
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
    if (this.paused) this.ui.open("lighting");
    else this.pause("lighting");
  },

  /** Whether the case's ready-made lightings are for the field as it tiles
   *  now: they are made for its own tiling (tools/demo_light.py). */
  get readyMadeFitsTiling() {
    return this.renderer.periodic === (this.scene?.periodicDefault ?? true);
  },

  /** Why the sun screen is computing for this tiling, in a sentence, or
   *  null where the tiling is not why. */
  sunScreenTilingNote() {
    const tiled = (on) => (on ? "tiled" : "untiled");
    const now = this.renderer.periodic;
    const held = this.renderer.witness;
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

  /** The computations on this machine that say how long one takes for the sun
   *  as it is now (lightingtimes.js runsFor): { runs, elevation, own }, those
   *  for the sun nearest it in height, as a low sun's light is longer in the
   *  preparing (on congestus, 8 s in all at 51 degrees and 59 s at 4). null
   *  before the first. */
  get sunScreenTimed() {
    const { runs: all, own } = runsFor(this.scene);
    if (!all.length) return null;
    const off = (r) => Math.abs(r.sunElevation - this.aimedSun.elevation);
    const { sunElevation: elevation } = all.reduce((a, b) => (off(b) < off(a) ? b : a));
    return { runs: all.filter((r) => r.sunElevation === elevation), elevation, own };
  },

  /** How long a lighting of `photons` takes on this machine for this case,
   *  Compute to witness drawing, in words: "about 12 s", or "roughly" that
   *  going by another case's. null before any computation here has said how
   *  long one takes (sunScreenTimed, lightingWait). */
  sunScreenWait(photons) {
    const timed = this.sunScreenTimed;
    let wait;
    try {
      wait = lightingWait(timed?.runs ?? [], photons);
    } catch (err) {
      // A label, not worth the sun screen: said in the console, not shown.
      console.error(`soar: the lighting's wait: ${err.message}`);
      return null;
    }
    return wait && `${timed.own ? wait.kind : "roughly"} ${spell(wait.seconds)}`;
  },

  /** Choose the photons the sun screen computes with (PHOTON_CHOICES). */
  setLightingPhotons(photons) {
    if (!PHOTON_CHOICES.includes(photons)) {
      throw new Error(`a lighting takes ${PHOTON_CHOICES.join(", ")} photons; ` +
                      `got ${photons}`);
    }
    this.lightingPhotons = photons;
  },

  /** What the screen would compute for the sun as it is now, and the haze and
   *  the crystals chosen (lightingRecipe): over the floor witness draws, like the
   *  lighting held where there is one. Throws for a sun it cannot light. */
  sunScreenRecipe() {
    const s = this._sunScreen;
    if (!s) throw new Error("a lighting is computed from the sun screen, which is not open");
    return lightingRecipe({
      sun: this.aimedSun,
      periodic: this.renderer.periodic, bmax: this.scene.bmax,
      windSpeed: witnessWind(wantedWitnessFloor()),
      photons: this.lightingPhotons, hazeDry: s.hazeDry,
      crystals: this.scene.hasIce ? s.crystals : null,
      like: this.renderer.witness?.light ?? null });
  },

  /** Why the sun screen cannot compute a lighting for the sun as it is now,
   *  or null where it can. */
  get sunScreenProblem() {
    try {
      this.sunScreenRecipe();
      return null;
    } catch (err) {
      return err.message;
    }
  },

  /** The sun and the ice crystals are `screen`'s, a WitnessScreen's: its
   *  lighting's, in the step in which witness draws with it. */
  _takeLightOf(screen) {
    this.sunAzimuth = mod360(screen.sunAzimuth);
    this.sunElevation = screen.sunElevation;
    this.crystals = crystalsOf(screen.light) ?? this.crystals;
  },

  /** Take `screen`, a WitnessScreen of this scene: witness draws with it, and
   *  the sun screen opens over it. */
  async _leaveSunScreenWith(screen) {
    this._keepHaze(this._sunScreen);
    this._sunScreen = null;
    this._takeLightOf(screen);
    await this._holdScreen(screen);
    if (!this.renderer.witnessActive) this._showRenderer("witness");
    this._wake("another lighting");
    this.openSunScreen();
  },

  /** Draw with glimpse in witness's place, under the sun aimed. */
  async renderWithGlimpse() {
    const s = this._sunScreen;
    if (!s || s.computing) return;
    try {
      await this._previewSunScreen();
    } catch (err) {
      console.error(err);
      this.ui.say(`Could not switch to Glimpse: ${err.message}`, 8);
      return;
    }
    // Not so where the screen was left, or the field went, meanwhile.
    if (this._sunScreen !== s || this.renderer.witnessActive) return;
    this.ui.say("Lighting model set to Glimpse.", 5);
  },

  /** The suns there is a lighting of for the field as it tiles, made with
   *  `crystals` (the sun screen's), each once: { sun, index, light, held }.
   *  The case's ready-made ones (`index` of sceneLightings) and those computed
   *  here (`light`), the last computed for a sun in place of any before it.
   *  `held` is the lighting witness has. */
  precomputedSuns(crystals = this._sunScreen.crystals) {
    const { witness, periodic } = this.renderer;
    const wanted = this.scene.hasIce ? crystals : null;
    const made = (of) => sameCrystals(of, wanted);
    const suns = new Map();
    const add = (sun, entry) => suns.set(sunKey(sun), { sun, index: null, light: null, ...entry });
    if (this.readyMadeFitsTiling) {
      this.sceneLightings.forEach(({ sun, ice }, index) => {
        if (made(ice)) add(sun, { index, held: witness?.lightingIndex === index });
      });
    }
    for (const light of this.scene.computedLights ?? []) {
      if (light.periodic !== periodic || !made(crystalsOf(light))) continue;
      add({ azimuth: light.sunAzimuth, elevation: light.sunElevation },
          { light, held: witness?.light === light });
    }
    return [...suns.values()];
  },

  /** Keep `light`, just computed for `scene`, for its sun to be picked again:
   *  in place of one of the same sun, tiling and crystals, and of the oldest where they
   *  come to more than COMPUTED_LIGHTS_MAX_BYTES. */
  _keepLight(scene, light) {
    const key = (l) => `${sunKey({ azimuth: l.sunAzimuth, elevation: l.sunElevation })} ` +
                       `${l.periodic} ${l.ice}`;
    const bytes = (l) => l.flux.byteLength + l.grid.byteLength;
    const all = [...(scene.computedLights ?? []).filter((l) => key(l) !== key(light)), light];
    while (all.length > 1 && all.reduce((n, l) => n + bytes(l), 0) > COMPUTED_LIGHTS_MAX_BYTES) {
      all.shift();
    }
    scene.computedLights = all;
  },

  /** Take a lighting there is already (one of precomputedSuns), in the sun
   *  and the air it was made in. Where glimpse draws, the sun and the haze
   *  move to its before witness draws with it. */
  async useLighting({ index, light, held: isHeld }) {
    const s = this._sunScreen;
    if (!s || s.computing) return;
    const { scene } = this;
    const { witness, witnessActive } = this.renderer;
    const held = isHeld ? witness : null;
    // Drawn with already, and glimpse not on its way with another sun.
    if (held && witnessActive && !s.preview) return;
    s.error = null;
    let loaded = null;
    try {
      if (!held) {
        const say = (message, share) => this._sayShare(message, share);
        loaded = await this._lightingScreen(scene, { light, index }, say);
        if (this._sunScreen !== s || this.scene !== scene) {
          loaded.destroy();
          return;
        }
      }
      const screen = held ?? loaded;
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
      loaded = null;
      await this._leaveSunScreenWith(screen);
      this.ui.say("Lighting model set to Witness.", 5);
    } catch (err) {
      loaded?.destroy();
      if (this._sunScreen !== s) return;
      console.error(err);
      s.error = err.message;
      this.ui.open("lighting");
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
      this.ui.open("lighting");
      return;
    }
    const abort = new AbortController();
    s.computing = { abort, stage: "Computing photon density", share: 0, recipe };
    // Whether this computation is still the one awaited.
    const wanted = () => this._sunScreen === s && s.computing?.abort === abort;
    this.ui.open("witnessComputing");
    const progress = (stage, share) => {
      if (!wanted()) return;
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
      if (!wanted() || this.scene !== scene) {
        screen.destroy();
        return;
      }
      // Kept for whoever asks how long it took (tools/witness_flight.mjs).
      this.lastLighting = {
        sun: { azimuth: recipe.sunAzimuth, elevation: recipe.sunElevation },
        photons: recipe.photons, walkSeconds: made.seconds,
        seconds: (performance.now() - t0) / 1000, stats: made.stats };
      this._keepLight(scene, made.light);
      const held = screen;
      screen = null;
      await this._leaveSunScreenWith(held);
      // What the next lighting's wait will be (sunScreenWait).
      const now = performance.now();
      keepRun(scene, {
        photons: recipe.photons, sunElevation: recipe.sunElevation,
        seconds: (now - t1) / 1000, walkSeconds: made.stats.seconds });
      this.ui.refreshSunScreen();
      this.ui.say("Witness photon density finished.", 6);
    } catch (err) {
      screen?.destroy();
      if (!wanted()) return;             // stopped
      console.error(err);
      s.computing = null;
      s.error = err.message;
      this.ui.open("lighting");
      // A sun aimed while witness drew is shown now that the card is free.
      if (s.aim) this._previewOrSay();
    }
  },

  /** Stop the lighting being computed: the computing panel's Cancel, and Esc
   *  there. Back to where it was asked for. */
  stopSunLighting() {
    const s = this._sunScreen;
    if (!s?.computing) return;
    this._abortSunLighting(s);
    this.ui.open("lighting");
    // A sun aimed while witness drew is shown now that the card is free.
    if (s.aim) this._previewOrSay();
  },

  _abortSunLighting(s) {
    const { abort } = s.computing;
    s.computing = null;
    abort.abort(new DOMException("computing the photon density was stopped", "AbortError"));
  },

  /**
   * Leave the sun screen: what draws goes on drawing, glimpse under the sun,
   * in the haze and tiled as chosen, and what is being computed stops. Called
   * by the UI whenever one of SUN_SCREEN_PANELS is left for anything else.
   */
  leaveSunScreen() {
    const s = this._sunScreen;
    if (!s) return;
    this._sunScreen = null;
    if (s.computing) this._abortSunLighting(s);
    this._wake("sun screen left");
    if (this.renderer.witnessActive) return;
    // From the screen's air to glimpse's own haze.
    this._keepHaze(s);
    this.crystals = s.crystals;
    this.renderer.resetAccumulation();
  },
};
