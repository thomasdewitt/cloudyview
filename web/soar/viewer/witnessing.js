// Viewer methods (witnessing): which march makes the picture, glimpse's or
// witness's, and witness's lighting: the ready-made ones a demo names in its
// meta.json ("lights"), fetched, checked against the demo and prepared
// (witnessscreen.js) only when witness is asked for, or one computed for
// another sun on the sun screen (viewer/sunscreen.js).
//
// witness is lit by its lighting's sun. The sun is never moved under it:
// another sun is another lighting, and that is the sun screen's work.

"use strict";

import * as K from "../constants.js";
import { mod360 } from "../spectral.js";
import { demoLights, fetchLight, requireDemo } from "../lightfile.js";
import { WITNESS_FLOORS, WitnessScreen, witnessProblem } from "../witnessscreen.js";

/** The renderer the page's address asks for, ?renderer=glimpse|witness, or
 *  null where it does not say. For tools and tests, and it holds in every
 *  mode. */
export function wantedRenderer(search = location.search) {
  const asked = new URLSearchParams(search).get("renderer");
  if (asked === null) return null;
  if (!K.RENDERERS.includes(asked)) {
    throw new Error(`?renderer=${asked}: expected ${K.RENDERERS.join(" or ")}.`);
  }
  return asked;
}

/**
 * "witness" or "glimpse" for a visitor who is not offered the choice (a mode
 * whose menu has no lighting model), on one case: the whole rule, here.
 * `lighting`: whether the case has a ready-made lighting for the field as it
 * tiles, and witness can draw it; nothing is computed unasked. `holdsRate`:
 * whether this machine flies witness at the frame rate the automatic tier
 * asks for, or null where that has not been measured, which is not a yes.
 *
 * Thomas, 2026-12-18: "Basic mode gets witness if it is performant enough,
 * otherwise glimpse."
 */
export function rendererFor({ lighting, holdsRate }) {
  return lighting && holdsRate === true ? "witness" : "glimpse";
}

/** What witness draws below the field: ?witnessFloor=sea|black, else the
 *  sea. Black is for tests. */
export function wantedWitnessFloor(search = location.search) {
  const asked = new URLSearchParams(search).get("witnessFloor");
  if (asked === null) return "sea";
  if (!WITNESS_FLOORS.includes(asked)) {
    throw new Error(`?witnessFloor=${asked}: expected ${WITNESS_FLOORS.join(" or ")}.`);
  }
  return asked;
}

/** The ready-made lightings `scene`'s demo names: [] for a file, or a demo
 *  without any. */
export const lightingsOf = (scene) => (scene?.demoMeta ? demoLights(scene.demoMeta) : []);

/** Why witness is not flown where the case has no lighting made for it. */
export const NO_LIGHTING =
  "no precomputed Witness photon density field exists";

const NOT_WANTED = new Error("glimpse is no longer wanted");

export const witnessing = {
  get sceneLightings() { return lightingsOf(this.scene); },

  /** Why witness cannot draw this scene with any lighting, or null when
   *  it can (a lighting may still have to be loaded or computed). */
  get witnessUnavailable() {
    if (!this.scene) return "nothing is loaded yet.";
    return witnessProblem(this.scene);
  },

  /**
   * A WitnessScreen of `scene` lit by `light` (the march's light), tiled as
   * the lighting was made, over the floor the page asks for; not held yet.
   * The scene's ice fraction is read first where the lighting has ice.
   * `progress(message, share)`.
   */
  async _screenFor(scene, light, progress = null) {
    if (light.hasIce && !scene.iceTexture) {
      await this.readIceFraction(scene, (message, share) => progress?.(message, share));
    }
    progress?.("Preparing the lighting…", null);
    return WitnessScreen.create(this.device, scene, light, {
      periodic: light.periodic, floor: wantedWitnessFloor(),
      grid: this.renderer.witnessGridRule,
      onProgress: (share) => progress?.("Preparing the lighting…", share) });
  },

  /** The demo's ready-made lighting `index`, fetched, checked against the
   *  demo's files and prepared: a WitnessScreen, not held yet. */
  async _readyMadeScreen(scene, index, progress = null) {
    const block = this.sceneLightings[index];
    if (!block) throw new Error(`this case has no ready-made lighting ${index}`);
    progress?.("Loading the lighting…", 0);
    const light = await fetchLight(`${scene.demoBase}/${block.file}`, {
      onProgress: (share) => progress?.("Loading the lighting…", share) });
    requireDemo(light, scene.demoMeta, scene.demoTrailers);
    const screen = await this._screenFor(scene, light, progress);
    screen.lightingIndex = index;
    return screen;
  },

  /** Hold `screen` as witness's lighting, letting the one held before go. */
  async _holdScreen(screen) {
    this.renderer.setWitness(screen);
    this.renderer.onWitnessProblem = (message) => this.ui.say(message, 10);
    this.renderer.onWitnessGrid = (event) => this._witnessGridEvent(event);
    await this.renderer.prepareScreen(screen);
  },

  /** What the renderer says of witness's grid being filled again for a
   *  tier (Renderer._watchWitnessGrid): said when it is slow or fails, and
   *  the picture drawn again when it is in place. */
  _witnessGridEvent({ state, divisor, error }) {
    if (state === "slow" && this.renderer.witnessActive) {
      this.ui.notice("grid", "Preparing Witness's shadows…", 4,
                     () => this.renderer.witnessActive
                           && this.renderer.witness?.grid.wanted === divisor);
    } else if (state === "failed") {
      this.ui.say("Witness could not change its shadow resolution: " +
                  `${error?.message || error}`, 10);
    } else if (state === "done") {
      if (this.ui.panel === "quality") this.ui.open("quality");
      this._wake("witness grid");
    }
  },

  /**
   * Draw with `kind`'s march, as it stands: the checks are the caller's.
   * witness lets go of what glimpse draws with; glimpse needs it held, and
   * after witness _showGlimpse makes it again first.
   */
  _showRenderer(kind) {
    // witness draws no false colour: ice detection goes off before it.
    if (kind === "witness") this.disableIceMode();
    this.renderer.setRendererKind(kind);
    if (kind === "witness") this.renderer.releaseGlimpse();
    // The two cost differently: the tier is measured again, where it is the
    // app's choice.
    if (this._autoTier) this._beginAutoTier();
    else this._keepTierChosen();
    this._wake("renderer");
    // The pause menu says which of the two is drawing, in more than one row;
    // and the sun panel moves glimpse's sun, which witness's is not.
    if (this.ui.panel === "main") this.ui.open("main");
    else if (kind === "witness" && this.ui.panel === "sun") this.ui.openLight();
  },

  /** glimpse, from witness or not: what it draws with made first where
   *  witness let it go (_prepareGlimpse), the one wait, with
   *  witness drawing. `wanted` is asked meanwhile and after: where it says
   *  no, witness stays. Throws what stops it, witness still drawing. */
  async _showGlimpse(wanted = () => true) {
    const { scene } = this;
    // No longer where another that waited for the same light has shown it.
    const due = () => this.scene === scene && wanted() && this.renderer.witnessActive;
    do {
      await this._prepareGlimpse(wanted);
      // A still or a video begun meanwhile has the renderer until it ends,
      // and a still lets glimpse's light go then (_captureWith).
      await this._capture?.ended;
    } while (due() && !this.renderer.glimpseReady);
    if (due()) this._showRenderer("glimpse");
  },

  /**
   * What glimpse draws the scene with, made for the view: by day its quick
   * light (quickscreen.js), for which the scene's ice is read where it has
   * any; else the stored sun shadows of its own march, which are baked a few
   * planes a frame from here on, the march going to the sun itself meanwhile.
   * `sharing` where frames are drawn meanwhile. `progress(message, share)`.
   */
  async _makeGlimpseLight(progress = null, {
    sharing = false, onShare = null, scene = this.scene, renderer: r = this.renderer,
    view = null, wanted = () => this.renderer === r } = {}) {
    view ??= this._viewKwargs();
    if (!r.glimpseIsQuick) {
      await r.allocateLightCache();
      r.startLightBake(view);
      return;
    }
    if (scene.hasIce && !scene.iceTexture) {
      await this.readIceFraction(scene, (message, share) => progress?.(message, share),
                                 { renderer: r, wanted });
    }
    if (!wanted()) return;
    r.onGlimpseLight = (err) => this._glimpseLightEvent(err);
    r.onWitnessProblem = (message) => this.ui.say(message, 10);
    r.onWitnessGrid = (event) => this._witnessGridEvent(event);
    await r.lightGlimpse(view, {
      floor: wantedWitnessFloor(), sharing,
      onProgress: (share) => {
        progress?.("Lighting the cloud…", share);
        onShare?.(share);
      } });
  },

  /** glimpse's light has followed the view to another sun, haze or tiling:
   *  the picture is drawn again. Where it could not, that is said, and the
   *  light in hand stays. */
  _glimpseLightEvent(err) {
    if (err) {
      console.error(err);
      this.ui.say(`Glimpse could not light this view: ${err.message}`, 8);
    }
    this._wake("glimpse's light");
  },

  /** A scene that has lost its nest is one glimpse draws by day: its light is
   *  made, its own march drawing meanwhile, whose shadows then go. */
  async _glimpseWithoutNest() {
    const { renderer: r } = this;
    if (!r.glimpseIsQuick || r.witnessActive) return;
    try {
      await this._makeGlimpseLight(null, { sharing: true });
      if (this.renderer === r && !r.iceModeActive) r.releaseLightCache();
    } catch (err) {
      if (this.renderer === r) this._glimpseLightEvent(err);
      return;
    }
    this._wake("glimpse's light");
  },

  /**
   * What glimpse draws with, let go while witness drew, made again while
   * witness's frames go on, their times told to neither the probe nor the
   * governor (the loop's _preparingGlimpse): its quick light by day, or its
   * own march's stored sun shadows (shareLightBake). How far it is stays on
   * screen until it is done. For a still, which owns the card, it is made at
   * once and not spoken of.
   *
   * A second call waits for the first. Once no caller's `wanted` says yes,
   * or on a failure, it is let go again: witness is still drawing.
   */
  _prepareGlimpse(wanted = () => true) {
    const { scene, renderer: r } = this;
    if (this._preparingGlimpse?.scene === scene) {
      this._preparingGlimpse.wanted.push(wanted);
      return this._preparingGlimpse.promise;
    }
    if (r.glimpseReady) return Promise.resolve();
    const fill = { scene, wanted: [wanted] };
    this._preparingGlimpse = fill;
    let said = null;
    const say = (share) => {
      const percent = Math.round(100 * share);
      if (this._capturing || percent === said) return;
      said = percent;
      this._sayShare("Preparing Glimpse…", share);
    };
    const asked = () => {
      if (this.scene !== scene || !fill.wanted.some((w) => w())) throw NOT_WANTED;
    };
    fill.promise = (async () => {
      try {
        say(0);
        await this._makeGlimpseLight(null, { sharing: !this._capturing,
          onShare: (share) => { asked(); say(share); } });
        asked();
        if (r.lightBakePending) {
          if (this._capturing) await r.finishLightBake();
          else await r.shareLightBake({ onProgress: (share) => { asked(); say(share); } });
        }
        // Done on the card before glimpse's first frame and its probe.
        await r.device.queue.onSubmittedWorkDone();
        asked();
      } catch (err) {
        // Another field's light, where there is one by now, is its own.
        if (this.scene === scene && r.witnessActive) r.releaseGlimpse();
        if (err !== NOT_WANTED) throw err;
      } finally {
        if (this._preparingGlimpse === fill) this._preparingGlimpse = null;
        this._wake("glimpse's light");
      }
    })();
    return fill.promise;
  },

  /**
   * Hold witness for the demo's first lighting (_readyMadeScreen). Once
   * per scene; a second call waits for the first. `progress(message,
   * share)`.
   */
  async _holdWitness(progress = null) {
    const scene = this.scene;
    if (this.renderer.witness) return;
    if (this._witnessLoading?.scene === scene) {
      await this._witnessLoading.promise;
      return;
    }
    const why = this.witnessUnavailable;
    if (why) throw new Error(why);
    if (!this.sceneLightings.length) throw new Error(`${NO_LIGHTING}.`);
    const promise = (async () => {
      const screen = await this._readyMadeScreen(scene, 0, progress);
      if (this.scene !== scene) {
        screen.destroy();
        return;
      }
      await this._holdScreen(screen);
    })();
    this._witnessLoading = { scene, promise };
    try {
      await promise;
    } finally {
      if (this._witnessLoading?.promise === promise) this._witnessLoading = null;
    }
  },

  /**
   * Draw with `kind`'s march, "glimpse" or "witness". witness's lighting is
   * loaded first where it is not held yet, and the sun goes to the
   * lighting's. Throws what stops it; the toggle says it.
   */
  async setRenderer(kind, progress = null) {
    if (!K.RENDERERS.includes(kind)) {
      throw new Error(`unknown renderer '${kind}': ${K.RENDERERS.join(", ")}`);
    }
    if (kind === this.renderer.rendererKind) return;
    const scene = this.scene;
    if (kind === "witness") {
      await this._holdWitness(progress);
      if (this.scene !== scene) return;
      if (this.renderer.periodic !== this.renderer.witness.periodic) {
        throw new Error("Witness's lighting is for this field " +
                        `${this.renderer.witness.periodic ? "tiled" : "untiled"}; ` +
                        "set the tiling back to fly it");
      }
      const w = this.renderer.witness;
      this.setSun({ azimuth: w.sunAzimuth, elevation: w.sunElevation });
      if (this.sunAzimuth !== mod360(w.sunAzimuth) ||
          this.sunElevation !== w.sunElevation) {
        throw new Error(`the lighting's sun (elevation ${w.sunElevation} deg) ` +
                        "is outside the sun the viewer flies under");
      }
    }
    if (kind === "glimpse") await this._showGlimpse();
    else this._showRenderer(kind);
  },

  /** Whether this machine flies witness fast enough for rendererFor, or null
   *  while nothing has been measured on this field. It is asked when a
   *  field loads, on coming to basic, and each time the tier probe settles,
   *  when tierMeasured has what it found. Once witness has been flown the
   *  answer is its own measurement and nothing else, whatever glimpse was
   *  measured at, or the two renderers would take turns: a witness found too
   *  slow is not tried again on this field. At the cheapest tier it needs
   *  room under the line the governor refuses it at in flight
   *  (K.WITNESS_GIVEN_UNDER_SHARE of K.WITNESS_HOLDS_RATE_MS), or a machine
   *  on the line is given it and has it taken away.
   *  Before that it is whether glimpse's measurement makes witness worth
   *  trying (K.WITNESS_TRIED_UNDER_GLIMPSE_MS). Anything else that finds
   *  witness too slow on this field says so through refuseWitness, and that
   *  no is kept as the probe's is. */
  get witnessHoldsRate() {
    const { witness, glimpse, witnessRefused } = this.tierMeasured ?? {};
    const floor = K.QUALITY_TIERS_CHEAPEST_FIRST[0];
    if (witnessRefused) return false;
    if (witness) {
      return witness.tier !== floor
        || witness.ms <= K.WITNESS_GIVEN_UNDER_SHARE * K.WITNESS_HOLDS_RATE_MS;
    }
    if (glimpse) return glimpse.tier !== floor || glimpse.ms <= K.WITNESS_TRIED_UNDER_GLIMPSE_MS;
    return null;
  },

  /**
   * Witness is too slow on this field, for `reason` (a few words, for the
   * console): witnessHoldsRate is no until another field loads, whatever
   * the probe measured, and the renderer is picked again, which in a mode
   * that picks puts glimpse back. For what the tier probe cannot see, such
   * as a flight that misses the rate at the cheapest tier.
   */
  refuseWitness(reason) {
    if (typeof reason !== "string" || !reason) {
      throw new Error("refuseWitness: say why, in a few words");
    }
    this.tierMeasured.witnessRefused = reason;
    console.info(`soar: witness is not flown on this field again: ${reason}`);
    return this.flyRendererPicked();
  },

  /** The renderer flown where the choice is not the visitor's: the
   *  address's, where that is glimpse or witness can fly here, else
   *  rendererFor's. null in a mode whose menu offers the lighting model. */
  get rendererPicked() {
    if (this.ui.allows("lightingModel")) return null;
    const lighting = !this.witnessUnavailable && this.readyMadeFitsTiling &&
                     this.sceneLightings.length > 0;
    const asked = wantedRenderer();
    if (asked === "glimpse") return asked;
    if (asked === "witness" && (lighting || this.renderer.witnessActive)) return asked;
    return rendererFor({ lighting, holdsRate: this.witnessHoldsRate });
  },

  /** On coming to a mode without the choice, in flight, and when the tier
   *  probe has settled in one: draw with the renderer picked for it, and say
   *  so where that is another. witness's lighting takes a while to load, and
   *  what is picked is asked again after it: a visitor back in a mode with
   *  the choice by then keeps what they fly there. */
  async flyRendererPicked() {
    const { scene } = this;
    const kind = this.rendererPicked;
    if (!scene || kind === null || kind === this.renderer.rendererKind) return;
    try {
      if (kind === "witness") {
        await this._holdWitness((message, share) => this._sayShare(message, share));
        if (this.scene !== scene || this.rendererPicked !== kind) return;
      }
      if (kind === "glimpse") await this._showGlimpse(() => this.rendererPicked === kind);
      else await this.setRenderer(kind);
      if (this.scene !== scene || this.renderer.rendererKind !== kind) return;
      this.ui.say(`Lighting model set to ${K.RENDERER_NAMES[kind]}.`, 4);
    } catch (err) {
      console.error(err);
      this.ui.say(`Could not switch to ${K.RENDERER_NAMES[kind]}: ${err.message}`, 8);
    }
  },

  /** Say a wait's line, with how far it is where that is known. */
  _sayShare(message, share) {
    this.ui.say(`${message}${share > 0 && share < 1
      ? ` (${(share * 100).toFixed(0)}%)` : ""}`, 6);
  },

  /**
   * Under witness, draw with another of the case's ready-made lightings,
   * `index` of sceneLightings, and move the sun to its: the whole of Time of
   * day in a mode that computes none (panels/light.js _panel_readySuns). The one held
   * draws until the new one is ready.
   */
  async takeReadyMade(index) {
    if (this._takingReadyMade || this.renderer.witness?.lightingIndex === index) return;
    const scene = this.scene;
    this._takingReadyMade = true;
    try {
      const screen = await this._readyMadeScreen(
        scene, index, (message, share) => this._sayShare(message, share));
      if (this.scene !== scene || !this.renderer.witnessActive ||
          screen.periodic !== this.renderer.periodic) {
        screen.destroy();
        return;
      }
      // The sun is the lighting's, in the same step as the lighting itself.
      this.sunAzimuth = mod360(screen.sunAzimuth);
      this.sunElevation = screen.sunElevation;
      await this._holdScreen(screen);
      this._wake("another lighting");
      if (this.ui.panel === "readySuns") this.ui.open("readySuns");
    } catch (err) {
      console.error(err);
      this.ui.say(`Could not load that lighting: ${err.message}`, 8);
    } finally {
      this._takingReadyMade = false;
    }
  },

  /** Whether witness has no lighting for the field as it tiles now, held
   *  or ready-made: picking it then opens the sun screen. */
  get witnessNeedsLighting() {
    const held = this.renderer.witness;
    if (held) return held.periodic !== this.renderer.periodic;
    return !this.sceneLightings.length || !this.readyMadeFitsTiling;
  },

  /**
   * The lighting screen's choice of model (panels/light.js), and the only
   * way a hand changes it: `to`, "glimpse" or "witness", said on screen once
   * it draws. Where there is no lighting for the field as it tiles, witness
   * opens the sun screen, which computes one. Picked on that screen, glimpse
   * keeps the sun aimed there.
   */
  async pickRenderer(to) {
    const name = K.RENDERER_NAMES[to];
    const why = to === "witness" ? this.witnessUnavailable : null;
    if (why) {
      this.ui.say(`Could not switch to ${name}: ${why}`, 8);
      return;
    }
    if (to === this.renderer.rendererKind && !(to === "glimpse" && this.sunScreen)) return;
    if (to === "witness" && this.witnessNeedsLighting) {
      this.openSunScreen();
      return;
    }
    const { scene } = this;
    try {
      if (to === "glimpse" && this.sunScreen) await this._leaveSunScreenForGlimpse();
      else await this.setRenderer(to, (message, share) => this._sayShare(message, share));
    } catch (err) {
      console.error(err);
      this.ui.say(`Could not switch to ${name}: ${err.message}`, 8);
      return;
    }
    // Not so where the choice was taken back, or the field went, meanwhile.
    if (this.scene !== scene || this.renderer.rendererKind !== to
        || (to === "glimpse" && this.sunScreen)) return;
    this.ui.say(`Lighting model set to ${name}.`, 5);
    // The screen is left as it is chosen from, on the other's panel (for
    // witness _showRenderer has seen to it).
    if (this.ui.panel === "witnessSun" && to === "glimpse") this.ui.openLight();
  },
};
