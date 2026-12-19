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

/** The renderer the page asks for: ?renderer=glimpse|witness, else
 *  DEFAULT_RENDERER. */
export function wantedRenderer(search = location.search) {
  const asked = new URLSearchParams(search).get("renderer");
  if (asked === null) return K.DEFAULT_RENDERER;
  if (!K.RENDERERS.includes(asked)) {
    throw new Error(`?renderer=${asked}: expected ${K.RENDERERS.join(" or ")}.`);
  }
  return asked;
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

/** What is said where witness is asked for and the case has no lighting. */
export const NO_LIGHTING =
  "this case has no ready-made lighting for witness.";

export const witnessing = {
  /** The lightings this scene's demo names: [] for a file, or a demo
   *  without any. */
  get sceneLightings() {
    return this.scene?.demoMeta ? demoLights(this.scene.demoMeta) : [];
  },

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
    await this.renderer.prepareWitness();
  },

  /** What the renderer says of witness's grid being filled again for a
   *  tier (Renderer._watchWitnessGrid): said when it is slow or fails, and
   *  the picture drawn again when it is in place. */
  _witnessGridEvent({ state, divisor, error }) {
    if (state === "slow" && this.renderer.witnessActive) {
      this.ui.notice("grid", "Preparing witness's grid of the depth toward the sun at " +
                             `${K.witnessGridName(divisor)}…`, 4,
                     () => this.renderer.witnessActive
                           && this.renderer.witness?.grid.wanted === divisor);
    } else if (state === "failed") {
      this.ui.say(`witness kept its grid of the depth toward the sun: filling it at ` +
                  `${K.witnessGridName(divisor)} failed (${error?.message || error}).`, 10);
    } else if (state === "done") {
      if (this.ui.panel === "quality") this.ui.open("quality");
      this._wake("witness grid");
    }
  },

  /**
   * Draw with `kind`'s march, as it stands: the checks are the caller's.
   * witness lets glimpse's stored sun shadows go; glimpse needs them held,
   * and after witness _showGlimpse makes them again first.
   */
  _showRenderer(kind) {
    // witness draws no false colour: ice detection goes off before it.
    if (kind === "witness" && this.iceModeOn) {
      this._iceLentByWitness = false;
      this.disableIceMode();
    }
    this.renderer.setRendererKind(kind);
    if (kind === "witness") this.renderer.releaseLightCache();
    // The two cost differently: the tier is measured again.
    this._beginAutoTier();
    this._wake("renderer");
    // The pause menu says which of the two is drawing, in more than one row.
    if (this.ui.panel === "main") this.ui.open("main");
  },

  /** glimpse, from witness or not: its stored sun shadows made first
   *  where witness let them go (_prepareGlimpseCache), the one wait. Throws
   *  what stops it, witness still drawing. */
  async _showGlimpse() {
    const scene = this.scene;
    await this._prepareGlimpseCache();
    if (this.scene !== scene) return;
    this._showRenderer("glimpse");
  },

  /**
   * glimpse's cache of the depth toward the sun, let go while witness
   * drew, made again and filled at once: 64 planes a step with the live
   * frames held off (the loop's _preparingGlimpse), said on screen unless
   * a still is being taken. A change of sun inside glimpse bakes it 8
   * planes a frame instead (setSun), as it always has. On a failure the
   * cache is let go again: witness is still drawing.
   */
  async _prepareGlimpseCache() {
    const r = this.renderer;
    if (r.lightCacheHeld) return;
    const scene = this.scene;
    this._preparingGlimpse = true;
    if (!this._capturing) this.ui.say("Preparing glimpse's stored sun shadows…", 4);
    try {
      await r.allocateLightCache();
      if (this.scene !== scene) return;
      r.startLightBake(this._viewKwargs());
      await r.finishLightBake();
      // Done on the card before glimpse's first frame and its probe.
      await r.device.queue.onSubmittedWorkDone();
    } catch (err) {
      if (r.witnessActive) r.releaseLightCache();
      throw err;
    } finally {
      this._preparingGlimpse = false;
      this._wake("glimpse's shadows");
    }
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
    if (!this.sceneLightings.length) throw new Error(NO_LIGHTING);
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
        throw new Error("witness's lighting is for this case " +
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

  /** Where a lighting is computed, as a sentence to follow one that says
   *  there is none; "" in a mode whose menu has no such row. */
  get whereLightingIsComputed() {
    return this.ui.allows("lightingModel")
      ? " Lighting model in the menu computes one." : "";
  },

  /** Whether witness has no lighting for the field as it tiles now, held
   *  or ready-made: picking it then opens the sun screen. */
  get witnessNeedsLighting() {
    const held = this.renderer.witness;
    if (held) return held.periodic !== this.renderer.periodic;
    return !this.sceneLightings.length || !this.readyMadeFitsTiling;
  },

  /** The pause menu's "Lighting model" (ui.js _lightingModelRow):
   *  glimpse <-> witness, said on screen either way. Where there is no
   *  lighting for the field as it tiles, it opens the sun screen, which
   *  computes one. */
  toggleRenderer() {
    const to = this.renderer.rendererKind === "witness" ? "glimpse" : "witness";
    const why = to === "witness" ? this.witnessUnavailable : null;
    if (why) {
      this.ui.say(`Not switched to witness: ${why}`, 8);
      return;
    }
    if (to === "witness" && this.witnessNeedsLighting) {
      this.openSunScreen();
      return;
    }
    const say = (message, share) => this.ui.say(
      `${message}${share > 0 && share < 1 ? ` (${(share * 100).toFixed(0)}%)` : ""}`, 6);
    const ice = to === "witness" && this.iceModeOn;
    this.setRenderer(to, say).then(() => {
      const w = this.renderer.witness;
      const off = ice && !this.iceModeOn
        ? "\n\nIce detection is off: glimpse draws it." : "";
      this.ui.say(to === "witness"
        ? `witness, lit by the sun at azimuth ${w.sunAzimuth}°, elevation ` +
          `${w.sunElevation}°.${off}`
        : "glimpse draws.", to === "witness" && off ? 8 : 5);
    }, (err) => {
      console.error(err);
      this.ui.say(`Not switched to ${to}: ${err.message}`, 8);
    });
  },
};
