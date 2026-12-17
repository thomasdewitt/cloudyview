// Viewer methods (witnessing): which march makes the picture, glimpse's or
// witness's, and witness's lighting: the ready-made ones a demo names in its
// meta.json ("lights"), fetched, checked against the demo and prepared
// (witnessscreen.js) only when witness is asked for.
//
// witness is lit by its lighting's sun. Moving the sun under it is the sun
// screen's work, still to come; until then the sun stays where the lighting
// has it, and saying so is the control's answer.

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

export const witnessing = {
  /** The lightings this scene's demo names: [] for a file, or a demo
   *  without any. */
  get sceneLightings() {
    return this.scene?.demoMeta ? demoLights(this.scene.demoMeta) : [];
  },

  /** Why witness cannot draw this scene, or null when it can (its
   *  lighting may still have to be loaded). */
  get witnessUnavailable() {
    if (!this.scene) return "nothing is loaded yet.";
    const problem = witnessProblem(this.scene);
    if (problem) return problem;
    if (!this.sceneLightings.length) {
      return "this case has no ready-made lighting yet, and choosing a sun " +
        "for witness is still to come.";
    }
    return null;
  },

  /**
   * Hold witness for the demo's first lighting: fetch it, read the ice
   * fraction where it has ice, check both against the demo's files, and
   * compute what is not shipped (WitnessScreen.create). Once per scene;
   * a second call waits for the first. `progress(message, share)`.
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
    const block = this.sceneLightings[0];
    const promise = (async () => {
      progress?.("Loading the lighting…", 0);
      const light = await fetchLight(`${scene.demoBase}/${block.file}`, {
        onProgress: (share) => progress?.("Loading the lighting…", share) });
      if (light.hasIce && !scene.iceTexture) {
        await this.readIceFraction(scene, (message, share) => progress?.(message, share));
      }
      if (this.scene !== scene) return;
      requireDemo(light, scene.demoMeta, scene.demoTrailers);
      progress?.("Preparing the lighting…", 0);
      // Tiled as the lighting was made: the case's own tiling, which
      // requireDemo held it to.
      const screen = await WitnessScreen.create(this.device, scene, light,
                                                { periodic: light.periodic,
                                                  floor: wantedWitnessFloor() });
      if (this.scene !== scene) {
        screen.destroy();
        return;
      }
      this.renderer.setWitness(screen);
      this.renderer.onWitnessProblem = (message) => this.ui.say(message, 10);
      await this.renderer.prepareWitness();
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
    this.renderer.setRendererKind(kind);
    // The two cost differently: the tier is measured again.
    this._beginAutoTier();
    this._wake("renderer");
  },

  /** G: glimpse <-> witness, said on screen either way. */
  toggleRenderer() {
    const to = this.renderer.rendererKind === "witness" ? "glimpse" : "witness";
    const say = (message, share) => this.ui.say(
      `${message}${share > 0 && share < 1 ? ` (${(share * 100).toFixed(0)}%)` : ""}`, 6);
    this.setRenderer(to, say).then(() => {
      const w = this.renderer.witness;
      this.ui.say(to === "witness"
        ? `witness, lit by the sun at azimuth ${w.sunAzimuth}°, elevation ` +
          `${w.sunElevation}°. G for glimpse.`
        : "glimpse. G for witness.", 5);
    }, (err) => {
      console.error(err);
      this.ui.say(`Not switched to ${to}: ${err.message}`, 8);
    });
  },
};
