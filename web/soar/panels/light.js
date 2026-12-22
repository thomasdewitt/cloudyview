// The lighting screen (UI methods): which model lights the picture, and the
// sun; for witness also the air and the photons of its light. glimpse's is
// the panel "sun", witness's "witnessSun" (viewer/sunscreen.js does what it
// asks) and "witnessComputing"; a mode without the choice of model has the
// sun alone, under witness as the case's ready-made ones ("readySuns").

"use strict";

import * as K from "../constants.js";
import { PHOTON_CHOICES, SUN_SCREEN_HAZE_SLIDER, hazeDryOfSlider } from "../witnessscreen.js";
import { compassOf } from "../spectral.js";
import { el, item, segmented, sliderRow, sunWords } from "./widgets.js";

/** sunWords as the start of a line. */
const sunTitle = (azimuth, elevation) => {
  const words = sunWords(azimuth, elevation);
  return words[0].toUpperCase() + words.slice(1);
};

export const lightPanels = {
  /** Open the lighting screen of the model that is drawing. */
  openLight() {
    if (!this.app.renderer.witnessActive) this.open("sun");
    else if (this.allows("lightingModel")) this.app.openSunScreen();
    else if (this._readySuns().some(({ held }) => !held)) this.open("readySuns");
    else this.open("main");
  },

  /** The lighting screen's head: its title and, in a mode that has it, the
   *  choice of model at the line's end, `on` the one chosen. */
  _lightHead(on) {
    if (!this.allows("lightingModel")) return this._header(null, "Time of day");
    const app = this.app;
    const head = this._header(null, "Lighting model & time of day");
    head.classList.add("light-head");
    const why = app.witnessUnavailable;
    const choice = segmented(
      [[K.RENDERER_NAMES.glimpse, "glimpse"],
       [K.RENDERER_NAMES.witness, "witness", why ? { disabled: true, tip: why } : {}]],
      (kind) => kind === on,
      (kind) => app.pickRenderer(kind));
    choice.classList.add("model");
    head.append(choice);
    return head;
  },

  _panel_sun() {
    const m = this.menu;
    m.append(this._lightHead("glimpse"));
    this._sunControls("sun", m);
    m.append(el("div", "divider"));
    m.append(this._backButton());
  },

  /** The case's ready-made lightings for the field as it tiles:
   *  { index, sun, held }. */
  _readySuns() {
    const app = this.app;
    if (!app.readyMadeFitsTiling) return [];
    return app.sceneLightings.map(({ sun }, index) => (
      { index, sun, held: app.renderer.witness?.lightingIndex === index }));
  },

  /** Time of day under witness in a mode that computes no lighting: the
   *  ready-made ones, to pick from. */
  _panel_readySuns() {
    const m = this.menu;
    m.append(this._header(null, "Time of day"));
    for (const { index, sun, held } of this._readySuns()) {
      m.append(item(sunTitle(sun.azimuth, sun.elevation),
                    held ? "The sun now" : "Loads its light",
                    () => this.app.takeReadyMade(index), { disabled: held }));
    }
    m.append(el("div", "divider"));
    m.append(this._backButton());
  },

  /** The sun's presets, its two sliders and the readout, put in `m` and
   *  moving the sun as they go (aimedSun); a preset re-opens `panel`, and
   *  `onMove` is called as a slider moves it. */
  _sunControls(panel, m, onMove = null) {
    const app = this.app;
    m.append(segmented(
      K.SUN_PRESETS.map((p) => [
        p.name[0].toUpperCase() + p.name.slice(1), p.name]),
      (name) => {
        const p = K.SUN_PRESETS.find((q) => q.name === name);
        const { azimuth, elevation } = app.aimedSun;
        return p && Math.abs(elevation - p.elevation) < 0.05
          && Math.abs((azimuth - p.azimuth) % 360.0) < 0.05;
      },
      (name) => {
        const p = K.SUN_PRESETS.find((q) => q.name === name);
        app.setSun({ azimuth: p.azimuth, elevation: p.elevation });
        this.open(panel);
      }));

    m.append(el("div", "divider"));
    const readout = el("div", "row");
    const refresh = () => {
      const { azimuth, elevation } = app.aimedSun;
      readout.textContent =
        `Zenith ${(90.0 - elevation).toFixed(1)}° · elevation ` +
        `${elevation.toFixed(1)}° · azimuth ` +
        `${azimuth.toFixed(0)}° (${compassOf(azimuth)})`;
    };
    const opened = app.aimedSun;
    m.append(sliderRow("Solar zenith", {
      min: 0, max: 90 - K.MIN_SUN_ELEVATION_DEG, step: 0.5,
      value: 90.0 - opened.elevation, format: (v) => `${v.toFixed(1)}°`,
      onInput: (v) => { app.setSun({ zenith: v }); refresh(); onMove?.(); },
    }));
    m.append(sliderRow("Solar azimuth", {
      min: 0, max: 360, step: 1, value: opened.azimuth,
      format: (v) => `${v.toFixed(0)}°`,
      onInput: (v) => { app.setSun({ azimuth: v }); refresh(); onMove?.(); },
    }));
    refresh();
    m.append(readout);
  },

  /**
   * The sun screen (viewer/sunscreen.js): another sun for witness is another
   * lighting, a ready-made one of the case's or one computed for the sun
   * aimed here. Where the picture is glimpse's meanwhile, the panel says so.
   * Docked under that picture, so it is laid out wide and short: the sun,
   * the air and the photons side by side (viewer.css .sun-cols), the
   * ready-made lightings above them, what to do with them below.
   */
  _panel_witnessSun() {
    const app = this.app;
    const m = this.menu;
    const s = app.sunScreen;
    m.append(this._lightHead("witness"));
    const preview = el("div", "row note");
    m.append(preview);
    if (s?.error) m.append(el("div", "row note", `Not done: ${s.error}`));
    const tiling = app.sunScreenTilingNote();
    if (tiling) m.append(el("div", "row note", tiling));
    // The case's own lightings are for its own tiling.
    const lightings = app.readyMadeFitsTiling ? app.sceneLightings : [];
    if (lightings.length) {
      const ready = el("div", "sun-ready");
      ready.append(el("h3", null, "Ready-made"));
      lightings.forEach((block, i) => {
        const held = app.renderer.witness?.lightingIndex === i;
        ready.append(item(
          sunTitle(block.sun.azimuth, block.sun.elevation),
          held ? "Current" : null, () => app.useLighting(i)));
      });
      m.append(ready);
    }
    const cols = el("div", "sun-cols");
    const column = (title) => {
      const col = el("div", "col");
      col.append(el("h3", null, title));
      cols.append(col);
      return col;
    };
    this._sunControls("witnessSun", column("Sun"), () => { sayWaits(); refresh(); });
    if (s) this._sunScreenAir(s, column("Air"));
    let recipe = null;
    let why = null;
    try {
      recipe = app.sunScreenRecipe();
    } catch (err) {
      why = err.message;
    }
    // The photons, the reader's: fewer for a slower machine. The wait of
    // each is said once this case has been computed here: before that this
    // machine's time is not known.
    const million = (n) => `${(n / 1e6).toLocaleString("en-US")} million`;
    const photons = column("Photons");
    photons.append(segmented(
      // "1 M", not "1 million": three words a chip wrap the row in a
      // narrow column or a wider face. The note below spells them out.
      PHOTON_CHOICES.map((n) => [`${(n / 1e6).toLocaleString("en-US")} M`, String(n)]),
      (v) => Number(v) === app.lightingPhotons,
      (v) => { app.setLightingPhotons(Number(v)); this.open("witnessSun"); }));
    const waitsNote = el("div", "row note");
    photons.append(waitsNote);
    m.append(cols);
    const compute = item("Compute photon density for this sun", recipe ? " " : why,
                         () => app.computeSunLighting());
    compute.classList.add("go");
    // The waits are of the timed sun nearest this one in height, and named
    // as that sun's where it is another: they follow the sun as it moves.
    const sayWaits = () => {
      const { elevation } = app.aimedSun;
      const timed = app.sunScreenTimed?.elevation ?? elevation;
      const at = Math.round(timed) === Math.round(elevation)
        ? "" : ` with the sun at ${Math.round(timed)}°`;
      const waits = PHOTON_CHOICES.map((n) => [n, app.sunScreenWait(n)]);
      waitsNote.textContent = waits.every(([, w]) => w)
        ? `On this machine${at}: ` +
          `${waits.map(([n, w]) => `${million(n)} ${w}`).join(" · ")}.` +
          (at && timed > elevation ? " A lower sun can take longer." : "")
        : "More photons, less noise in the light, and a longer wait: a " +
          "million suits a laptop, a hundred million a fast graphics card.";
      if (!recipe) return;
      const wait = app.sunScreenWait(recipe.photons);
      compute.children[1].textContent =       // its note
        `${recipe.photons.toLocaleString("en-US")} photons` +
        (wait ? `, ${wait}${at}` : "");
    };
    sayWaits();
    const foot = this._sunScreenFoot(compute);
    m.append(foot);
    // What a move of the sun or the haze changes: whose picture it is, and
    // what leaving undoes.
    const refresh = () => {
      preview.textContent = app.renderer.witnessActive
        ? "" : "The picture is Glimpse's, to aim the sun by.";
      foot.refresh();
    };
    this._refreshWitnessSun = refresh;
    refresh();
  },

  /** The sun screen's foot: `items`, then the way out, on one line: Cancel,
   *  saying what it puts back, or Back where nothing was changed. */
  _sunScreenFoot(...items) {
    const foot = el("div", "sun-foot");
    const back = item("Cancel", " ", () => this.open("main"));
    foot.append(...items, back);
    foot.refresh = () => {
      const changed = Boolean(this.app.sunScreen?.computing) || this.app.sunScreenChanged;
      back.children[0].textContent = changed ? "Cancel" : "Back";
      back.children[1].textContent = changed ? this._sunScreenBack() : "";
    };
    foot.refresh();
    return foot;
  },

  /** The sun screen's air: its dry haze at the ground, the quantity, range,
   *  step and words of behold's row in the capture panel, and what glimpse
   *  draws for it meanwhile (viewer/sunscreen.js sunScreenPreview); put in
   *  the column `m`. */
  _sunScreenAir(s, m) {
    const app = this.app;
    const km = (d) => `${d < 10 ? d.toFixed(1) : d.toFixed(0)} km`;
    const note = el("div", "row note");
    const held = el("div", "row warn");
    const refresh = () => {
      const air = app.sunScreenAir;
      const p = app.sunScreenPreview;
      note.textContent =
        "Haze is the dry aerosol's extinction at sea level, per metre; the " +
        `humidity (${Math.round(air.relative_humidity * 100)}%) swells it. ` +
        `Light at the ground falls to 1/e in ${km(p.eFoldingKm)}, the ` +
        "molecules included. Glimpse draws a haze about as thick, thinning " +
        "with height as Witness's does.";
      // Empty, the row is not drawn (viewer.css .row.warn:empty).
      held.textContent = p.held
        ? `Glimpse's haze goes no ${p.held === "haziest" ? "thicker" : "thinner"}: ` +
          `the picture here is held at 1/e in ${km(p.heldKm)}.`
        : "";
    };
    const { min, max, step } = SUN_SCREEN_HAZE_SLIDER;
    m.append(sliderRow("Dry haze at the ground", {
      min, max, step, value: s.hazeDry * 1e5,
      format: (v) => `${v.toFixed(1)}e-5`,
      onInput: (v) => {
        app.setSunScreenHaze(hazeDryOfSlider(v));
        refresh();
        this._refreshWitnessSun?.();
      },
    }));
    refresh();
    m.append(note, held);
  },

  /** What the sun screen's Cancel puts back: glimpse alone, where witness
   *  has no lighting to go back to. */
  _sunScreenBack() {
    if (!this.app.renderer.witness) return "Back to Glimpse";
    const s = this.app.sunScreen;
    const tiling = s && s.before.periodic !== this.app.renderer.periodic;
    return tiling ? "Back to the sun, the tiling and the lighting you had"
                  : "Back to the sun and the lighting you had";
  },

  /** The sun screen while the photon density is computed: how far it is,
   *  and Cancel. refreshSunScreen keeps the bar. */
  _panel_witnessComputing() {
    const m = this.menu;
    const c = this.app.sunScreen?.computing;
    m.append(this._header(null, "Computing photon density"));
    if (c) {
      m.append(el("div", "row note",
                  `For the sun at elevation ${c.recipe.sunElevation.toFixed(1)}°, ` +
                  `azimuth ${c.recipe.sunAzimuth.toFixed(0)}°, the field ` +
                  `${this.app.renderer.periodic ? "tiled" : "untiled"}: ` +
                  `${c.recipe.photons.toLocaleString("en-US")} photons, in dry ` +
                  `haze ${(c.recipe.air.haze_dry * 1e5).toFixed(1)}e-5 per metre.`));
    }
    const stage = el("div", "row");
    const bar = el("div", "progress-bar");
    bar.append(el("span"));
    m.append(stage, bar);
    this._sunProgress = { stage, bar };
    this.refreshSunScreen();
    m.append(this._sunScreenFoot());
  },

  /** Bring the panel up to the sun screen's state: whose picture it is, or
   *  the computing panel's stage and bar. A stage with no share yet (null)
   *  is its line alone over an empty bar. */
  refreshSunScreen() {
    if (this.panel === "witnessSun") this._refreshWitnessSun?.();
    const c = this.app.sunScreen?.computing;
    if (this.panel !== "witnessComputing" || !this._sunProgress || !c) return;
    if (c.share === null) {
      this._sunProgress.stage.textContent = c.stage;
      this._sunProgress.bar.firstChild.style.width = "0%";
      return;
    }
    const share = Math.max(0, Math.min(1, c.share ?? 0));
    this._sunProgress.stage.textContent =
      `${c.stage.replace(/…$/, "")} — ${(share * 100).toFixed(0)}%`;
    this._sunProgress.bar.firstChild.style.width = `${share * 100}%`;
  },
};
