// The panels that choose the sun and, for witness, its light (UI methods):
// viewer/sunscreen.js does what they ask.

"use strict";

import * as K from "../constants.js";
import { PHOTON_CHOICES, SUN_SCREEN_HAZE_SLIDER, hazeDryOfSlider } from "../witnessscreen.js";
import { el, item, segmented, sliderRow, sunWords } from "./widgets.js";

export const lightPanels = {
  _panel_sun() {
    const m = this.menu;
    m.append(this._header("time of day", "Sun"));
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
    m.append(this._header("time of day", "Sun"));
    for (const { index, sun, held } of this._readySuns()) {
      const words = sunWords(sun.azimuth, sun.elevation);
      m.append(item(words[0].toUpperCase() + words.slice(1),
                    held ? "The sun now" : "Loads its light",
                    () => this.app.takeReadyMade(index), { disabled: held }));
    }
    m.append(el("div", "divider"));
    m.append(this._backButton());
  },

  /** The sun's presets, its two sliders and the readout, put in `m` and
   *  moving the sun (glimpse's) as they go; a preset re-opens `panel`, and
   *  `onMove` is called as a slider moves it. */
  _sunControls(panel, m, onMove = null) {
    const app = this.app;
    m.append(segmented(
      K.SUN_PRESETS.map((p) => [
        p.name[0].toUpperCase() + p.name.slice(1), p.name]),
      (name) => {
        const p = K.SUN_PRESETS.find((q) => q.name === name);
        return p && Math.abs(app.sunElevation - p.elevation) < 0.05
          && Math.abs((app.sunAzimuth - p.azimuth) % 360.0) < 0.05;
      },
      (name) => {
        const p = K.SUN_PRESETS.find((q) => q.name === name);
        app.setSun({ azimuth: p.azimuth, elevation: p.elevation });
        this.open(panel);
      }));

    m.append(el("div", "divider"));
    const readout = el("div", "row");
    const refresh = () => {
      readout.textContent =
        `zenith ${app.sunZenith.toFixed(1)}° · elevation ` +
        `${app.sunElevation.toFixed(1)}° · azimuth ` +
        `${app.sunAzimuth.toFixed(0)}° (${app.sunCompass})`;
    };
    m.append(sliderRow("Solar zenith", {
      min: 0, max: 90 - K.MIN_SUN_ELEVATION_DEG, step: 0.5,
      value: app.sunZenith, format: (v) => `${v.toFixed(1)}°`,
      onInput: (v) => { app.setSun({ zenith: v }); refresh(); onMove?.(); },
    }));
    m.append(sliderRow("Solar azimuth", {
      min: 0, max: 360, step: 1, value: app.sunAzimuth,
      format: (v) => `${v.toFixed(0)}°`,
      onInput: (v) => { app.setSun({ azimuth: v }); refresh(); onMove?.(); },
    }));
    refresh();
    m.append(readout);
  },

  /**
   * The sun screen (viewer/sunscreen.js): witness's sun is another lighting,
   * a ready-made one of the case's or one computed for the sun aimed here.
   * The picture is glimpse's while the panel is up, and the panel says so.
   * Docked under that picture, so it is laid out wide and short: the sun,
   * the air and the photons side by side (viewer.css .sun-cols), the
   * ready-made lightings above them, what to do with them below.
   */
  _panel_witnessSun() {
    const app = this.app;
    const m = this.menu;
    const s = app.sunScreen;
    // Before witness has any lighting there is no sun of its to change.
    const head = this._header("witness",
                              app.renderer.witness ? "Change the sun" : "Choose a sun");
    head.append(el("div", "row note",
                   "The picture is glimpse's, to aim the sun by. witness's light " +
                   "is the photon density for the sun you choose."));
    m.append(head);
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
          `Elevation ${block.sun.elevation}°, azimuth ${block.sun.azimuth}°`,
          held ? "The lighting you had" : "Ready at once",
          () => app.useLighting(i)));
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
    this._sunControls("witnessSun", column(lightings.length ? "Another sun" : "Sun"),
                      () => sayWaits());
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
      const timed = app.sunScreenTimed?.elevation ?? app.sunElevation;
      const at = Math.round(timed) === Math.round(app.sunElevation)
        ? "" : ` with the sun at ${Math.round(timed)}°`;
      const waits = PHOTON_CHOICES.map((n) => [n, app.sunScreenWait(n)]);
      waitsNote.textContent = waits.every(([, w]) => w)
        ? `On this machine${at}: ` +
          `${waits.map(([n, w]) => `${million(n)} ${w}`).join(" · ")}.` +
          (at && timed > app.sunElevation ? " A lower sun can take longer." : "")
        : "More photons, less noise in the light, and a longer wait: a " +
          "million suits a laptop, a hundred million a fast graphics card.";
      if (!recipe) return;
      const wait = app.sunScreenWait(recipe.photons);
      compute.children[1].textContent =       // its note
        `${recipe.photons.toLocaleString("en-US")} photons` +
        (wait ? `, ${wait}${at}` : "");
    };
    sayWaits();
    m.append(this._sunScreenFoot(compute));
  },

  /** The sun screen's foot: `items`, then Cancel, on one line. */
  _sunScreenFoot(...items) {
    const foot = el("div", "sun-foot");
    foot.append(...items,
                item("Cancel", this._sunScreenBack(), () => this.open("main")));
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
        "molecules included. glimpse draws a haze about as thick, thinning " +
        "with height as witness's does.";
      // Empty, the row is not drawn (viewer.css .row.warn:empty).
      held.textContent = p.held
        ? `glimpse's haze goes no ${p.held === "haziest" ? "thicker" : "thinner"}: ` +
          `the picture here is held at 1/e in ${km(p.heldKm)}.`
        : "";
    };
    const { min, max, step } = SUN_SCREEN_HAZE_SLIDER;
    m.append(sliderRow("Dry haze at the ground", {
      min, max, step, value: s.hazeDry * 1e5,
      format: (v) => `${v.toFixed(1)}e-5`,
      onInput: (v) => { app.setSunScreenHaze(hazeDryOfSlider(v)); refresh(); },
    }));
    refresh();
    m.append(note, held);
  },

  /** What the sun screen's Cancel puts back: glimpse alone, where witness
   *  has no lighting to go back to. */
  _sunScreenBack() {
    if (!this.app.renderer.witness) return "Back to glimpse";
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
    m.append(this._header("witness", "Computing photon density"));
    if (c) {
      m.append(el("div", "row note",
                  `For the sun at elevation ${c.recipe.sunElevation.toFixed(1)}°, ` +
                  `azimuth ${c.recipe.sunAzimuth.toFixed(0)}°, the field ` +
                  `${this.app.renderer.periodic ? "tiled" : "untiled"}: ` +
                  `${c.recipe.photons.toLocaleString("en-US")} photons, in dry ` +
                  `haze ${(c.recipe.air.haze_dry * 1e5).toFixed(1)}e-5 per metre. ` +
                  "The picture is glimpse's until it is done."));
    }
    const stage = el("div", "row");
    const bar = el("div", "progress-bar");
    bar.append(el("span"));
    m.append(stage, bar);
    this._sunProgress = { stage, bar };
    this.refreshSunScreen();
    m.append(this._sunScreenFoot());
  },

  /** Bring the computing panel's stage and bar up to the sun screen's. A
   *  stage with no share yet (null) is its line alone over an empty bar. */
  refreshSunScreen() {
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
