// The lighting screen (UI methods): which model lights the picture, and the
// sun; for witness also the air and the photons of its light. It is the
// panels "lighting" and "witnessComputing" (viewer/sunscreen.js does what they
// ask). A mode without the choice of model has the sun alone, "sun", and
// under witness the case's ready-made ones, "readySuns".

"use strict";

import * as K from "../constants.js";
import { CLEAR_AIR_KM, kmOfAir, spellKm } from "../hazescale.js";
import { PHOTON_CHOICES } from "../witnessscreen.js";
import { compassOf } from "../spectral.js";
import { sunKey } from "../viewer/sunscreen.js";
import { advanced, choiceRow, crystalRows, el, hazeRow, item, segmented, sliderRow, steadyLine,
         sunWords } from "./widgets.js";

/** The azimuth that is longest in words: three digits and three letters. */
const WIDEST_AZIMUTH = 292;

/** sunWords as the start of a line. */
const sunTitle = (azimuth, elevation) => {
  const words = sunWords(azimuth, elevation);
  return words[0].toUpperCase() + words.slice(1);
};

/** A sun on a button of its own: told from any other the sliders reach. */
const sunLabel = ({ azimuth, elevation }) =>
  (K.SUN_PRESETS.some((p) => sunKey(p) === sunKey({ azimuth, elevation }))
    ? sunTitle(azimuth, elevation)
    : `${Number((90 - elevation).toFixed(1))}° zenith, ${Math.round(azimuth)}° azimuth ` +
      `(${compassOf(azimuth)})`);

export const lightPanels = {
  /** Open the lighting screen, or what a mode without it has. */
  openLight() {
    if (this.allows("lightingModel")) this.app.openSunScreen();
    else if (!this.app.renderer.witnessActive) this.open("sun");
    else if (this._readySuns().some(({ held }) => !held)) this.open("readySuns");
    else this.open("main");
  },

  _panel_sun() {
    const m = this.menu;
    m.append(this._header(null, this.app.scene.city ? "Moon position" : "Time of day"));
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
   *  `onMove` is called as a slider moves it. Over the night city the words
   *  are the moon's. */
  _sunControls(panel, m, onMove = null) {
    const app = this.app;
    const night = Boolean(app.scene.city);
    const body = night ? "Moon" : "Solar";
    m.append(segmented(
      K.SUN_PRESETS.map((p) => {
        const name = night ? p.moon : p.name;
        return [name[0].toUpperCase() + name.slice(1), p.name];
      }),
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
    const readout = steadyLine("row");
    const words = ({ azimuth, elevation }) =>
      `Zenith ${(90.0 - elevation).toFixed(1)}° · elevation ` +
      `${elevation.toFixed(1)}° · azimuth ` +
      `${azimuth.toFixed(0)}° (${compassOf(azimuth)})`;
    const refresh = () => readout.say(
      words(app.aimedSun), [words({ azimuth: WIDEST_AZIMUTH, elevation: 45 })]);
    const opened = app.aimedSun;
    m.append(sliderRow(`${body} zenith`, {
      min: 0, max: 90 - K.MIN_SUN_ELEVATION_DEG, step: 0.5,
      value: 90.0 - opened.elevation, format: (v) => `${v.toFixed(1)}°`,
      onInput: (v) => { app.setSun({ zenith: v }); refresh(); onMove?.(); },
    }));
    m.append(sliderRow(`${body} azimuth`, {
      min: 0, max: 360, step: 1, value: opened.azimuth,
      format: (v) => `${v.toFixed(0)}°`,
      onInput: (v) => { app.setSun({ azimuth: v }); refresh(); onMove?.(); },
    }));
    refresh();
    m.append(readout);
  },

  /**
   * The lighting screen (viewer/sunscreen.js). Its head says which model the
   * picture is drawn with, which is glimpse once a sun is aimed that witness
   * has no lighting of. The sun is on the left; on the right are the two ways
   * to draw it, what witness's light is computed with, and the suns that need
   * no computing. Docked under the picture the sun is aimed by, so it is laid
   * out wide and short (viewer.css .sun-cols).
   */
  _panel_lighting() {
    const app = this.app;
    const m = this.menu;
    const s = app.sunScreen;            // null where witness cannot draw the field
    const head = this._header(null, "Lighting model & time of day");
    head.classList.add("light-head");
    const now = el("b");
    const drawn = el("span", "light-now", "Currently rendered with ");
    drawn.append(now);
    head.append(drawn);
    m.append(head);
    if (s?.error) m.append(el("div", "row note", `Not done: ${s.error}`));
    const tiling = s && app.sunScreenTilingNote();
    if (tiling) m.append(el("div", "row note", tiling));

    const cols = el("div", "sun-cols");
    const sun = el("div", "col");
    const light = el("div", "col");
    cols.append(sun, light);
    m.append(cols);
    sun.append(el("h3", null, "Sun location"));
    this._sunControls("lighting", sun, () => refresh());

    const compute = item("Compute photon density and render using Witness", " ",
                         () => app.computeSunLighting());
    compute.classList.add("go");
    const glimpse = item("Render using Glimpse", null, () => app.renderWithGlimpse());
    const models = el("div", "models");
    models.append(compute, glimpse);
    light.append(models);
    const rows = s ? [this._photonRow(light)] : [];
    this._hazeRow(light);
    if (s) rows.push(this._precomputedRow(light));
    if (s && app.scene.hasIce) {
      light.append(advanced(
        "Advanced", this._lightAdvancedOpen, (open) => { this._lightAdvancedOpen = open; },
        ...crystalRows(s.crystals, (crystals) => {
          app.setSunScreenCrystals(crystals);
          this.open("lighting");
        })));
    }
    m.append(this._sunScreenFoot("Back", () => this.open("main")));

    // What a move of the sun or the haze changes, or the picture changing hands.
    const refresh = () => {
      now.textContent = K.RENDERER_NAMES[app.renderer.rendererKind];
      const why = s ? app.sunScreenProblem : app.witnessUnavailable;
      compute.disabled = why !== null;
      compute.children[1].textContent = why ?? "";       // its note
      glimpse.disabled = !s || !app.renderer.witnessActive;
      for (const row of rows) row?.refresh?.();
    };
    this._refreshLighting = refresh;
    refresh();
  },

  /** The photons, the reader's choice, and the wait of each on this machine
   *  (sunScreenWait). */
  _photonRow(m) {
    const app = this.app;
    m.append(choiceRow("Photons", segmented(
      PHOTON_CHOICES.map((n) => [`${(n / 1e6).toLocaleString("en-US")} M`, String(n)]),
      (v) => Number(v) === app.lightingPhotons,
      (v) => { app.setLightingPhotons(Number(v)); this.open("lighting"); })));
    const line = steadyLine("row note");
    m.append(line);
    // The waits are of the timed sun nearest this one in height, and named
    // as that sun's where it is another: they follow the sun as it moves.
    const waits = (timed, elevation) => {
      const at = !timed.own || Math.round(timed.elevation) === Math.round(elevation)
        ? "" : ` with the sun at ${Math.round(timed.elevation)}°`;
      const each = PHOTON_CHOICES.map((n) => (
        `${(n / 1e6).toLocaleString("en-US")} million ${app.sunScreenWait(n, timed)}`));
      return `On this machine${at}: ${each.join(" · ")}.` +
        (at && timed.elevation > elevation ? " A lower sun can take longer." : "");
    };
    line.refresh = () => {
      const { elevation } = app.aimedSun;
      const times = app.sunScreenTimes;
      const off = (t) => Math.abs(t.elevation - elevation);
      line.say(times.length
        ? waits(times.reduce((a, b) => (off(b) < off(a) ? b : a)), elevation)
        : "Time estimates appear here once one has been computed on this machine.",
      // Each at its longest: under a sun below every sun timed.
      times.map((t) => waits(t, -1)));
    };
    return line;
  },

  /** The haze a lighting is computed in and glimpse draws. */
  _hazeRow(m) {
    const app = this.app;
    m.append(hazeRow("Haze length scale", {
      km: kmOfAir(app.sunScreenAir ?? app.flownAir), clearest: CLEAR_AIR_KM,
      onInput: (km) => {
        if (app.sunScreen) app.setSunScreenHazeKm(km);
        else app.setHazeKm(km);
        this._refreshLighting?.();
      },
    }));
  },

  /** The suns witness draws at once, the one it is drawing lit. */
  _precomputedRow(m) {
    const app = this.app;
    const suns = app.precomputedSuns();
    if (!suns.length) return null;
    const choice = segmented(
      suns.map(({ sun }, i) => [sunLabel(sun), String(i)]),
      (i) => suns[i].held && app.renderer.witnessActive,
      (i) => app.useLighting(suns[i]));
    const row = el("div", "sun-ready");
    row.append(el("h3", null, "Precomputed sun positions for Witness:"), choice);
    m.append(row);
    return choice;
  },

  /** The foot of one of the sun screen's panels: its way out. */
  _sunScreenFoot(label, out) {
    const foot = el("div", "sun-foot");
    foot.append(item(label, null, out));
    return foot;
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
                  `${c.recipe.photons.toLocaleString("en-US")} photons, in a ` +
                  `haze of ${spellKm(kmOfAir({
                    hazeDry: c.recipe.air.haze_dry,
                    relativeHumidity: c.recipe.air.relative_humidity }))}` +
                  (c.recipe.crystals ? `, the ice ${c.recipe.crystals.habit}, ` +
                    `roughness ${c.recipe.crystals.roughness}.` : ".")));
    }
    const stage = el("div", "row");
    const bar = el("div", "progress-bar");
    bar.append(el("span"));
    m.append(stage, bar);
    this._sunProgress = { stage, bar };
    this.refreshSunScreen();
    m.append(this._sunScreenFoot("Cancel", () => this.app.stopSunLighting()));
  },

  /** Bring the panel up to the sun screen's state: whose picture it is, or
   *  the computing panel's stage and bar. A stage with no share yet (null)
   *  is its line alone over an empty bar. */
  refreshSunScreen() {
    if (this.panel === "lighting") this._refreshLighting?.();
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
