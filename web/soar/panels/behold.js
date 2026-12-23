// The render panel with behold chosen (UI methods): its settings and how far
// its render is. The rest of the panel is every renderer's (capture.js);
// viewer/beholding.js runs it.

"use strict";

import * as K from "../constants.js";
import { CLEAR_AIR_KM, kmOfAir } from "../hazescale.js";
import { WIND_RANGE_M_S } from "../pathtracer.js";
import { advanced, el, hazeRow, powerRow, sliderRow } from "./widgets.js";

export const beholdPanel = {
  /** Behold's settings: its samples, and the air and the sea it traces in, the
   *  view's and behold.py's until moved here. */
  _beholdSettings() {
    const app = this.app;
    const [windLo, windHi] = WIND_RANGE_M_S;
    const problem = app.beholdProblem();
    return [
      powerRow("Samples per pixel", {
        count: app.beholdSpp, most: K.BEHOLD_SPP_MOST,
        onInput: (n) => { app.beholdSpp = n; },
      }),
      advanced(
        "Advanced: the air and the sea", this._beholdAdvancedOpen,
        (open) => { this._beholdAdvancedOpen = open; },
        hazeRow("Haze length scale", {
          km: kmOfAir(app.beholdAir), clearest: CLEAR_AIR_KM,
          onInput: (km) => { app.beholdHazeKm = km; },
        }),
        sliderRow("Wind over the sea", {
          min: Math.ceil(windLo * 10) / 10, max: windHi, step: 0.1,
          value: app.beholdWind,
          format: (v) => `${v.toFixed(1)} m/s`,
          onInput: (v) => { app.beholdWind = v; },
        }),
        el("div", "row note",
           "The haze starts at the view's. The wind roughens the sea.")),
      problem ? el("div", "row warn", problem) : el("div", "row note",
        "Behold path traces the light, so a picture takes minutes, not a " +
        "frame. Keep this tab open while it renders; leaving this menu " +
        "stops it, and Resume carries on."),
      ...(!problem && app.beholdNote ? [el("div", "row note", app.beholdNote)] : []),
    ];
  },

  /** Whether the render panel is showing behold's picture and status. */
  get beholdOnPanel() {
    return this.imageOnPanel && this.app.captureKind === "behold";
  },

  /** How far a run is: { fraction, words }. */
  _beholdProgress(run) {
    const { status, done, spp, error } = run;
    if (status === "starting" || status === "running") {
      return { fraction: run.fraction ?? 0, words: run.progress ?? "Getting ready…" };
    }
    return { fraction: done / spp, words: {
      stopped: `Stopped at ${done} of ${spp} samples per pixel.${error ? ` ${error}` : ""}`,
      done: `Done: ${done} samples per pixel.`,
      failed: `Failed: ${error}`,
    }[status] };
  },
};
