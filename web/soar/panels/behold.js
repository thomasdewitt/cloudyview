// The render panel with behold chosen (UI methods): its settings, its picture
// as it refines, and what it can be told. viewer/beholding.js runs it.

"use strict";

import * as K from "../constants.js";
import { CLEAR_AIR_KM, kmOfAir } from "../hazescale.js";
import { WIND_RANGE_M_S } from "../pathtracer.js";
import { AGAIN } from "./capture.js";
import {
  advanced, choiceRow, el, hazeRow, inlineSwitch, segmented, sliderRow,
} from "./widgets.js";

export const beholdPanel = {
  /**
   * The render panel with behold chosen: the renderer and size rows
   * (`head`) and its own settings on the left; on the right the picture as
   * it refines, its exposure, and the render buttons or Stop, Resume and
   * Download.
   * viewer/beholding.js runs it and calls refreshBehold as it goes.
   */
  _captureBehold(head) {
    const app = this.app;
    const run = app.beholdShown;
    const busy = run?.status === "running";
    const size = run && run.status !== "failed" ? run.size
                                                : app.captureDimensions();
    const { left, right, preview, bar, status } = this._renderColumns(size);
    left.append(...head);
    left.append(choiceRow("Samples per pixel", segmented(
      K.BEHOLD_SPP_CHOICES.map((n) => [String(n), n, busy
        ? { disabled: true, tip: "Behold is rendering" } : {}]),
      (v) => Number(v) === app.beholdSpp,
      (v) => { app.beholdSpp = v; this.open("capture"); })));

    // The air is the view's and the wind behold.py's, until moved here.
    const [windLo, windHi] = WIND_RANGE_M_S;
    const air = advanced(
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
         "The haze starts at the view's. The wind roughens the sea."));
    if (busy) {
      for (const input of air.querySelectorAll("input")) {
        input.disabled = true;
      }
    }
    left.append(air);

    const fresh = !run || run.status === "failed";
    const problem = fresh ? app.beholdProblem(size) : null;
    if (problem) {
      left.append(el("div", "row warn", problem));
    } else {
      left.append(el("div", "row note",
        "Behold path traces the light, so a picture takes minutes, not a " +
        "frame. Keep this tab open while it renders; leaving this menu " +
        "stops it, and Resume carries on."));
      if (app.beholdNote) left.append(el("div", "row note", app.beholdNote));
    }

    // The exposure: the picture is remade from its radiance as the slider
    // moves, during the render and after it. Auto is the metered exposure,
    // metered again at each round's end; moving the slider sets it by hand.
    // refreshBehold keeps the slider on the meter while auto is on.
    let exposure = null;
    if (run?.mean) {
      const auto = inlineSwitch("Auto exposure", () => !run.exposureByHand, (on) => {
        if (on) app.setBeholdAutoExposure();
        else run.exposureByHand = true;
        this.refreshBehold();
      });
      exposure = sliderRow(["Exposure (auto ", auto, ")"], {
        min: K.EXPOSURE_LIMITS[0], max: K.EXPOSURE_LIMITS[1], step: 0.05,
        value: run.look.exposure, format: (v) => v.toFixed(2),
        onInput: (v) => { app.setBeholdExposure(v); this.refreshBehold(); },
      });
      exposure.classList.add("behold-exposure");
      exposure.auto = auto;
      right.append(exposure);
    }
    this._behold = { preview, status, bar, exposure, shown: null,
                     state: run?.status ?? null };

    const render = () => { app.discardBehold(); app.startBehold(); };
    const actions = {
      running: [["Stop", "Keeps the samples to the last round's end",
                 () => app.stopBehold()]],
      stopped: [["Resume", `On to ${run?.spp} samples per pixel`,
                 () => app.resumeBehold()],
                ["Download", `${run?.done} samples per pixel, as a PNG`,
                 () => app.saveBehold(), { disabled: !run?.picture }],
                ["Start again", AGAIN, render]],
      done: [["Download", "As a PNG, at this exposure", () => app.saveBehold()],
             ["Render another", AGAIN, render]],
    }[run?.status];
    right.append(actions ? this._renderActions(actions)
                         : this._renderButtons(render, Boolean(problem)));
    this.refreshBehold();
  },

  /** Whether the render panel is showing behold's preview and status. */
  get beholdOnPanel() {
    return this.panel === "capture" && !this.menu.hidden &&
      this.app.captureRenderer === "behold" &&
      Boolean(this._behold?.preview.isConnected);
  },

  /**
   * Bring the behold part of the render panel up to date: the picture, the
   * bar, the status line and the exposure where only they changed, the
   * whole panel where the run moved on (its buttons are different). Off the
   * render panel there is nothing to show: a run goes on while the menu is
   * open, and the panel shows where it has got to when it is opened again.
   */
  refreshBehold() {
    const app = this.app;
    const run = app.beholdShown;
    if (!this.beholdOnPanel) return;
    const view = this._behold;
    // A new state has other buttons, and the first radiance brings the
    // exposure slider: both rebuild the panel.
    if ((run?.status ?? null) !== view.state ||
        Boolean(run?.mean) !== Boolean(view.exposure)) {
      this.open("capture");
      return;
    }
    if (run?.picture && run.picture !== view.shown) {
      this._showPicture(view.preview, run.picture);
      view.shown = run.picture;
    }
    if (view.exposure) {
      // Where the meter has it, or where the hand left it; not under a hand
      // still on the slider, whose value it already is.
      if (run.look.exposure !== null) {
        view.exposure.setValue(run.look.exposure);
      }
      view.exposure.auto.refresh();
    }
    const fraction = !run ? 0 : run.status === "running"
      ? run.fraction ?? 0 : run.done / run.spp;
    view.bar.hidden = !run;
    view.bar.firstChild.style.width = `${Math.min(1, fraction) * 100}%`;
    view.status.textContent = !run ? "" : run.status === "running"
      ? run.progress ?? "Getting ready…"
      : run.status === "stopped"
        ? `Stopped at ${run.done} of ${run.spp} samples per pixel.` +
          (run.error ? ` ${run.error}` : "")
        : run.status === "done"
          ? `Done: ${run.done} samples per pixel.`
          : `Failed: ${run.error}`;
  },
};
