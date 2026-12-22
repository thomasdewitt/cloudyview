// The still panel with behold chosen (UI methods): its settings, its picture
// as it refines, and what it can be told. viewer/beholding.js runs it.

"use strict";

import * as K from "../constants.js";
import { WIND_RANGE_M_S } from "../pathtracer.js";
import { el, item, segmented, sliderRow } from "./widgets.js";

export const beholdPanel = {
  /**
   * The capture panel with behold chosen: the renderer and size rows
   * (`head`) and its own settings on the left; on the right the picture as
   * it refines, its exposure, and Render, Stop, Resume and Save.
   * viewer/beholding.js runs it and calls refreshBehold as it goes.
   */
  _captureBehold(head) {
    const app = this.app;
    const m = this.menu;
    const run = app.beholdShown;
    const busy = run?.status === "running";
    const size = run && run.status !== "failed" ? run.size
                                                : app.captureDimensions();
    // Settings on the left, the picture on the right: a docked panel is
    // meant to be looked past, so it stays short.
    const cols = el("div", "behold-cols");
    const left = el("div", "col");
    const right = el("div", "col");
    cols.append(left, right);
    m.append(cols);

    left.append(...head);
    left.append(el("h3", null, "samples per pixel"));
    left.append(segmented(
      K.BEHOLD_SPP_CHOICES.map((n) => [String(n), n, busy
        ? { disabled: true, tip: "behold is rendering" } : {}]),
      (v) => Number(v) === app.beholdSpp,
      (v) => { app.beholdSpp = v; this.open("capture"); }));

    // The air: behold.py's defaults, which few will change.
    const advanced = el("details", "advanced");
    advanced.open = Boolean(this._beholdAdvancedOpen);
    advanced.addEventListener("toggle", () => {
      this._beholdAdvancedOpen = advanced.open;
    });
    advanced.append(el("summary", null, "Advanced: the air and the sea"));
    const [windLo, windHi] = WIND_RANGE_M_S;
    advanced.append(
      sliderRow("Dry haze at the ground", {
        min: 0, max: 20, step: 0.5, value: app.beholdHaze / 1e-5,
        format: (v) => `${v.toFixed(1)}e-5`,
        onInput: (v) => { app.beholdHaze = v * 1e-5; },
      }),
      sliderRow("Relative humidity", {
        min: 0, max: 98, step: 1, value: Math.round(app.beholdHumidity * 100),
        format: (v) => `${v.toFixed(0)}%`,
        onInput: (v) => { app.beholdHumidity = v / 100; },
      }),
      sliderRow("Wind over the sea", {
        min: Math.ceil(windLo * 10) / 10, max: windHi, step: 0.1,
        value: app.beholdWind,
        format: (v) => `${v.toFixed(1)} m/s`,
        onInput: (v) => { app.beholdWind = v; },
      }),
      el("div", "row note",
         "Haze is the dry aerosol's extinction at sea level, per metre; " +
         "the humidity swells it. The wind roughens the sea."));
    if (busy) {
      for (const input of advanced.querySelectorAll("input")) {
        input.disabled = true;
      }
    }
    left.append(advanced);

    const fresh = !run || run.status === "failed";
    const problem = fresh ? app.beholdProblem(size) : null;
    if (problem) {
      left.append(el("div", "row warn", problem));
    } else {
      left.append(el("div", "row note",
        "behold path traces the light, so a picture takes minutes, not a " +
        "frame. Keep this tab open while it renders; leaving this menu " +
        "stops it, and Resume carries on."));
      if (app.beholdNote) left.append(el("div", "row note", app.beholdNote));
    }

    // The picture so far, the bar and the status line: refreshBehold keeps
    // these three current without rebuilding the panel.
    const preview = el("canvas", "behold-preview");
    preview.width = size[0];
    preview.height = size[1];
    const status = el("div", "row behold-status");
    const bar = el("div", "behold-bar");
    bar.append(el("span"));
    right.append(preview, bar, status);

    // The exposure: the picture is remade from its radiance as the slider
    // moves, during the render and after it. Auto is the metered exposure,
    // metered again at each round's end; moving the slider sets it by hand.
    // refreshBehold keeps the slider on the meter while auto is on.
    let exposure = null;
    if (run?.mean) {
      const auto = el("button", "mini");
      auto.addEventListener("click", () => {
        if (run.exposureByHand) app.setBeholdAutoExposure();
        else run.exposureByHand = true;
        this.refreshBehold();
      });
      exposure = sliderRow(["Exposure (auto: ", auto, ")"], {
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

    const buttons = el("div", "behold-actions");
    const action = (label, note, fn, opts) => buttons.append(
      item(label, note, fn, opts));
    const spp = run?.spp ?? app.beholdSpp;
    const where = `${size[0]}x${size[1]}, ${spp} samples a pixel`;
    if (busy) {
      action("Stop", "keeps the samples to the last round's end",
             () => app.stopBehold());
    } else if (run?.status === "stopped") {
      action("Resume", `on to ${run.spp} samples a pixel`,
             () => app.resumeBehold());
      action("Save what is there", `${run.done} samples a pixel, as a PNG`,
             () => app.saveBehold(), { disabled: !run.picture });
      action("Start again", "with the settings on the left, from here",
             () => { app.discardBehold(); app.startBehold(); });
    } else if (run?.status === "done") {
      action("Save the picture", "as a PNG, at this exposure",
             () => app.saveBehold());
      action("Render another", "with the settings on the left, from here",
             () => { app.discardBehold(); app.startBehold(); });
    } else {
      action("Render with behold", where,
             () => { app.discardBehold(); app.startBehold(); },
             { disabled: Boolean(problem) });
    }
    right.append(buttons);
    this.refreshBehold();

    m.append(el("div", "divider"));
    m.append(this._backButton());
  },

  /** Whether the capture panel is showing behold's preview and status. */
  get beholdOnPanel() {
    return this.panel === "capture" && !this.menu.hidden &&
      this.app.captureRenderer === "behold" &&
      Boolean(this._behold?.preview.isConnected);
  },

  /**
   * Bring the behold part of the capture panel up to date: the picture, the
   * bar, the status line and the exposure where only they changed, the
   * whole panel where the run moved on (its buttons are different). Off the
   * capture panel there is nothing to show: a run goes on while the menu is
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
      view.preview.getContext("2d").putImageData(run.picture, 0, 0);
      view.shown = run.picture;
    }
    view.preview.classList.toggle("empty", !run?.picture);
    if (view.exposure) {
      // Where the meter has it, or where the hand left it; not under a hand
      // still on the slider, whose value it already is.
      if (run.look.exposure !== null) {
        view.exposure.setValue(run.look.exposure);
      }
      view.exposure.auto.textContent = run.exposureByHand ? "off" : "on";
      view.exposure.auto.classList.toggle("on", !run.exposureByHand);
    }
    const fraction = !run ? 0 : run.status === "running"
      ? run.fraction ?? 0 : run.done / run.spp;
    view.bar.hidden = !run;
    view.bar.firstChild.style.width = `${Math.min(1, fraction) * 100}%`;
    view.status.textContent = !run ? "" : run.status === "running"
      ? run.progress ?? "Getting ready…"
      : run.status === "stopped"
        ? `Stopped at ${run.done} of ${run.spp} samples a pixel.` +
          (run.error ? ` ${run.error}` : "")
        : run.status === "done"
          ? `Done: ${run.done} samples a pixel.`
          : `Failed: ${run.error}`;
  },
};
