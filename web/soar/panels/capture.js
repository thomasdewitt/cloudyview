// The render panel (UI methods): its renderer, its size, glimpse's and
// witness's settings, and the buttons that make the image, here or in a
// terminal. behold's settings are in behold.js, the command in terminal.js.

"use strict";

import * as K from "../constants.js";
import { el, flipSwitch, item, segmented } from "./widgets.js";

export const capturePanel = {
  /** Stills only. Video options live in the track panel, which appears when
   *  a recording stops — they mean nothing before a track exists. */
  _panel_capture() {
    const app = this.app;
    const m = this.menu;
    m.append(this._header(null, "Render image"));

    // Which renderer makes the image: glimpse's march, witness's from the
    // lighting held or a ready-made one it loads first (the renderer flown
    // until one is chosen), or behold's path tracer, which follows the light
    // where soar marches it.
    const names = K.RENDERER_NAMES;
    const running = app.beholdRun?.status === "running";
    const busy = running ? { disabled: true, tip: "Behold is rendering" } : null;
    const whyNotWitness = app.witnessStillWhyNot();
    // The size is the running render's until it ends.
    const head = [
      el("h3", null, "Renderer"), segmented(
        [[names.glimpse, "glimpse", busy ?? {}],
         [names.witness, "witness", busy ?? (whyNotWitness
           ? { disabled: true, tip: whyNotWitness } : {})],
         [names.behold, "behold"]],
        (v) => v === app.captureKind,
        (v) => { app.captureRenderer = v; this.open("capture"); }),
      el("h3", null, "Size"), segmented(
        [["Window", "window", busy ?? {}],
         ...K.CAPTURE_SIZE_PRESETS.map(([label, size]) =>
           [label, size.join("x"), busy ?? {}])],
        (v) => v === (app.captureSize ? app.captureSize.join("x") : "window"),
        (v) => {
          app.captureSize = v === "window" ? null : v.split("x").map(Number);
          this.open("capture");
        })];

    // behold's settings go in a column of their own, beside its picture.
    if (app.captureKind === "behold") {
      this._captureBehold(head);
      return;
    }
    m.append(...head);
    if (app.captureKind === "witness") this._captureWitness(whyNotWitness);
    else this._captureGlimpse();
    m.append(el("div", "row",
      "For video: press R while flying to record a track."));
    m.append(el("div", "divider"));
    m.append(this._backButton());
  },

  /**
   * An image by glimpse: its tier and the overlays switch. A capture picks
   * its own tier and marches what a PARKED view at that tier converges to, at
   * the capture size, with that tier's parked sample count; glimpse --quality
   * reproduces exactly this from the CLI. "Custom" is the session's hand-set
   * look verbatim, and is the panel's own selection whenever any of
   * haze/LOD/auto-exposure is by hand (see the track panel's note).
   */
  _captureGlimpse() {
    const app = this.app;
    this._captureChoice("Quality", segmented(
      [...K.tiersFor("glimpse").map(
        (n) => [K.QUALITY_PRESETS[n].label.split(" —")[0], n]),
       ["Custom", "custom"]],
      (v) => v === app.captureStillTier,
      (v) => { app.captureStillTier = v; this.open("capture"); }));
    this.menu.append(el("div", "divider"),
                     this._renderButtons(() => app.saveScreenshot()));
  },

  /** An image by witness: its rays per pixel, the overlays switch, how it is
   *  marched, and why not where it cannot draw this view (`whyNot`). */
  _captureWitness(whyNot) {
    const app = this.app;
    const m = this.menu;
    this._captureChoice("Rays per pixel", segmented(
      K.WITNESS_STILL_RAYS.map((n) => [String(n), String(n)]),
      (v) => Number(v) === app.witnessStillRays,
      (v) => { app.witnessStillRays = Number(v); this.open("capture"); }));
    const settings = app.witnessStillSettings();
    const grid = K.witnessGridName(K.witnessGridDivisor(
      settings.grid, app.scene.shape.reduce((a, n) => a * n, 1)));
    m.append(el("div", "row note",
                (app.stillLighting !== null && !app.renderer.witness
                  ? "Loads its ready-made lighting first. " : "") +
                `Marched in steps of ${settings.stepVoxels} voxel; the shadow ` +
                `toward the sun is read from its grid at ${grid}` +
                (settings.nearVoxels > 0
                  ? `, after marching it for the first ${settings.nearVoxels} voxels ` +
                    "from each point."
                  : ".")));
    // The march toward the sun before the grid: sharper shadow edges where
    // the grid is at half, for minutes a still on the big fields.
    m.append(item(this._stillAdvancedOpen ? "Advanced ▾" : "Advanced ▸",
                  this._stillAdvancedOpen ? null : "March toward the sun first",
                  () => {
                    this._stillAdvancedOpen = !this._stillAdvancedOpen;
                    this.open("capture");
                  }));
    if (this._stillAdvancedOpen) {
      m.append(el("h3", null, "March toward the sun first"));
      m.append(segmented(
        K.WITNESS_STILL_NEAR.map((n) => [n ? `${n} voxels` : "None", String(n)]),
        (v) => Number(v) === app.witnessStillNear,
        (v) => { app.witnessStillNear = Number(v); this.open("capture"); }));
      m.append(el("div", "row note",
                  "Marched from each point before the grid is read: a few percent " +
                  "of the cloud's pixels nearer the march all the way where the grid " +
                  "is at half, and many times the still's time on the big fields."));
    }
    m.append(el("div", "divider"));
    if (whyNot) m.append(el("div", "row warn", whyNot));
    m.append(this._renderButtons(() => app.saveScreenshot(), Boolean(whyNot)));
  },

  /** A choice under its label, and the overlays switch at the line's end:
   *  the same line the track panel draws, so the two read as one design. */
  _captureChoice(label, choice) {
    const app = this.app;
    const row = el("div", "seg-row");
    const group = el("div", "seg-group");
    group.append(el("h3", null, label), choice);
    row.append(group, flipSwitch(
      "Include flyer and minimap",
      () => app.captureOverlays,
      (v) => { app.captureOverlays = v; }));
    this.menu.append(row);
  },

  /** Render in browser, which is `render`, and Render in terminal, where the
   *  mode has it and there is a command: none draws a view as witness does. */
  _renderButtons(render, disabled = false) {
    const app = this.app;
    const go = (label, fn) => {
      const b = item(label, null, fn, { disabled });
      b.classList.add("go");
      return b;
    };
    const row = el("div", "render-go");
    row.append(go("Render in browser", render));
    if (this.allows("terminal") && app.captureKind !== "witness") {
      row.append(go("Render in terminal", () => app.openTerminal()));
    }
    return row;
  },
};
