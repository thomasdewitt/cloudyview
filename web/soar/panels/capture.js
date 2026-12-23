// The render panel (UI methods): on the left its renderer, its size and that
// renderer's settings; on the right the picture, how far it is, and the
// buttons that make it, here or in a terminal, and save it. behold's side of
// it is in behold.js, the command in terminal.js.

"use strict";

import * as K from "../constants.js";
import { advanced, choiceRow, el, flipSwitch, item, segmented } from "./widgets.js";

/** The note of a button that renders over a picture there is. */
export const AGAIN = "With the settings on the left, from here";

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
      choiceRow("Renderer", segmented(
        [[names.glimpse, "glimpse", busy ?? {}],
         [names.witness, "witness", busy ?? (whyNotWitness
           ? { disabled: true, tip: whyNotWitness } : {})],
         [names.behold, "behold", app.scene.city
           ? { disabled: true, tip: app.beholdProblem() } : {}]],
        (v) => v === app.captureKind,
        (v) => { app.captureRenderer = v; this.open("capture"); })),
      choiceRow("Size", segmented(
        [["Window", "window", busy ?? {}],
         ...K.CAPTURE_SIZE_PRESETS.map(([label, size]) =>
           [label, size.join("x"), busy ?? {}])],
        (v) => v === (app.captureSize ? app.captureSize.join("x") : "window"),
        (v) => {
          app.captureSize = v === "window" ? null : v.split("x").map(Number);
          this.open("capture");
        }))];
    if (app.captureKind === "behold") this._captureBehold(head);
    else this._captureStill(head, whyNotWitness);
    m.append(el("div", "divider"));
    const back = this._backButton();
    // A still has the renderer until it ends or is cancelled.
    back.disabled = app.stillRendering;
    m.append(back);
  },

  /**
   * The panel's two columns, put on the menu: { left, right, preview, bar,
   * status }. On the right is the picture, of `size`, which a click enlarges;
   * under it the bar and the line that say how far it is.
   */
  _renderColumns(size) {
    const cols = el("div", "render-cols");
    const left = el("div", "col");
    const right = el("div", "col");
    cols.append(left, right);
    this.menu.append(cols);
    const preview = el("canvas", "render-picture empty");
    preview.width = size[0];
    preview.height = size[1];
    preview.addEventListener("click", () => this._enlarge(preview));
    const bar = el("div", "render-bar");
    bar.append(el("span"));
    const status = el("div", "row render-status");
    right.append(preview, bar, status);
    return { left, right, preview, bar, status };
  },

  /** Put `picture` (an ImageData) in `preview`, and in the window where it
   *  is enlarged. */
  _showPicture(preview, picture) {
    for (const canvas of [preview, this._enlarged?.firstChild]) {
      canvas?.getContext("2d").putImageData(picture, 0, 0);
    }
    preview.classList.remove("empty");
  },

  /** The picture of `preview` over the whole window, until a click or Esc. */
  _enlarge(preview) {
    if (preview.classList.contains("empty")) return;
    const canvas = el("canvas");
    canvas.width = preview.width;
    canvas.height = preview.height;
    canvas.getContext("2d").drawImage(preview, 0, 0);
    this._enlarged = el("div", "enlarged");
    this._enlarged.append(canvas);
    this._enlarged.addEventListener("click", () => this.shrinkPicture());
    this.menu.parentElement.append(this._enlarged);
  },

  /** Put an enlarged picture away; whether there was one. */
  shrinkPicture() {
    const was = this._enlarged ?? null;
    was?.remove();
    this._enlarged = null;
    return was !== null;
  },

  /** An image by glimpse or witness (viewer/capturing.js renderImage), whose
   *  last one is kept with the panel until it is saved. */
  _captureStill(head, whyNotWitness) {
    const app = this.app;
    const kind = app.captureKind;
    const still = app.still?.kind === kind ? app.still : null;
    const rendering = app.stillRendering;
    const view = this._renderColumns(still?.size ?? app.captureDimensions());
    const { left, right } = view;
    const whyNot = kind === "witness" ? whyNotWitness : null;
    left.append(...head,
                ...(kind === "witness" ? this._witnessSettings() : this._glimpseSettings()),
                this._overlaysSwitch(),
                el("div", "row note", "For video: press R while flying to record a track."));
    if (rendering) {
      for (const control of left.querySelectorAll("button, input")) control.disabled = true;
    }
    if (whyNot) right.append(el("div", "row warn", whyNot));

    const render = () => app.renderImage();
    if (rendering) {
      right.append(this._renderActions([["Cancel", "Esc", () => app.cancelCapture(),
                                         { disabled: still.status === "stopping" }]]));
    } else if (still?.status === "done") {
      right.append(this._renderActions(
        [["Download", "As a PNG", () => app.downloadStill()],
         ["Render another", AGAIN, render, { disabled: Boolean(whyNot) }],
         ...(this._hasCommand ? [["Render in terminal", "The command for it",
                                  () => app.openTerminal()]] : [])]));
    } else {
      right.append(this._renderButtons(render, Boolean(whyNot)));
    }
    this._stillView = { ...view, state: still?.status ?? null };
    if (still?.picture) this._showPicture(view.preview, still.picture);
    this.refreshStill();
  },

  /** Bring the panel up to the still's state: the bar and the line where only
   *  they moved, the whole panel where its buttons are other ones. */
  refreshStill() {
    const view = this._stillView;
    if (this.panel !== "capture" || this.menu.hidden || !view?.preview.isConnected) return;
    const { still } = this.app;
    const mine = still?.kind === this.app.captureKind ? still : null;
    if ((mine?.status ?? null) !== view.state) {
      this.open("capture");
      return;
    }
    view.bar.hidden = !this.app.stillRendering;
    view.bar.firstChild.style.width = `${Math.min(1, mine?.fraction ?? 0) * 100}%`;
    view.status.textContent = !mine ? "" : {
      rendering: mine.stage,
      stopping: "Cancelling…",
      done: `Done: ${mine.size.join("x")}. Click the picture to enlarge it.`,
      failed: `Failed: ${mine.error}`,
    }[mine.status];
  },

  /**
   * Glimpse's settings: its tier. A capture picks its own tier and marches
   * what a PARKED view at that tier converges to, at the capture size, with
   * that tier's parked sample count; glimpse --quality reproduces exactly this
   * from the CLI. "Custom" is the session's hand-set look verbatim, and is the
   * panel's own selection whenever any of haze/LOD/auto-exposure is by hand
   * (see the track panel's note).
   */
  _glimpseSettings() {
    const app = this.app;
    return [choiceRow("Quality", segmented(
      [...K.QUALITY_TIER_NAMES.map(
        (n) => [K.QUALITY_PRESETS[n].label.split(" —")[0], n]),
       ["Custom", "custom"]],
      (v) => v === app.captureStillTier,
      (v) => { app.captureStillTier = v; this.open("capture"); }))];
  },

  /** Witness's settings: its rays per pixel and how it is marched. */
  _witnessSettings() {
    const app = this.app;
    const settings = app.witnessStillSettings();
    const grid = K.witnessGridName(K.witnessGridDivisor(
      settings.grid, app.scene.shape.reduce((a, n) => a * n, 1)));
    const march = el("div", "row note",
                (app.stillLighting !== null && !app.renderer.witness
                  ? "Loads its ready-made lighting first. " : "") +
                `Marched in steps of ${settings.stepVoxels} voxel; the shadow ` +
                `toward the sun is read from its grid at ${grid}` +
                (settings.nearVoxels > 0
                  ? `, after marching it for the first ${settings.nearVoxels} voxels ` +
                    "from each point."
                  : "."));
    // The march toward the sun before the grid: sharper shadow edges where
    // the grid is at half, for minutes a still on the big fields.
    const near = advanced(
      "Advanced: march toward the sun first", this._stillAdvancedOpen,
      (open) => { this._stillAdvancedOpen = open; },
      segmented(
        K.WITNESS_STILL_NEAR.map((n) => [n ? `${n} voxels` : "None", String(n)]),
        (v) => Number(v) === app.witnessStillNear,
        (v) => { app.witnessStillNear = Number(v); this.open("capture"); }),
      el("div", "row note",
         "Marched from each point before the grid is read: a few percent " +
         "of the cloud's pixels nearer the march all the way where the grid " +
         "is at half, and many times the still's time on the big fields."));
    const rays = choiceRow("Rays per pixel", segmented(
      K.WITNESS_STILL_RAYS.map((n) => [String(n), String(n)]),
      (v) => Number(v) === app.witnessStillRays,
      (v) => { app.witnessStillRays = Number(v); this.open("capture"); }));
    return [rays, march, near];
  },

  /** For the still and the track panel alike: a capture shows the flight
   *  apparatus or it doesn't. */
  _overlaysSwitch() {
    const app = this.app;
    return flipSwitch("Include flyer and minimap",
                      () => app.captureOverlays,
                      (v) => { app.captureOverlays = v; });
  },

  /** A row of buttons that say more: [label, note, press, options]. */
  _renderActions(actions) {
    const row = el("div", "render-actions");
    for (const [label, ...rest] of actions) {
      const b = item(label, ...rest);
      if (label === "Download") b.classList.add("go");
      row.append(b);
    }
    return row;
  },

  /** Whether the mode has a terminal's command, and there is one for the
   *  renderer chosen: none draws a view as witness does. */
  get _hasCommand() {
    return this.allows("terminal") && this.app.captureKind !== "witness";
  },

  /** Render in browser, which is `render`, and Render in terminal. */
  _renderButtons(render, disabled = false) {
    const app = this.app;
    const go = (label, fn) => {
      const b = item(label, null, fn, { disabled });
      b.classList.add("go");
      return b;
    };
    const row = el("div", "render-go");
    row.append(go("Render in browser", render));
    if (this._hasCommand) {
      row.append(go("Render in terminal", () => app.openTerminal()));
    }
    return row;
  },
};
