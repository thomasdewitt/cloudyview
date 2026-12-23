// The render panel (UI methods): on the left its renderer, its size and that
// renderer's settings, the buttons that make the picture, here or in a
// terminal, and under them the camera's settings and the button that saves it;
// on the right the picture, and how far it is. behold's own settings are in
// behold.js, the command in terminal.js; what the camera's settings do to a
// picture made is viewer/developing.js.

"use strict";

import * as K from "../constants.js";
import { sameCrystals } from "../crystals.js";
import {
  advanced, cameraRows, choiceRow, crystalRows, el, flipSwitch, item, powerRow, segmented,
} from "./widgets.js";

/** An image's status while it is being made. */
const BUSY = ["starting", "running", "rendering", "stopping"];

export const capturePanel = {
  /** Stills only. Video options live in the track panel, which appears when
   *  a recording stops — they mean nothing before a track exists. */
  _panel_capture() {
    const app = this.app;
    const kind = app.captureKind;
    const head = this._header(null, "Render image");
    const full = el("button", "chip");
    full.addEventListener("click", () => this.setFullPanel(!this.fullPanel));
    head.classList.add("render-head");
    head.append(full);

    const cols = el("div", "render-cols");
    const left = el("div", "col");
    const right = el("div", "col");
    cols.append(left, right);

    // The settings are the running render's until it ends.
    const settings = el("fieldset");
    settings.append(...this._renderHead(), ...{
      glimpse: () => this._glimpseSettings(),
      witness: () => this._witnessSettings(),
      behold: () => this._beholdSettings(),
    }[kind]());
    if (kind !== "behold") {
      settings.append(this._overlaysSwitch(),
        el("div", "row note", "For video: press R while flying to record a track."));
    }
    const buttons = el("div", "render-go");
    const camera = cameraRows(app.panelCamera, () => app.panelCamera.auto, {
      onSet: (name, value) => app.setImageCamera(name, value),
      onAuto: (on) => app.setImageAutoExposure(on),
    });
    const save = el("div", "render-go");
    left.append(settings, buttons, el("div", "divider"),
                camera.exposure, camera.whitePoint, camera.contrast, camera.gamma, save);

    const preview = el("canvas", "render-picture empty");
    [preview.width, preview.height] = app.shownImage?.size ?? app.captureDimensions();
    preview.addEventListener("click", () => this.setFullPanel(!this.fullPanel));
    const bar = el("div", "render-bar");
    bar.append(el("span"));
    const status = el("div", "row render-status");
    right.append(preview, bar, status);

    const back = this._backButton();
    this.menu.append(head, cols, el("div", "divider"), back);
    this._image = { full, settings, buttons, camera, save, preview, bar, status, back,
                    shown: null, state: null };
    this.setFullPanel(this.fullPanel);
    this.refreshImage();
  },

  /** Whether the render panel is up. */
  get imageOnPanel() {
    return this.panel === "capture" && !this.menu.hidden &&
      Boolean(this._image?.preview.isConnected);
  },

  /** The panel over the whole window, the picture as large as that leaves it,
   *  or back in its corner. */
  setFullPanel(on) {
    this.fullPanel = on;
    this.menu.classList.toggle("full", on);
    if (this._image) this._image.full.textContent = on ? "Leave full screen" : "⛶ Full screen";
  },

  /**
   * Bring the panel up to its image: the picture, how far it is, the buttons it
   * has now, and the exposure where the meter has it. In place, so that a
   * slider under the hand is left there.
   */
  refreshImage() {
    if (!this.imageOnPanel) return;
    const { app } = this;
    const view = this._image;
    const image = app.shownImage;
    const status = image?.status ?? null;
    const busy = BUSY.includes(status);
    const picture = image?.picture ?? null;
    const state = `${status} ${Boolean(picture)}`;
    if (state !== view.state) {
      view.state = state;
      view.settings.disabled = busy;
      // A still has the renderer until it ends or is cancelled.
      view.back.disabled = app.stillRendering;
      view.buttons.replaceChildren(...this._renderButtons(status, busy));
      view.save.replaceChildren(...(picture && !app.stillRendering
        ? [goButton("Download", () => app.downloadImage())] : []));
    }
    if (picture !== view.shown) {
      view.shown = picture;
      const { preview } = view;
      const [w, h] = image?.size ?? app.captureDimensions();
      if (preview.width !== w || preview.height !== h) {
        [preview.width, preview.height] = [w, h];
      }
      preview.classList.toggle("empty", !picture);
      const canvas = preview.getContext("2d");
      if (picture) canvas.putImageData(picture, 0, 0);
      else canvas.clearRect(0, 0, w, h);
    }
    const { auto, exposure } = app.panelCamera;
    if (auto) view.camera.exposure.setValue(exposure);
    view.camera.auto.refresh();
    const { fraction, words } = !image ? { fraction: 0, words: "" }
      : image.kind === "behold" ? this._beholdProgress(image) : stillProgress(image);
    view.bar.hidden = !(busy || (image?.kind === "behold" && status !== "failed"));
    view.bar.firstChild.style.width = `${Math.min(1, fraction) * 100}%`;
    view.status.textContent = words;
  },

  /** The buttons under the settings, by where the image is. */
  _renderButtons(status, busy) {
    const { app } = this;
    if (app.stillRendering) {
      return [item("Cancel", null, () => app.cancelCapture(),
                   { disabled: status === "stopping" })];
    }
    if (busy) return [item("Stop", null, () => app.stopBehold())];
    const behold = app.captureKind === "behold";
    const cannot = Boolean(behold ? app.beholdProblem()
      : app.captureKind === "witness" && app.witnessStillWhyNot());
    return [
      ...(status === "stopped" ? [goButton("Resume", () => app.resumeBehold())] : []),
      goButton("Render in browser",
               () => (behold ? app.startBehold() : app.renderImage()), cannot),
      // None draws a view as witness does, so it has no command.
      ...(this.allows("terminal") && app.captureKind !== "witness"
        ? [goButton("Render in terminal", () => app.openTerminal(), cannot)] : []),
    ];
  },

  /**
   * Which renderer makes the image, and its size: glimpse's march, witness's
   * from the lighting held or another it loads first (the renderer
   * flown until one is chosen), or behold's path tracer, which follows the
   * light where soar marches it.
   */
  _renderHead() {
    const app = this.app;
    const names = K.RENDERER_NAMES;
    const whyNotWitness = app.witnessStillWhyNot();
    return [
      choiceRow("Renderer", segmented(
        [[names.glimpse, "glimpse"],
         [names.witness, "witness", whyNotWitness
           ? { disabled: true, tip: whyNotWitness } : {}],
         [names.behold, "behold", app.scene.city
           ? { disabled: true, tip: app.beholdProblem() } : {}]],
        (v) => v === app.captureKind,
        (v) => {
          app.captureRenderer = v;
          this.open("capture");
          app.developShown();
        })),
      choiceRow("Size", segmented(
        [["Window", "window"],
         ...K.CAPTURE_SIZE_PRESETS.map(([label, size]) => [label, size.join("x")])],
        (v) => v === (app.captureSize ? app.captureSize.join("x") : "window"),
        (v) => {
          app.captureSize = v === "window" ? null : v.split("x").map(Number);
          this.open("capture");
        }))];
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
    const quality = choiceRow("Quality", segmented(
      [...K.QUALITY_TIER_NAMES.map(
        (n) => [K.QUALITY_PRESETS[n].label.split(" —")[0], n]),
       ["Custom", "custom"]],
      (v) => v === app.captureStillTier,
      (v) => { app.captureStillTier = v; this.open("capture"); }));
    // The march of the night city and of a nest knows no crystals.
    return app.renderer.glimpseIsQuick && app.scene.hasIce
      ? [quality, this._stillAdvanced()] : [quality];
  },

  /** The render panel's Advanced fold, open or shut whichever the renderer:
   *  the ice crystals, where the field has ice, and `rows`. */
  _stillAdvanced(...rows) {
    const app = this.app;
    return advanced(
      "Advanced", this._stillAdvancedOpen,
      (open) => { this._stillAdvancedOpen = open; },
      ...(app.scene.hasIce ? crystalRows(app.stillCrystals, (crystals) => {
        // The view's own are followed again.
        app.captureCrystals = sameCrystals(crystals, app.crystals) ? null : crystals;
        this.open("capture");
      }) : []),
      ...rows);
  },

  /** Witness's settings: its rays per pixel and how it is marched. */
  _witnessSettings() {
    const app = this.app;
    const settings = app.witnessStillSettings();
    const grid = K.witnessGridName(K.witnessGridDivisor(
      settings.grid, app.scene.shape.reduce((a, n) => a * n, 1)));
    const march = el("div", "row note",
                (app.stillLighting?.held === false ? "Loads its lighting first. " : "") +
                `Marched in steps of ${settings.stepVoxels} voxel; the shadow ` +
                `toward the sun is read from its grid at ${grid}` +
                (settings.nearVoxels > 0
                  ? `, after marching it for the first ${settings.nearVoxels} voxels ` +
                    "from each point."
                  : "."));
    // The march toward the sun before the grid: sharper shadow edges where
    // the grid is at half, for minutes a still on the big fields.
    const near = this._stillAdvanced(
      choiceRow("March toward the sun", segmented(
        K.WITNESS_STILL_NEAR.map((n) => [n ? `${n} voxels` : "None", String(n)]),
        (v) => Number(v) === app.witnessStillNear,
        (v) => { app.witnessStillNear = Number(v); this.open("capture"); })),
      el("div", "row note",
         "Marched from each point before the grid is read: a few percent " +
         "of the cloud's pixels nearer the march all the way where the grid " +
         "is at half, and many times the still's time on the big fields."));
    const rays = powerRow("Rays per pixel", {
      count: app.witnessStillRays, most: K.WITNESS_STILL_RAYS_MOST,
      onInput: (n) => { app.witnessStillRays = n; },
    });
    const whyNot = app.witnessStillWhyNot();
    return [rays, march, near, ...(whyNot ? [el("div", "row warn", whyNot)] : [])];
  },

  /** For the still and the track panel alike: a capture shows the flight
   *  apparatus or it doesn't. */
  _overlaysSwitch() {
    const app = this.app;
    return flipSwitch("Include flyer and minimap",
                      () => app.captureOverlays,
                      (v) => { app.captureOverlays = v; });
  },
};

/** A button of the panel's rows. */
function goButton(label, onClick, disabled = false) {
  const button = item(label, null, onClick, { disabled });
  button.classList.add("go");
  return button;
}

/** How far a still is: { fraction, words }. */
function stillProgress({ status, stage, fraction, size, error }) {
  return { fraction, words: {
    rendering: stage,
    stopping: "Cancelling…",
    done: `Done: ${size.join("x")}.`,
    failed: `Failed: ${error}`,
  }[status] };
}
