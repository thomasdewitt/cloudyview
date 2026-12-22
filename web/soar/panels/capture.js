// The still panel (UI methods): its renderer, its size, and glimpse's and
// witness's settings. behold's are in behold.js.

"use strict";

import * as K from "../constants.js";
import { el, flipSwitch, item, segmented } from "./widgets.js";

export const capturePanel = {
  /** Stills only. Video options live in the track panel, which appears when
   *  a recording stops — they mean nothing before a track exists. */
  _panel_capture() {
    const app = this.app;
    const m = this.menu;
    m.append(this._header("capture", "Still image"));

    // Which renderer makes the still: glimpse's march, witness's from the
    // lighting held (the one flown until one is chosen), or behold's path
    // tracer, which follows the light where soar marches it.
    const running = app.beholdRun?.status === "running";
    const busy = running ? { disabled: true, tip: "behold is rendering" } : null;
    const whyNotWitness = app.witnessStillWhyNot();
    const head = [el("h3", null, "renderer"), segmented(
      [["glimpse", "glimpse", busy ?? {}],
       ["witness", "witness", busy ?? (whyNotWitness
         ? { disabled: true, tip: `${whyNotWitness}.` } : {})],
       ["behold", "behold"]],
      (v) => v === app.captureKind,
      (v) => { app.captureRenderer = v; this.open("capture"); })];
    // Why witness is greyed, in the panel: a tip needs a mouse over it.
    // With witness chosen already, Save says it.
    if (whyNotWitness && !busy && app.captureKind !== "witness") {
      head.push(el("div", "row note", `No witness still: ${whyNotWitness}.`));
    }

    // The size is the running render's until it ends.
    const sizeOpts = running ? { disabled: true, tip: "behold is rendering" }
                             : {};
    head.push(el("h3", null, "size"), segmented(
      [["Window", "window", sizeOpts],
       ...K.CAPTURE_SIZE_PRESETS.map(([label, size]) =>
         [label, size.join("x"), sizeOpts])],
      (v) => v === (app.captureSize ? app.captureSize.join("x") : "window"),
      (v) => {
        app.captureSize = v === "window" ? null : v.split("x").map(Number);
        this.open("capture");
      }));

    // behold's settings go in a column of their own, beside its picture.
    if (app.captureRenderer === "behold") {
      this._captureBehold(head);
      return;
    }
    m.append(...head);
    if (app.captureKind === "witness") {
      this._captureWitness(whyNotWitness);
      return;
    }

    // A capture picks its own tier — the still leans expensive by default —
    // and marches what a PARKED view at that tier converges to, at the
    // capture size, with that tier's parked sample count as its spp; glimpse
    // --quality reproduces exactly this from the CLI. "Custom" is the
    // session's hand-set look verbatim, and is the panel's own selection
    // whenever any of haze/LOD/auto-exposure is by hand (see the track
    // panel's note).
    // The same line the track panel draws: tiers on the left, the shared
    // overlays switch on the right, so the two capture panels read as one
    // design.
    const qualityRow = el("div", "seg-row");
    const qualityGroup = el("div", "seg-group");
    qualityGroup.append(el("h3", null, "quality"));
    qualityGroup.append(segmented(
      [...K.QUALITY_TIER_NAMES.map(
        (n) => [K.QUALITY_PRESETS[n].label.split(" —")[0], n]),
       ["Custom", "custom"]],
      (v) => v === app.captureStillTier,
      (v) => { app.captureStillTier = v; this.open("capture"); }));
    qualityRow.append(qualityGroup, flipSwitch(
      "Include flyer and minimap",
      () => app.captureOverlays,
      (v) => { app.captureOverlays = v; }));
    m.append(qualityRow);

    m.append(el("div", "divider"));
    m.append(item("Save a still",
                  `${K.QUALITY_PRESETS[
                    app.capturePresetTier(app.captureStillTier)].parkedFrames} ` +
                  "samples per pixel, then a PNG download · shortcut: P",
                  () => app.saveScreenshot()));

    m.append(el("div", "row",
      "For video: press R while flying to record a track."));
    m.append(el("div", "divider"));
    m.append(this._backButton());
  },

  /**
   * The capture panel's still with witness chosen, below the renderer and
   * size rows: its rays a pixel, the overlays switch, and Save, which says
   * why not where witness cannot draw this view (`whyNot`).
   */
  _captureWitness(whyNot) {
    const app = this.app;
    const m = this.menu;
    const row = el("div", "seg-row");
    const group = el("div", "seg-group");
    group.append(el("h3", null, "rays a pixel"));
    group.append(segmented(
      K.WITNESS_STILL_RAYS.map((n) => [n.toLocaleString("en-US"), String(n)]),
      (v) => Number(v) === app.witnessStillRays,
      (v) => { app.witnessStillRays = Number(v); this.open("capture"); }));
    row.append(group, flipSwitch(
      "Include flyer and minimap",
      () => app.captureOverlays,
      (v) => { app.captureOverlays = v; }));
    m.append(row);
    const settings = app.witnessStillSettings();
    const grid = K.witnessGridName(K.witnessGridDivisor(settings.grid,
                                                        app.renderer.witness.voxels));
    m.append(el("div", "row note",
                "From the lighting held, in steps of " +
                `${settings.stepVoxels} voxel; the shadow toward the sun is read from ` +
                `its grid at ${grid}` + (settings.nearVoxels > 0
                  ? `, after marching it for the first ${settings.nearVoxels} voxels ` +
                    "from each point."
                  : ".")));
    // The march toward the sun before the grid: sharper shadow edges where
    // the grid is at half, for minutes a still on the big fields.
    m.append(item(this._stillAdvancedOpen ? "Advanced ▾" : "Advanced ▸",
                  this._stillAdvancedOpen ? null : "march toward the sun first",
                  () => {
                    this._stillAdvancedOpen = !this._stillAdvancedOpen;
                    this.open("capture");
                  }));
    if (this._stillAdvancedOpen) {
      m.append(el("h3", null, "March toward the sun first"));
      m.append(segmented(
        K.WITNESS_STILL_NEAR.map((n) => [n ? `${n} voxels` : "none", String(n)]),
        (v) => Number(v) === app.witnessStillNear,
        (v) => { app.witnessStillNear = Number(v); this.open("capture"); }));
      m.append(el("div", "row note",
                  "Marched from each point before the grid is read: a few percent " +
                  "of the cloud's pixels nearer the march all the way where the grid " +
                  "is at half, and many times the still's time on the big fields."));
    }
    m.append(el("div", "divider"));
    m.append(item("Save a still",
                  whyNot ?? `${app.witnessStillRays.toLocaleString("en-US")} rays ` +
                            "a pixel, then a PNG download · shortcut: P",
                  () => app.saveScreenshot(), { disabled: Boolean(whyNot) }));
    m.append(el("div", "row",
      "For video: press R while flying to record a track."));
    m.append(el("div", "divider"));
    m.append(this._backButton());
  },
};
