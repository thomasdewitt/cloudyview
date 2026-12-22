// What a recorded flight becomes (a UI method): a video, or a file.

"use strict";

import * as K from "../constants.js";
import { el, flipSwitch, item, segmented, sliderRow } from "./widgets.js";

export const trackPanel = {
  /** What R offers when you stop recording — including every video option.
   *  Video settings live HERE, not in the capture panel: they only mean
   *  anything once a track exists. */
  _panel_track({ samples, knocks }) {
    const app = this.app;
    const m = this.menu;
    const duration = samples[samples.length - 1][0];
    m.append(this._header(null, "Flight recorded"));

    const summary = el("div", "row");
    m.append(summary);

    m.append(el("div", "divider"));
    m.append(el("h3", null, "Size"));
    m.append(segmented(
      [["Window", "window"],
       ...K.CAPTURE_SIZE_PRESETS.map(([label, size]) => [label, size.join("x")])],
      (v) => v === (app.captureSize ? app.captureSize.join("x") : "window"),
      (v) => {
        app.captureSize = v === "window" ? null : v.split("x").map(Number);
        this.open("track", { samples, knocks });
      }));

    // Whether video works at all is a question only video.js can answer, and
    // it answers it by encoding a frame — so the button is built optimistically
    // and the capability line is filled in once the module has loaded.
    const render = item("Render it to video", "",
                        () => app.renderTrackVideo(samples, knocks));
    const refresh = () => {
      let frames = null, problem = "";
      try {
        frames = app.trackFrameCount(samples);
      } catch (err) {
        problem = ` ${String(err.message || err)}`;
      }
      summary.textContent =
        `${samples.length} samples over ${duration.toFixed(1)} seconds` +
        (frames === null
          ? `.${problem}`
          : `, which becomes ${frames} frames at ` +
            `${app.videoFps.toFixed(0)} fps.`);
      if (render.disabled) return;   // the capability line owns the note
      const note = render.querySelector(".note");
      if (note) {
        // "custom" has no preset row; its lighting method and spp are the
        // live tier's (capturePresetTier resolves it).
        const tier = app.captureVideoTier;
        const preset = app.capturePresetTier(tier, app.renderer.rendererKind);
        note.textContent =
          `${K.QUALITY_PRESETS[preset].parkedFrames} samples ` +
          `per pixel at the ` +
          `${tier === "custom" ? "Custom"
             : K.QUALITY_PRESETS[preset].label.split(" —")[0]} ` +
          `preset, ${app.videoFps.toFixed(0)} fps`;
      }
    };
    m.append(sliderRow("Frame rate", {
      min: K.VIDEO_FPS_LIMITS[0], max: K.VIDEO_FPS_LIMITS[1], step: 1,
      value: app.videoFps, format: (v) => `${v.toFixed(0)} fps`,
      onInput: (v) => { app.videoFps = v; refresh(); },
    }));
    // The video's tier: each rendered frame is what a PARKED view at that
    // tier converges to, at the capture size, accumulated to its parked spp.
    // "Custom" is the session's hand-set look verbatim, and is what the
    // panel selects on its own the moment any of haze/LOD/auto-exposure is
    // by hand — a named tier is the pure preset and would silently discard
    // exactly what the user just set. Refreshed in place — reopening the
    // panel would drop its {samples} context, which is the recording itself.
    const qualityRow = el("div", "seg-row");
    const qualityGroup = el("div", "seg-group");
    qualityGroup.append(el("h3", null, "Quality"));
    const tierSeg = segmented(
      [...K.tiersFor(app.renderer.rendererKind).map(
        (n) => [K.QUALITY_PRESETS[n].label.split(" —")[0], n]),
       ["Custom", "custom"]],
      (v) => v === app.captureVideoTier,
      (v) => { app.captureVideoTier = v; refresh(); tierSeg.refresh(); });
    qualityGroup.append(tierSeg);
    // One switch for both overlays, shared with the still panel: a capture
    // either shows the flight apparatus or it doesn't.
    qualityRow.append(qualityGroup, flipSwitch(
      "Include flyer and minimap",
      () => app.captureOverlays,
      (v) => { app.captureOverlays = v; }));
    m.append(qualityRow);

    m.append(el("div", "divider"));
    m.append(render);
    refresh();
    import("../video.js").then(({ videoCapabilities }) => {
      const caps = videoCapabilities();
      if (caps.available) return;
      render.disabled = true;
      const note = render.querySelector(".note");
      if (note) note.textContent = caps.why;
    });
    m.append(item("Save the track", "A .json the soar command renders to video",
                  () => {
                    app.downloadTrack(samples, knocks).catch((err) => {
                      console.error(err);
                      this.say(`Could not save the track: ${err.message}`, 6);
                    });
                    this.open("main");
                  }));
    m.append(item("Discard it", null, () => this.open("main")));
  },
};
