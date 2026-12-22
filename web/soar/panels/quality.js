// The Quality panel (UI methods): the tiers, and Advanced.

"use strict";

import * as K from "../constants.js";
import { CLEAR_AIR_KM, kmOfAir, spellKm } from "../hazescale.js";
import { hazeEFoldingKm } from "../spectral.js";
import { el, hazeRow, inlineSwitch, item, segmented, sliderRow } from "./widgets.js";

export const qualityPanel = {
  _panel_quality() {
    const app = this.app;
    const r = app.renderer;
    const m = this.menu;
    m.append(this._header(null, "Quality"));

    // The tiers and the preview share one line. This panel is docked at the
    // bottom to be looked PAST, and every row it does not spend is sky —
    // which is also why there is no prose explaining each of these.
    const head = el("div", "seg-row");
    // Everything here goes through the viewer rather than straight at the
    // renderer, because every one of these changes the picture and the frame
    // loop may be asleep in front of it — the viewer's setters are what wake
    // it. Reaching past them would leave a slider that moves and a view that
    // does not.
    //
    // Auto leads the tier buttons: picking a tier by hand ends the automatic
    // choice for the session, and this is the way back. A hand-changed
    // Advanced setting grows a selected "Custom" chip on the right, and any
    // preset (Auto included) resets every Advanced setting and clears it.
    let tierRow;
    const buildTierRow = () => segmented(
      [["Auto", "__auto"],
       ...K.QUALITY_TIER_NAMES.map(
         (n) => [K.QUALITY_PRESETS[n].label.split(" —")[0], n]),
       ...(app.qualityCustom ? [["Custom", "__custom"]] : [])],
      (v) => app.qualityCustom
        ? v === "__custom"
        : (v === "__auto" ? app.autoTier : v === r.qualityTier),
      (v) => {
        if (v === "__custom") return;      // a state, not a choice
        if (v === "__auto") app.enableAutoTier();
        else app.setQualityTier(v);
        this.open("quality");
      });
    tierRow = buildTierRow();
    head.append(tierRow);
    m.append(head);
    // Where witness's march draws, for witness or for glimpse by day: the grid
    // of the depth toward the sun in use, one being filled, and one the auto
    // tier's choice waits to fill until the camera is still.
    if (r.screen) {
      const g = r.screen.grid;
      const size = (bytes) => (bytes < 0.1 * 2 ** 30
        ? `${(bytes / 2 ** 20).toFixed(1)} MiB` : `${(bytes / 2 ** 30).toFixed(2)} GiB`);
      m.append(el("div", "row note", g.wanted !== null
        ? `Depth toward the sun: ${K.witnessGridName(g.divisor)}, being filled at ` +
          `${K.witnessGridName(g.wanted)}…`
        : `Depth toward the sun: ${K.witnessGridName(g.divisor)}, ${size(g.bytes)}` +
          (g.divisor > 1 ? ` (full resolution: ${size(g.fullBytes)})` : "") +
          (g.waiting !== null
            ? `; ${K.witnessGridName(g.waiting)} once the camera is still` : "") + "."));
    }
    // Called from every Advanced control's first hand-change: flips the
    // custom state and re-renders the tier row IN PLACE — the panel must not
    // rebuild wholesale under a hand still dragging a slider.
    const noteCustom = () => {
      if (app.qualityCustom) return;
      app.markQualityCustom();
      const fresh = buildTierRow();
      tierRow.replaceWith(fresh);
      tierRow = fresh;
    };

    m.append(item(this._advancedOpen ? "Advanced ▾" : "Advanced ▸",
                  this._advancedOpen ? null
                    : "Preview, render scales, image controls",
                  () => {
                    this._advancedOpen = !this._advancedOpen;
                    this.open("quality");
                  }));
    if (!this._advancedOpen) {
      m.append(el("div", "divider"));
      m.append(this._backButton());
      return;
    }

    const show = el("div", "seg-group");
    show.append(el("h3", null, "Show"));
    show.append(segmented(
      [["Live", "live"], ["Still", "still"]],
      (v) => v === this._qualityPreview,
      (v) => { this._qualityPreview = v; this.open("quality"); }));
    m.append(show);

    m.append(el("div", "divider"));
    // Two columns while docked at the bottom: the panel exists to be looked
    // PAST — every row it saves is sky the sliders are actually changing.
    const sliders = el("div", "slider-grid");
    m.append(sliders);
    // Two scales, because the tier has two: what it marches at while you
    // move, and what a held view climbs to. The step has to divide the floor:
    // at 0.05 the slider could not reach 0.125 at all, and the bottom of its
    // own range was unselectable.
    const scaleRow = (label, value, onInput) => sliderRow(label, {
      min: K.MIN_RENDER_SCALE, max: K.MAX_RENDER_SCALE,
      step: K.RENDER_SCALE_SLIDER_STEP,
      value, format: (v) => `${v.toFixed(3)}x`, onInput,
    });
    sliders.append(scaleRow("Render scale, moving", r.flightRenderScale,
                            (v) => { app.setRenderScale(v); noteCustom(); }));
    sliders.append(scaleRow("Render scale, still", r.holdRenderScale,
                            (v) => { app.setHoldRenderScale(v); noteCustom(); }));
    // Samples a parked view settles at; also what a capture at this tier
    // would spend, unless the capture panel's own tier says otherwise.
    sliders.append(sliderRow("Parked samples", {
      min: K.PARKED_SPP_LIMITS[0], max: K.PARKED_SPP_LIMITS[1], step: 1,
      value: app.parkedSpp, format: (v) => `${v}`,
      onInput: (v) => { app.setParkedSpp(v); noteCustom(); },
    }));
    // Smoothing, not alpha — up is more. The tier sets how far up goes.
    sliders.append(sliderRow("Motion smoothing", {
      min: 0.0, max: 1.0, step: 0.01, value: app.motionSmoothing,
      format: (v) => v.toFixed(2),
      onInput: (v) => { app.setMotionSmoothing(v); noteCustom(); },
    }));
    // Exposure is a slider full stop, with auto as its mode, so auto is a
    // switch inside the label rather than a row of its own. Dragging the
    // slider is choosing manual: setExposure turns auto off, and the switch
    // has to be repainted where it stands, since nothing rebuilds the panel
    // under a hand that is still on the slider.
    const auto = inlineSwitch("Auto exposure", () => app.autoExposure,
                              (on) => { app.setAutoExposure(on); noteCustom(); });
    const exposureRow = sliderRow(["Exposure (auto ", auto, ")"], {
      min: K.EXPOSURE_LIMITS[0], max: K.EXPOSURE_LIMITS[1], step: 0.05,
      value: app.exposure, format: (v) => v.toFixed(2),
      onInput: (v) => { app.setExposure(v); auto.refresh(); noteCustom(); },
    });
    sliders.append(exposureRow);
    this._exposureRow = exposureRow;
    sliders.append(sliderRow("Tone-map gamma", {
      min: K.TONE_MAP_GAMMA_LIMITS[0], max: K.TONE_MAP_GAMMA_LIMITS[1],
      step: 0.01, value: app.toneMapGamma, format: (v) => v.toFixed(2),
      onInput: (v) => { app.setToneMapGamma(v); noteCustom(); },
    }));
    this._qualityHaze(sliders, noteCustom);
    // Only glimpse's own march has it: witness's takes the tier's steps.
    if (!r.screen) {
      sliders.append(sliderRow("Level of detail", {
        min: K.LOD_STRENGTH_LIMITS[0], max: K.LOD_STRENGTH_LIMITS[1],
        step: 0.01, value: app.lodStrength,
        format: (v) => `${v.toFixed(2)}x`,
        onInput: (v) => { app.setLodStrength(v); noteCustom(); },
      }));
    }
    sliders.append(sliderRow("White point", {
      min: 4.0, max: 40.0, step: 0.5, value: app.toneMapWhitePoint,
      format: (v) => v.toFixed(1),
      onInput: (v) => { app.setToneMapWhitePoint(v); noteCustom(); },
    }));
    sliders.append(sliderRow("Contrast", {
      min: 0.5, max: 1.6, step: 0.01, value: app.contrast,
      format: (v) => v.toFixed(2),
      onInput: (v) => { app.setContrast(v); noteCustom(); },
    }));
    m.append(el("div", "divider"));
    m.append(this._backButton());
  },

  /** The haze, by whose march draws. Witness's light was made in an air of its
   *  own, so there it is only said. Glimpse's by day thins with height always,
   *  and is no clearer than the molecules leave it. */
  _qualityHaze(sliders, noteCustom) {
    const app = this.app;
    const r = app.renderer;
    if (r.witnessActive) {
      sliders.append(el("div", "row note",
        `Haze: ${spellKm(kmOfAir(app.flownAir))}, part of this lighting. ` +
        "Another haze needs another lighting."));
      return;
    }
    // The profile rides inside the label the way auto does on Exposure: it is
    // a mode of this slider, not a control of its own. Off means the
    // sea-level extinction applies at every altitude — unphysical, and the
    // cheapest range lever there is, because an exponential atmosphere lets
    // an upward ray leave the haze and march to the ceiling.
    const label = r.screen ? "Haze" : ["Haze (height dependent ", inlineSwitch(
      "Haze thins with height", () => app.hazeHeightDependent,
      (on) => { app.setHazeHeightDependent(on); noteCustom(); }), ")"];
    sliders.append(hazeRow(label, {
      km: hazeEFoldingKm(app.haze),
      clearest: r.glimpseIsQuick ? CLEAR_AIR_KM : K.HAZE_MAX_E_FOLDING_KM,
      onInput: (km) => { app.setHazeKm(km); noteCustom(); },
    }));
  },
};
