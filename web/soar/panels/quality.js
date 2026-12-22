// The Quality panel (UI methods): the tiers, and Advanced.

"use strict";

import * as K from "../constants.js";
import { hazeEFoldingKm, hazeFromEFoldingKm, HAZE_MIN } from "../spectral.js";
import { el, item, segmented, sliderRow } from "./widgets.js";

export const qualityPanel = {
  _panel_quality() {
    const app = this.app;
    const r = app.renderer;
    const m = this.menu;
    m.append(this._header("performance", "Quality"));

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
    // Under witness, the grid of the depth toward the sun in use, one being
    // filled, and one the auto tier's choice waits to fill until the camera
    // is still.
    if (r.witnessActive) {
      const g = r.witness.grid;
      const gib = (bytes) => `${(bytes / 2 ** 30).toFixed(2)} GiB`;
      m.append(el("div", "row note", g.wanted !== null
        ? `Depth toward the sun: ${K.witnessGridName(g.divisor)}, being filled at ` +
          `${K.witnessGridName(g.wanted)}…`
        : `Depth toward the sun: ${K.witnessGridName(g.divisor)}, ${gib(g.bytes)}` +
          (g.divisor > 1 ? ` (full resolution: ${gib(g.fullBytes)})` : "") +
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
                    : "preview, render scales, lighting method, image controls",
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
    show.append(el("h3", null, "show"));
    show.append(segmented(
      [["Live", "live"], ["Still", "still"]],
      (v) => v === this._qualityPreview,
      (v) => { this._qualityPreview = v; this.open("quality"); }));
    m.append(show);

    // The lighting method, spelled as the two switches the presets set: on
    // for the cache always means the /2 bake (there is no other resolution).
    const boolRow = (label, get, set) => {
      const b = el("button", "mini");
      const paint = () => {
        b.textContent = get() ? "on" : "off";
        b.classList.toggle("on", get());
      };
      paint();
      b.addEventListener("click", () => { set(!get()); paint(); noteCustom(); });
      const row = el("div", "row");
      row.append(`${label}: `, b);
      return row;
    };
    // glimpse's alone: witness draws without them.
    if (!app.renderer.witnessActive) {
      m.append(boolRow("Stored sun shadows",
                       () => app.lightCacheOn, (v) => app.setLightCache(v)));
    }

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
    // Exposure is a slider full stop, with auto as its mode — so auto is a
    // word inside the label rather than a row of
    // its own. Dragging the slider is choosing manual: setExposure turns
    // auto off, and the toggle has to be repainted where it stands, since
    // nothing rebuilds the panel under a hand that is still on the slider.
    const auto = el("button", "mini");
    const paintAuto = () => {
      auto.textContent = app.autoExposure ? "on" : "off";
      auto.classList.toggle("on", app.autoExposure);
    };
    paintAuto();
    auto.addEventListener("click", () => {
      app.setAutoExposure(!app.autoExposure);
      paintAuto();
      noteCustom();
    });
    const exposureRow = sliderRow(["Exposure (auto: ", auto, ")"], {
      min: K.EXPOSURE_LIMITS[0], max: K.EXPOSURE_LIMITS[1], step: 0.05,
      value: app.exposure, format: (v) => v.toFixed(2),
      onInput: (v) => { app.setExposure(v); paintAuto(); noteCustom(); },
    });
    sliders.append(exposureRow);
    this._exposureRow = exposureRow;
    sliders.append(sliderRow("Tone-map gamma", {
      min: K.TONE_MAP_GAMMA_LIMITS[0], max: K.TONE_MAP_GAMMA_LIMITS[1],
      step: 0.01, value: app.toneMapGamma, format: (v) => v.toFixed(2),
      onInput: (v) => { app.setToneMapGamma(v); noteCustom(); },
    }));
    // Read out as the distance it means. The knob drives four terms and is
    // not a length, but this is the length it implies at sea level, and it is
    // what the periodic march cap is derived from.
    // The profile rides inside the label the way auto does on Exposure: it is
    // a mode of this slider, not a control of its own. Off means the
    // sea-level extinction applies at every altitude — unphysical, and the
    // cheapest range lever there is, because an exponential atmosphere lets
    // an upward ray leave the haze and march to the ceiling.
    const profile = el("button", "mini");
    const paintProfile = () => {
      profile.textContent = app.hazeHeightDependent ? "on" : "off";
      profile.classList.toggle("on", app.hazeHeightDependent);
    };
    paintProfile();
    profile.addEventListener("click", () => {
      app.setHazeHeightDependent(!app.hazeHeightDependent);
      paintProfile();
      noteCustom();
    });
    // Scaled in the distance it reads out, logarithmically, rather than in
    // the aerosol coordinate. The range it has to cover is 2.5 km to 200 km —
    // eighty-fold — and linear travel in `haze` spends more than half its
    // length between 2 and 5 km of visibility, where consecutive positions
    // are indistinguishable, and crosses the whole clear end in a few pixels.
    // Log travel gives every position the same RATIO of change.
    //
    // The slider still runs clear-to-murky left-to-right, which is why the
    // mapping is inverted: it is labelled Haze, and dragging right must add
    // haze. Position is a plain 0..1; only the readout is a physical number.
    const hazeKm = (p) => K.HAZE_MAX_E_FOLDING_KM
      * (hazeEFoldingKm(K.HAZE_MAX) / K.HAZE_MAX_E_FOLDING_KM) ** p;
    const hazePosition = (haze) =>
      Math.log(hazeEFoldingKm(haze) / K.HAZE_MAX_E_FOLDING_KM)
      / Math.log(hazeEFoldingKm(K.HAZE_MAX) / K.HAZE_MAX_E_FOLDING_KM);
    sliders.append(sliderRow(["Haze (height dependent: ", profile, ")"], {
      min: 0.0, max: 1.0, step: 0.002, value: hazePosition(app.haze),
      format: (p) => {
        const km = hazeKm(p);
        return `${km >= 100 ? km.toFixed(0) : km.toFixed(1)} km`;
      },
      onInput: (p) => {
        app.setHaze(
          Math.min(K.HAZE_MAX, Math.max(HAZE_MIN, hazeFromEFoldingKm(hazeKm(p)))));
        noteCustom();
      },
    }));
    sliders.append(sliderRow("Level of detail", {
      min: K.LOD_STRENGTH_LIMITS[0], max: K.LOD_STRENGTH_LIMITS[1],
      step: 0.01, value: app.lodStrength,
      format: (v) => `${v.toFixed(2)}x`,
      onInput: (v) => { app.setLodStrength(v); noteCustom(); },
    }));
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
};
