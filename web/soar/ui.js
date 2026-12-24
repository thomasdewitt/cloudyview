// The overlay: menu, panels, readouts, prompts. This file is the shell: the
// messages, the readouts, and a panel's opening and closing. The panels are
// in panels/, one file per concern, their methods installed on UI.prototype
// at the foot of this file.
//
// Menus are click-only. Keys are reserved for things you do WHILE flying —
// where reaching for a menu would mean losing the shot. Esc, Tab, F, F3 (or
// `), B, I, M, R, Z and P (or F12) are the whole keyboard surface once you
// are in the air. A flight by touch has no keys: the toolbar and the Controls
// panel have buttons for what they do.

"use strict";

import * as K from "./constants.js";
import { SUN_SCREEN_PANELS } from "./viewer/sunscreen.js";
import { onTap } from "./viewer/touch.js";
import { MODE_KEY, MODES, readMode } from "./panels/modes.js";
import { distance, el, item } from "./panels/widgets.js";
import { beholdPanel } from "./panels/behold.js";
import { capturePanel } from "./panels/capture.js";
import { controlsPanel } from "./panels/controls.js";
import { lightPanels } from "./panels/light.js";
import { pausePanels } from "./panels/pause.js";
import { qualityPanel } from "./panels/quality.js";
import { questionPanels } from "./panels/questions.js";
import { terminalPanel } from "./panels/terminal.js";
import { trackPanel } from "./panels/track.js";

// Panels whose controls change (or capture) the picture dock to the bottom
// edge instead of the centre — anything where one would want to SEE the view
// while the panel is up. Navigation and questions stay
// centred. The sun screen is aimed by the picture too, in both its states.
const DOCKED_PANELS = new Set(
  ["quality", "sun", "readySuns", "terminal", "capture", "track",
   ...SUN_SCREEN_PANELS]);
/** The render panel and what opens from it. */
const IMAGE_PANELS = ["capture", "terminal"];

export class UI {
  /** `app` is the viewer; see viewer.js and viewer/ for the surface used
   *  here. */
  constructor(root, app) {
    this.root = root;
    this.app = app;
    this.panel = null;          // null while flying
    // What the Quality panel shows while it is open, remembered for the
    // session. It is a preview, not a setting: only the panel turns it on and
    // leaving the panel always turns it off. See HOLD_MODES.
    this._qualityPreview = K.DEFAULT_QUALITY_PREVIEW;
    // Which menu the pause screen offers. Persisted, so a research session
    // stays a research session across a reload.
    this.mode = readMode();
    // The render panel, over the whole window or not (panels/capture.js).
    this.fullPanel = false;
    this._build();
  }

  /**
   * Switch modes. Takes effect on the next menu build, which is immediate —
   * the caller re-opens the panel it is standing in.
   *
   * A mode this table does not have, or one that can only be entered from
   * the start page, is a bug in the caller rather than something to
   * interpret.
   */
  setMode(mode) {
    const spec = MODES[mode];
    if (!spec) throw new Error(`no such mode: ${mode}`);
    if (this.mode === mode) return;
    if (spec.landingOnly) {
      throw new Error(
        `mode '${mode}' is entered from the start page, not in flight: it ` +
        "compiles a different shader and loads a different surface tile.");
    }
    this.mode = mode;
    try {
      localStorage.setItem(MODE_KEY, mode);
    } catch {
      // Storage denied. The mode still applies to this session; only its
      // memory is lost, and there is nothing to do about that here.
    }
    // A mode that does not carry a control cannot leave that control on: the
    // new menu has no ice row and the new mode refuses I, so ice detection
    // left running would be a picture with no way back out of it. Cancels a
    // pending activation too — see viewer.disableIceMode.
    if (!this.allows("ice")) this.app.disableIceMode?.();
    // Nor leave the renderer the visitor chose, with no row to choose again.
    this.app.flyRendererPicked?.();
    this.app.tutorial?.onModeChange(mode);
  }

  /** Whether the current mode's menu carries this item. */
  allows(key) {
    const allow = MODES[this.mode].items;
    return allow === null || allow.includes(key);
  }

  _build() {
    const root = this.root;

    this.hint = el("div", "panel");
    this.hint.id = "hint";
    this.hint.innerHTML =
      "<b>Click</b> to fly &nbsp;·&nbsp; <b>WASD</b> move &nbsp;·&nbsp; " +
      "<b>Space / Shift</b> up, down &nbsp;·&nbsp; <b>scroll</b> speed " +
      "&nbsp;·&nbsp; <b>Esc</b> menu" +
      '<div class="sub"></div>';
    this.hintSub = this.hint.querySelector(".sub");

    this.stats = el("div", "panel");
    this.stats.id = "stats";
    this.stats.hidden = true;

    // The speed readout is its own corner chip rather than a line of the
    // stats overlay: speed flashes for a second and a half after the wheel
    // moves, whatever the overlay is doing, and the tutorial points at it.
    // fps lives in the stats overlay and nowhere else.
    this.speed = el("div", "panel");
    this.speed.id = "speed";
    this.speed.hidden = true;
    // Flying by touch, the speed is between the buttons that change it, all
    // the time (viewer/touch.js puts it there).
    this.touchSpeed = el("div", "pace");

    this.toolbar = el("div", "panel");
    this.toolbar.id = "toolbar";
    // The "menu" chip is a flight by touch's alone. Beside a keyboard its only
    // use would be as a rescue for the state "mouse free, menu closed, Escape
    // swallowed"; Escape pauses reliably from the keydown route, and a net
    // left up would hide the next regression.
    const forTouch = (words, onClick) => {
      const chip = el("button", "chip for-touch", words);
      onTap(chip, onClick);
      return chip;
    };
    this.stopRecording = forTouch("■ Stop recording",
                                  () => this.app.toggleTrackRecording());
    this.stopRecording.hidden = true;
    this.toolbar.append(
      forTouch("☰ Menu", () => {
        if (this.app.tutorialLets("menu")) this.app.pause();
      }),
      forTouch("Zen", () => {
        if (this.app.tutorialLets("z")) this.app.startZen();
      }));
    this.fsButton = el("button", "chip", "⛶ Fullscreen");
    onTap(this.fsButton, () => {
      this.app.toggleFullscreen();
      this.fsButton.blur();     // or Space, which climbs, would press it again
    });
    this.fsButton.hidden = !document.fullscreenEnabled;
    this.toolbar.append(this.fsButton, this.stopRecording);

    this.menu = el("div", "panel");
    this.menu.id = "menu";
    this.menu.hidden = true;

    this.toast = el("div", "panel");
    this.toast.id = "toast";
    this._toastUp = null;         // { kind } of the line up, null where it has none
    this._notices = new Map();    // the notices waiting, by kind

    this.progress = el("div", "panel");
    this.progress.id = "viewer-progress";
    this.progress.hidden = true;
    this.progress.innerHTML =
      '<div class="stage"></div><div class="bar"><span></span></div>';
    // Esc is said on it: a still or a video has the keyboard meanwhile.
    this.progressCancel = item("Cancel", "Esc", () => this._onProgressCancel());
    this.progress.append(this.progressCancel);

    // #speed before #stats: viewer.css lifts the overlay off the chip with a
    // sibling selector, and a sibling selector only looks forwards.
    root.append(this.hint, this.speed, this.stats, this.toolbar, this.progress,
                this.menu, this.toast);

    // The hint's lines wrap in a narrow window, and a line said goes above
    // it (viewer.css, #toast). Its height is zero while it is hidden.
    new ResizeObserver(() => root.style.setProperty(
      "--hint-height", `${this.hint.offsetHeight}px`)).observe(this.hint);
  }

  // --- transient messages --------------------------------------------------

  /** Say what was asked for, or what stopped it: shown at once, in place of
   *  whatever is up. What goes on by itself is a notice, below. A line that
   *  can stop being so before its time is up gives a `kind`, to `unsay`. */
  say(message, seconds = 2.5, kind = null) {
    this._showToast(kind, message, seconds);
  }

  /** Take down the line of this `kind`, shown or waiting: no longer so. */
  unsay(kind) {
    this._notices.delete(kind);
    if (this._toastUp?.kind === kind) this._toastDone();
  }

  /**
   * Say what goes on by itself: the quality measured, a grid being filled.
   * It waits for the line that is up to have had its time, so that
   * "Saved a … still." is read. A newer notice of the same `kind` takes the
   * older one's place, shown or waiting. When its turn comes, `still`
   * (a function, or null for always) says whether there is still anything
   * to say.
   */
  notice(kind, message, seconds = 2.5, still = null) {
    if (this._toastUp && this._toastUp.kind !== kind) {
      this._notices.delete(kind);
      this._notices.set(kind, { message, seconds, still });
      return;
    }
    this._notices.delete(kind);
    this._showToast(kind, message, seconds);
  }

  _showToast(kind, message, seconds) {
    this.toast.textContent = message;
    this.toast.classList.add("show");
    this._toastUp = { kind };
    clearTimeout(this._toastTimer);
    this._toastTimer = setTimeout(() => this._toastDone(), seconds * 1000);
  }

  /** The line up has had its time: the next notice waiting, or none. */
  _toastDone() {
    clearTimeout(this._toastTimer);
    this._toastUp = null;
    for (const [next, n] of this._notices) {
      this._notices.delete(next);
      if (n.still && !n.still()) continue;
      this._showToast(next, n.message, n.seconds);
      return;
    }
    this.toast.classList.remove("show");
  }

  /** The panel over the picture that says what is being done and how far it
   *  is, with a Cancel that calls `onCancel`. */
  showProgress(stage, fraction, onCancel) {
    this.progress.hidden = false;
    this._onProgressCancel = onCancel;
    this.progressCancel.disabled = false;
    this.progress.querySelector(".stage").textContent = stage;
    this.progress.querySelector(".bar span").style.width =
      `${Math.max(0, Math.min(1, fraction ?? 0)) * 100}%`;
  }

  /** Cancel was asked for and what is being done has yet to stop. */
  progressStopping() {
    this.progress.querySelector(".stage").textContent = "Cancelling…";
    this.progressCancel.disabled = true;
  }

  hideProgress() { this.progress.hidden = true; }

  setSubtitle(text) { this.hintSub.textContent = text; }

  // --- stats ---------------------------------------------------------------

  /**
   * Off, or the whole instrument. Two states, not three.
   *
   * A one-line middle rung, "42 fps · 180 m/s", would be two numbers that
   * have homes of their own: the speed chip is always in the corner, and fps
   * is a diagnostic. A diagnostic that is half on is a third state to reason
   * about and answers no question the full one does not.
   */
  cycleStats() {
    this.statsMode = this.statsMode === "full" ? "off" : "full";
    this.stats.hidden = this.statsMode === "off";
    return this.statsMode;
  }

  /**
   * The readout, which has to be honest about a loop that stops.
   *
   * An fps number describes frames the renderer is choosing to produce. Once
   * the view has converged it produces none — the loop either presents the
   * finished picture for the flyer to cross, or stops outright — and the
   * last number measured then sits there describing nothing. So a converged
   * view reports what it actually is: parked, and how many samples deep.
   * Same for the startup probe, whose frames are deliberately serialized
   * against the GPU queue and so have a frame rate that means nothing at all.
   */
  drawStats({ fps, camera, tier, renderScale, frame, minimap, flyer,
              recording, showSpeed, parked = false, converged = false,
              probing = false, autoTier = false, wakeReason = null, spp = 0,
              holdRung = 0, holdRungCount = 1, holdCapped = false,
              cityPosition = null }) {
    // The corner chip: speed while it is flashing, and the recording dot for
    // as long as a track is being taken — the one piece of flight state with
    // no other home once the stats overlay is off.
    const rec = recording ? "● REC" : "";
    const speed = showSpeed ? `${camera.speed.toFixed(0)} m/s` : "";
    this.speed.textContent = [rec, speed].filter(Boolean).join(" · ");
    this.speed.hidden = !(rec || speed);
    this.touchSpeed.textContent = `${camera.speed.toFixed(0)} m/s`;
    this.stopRecording.hidden = !recording;

    if (this.statsMode !== "full") {
      this.stats.hidden = true;
      return;
    }
    this.stats.hidden = false;
    // `fps` is null until the first half-second of marching has been
    // averaged, which on a slow machine is a while.
    const rate = fps == null ? "—" : `${fps.toFixed(0)} fps`;
    // Which half of the loop is running, in the words the code uses for it.
    const loop = probing ? `probing ${tier}`
      : converged ? (parked ? "parked · presenting only" : "parked")
      : holdCapped ? `holding — capped at rung ${holdRung + 1}/${holdRungCount}`
      : holdRung > 0 ? `holding — rung ${holdRung + 1}/${holdRungCount}`
      : "flying";
    const rel = camera.relativePosition();
    // Where the camera actually is, in the units the field is measured in.
    // The relative triple below is the reproduction commands' convention and
    // means nothing on its own; a metre is a metre.
    const rows = [
      ["fps", converged ? `parked · ${spp} spp` : rate],
      ["loop", loop +
               (converged && wakeReason ? ` · last woke: ${wakeReason}` : "")],
      ["pos", ["x", "y", "z"]
        .map((axis, i) => `${axis} ${distance(camera.position[i])}`)
        .join(" · ")],
      ["rel", `(${rel.map((v) => v.toFixed(2)).join(", ")})`],
      // Both frames, labelled, and only over a city. The relative triple is
      // still the one the reproduction commands take and still describes the
      // CLOUD field; the city triple is the only one that names a street,
      // because the tile sits at fixed world metres under a box whose size
      // varies from field to field. See scene.cityFramePosition.
      ...(cityPosition ? [["city", ["x", "y", "z"]
        .map((axis, i) => `${axis} ${distance(cityPosition[i])}`)
        .join(" · ")]] : []),
      ["view", `az ${camera.azimuth.toFixed(0)}° · el ` +
               `${camera.elevation.toFixed(0)}° · fov ${camera.fov.toFixed(0)}°`],
      ["speed", `${camera.speed.toFixed(0)} m/s`],
      ["tier", `${tier}${autoTier ? " (auto)" : ""} · ` +
               `${renderScale.toFixed(2)}x`],
      ["flags", `map ${minimap ? "on" : "off"} · flyer ${flyer}` +
                (recording ? " · REC" : "")],
      ["frame", `${frame}`],
    ];
    this.stats.innerHTML = rows
      .map(([k, v]) => `<div><span class="k">${k}</span> ${v}</div>`)
      .join("");
  }

  // --- menu ----------------------------------------------------------------

  get isOpen() { return !this.menu.hidden; }

  /**
   * Track the meter on the open Quality panel's exposure slider. Called by
   * the viewer whenever auto exposure applies a step; a detached row (panel
   * closed or rebuilt) takes the value harmlessly.
   */
  refreshExposure(value) {
    this._exposureRow?.setValue(value);
  }

  /** Leaving the sun screen's panels for anything else leaves the sun screen
   *  (viewer/sunscreen.js leaveSunScreen); `to` null is closing. And the render
   *  panel's its image, where another panel opens; the flight going on lets go
   *  of it too (viewer/input.js resume). */
  _leaving(to) {
    if (SUN_SCREEN_PANELS.includes(this.panel) && !SUN_SCREEN_PANELS.includes(to)) {
      this.app.leaveSunScreen?.();
    }
    if (IMAGE_PANELS.includes(this.panel) && to && !IMAGE_PANELS.includes(to)) {
      this.app.leaveImage();
    }
  }

  close() {
    this._leaving(null);
    this.setFullPanel(false);
    this.menu.hidden = true;
    this.panel = null;
    this._syncQualityPreview();
    // Every open/close keeps the chrome classes honest: a close with no
    // _syncChrome would leave `menu-open` describing a state the app is no
    // longer in.
    this.app._syncChrome?.();
  }

  /**
   * Esc: back out one level, or resume from the top.
   *
   * Resuming from the Escape KEY must not grab the pointer: Firefox honours
   * the request and then its own Escape handling exits the fresh lock, which
   * reads as lock loss and re-opens the menu — the "menu flashes away and
   * right back" bug. So the key resumes without capture (a click takes the
   * mouse); the clickable Resume items keep the grab, a click is a clean
   * gesture.
   */
  back(capture = true) {
    if (this.panel === "witnessComputing") this.app.stopSunLighting();
    else if (this.panel && this.panel !== "main") this.open("main");
    else this.app.resume({ capture });
  }

  open(name, context) {
    // A choice in a panel builds the panel again. It stays scrolled to where
    // it was, and the keyboard's focus stays on the choice.
    const again = this.panel === name && !this.menu.hidden;
    const top = again ? this.menu.scrollTop : 0;
    const held = again ? this._controls().indexOf(document.activeElement) : -1;
    const words = held < 0 ? null : document.activeElement.textContent;
    this._leaving(name);
    if (name !== "capture") this.setFullPanel(false);
    this.panel = name;
    this.menu.hidden = false;
    // Panels whose controls change the picture dock to the bottom edge so
    // the picture stays visible while it is being tuned — a centred box
    // sits exactly on top of the thing the sliders move.
    this.menu.classList.toggle("dock-bottom", DOCKED_PANELS.has(name));
    this.menu.classList.toggle("sun-screen", SUN_SCREEN_PANELS.includes(name));
    // The pause menu is two columns; every other centred panel is one.
    this.menu.classList.toggle("wide", name === "main");
    this._syncQualityPreview();
    this.menu.replaceChildren();
    const build = this[`_panel_${name}`];
    if (!build) throw new Error(`no such panel: ${name}`);
    this.app._syncChrome?.();
    try {
      build.call(this, context);
    } catch (err) {
      // A panel that throws half-way through leaves a blank box and no clue.
      console.error(`panel '${name}' failed:`, err);
      this.menu.append(this._header("Error", "This panel failed to build"));
      this.menu.append(el("div", "row", String(err.message || err)));
      this.menu.append(el("div", "divider"));
      this.menu.append(item("Back to flying", null, () => this.app.resume()));
    }
    this.menu.scrollTop = top;
    const now = this._controls()[held];
    if (now?.textContent === words) now?.focus({ preventScroll: true });
  }

  /** What the Tab key goes through in the open panel, in its order. */
  _controls() {
    return [...this.menu.querySelectorAll("button, input, summary")];
  }

  /**
   * Hold the flight picture still while — and only while — the Quality panel
   * is up, so its controls have something visible to act on. Driven from the
   * panel's lifecycle rather than from a setting, because a preview that
   * outlived the panel would quietly cost every later hold its still.
   */
  _syncQualityPreview() {
    this.app.setHoldMode?.(
      this.panel === "quality" ? this._qualityPreview : "still");
  }

  /** A panel head. `kicker` may be null where it would only restate the
   *  title — two lines saying one thing is worse than one. */
  _header(kicker, title) {
    const h = el("div", "panel-head");
    if (kicker) h.append(el("h3", null, kicker));
    h.append(el("p", "menu-title", title));
    return h;
  }

  _backButton(label = "Back") {
    return item(label, null, () => this.open("main"));
  }
}

for (const methods of [
  pausePanels, lightPanels, qualityPanel, capturePanel, beholdPanel,
  terminalPanel, trackPanel, controlsPanel, questionPanels,
]) {
  Object.defineProperties(UI.prototype,
                          Object.getOwnPropertyDescriptors(methods));
}
