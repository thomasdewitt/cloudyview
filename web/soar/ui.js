// The overlay: menu, panels, readouts, prompts.
//
// Menus are click-only. Keys are reserved for things you do WHILE flying —
// where reaching for a menu would mean losing the shot. Esc, Tab, F, F3 (or
// `), B, I, K, M, R and P (or F12) are the whole keyboard surface once you
// are in the air.

"use strict";

import * as K from "./constants.js";
import {
  compassOf, hazeEFoldingKm, hazeFromEFoldingKm, HAZE_MIN,
} from "./spectral.js";
import { T } from "./ingest/strings.js";
import { WIND_RANGE_M_S } from "./pathtracer.js";
import { SUN_SCREEN_PANELS } from "./viewer/sunscreen.js";
import { PHOTON_CHOICES, SUN_SCREEN_HAZE_SLIDER, hazeDryOfSlider } from "./witnessscreen.js";

/** Where the mode lives between sessions. Shared with tutorial.js. */
export const MODE_KEY = "soar.mode";

/**
 * What each mode's pause menu may show, as data.
 *
 * `items: null` means every item. The alternative — a conditional at each
 * item — spreads one decision across a dozen call sites, and the thing being
 * decided is a list.
 *
 * The tutorial and the way back to the start page are on every list: neither
 * is a research control, and a mode with no exit is not a mode.
 *
 * The labels carry the word "mode" — the toggle stands on the menu's title
 * line and has to say what it switches, not just which of three.
 */
export const MODES = {
  // In the start page's order (main.js MODES): the toggle is drawn in this
  // order, and the same three words should not swap sides between the two.
  research: { label: "Research mode", items: null },
  basic: {
    label: "Basic mode",
    items: ["sun", "lensWater", "capture", "controls", "tutorial", "leave"],
  },
  cyberpunk: {
    label: "Cyberpunk mode",
    // Basic's menu exactly: cyberpunk is basic's complexity over a different
    // scene, not a third set of controls.
    items: ["sun", "lensWater", "capture", "controls", "tutorial", "leave"],
    // Entered and left from the start page only. Basic and research differ by
    // which rows a menu carries, which a menu can change about itself
    // mid-flight; cyberpunk differs by which shader is compiled and which
    // surface tile is on the card, which is a load. Rather than pretend a
    // toggle can do it, the toggle says so and points at the way out that
    // every menu already has.
    landingOnly: true,
  },
};

/** What a mode's segment says, hovered, when it cannot be picked in flight. */
const startPageNote = (spec) =>
  `Return to start page to change to ${spec.label}.`;

export const DEFAULT_MODE = "basic";

/**
 * The stored mode, or the default.
 *
 * localStorage is writable by hand and survives a rename here, so an
 * unreadable value is a fact about the browser rather than an impossible
 * state: it is said out loud and replaced. A mode named in CODE that this
 * table does not have is a bug, and setMode throws on it.
 */
export function readMode() {
  let stored = null;
  try {
    stored = localStorage.getItem(MODE_KEY);
  } catch {
    return DEFAULT_MODE;         // storage denied (private mode, file://)
  }
  if (stored === null) return DEFAULT_MODE;
  if (MODES[stored]) return stored;
  console.warn(`soar: stored mode '${stored}' is not one this build has; ` +
               `using '${DEFAULT_MODE}'.`);
  return DEFAULT_MODE;
}

const el = (tag, className, text) => {
  const node = document.createElement(tag);
  if (className) node.className = className;
  if (text != null) node.textContent = text;
  return node;
};

/**
 * A labelled slider row that reports live and commits continuously.
 *
 * `label` is a string, or a list of strings and nodes when the label carries
 * a control of its own — the exposure row's auto toggle rides inside its
 * parentheses rather than spending a row of a panel meant to be looked past.
 */
function sliderRow(label, { min, max, step, value, format, onInput }) {
  const row = el("div", "row");
  const tag = el("label");
  tag.append(...(Array.isArray(label) ? label : [label]));
  row.append(tag);
  const input = el("input");
  input.type = "range";
  input.min = min; input.max = max; input.step = step; input.value = value;
  const readout = el("span", "value", format(value));
  input.addEventListener("input", () => {
    const v = Number(input.value);
    readout.textContent = format(v);
    onInput(v);
  });
  row.append(input, readout);
  row.setValue = (v) => { input.value = v; readout.textContent = format(v); };
  return row;
}

// Panels whose controls change (or capture) the picture dock to the bottom
// edge instead of the centre — anything where one would want to SEE the view
// while the panel is up. Navigation and questions stay
// centred. The sun screen is aimed by the picture too, in both its states.
const DOCKED_PANELS = new Set(
  ["quality", "sun", "readySuns", "terminal", "capture", "track",
   ...SUN_SCREEN_PANELS]);

/**
 * A row of mutually exclusive chips. An option may carry a third element,
 * `{ disabled, tip }` — a segment naming something real that this menu
 * cannot reach has to be visible to be honest about, unclickable to be true,
 * and to say why on hover rather than on a click defined to do nothing. The
 * tip is drawn by viewer.css (`.segmented button[data-tip]`), at once and in
 * the menu's own look, where a `title` waits a second and is the browser's.
 */
function segmented(options, isOn, onPick) {
  const wrap = el("div", "segmented");
  const buttons = options.map(([label, value, opts = {}]) => {
    const b = el("button", null, label);
    if (opts.disabled) {
      b.disabled = true;
      if (opts.tip) {
        b.dataset.tip = opts.tip;
        b.setAttribute("aria-label", `${label}. ${opts.tip}`);
      }
    } else {
      b.addEventListener("click", () => onPick(value));
    }
    b.dataset.value = String(value);
    return b;
  });
  wrap.append(...buttons);
  wrap.refresh = () => {
    for (const b of buttons) b.classList.toggle("on", isOn(b.dataset.value));
  };
  wrap.refresh();
  return wrap;
}

/** A length in the unit that reads at its own magnitude. */
function distance(metres) {
  return Math.abs(metres) < 1000.0
    ? `${metres.toFixed(0)} m`
    : `${(metres / 1000.0).toFixed(2)} km`;
}

/** A sun in words: its preset's name where it sits on one (the test the sun
 *  panel lights its segment by), else its zenith angle and its direction. */
function sunWords(azimuth, elevation) {
  const preset = K.SUN_PRESETS.find(
    (p) => Math.abs(elevation - p.elevation) < 0.05
           && Math.abs((azimuth - p.azimuth) % 360.0) < 0.05);
  return preset ? preset.name
    : `${(90.0 - elevation).toFixed(0)}° zenith, sun to the ${compassOf(azimuth)}`;
}

/** A labelled flip switch. The whole control — label included — greys out
 *  when off, so the state reads without finding the knob. */
function flipSwitch(label, isOn, onFlip) {
  const b = el("button", "flip");
  const track = el("span", "flip-track");
  track.append(el("span", "flip-knob"));
  b.append(el("span", null, label), track);
  b.refresh = () => b.classList.toggle("on", isOn());
  b.addEventListener("click", () => { onFlip(!isOn()); b.refresh(); });
  b.refresh();
  return b;
}

function item(label, note, onClick, { disabled = false } = {}) {
  const b = el("button", "item");
  b.append(el("span", null, label));
  if (note) b.append(el("span", "note", note));
  if (disabled) b.disabled = true;
  else b.addEventListener("click", onClick);
  return b;
}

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
    // pending activation too — see viewer.disableIceMode, which gives witness
    // back where it lent the picture, and says what to where it cannot.
    if (!this.allows("ice")) {
      const back = this.app.disableIceMode?.();
      if (back) this.say(`Ice detection off. ${back}`, 6);
    }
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

    this.toolbar = el("div", "panel");
    this.toolbar.id = "toolbar";
    // No "menu" chip here. Its only use would be as a rescue for the state
    // "mouse free, menu closed, Escape swallowed"; Escape pauses reliably
    // from the keydown route, and a net left up would hide the next
    // regression.
    this.fsButton = el("button", "chip", "⛶ fullscreen");
    this.fsButton.addEventListener("click", () => this.app.toggleFullscreen());
    this.toolbar.append(this.fsButton);

    this.menu = el("div", "panel");
    this.menu.id = "menu";
    this.menu.hidden = true;

    this.toast = el("div", "panel");
    this.toast.id = "toast";
    this._toastUp = null;         // { kind } of the line up, kind null for say's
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
  }

  // --- transient messages --------------------------------------------------

  /** Say what was asked for, or what stopped it: shown at once, in place of
   *  whatever is up. What goes on by itself is a notice, below. */
  say(message, seconds = 2.5) { this._showToast(null, message, seconds); }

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
    this._toastTimer = setTimeout(() => {
      this._toastUp = null;
      for (const [next, n] of this._notices) {
        this._notices.delete(next);
        if (n.still && !n.still()) continue;
        this._showToast(next, n.message, n.seconds);
        return;
      }
      this.toast.classList.remove("show");
    }, seconds * 1000);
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

  /** Leaving the sun screen's panels for anything else leaves the sun
   *  screen (viewer/sunscreen.js cancelSunScreen); `to` null is closing. */
  _leaving(to) {
    if (SUN_SCREEN_PANELS.includes(this.panel) && !SUN_SCREEN_PANELS.includes(to)) {
      this.app.cancelSunScreen?.();
    }
  }

  close() {
    this._leaving(null);
    // A behold render is the menu's: flying again stops it, keeping what
    // the last round made, so the picture is not held frozen behind the
    // flight.
    if (this.app.beholdRun?.status === "running") this.app.stopBehold();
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
    if (this.panel && this.panel !== "main") this.open("main");
    else this.app.resume({ capture });
  }

  open(name, context) {
    this._leaving(name);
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
      this.menu.append(this._header("error", "This panel failed to build"));
      this.menu.append(el("div", "row", String(err.message || err)));
      this.menu.append(el("div", "divider"));
      this.menu.append(item("Back to flying", null, () => this.app.resume()));
    }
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

  /**
   * The mode toggle, on the menu's title line.
   *
   * A word "Paused" there would only state the state, and the menu around
   * it already says so. What the menu cannot say for itself is which of
   * several menus it is, and that is the one thing worth a control on the
   * title line.
   */
  _modeToggle() {
    // All three modes are on the toggle, as on the start page. The ones this
    // flight cannot change to are there greyed, and say on hover where the
    // change is made: from the city, research and basic; from anything else,
    // the city. A mode that is entered from the start page is a different
    // load, so it is a way in or out of one that the air does not have.
    const here = Boolean(MODES[this.mode].landingOnly);
    const toggle = segmented(
      Object.entries(MODES).map(([name, spec]) => [
        spec.label, name,
        name !== this.mode && (here || spec.landingOnly)
          ? { disabled: true, tip: startPageNote(spec) } : {},
      ]),
      (name) => name === this.mode,
      (name) => { this.setMode(name); this.open("main"); });
    toggle.classList.add("mode");
    toggle.dataset.menuKey = "mode";
    return toggle;
  }

  /**
   * The pause menu: two columns, and Resume sits in the title line.
   *
   * Which rows appear is the mode's business and nothing else's — every row
   * is built into a table keyed by name and then filtered once, so the modes
   * differ by a list in MODES rather than by conditionals scattered through
   * here. Left column is how the picture looks; right column is the field you
   * are flying and what you take away from it. Leaving is neither, so it sits
   * alone at the foot.
   */
  _panel_main() {
    const app = this.app;
    const m = this.menu;

    const head = el("div", "menu-head");
    head.append(this._modeToggle());
    const resume = el("button", "resume");
    resume.append(el("span", null, "Resume"));
    resume.append(el("kbd", null, "Esc"));
    resume.addEventListener("click", () => app.resume());
    head.append(resume);
    m.append(head);

    const cols = el("div", "menu-cols");
    const appearance = el("div", "col");
    const session = el("div", "col");
    cols.append(appearance, session);
    m.append(cols);

    // Every row, by name. The key is also what the tutorial's spotlight
    // aims at, so renaming one moves both.
    const add = (col, key, node) => {
      if (!this.allows(key)) return;
      node.dataset.menuKey = key;
      col.append(node);
    };

    add(appearance, "lightingModel", this._lightingModelRow());
    add(appearance, "sun", this._sunRow());
    // The tier's name and nothing else. The render scale, and whether the
    // machine chose the tier, are the quality panel's business.
    add(appearance, "quality", item(
      "Quality…",
      K.QUALITY_PRESETS[app.renderer.qualityTier].label.split(" —")[0],
      () => this.open("quality")));
    // False-color phase. Research only, and the row appears whatever the
    // field carries: a row that vanishes for most fields reads as a bug,
    // where one that states the field has no ice data answers the question
    // it was going to raise.
    const iceNote = app.scene.iceNote;
    add(appearance, "ice", item(
      `Ice detection: ${app.iceModeOn ? "on" : "off"}`,
      iceNote ?? (app.renderer?.witnessActive
        ? "false-color the ice fraction — drawn by glimpse; witness comes " +
          "back when it goes off"
        : "false-color the ice fraction — liquid red, ice cyan"),
      // Reopened after the toggle settles, not before: the first activation
      // reads a volume, and a row that said "on" while it was still loading
      // would be describing a picture that is not on screen yet. Only if the
      // main menu is still what is showing — the read takes seconds, and a
      // load started meanwhile puts its own question panel there, which this
      // would replace, leaving that load waiting on controls nobody has.
      () => { app.toggleIceMode().then(() => {
        if (this.panel === "main") this.open("main");
      }); },
      { disabled: Boolean(iceNote) }));
    // Whether the field wraps is a fact about how the scene looks — an
    // endless sheet or a box in empty air — so it sits with the other two
    // that change the picture, above the overlay and window rows.
    // Drops on the lens after the camera flies through cloud: a row like the
    // others, flipped by clicking it. Not on stills — a still or capture is
    // always dry, so it stays reproducible; videos and the live view get the
    // water.
    add(appearance, "lensWater",
        item(`Lens water: ${app.lensWater ? "on" : "off"}`,
             "drops on the lens after flying through cloud; stills stay dry",
             () => { app.setLensWater(!app.lensWater); this.open("main"); }));
    add(appearance, "periodic",
        item(`Periodic domain: ${app.renderer.periodic ? "on" : "off"}`,
             "wrap the field laterally",
             // Under witness the sun screen takes the switch over.
             () => { if (!app.togglePeriodic()) this.open("main"); }));
    // No minimap, flyer or fullscreen row. Each was a row whose whole content
    // was a state and the key that cycles it, and the Controls panel is where
    // the keys are — so they are stated there, once, with their availability.
    // Nothing is lost but three rows off the menu: the
    // keys work from the flight, which is where you are when you want them.

    // What is loaded belongs on the control that would replace it, not in a
    // block of its own at the foot.
    const open = item("Open a NetCDF file…", `Current: ${app.sourceLabel}`,
                      () => app.pickFile());
    if (app.scene.nested) {
      const coverage = app.scene.nestCoverageFraction();
      open.append(el("span", "note",
        `+ nest, ${(app.renderer.dtView / app.renderer.dtViewNest).toFixed(0)}` +
        `× finer, covering ${(coverage * 100).toFixed(0)}% of the domain` +
        (coverage > 0.75 ? " — little of the outer field is visible" : "")));
    }
    add(session, "open", open);
    if (app.scene.nested) {
      add(session, "removeNest",
          item(`Remove the nest (${app.nestName ?? "nested field"})`,
               null, () => app.removeNest()));
    }
    // The panel does video too, and says so; the row is named for the thing
    // people open it to do. The ellipsis is the menu's mark for a row that
    // opens a panel rather than acting.
    add(session, "capture",
        item("Capture a still…", null, () => this.open("capture")));
    add(session, "terminal", item("Render this view in a terminal…", null,
                                  () => this.open("terminal")));
    add(session, "controls", item("Controls", null, () => this.open("controls")));
    // Up here rather than at the foot of the Controls panel, where it was: the
    // walkthrough is a thing you do with this session, like Capture and
    // Controls, and nobody opens a key-binding list looking for it.
    add(session, "tutorial",
        item("Replay the tutorial", null, () => this.app.tutorial?.replay()));
    const fov = sliderRow("Field of view", {
      min: K.FOV_LIMITS[0], max: K.FOV_LIMITS[1], step: 1,
      value: app.camera.fov, format: (v) => `${v.toFixed(0)}°`,
      onInput: (v) => app.setFov(v),
    });
    fov.classList.add("tight");
    add(session, "fov", fov);

    // Headers only over a column that got rows: basic mode empties neither,
    // but a mode list that did would otherwise leave a heading over nothing.
    if (appearance.childElementCount) {
      appearance.prepend(el("h3", null, "appearance"));
    }
    if (session.childElementCount) session.prepend(el("h3", null, "session"));

    m.append(el("div", "divider"));
    const foot = el("div", "menu-foot");
    if (this.allows("leave")) {
      const leave = item("Back to the start page", null, () => app.leave());
      leave.dataset.menuKey = "leave";
      foot.append(leave);
    }
    m.append(foot);
  }

  /**
   * glimpse or witness, as a choice of two, and the one switch there is:
   * picking the one that is not drawing is viewer/witnessing.js
   * toggleRenderer, with its refusals, its words, and its sun screen where
   * the case has no lighting. The row shows what is drawing, so a
   * press that is still loading has not moved it; the menu is built again
   * when the picture changes hands (_showRenderer).
   */
  _lightingModelRow() {
    const app = this.app;
    const row = el("div", "choice");
    const line = el("div", "choice-line");
    const drawing = () => app.renderer.rendererKind;
    const pick = segmented(
      K.RENDERERS.map((kind) => [kind, kind]),
      (kind) => kind === drawing(),
      (kind) => { if (kind !== drawing()) app.toggleRenderer(); });
    line.append(el("span", null, "Lighting model"), pick);
    row.append(line);
    // What picking witness would meet, said before it is picked.
    const note = app.witnessUnavailable
      ?? (app.witnessNeedsLighting
        ? "witness has no light for this field yet: picking it opens the " +
          "sun screen, to compute one"
        : "glimpse approximates the light; witness computes it first");
    row.append(el("span", "note", note));
    return row;
  }

  /**
   * The sun, and the way to another one. "Current: …", like the file row, in
   * the panel's own vocabulary (sunWords).
   *
   * Under witness the sun is its lighting's. Another sun is the sun screen's
   * (viewer/sunscreen.js), which can compute one; where the menu has no
   * Lighting model row, it is another of the case's ready-made lightings, and
   * without another the row says which sun it is and is nothing to press.
   */
  _sunRow() {
    const app = this.app;
    const sun = `Current: ${sunWords(app.sunAzimuth, app.sunElevation)}`;
    const pick = (onClick) => item("Time of day…", sun, onClick);
    if (!app.renderer.witnessActive) return pick(() => this.open("sun"));
    if (this.allows("lightingModel")) return pick(() => app.openSunScreen());
    if (this._readySuns().some(({ held }) => !held)) {
      return pick(() => this.open("readySuns"));
    }
    const row = el("div", "choice");
    row.append(el("span", null, "Time of day"), el("span", "note", sun));
    return row;
  }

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
  }

  _panel_sun() {
    const m = this.menu;
    m.append(this._header("time of day", "Sun"));
    this._sunControls("sun", m);
    m.append(el("div", "divider"));
    m.append(this._backButton());
  }

  /** The case's ready-made lightings for the field as it tiles:
   *  { index, sun, held }. */
  _readySuns() {
    const app = this.app;
    if (!app.readyMadeFitsTiling) return [];
    return app.sceneLightings.map(({ sun }, index) => (
      { index, sun, held: app.renderer.witness?.lightingIndex === index }));
  }

  /** Time of day under witness in a mode that computes no lighting: the
   *  ready-made ones, to pick from. */
  _panel_readySuns() {
    const m = this.menu;
    m.append(this._header("time of day", "Sun"));
    for (const { index, sun, held } of this._readySuns()) {
      const words = sunWords(sun.azimuth, sun.elevation);
      m.append(item(words[0].toUpperCase() + words.slice(1),
                    held ? "The sun now" : "Loads its light",
                    () => this.app.takeReadyMade(index), { disabled: held }));
    }
    m.append(el("div", "divider"));
    m.append(this._backButton());
  }

  /** The sun's presets, its two sliders and the readout, put in `m` and
   *  moving the sun (glimpse's) as they go; a preset re-opens `panel`, and
   *  `onMove` is called as a slider moves it. */
  _sunControls(panel, m, onMove = null) {
    const app = this.app;
    m.append(segmented(
      K.SUN_PRESETS.map((p) => [
        p.name[0].toUpperCase() + p.name.slice(1), p.name]),
      (name) => {
        const p = K.SUN_PRESETS.find((q) => q.name === name);
        return p && Math.abs(app.sunElevation - p.elevation) < 0.05
          && Math.abs((app.sunAzimuth - p.azimuth) % 360.0) < 0.05;
      },
      (name) => {
        const p = K.SUN_PRESETS.find((q) => q.name === name);
        app.setSun({ azimuth: p.azimuth, elevation: p.elevation });
        this.open(panel);
      }));

    m.append(el("div", "divider"));
    const readout = el("div", "row");
    const refresh = () => {
      readout.textContent =
        `zenith ${app.sunZenith.toFixed(1)}° · elevation ` +
        `${app.sunElevation.toFixed(1)}° · azimuth ` +
        `${app.sunAzimuth.toFixed(0)}° (${app.sunCompass})`;
    };
    m.append(sliderRow("Solar zenith", {
      min: 0, max: 90 - K.MIN_SUN_ELEVATION_DEG, step: 0.5,
      value: app.sunZenith, format: (v) => `${v.toFixed(1)}°`,
      onInput: (v) => { app.setSun({ zenith: v }); refresh(); onMove?.(); },
    }));
    m.append(sliderRow("Solar azimuth", {
      min: 0, max: 360, step: 1, value: app.sunAzimuth,
      format: (v) => `${v.toFixed(0)}°`,
      onInput: (v) => { app.setSun({ azimuth: v }); refresh(); onMove?.(); },
    }));
    refresh();
    m.append(readout);
  }

  /**
   * The sun screen (viewer/sunscreen.js): witness's sun is another lighting,
   * a ready-made one of the case's or one computed for the sun aimed here.
   * The picture is glimpse's while the panel is up, and the panel says so.
   * Docked under that picture, so it is laid out wide and short: the sun,
   * the air and the photons side by side (viewer.css .sun-cols), the
   * ready-made lightings above them, what to do with them below.
   */
  _panel_witnessSun() {
    const app = this.app;
    const m = this.menu;
    const s = app.sunScreen;
    // Before witness has any lighting there is no sun of its to change.
    const head = this._header("witness",
                              app.renderer.witness ? "Change the sun" : "Choose a sun");
    head.append(el("div", "row note",
                   "The picture is glimpse's, to aim the sun by. witness's light " +
                   "is the photon density for the sun you choose."));
    m.append(head);
    if (s?.error) m.append(el("div", "row note", `Not done: ${s.error}`));
    const tiling = app.sunScreenTilingNote();
    if (tiling) m.append(el("div", "row note", tiling));
    // The case's own lightings are for its own tiling.
    const lightings = app.readyMadeFitsTiling ? app.sceneLightings : [];
    if (lightings.length) {
      const ready = el("div", "sun-ready");
      ready.append(el("h3", null, "Ready-made"));
      lightings.forEach((block, i) => {
        const held = app.renderer.witness?.lightingIndex === i;
        ready.append(item(
          `Elevation ${block.sun.elevation}°, azimuth ${block.sun.azimuth}°`,
          held ? "The lighting you had" : "Ready at once",
          () => app.useLighting(i)));
      });
      m.append(ready);
    }
    const cols = el("div", "sun-cols");
    const column = (title) => {
      const col = el("div", "col");
      col.append(el("h3", null, title));
      cols.append(col);
      return col;
    };
    this._sunControls("witnessSun", column(lightings.length ? "Another sun" : "Sun"),
                      () => sayWaits());
    if (s) this._sunScreenAir(s, column("Air"));
    let recipe = null;
    let why = null;
    try {
      recipe = app.sunScreenRecipe();
    } catch (err) {
      why = err.message;
    }
    // The photons, the reader's: fewer for a slower machine. The wait of
    // each is said once this case has been computed here: before that this
    // machine's time is not known.
    const million = (n) => `${(n / 1e6).toLocaleString("en-US")} million`;
    const photons = column("Photons");
    photons.append(segmented(
      // "1 M", not "1 million": three words a chip wrap the row in a
      // narrow column or a wider face. The note below spells them out.
      PHOTON_CHOICES.map((n) => [`${(n / 1e6).toLocaleString("en-US")} M`, String(n)]),
      (v) => Number(v) === app.lightingPhotons,
      (v) => { app.setLightingPhotons(Number(v)); this.open("witnessSun"); }));
    const waitsNote = el("div", "row note");
    photons.append(waitsNote);
    m.append(cols);
    const compute = item("Compute photon density for this sun", recipe ? " " : why,
                         () => app.computeSunLighting());
    compute.classList.add("go");
    // The waits are of the timed sun nearest this one in height, and named
    // as that sun's where it is another: they follow the sun as it moves.
    const sayWaits = () => {
      const timed = app.sunScreenTimed?.elevation ?? app.sunElevation;
      const at = Math.round(timed) === Math.round(app.sunElevation)
        ? "" : ` with the sun at ${Math.round(timed)}°`;
      const waits = PHOTON_CHOICES.map((n) => [n, app.sunScreenWait(n)]);
      waitsNote.textContent = waits.every(([, w]) => w)
        ? `On this machine${at}: ` +
          `${waits.map(([n, w]) => `${million(n)} ${w}`).join(" · ")}.` +
          (at && timed > app.sunElevation ? " A lower sun can take longer." : "")
        : "More photons, less noise in the light, and a longer wait: a " +
          "million suits a laptop, a hundred million a fast graphics card.";
      if (!recipe) return;
      const wait = app.sunScreenWait(recipe.photons);
      compute.children[1].textContent =       // its note
        `${recipe.photons.toLocaleString("en-US")} photons` +
        (wait ? `, ${wait}${at}` : "");
    };
    sayWaits();
    m.append(this._sunScreenFoot(compute));
  }

  /** The sun screen's foot: `items`, then Cancel, on one line. */
  _sunScreenFoot(...items) {
    const foot = el("div", "sun-foot");
    foot.append(...items,
                item("Cancel", this._sunScreenBack(), () => this.open("main")));
    return foot;
  }

  /** The sun screen's air: its dry haze at the ground, the quantity, range,
   *  step and words of behold's row in the capture panel, and what glimpse
   *  draws for it meanwhile (viewer/sunscreen.js sunScreenPreview); put in
   *  the column `m`. */
  _sunScreenAir(s, m) {
    const app = this.app;
    const km = (d) => `${d < 10 ? d.toFixed(1) : d.toFixed(0)} km`;
    const note = el("div", "row note");
    const held = el("div", "row warn");
    const refresh = () => {
      const air = app.sunScreenAir;
      const p = app.sunScreenPreview;
      note.textContent =
        "Haze is the dry aerosol's extinction at sea level, per metre; the " +
        `humidity (${Math.round(air.relative_humidity * 100)}%) swells it. ` +
        `Light at the ground falls to 1/e in ${km(p.eFoldingKm)}, the ` +
        "molecules included. glimpse draws a haze about as thick, thinning " +
        "with height as witness's does.";
      // Empty, the row is not drawn (viewer.css .row.warn:empty).
      held.textContent = p.held
        ? `glimpse's haze goes no ${p.held === "haziest" ? "thicker" : "thinner"}: ` +
          `the picture here is held at 1/e in ${km(p.heldKm)}.`
        : "";
    };
    const { min, max, step } = SUN_SCREEN_HAZE_SLIDER;
    m.append(sliderRow("Dry haze at the ground", {
      min, max, step, value: s.hazeDry * 1e5,
      format: (v) => `${v.toFixed(1)}e-5`,
      onInput: (v) => { app.setSunScreenHaze(hazeDryOfSlider(v)); refresh(); },
    }));
    refresh();
    m.append(note, held);
  }

  /** What the sun screen's Cancel puts back: glimpse alone, where witness
   *  has no lighting to go back to. */
  _sunScreenBack() {
    if (!this.app.renderer.witness) return "Back to glimpse";
    const s = this.app.sunScreen;
    const tiling = s && s.before.periodic !== this.app.renderer.periodic;
    return tiling ? "Back to the sun, the tiling and the lighting you had"
                  : "Back to the sun and the lighting you had";
  }

  /** The sun screen while the photon density is computed: how far it is,
   *  and Cancel. refreshSunScreen keeps the bar. */
  _panel_witnessComputing() {
    const m = this.menu;
    const c = this.app.sunScreen?.computing;
    m.append(this._header("witness", "Computing photon density"));
    if (c) {
      m.append(el("div", "row note",
                  `For the sun at elevation ${c.recipe.sunElevation.toFixed(1)}°, ` +
                  `azimuth ${c.recipe.sunAzimuth.toFixed(0)}°, the field ` +
                  `${this.app.renderer.periodic ? "tiled" : "untiled"}: ` +
                  `${c.recipe.photons.toLocaleString("en-US")} photons, in dry ` +
                  `haze ${(c.recipe.air.haze_dry * 1e5).toFixed(1)}e-5 per metre. ` +
                  "The picture is glimpse's until it is done."));
    }
    const stage = el("div", "row");
    const bar = el("div", "progress-bar");
    bar.append(el("span"));
    m.append(stage, bar);
    this._sunProgress = { stage, bar };
    this.refreshSunScreen();
    m.append(this._sunScreenFoot());
  }

  /** Bring the computing panel's stage and bar up to the sun screen's. A
   *  stage with no share yet (null) is its line alone over an empty bar. */
  refreshSunScreen() {
    const c = this.app.sunScreen?.computing;
    if (this.panel !== "witnessComputing" || !this._sunProgress || !c) return;
    if (c.share === null) {
      this._sunProgress.stage.textContent = c.stage;
      this._sunProgress.bar.firstChild.style.width = "0%";
      return;
    }
    const share = Math.max(0, Math.min(1, c.share ?? 0));
    this._sunProgress.stage.textContent =
      `${c.stage.replace(/…$/, "")} — ${(share * 100).toFixed(0)}%`;
    this._sunProgress.bar.firstChild.style.width = `${share * 100}%`;
  }

  _panel_controls() {
    const app = this.app;
    const m = this.menu;
    m.append(this._header(null, "Controls"));
    const section = (title, rows) => {
      m.append(el("h3", null, title));
      for (const [key, what] of rows) {
        const row = el("div", "row");
        row.append(el("label", null, key));
        row.append(el("span", null, what));
        m.append(row);
      }
    };
    section("Flying", [
      ["W / S", "forward and back along the view"],
      ["A / D", "strafe"],
      ["Space", "climb"],
      ["Shift / C", "descend"],
      ["mouse", "look — Tab releases it, click takes it back"],
      ["scroll", "flight speed"],
    ]);
    // F-keys are Fn-gated on most laptops, so every one of them has a plain
    // key that does the same thing. F3 and ` are one binding, not two modes.
    //
    // The minimap and flyer keys carry their state and, when the field cannot
    // have one, the reason — this is the only place either is said, since
    // the menu has no rows for them, and a field that cannot carry a flyer
    // still owes an explanation of why.
    section("While flying", [
      ["Esc", "menu"],
      ["F", "fullscreen"],
      ["Z", "zen mode: the flight flies itself — Z or Esc to leave"],
      ["F3 or `", "stats overlay on/off"],
      ["B", app.availableFlyers.length
        ? `flyer — paper dart, swift, off (now: ${app.flyerLabel})`
        : `flyer — ${app._flyerProblem ?? "not available for this field"}`],
      ["M", app.minimap
        ? `minimap — corner, fullscreen, off (now: ${
            { corner: "corner", full: "fullscreen", off: "off" }[app.minimapMode]})`
        : `minimap — ${app._minimapProblem ?? "not available for this field"}`],
      ["R", "record a flight track — R again to stop"],
      ["P", "capture a still"],
      ...(this.allows("quality") && !app.renderer.witnessActive
        ? [["K", "stored sun shadows on/off (goes Custom; a preset resets)"]]
        : []),
      // Like B and M above: a field that cannot carry the mode owes the
      // reason, and the first press is a load, which is worth saying before
      // somebody waits on it wondering.
      ...(this.allows("ice")
        ? [["I", app.scene.iceAvailable
             ? "ice detection on/off — false-color the ice fraction " +
               "(the first use reads the ice volume)"
             : app.scene.iceNote]]
        : []),
    ]);
    // Replay lives in the pause menu's session column now — see _panel_main.
    m.append(this._backButton());
  }

  _panel_terminal() {
    const app = this.app;
    const m = this.menu;
    m.append(this._header(null, "Render in a terminal"));

    // The witness command takes neither this lighting nor the tier's march
    // (--light reads only its own saved light; the march has no flags), so
    // under witness glimpse is offered for what it keeps: the camera and
    // the sun.
    m.append(segmented(
      [[app.renderer.witnessActive ? "glimpse — this camera and sun"
                                   : "glimpse — exactly this view", "glimpse"],
       ["behold — path traced", "behold"]],
      (v) => v === app.terminalRenderer,
      (v) => { app.terminalRenderer = v; this.open("terminal"); }));
    if (app.renderer.witnessActive) {
      m.append(el("div", "row note",
        "There is no command for this view as witness draws it: the witness " +
        "command cannot read the lighting it is drawn from."));
    }

    m.append(el("div", "row",
      "Run this command in the folder where the file is saved."));
    if (app.terminalRenderer === "behold") {
      // glimpse drives the same WGSL as this view, so nothing is absent
      // from its frame and no outer/nest choice exists to offer; behold
      // needs its caveats and its outer/nest choice.
      if (app.scene?.nested) {
        // Two fields on screen and behold renders one, so which is wanted
        // cannot be read off the view — the camera sees both.
        m.append(el("div", "row",
          "behold renders one field, not a nested pair. The other one will " +
          "be absent from its frame."));
        m.append(segmented(
          [[`Outer (${app.scene.groupPath || "root group"})`, "outer"],
           [`Nested (${app.scene.nestGroup || "root group"})`, "nest"]],
          (v) => v === app.beholdField,
          (v) => { app.beholdField = v; this.open("terminal"); }));
      }
      m.append(segmented(
        K.BEHOLD_SPP_CHOICES.map((n) => [`${n} samples`, n]),
        (v) => v === app.beholdSpp,
        (v) => { app.beholdSpp = v; this.open("terminal"); }));
    }

    const command = app.terminalRenderer === "glimpse"
      ? app.glimpseCommand() : app.beholdCommand();
    const box = el("div", "row");
    box.style.display = "block";
    box.style.fontFamily = "var(--ui-mono)";
    box.style.fontSize = "11.5px";
    box.style.wordBreak = "break-all";
    box.textContent = command;
    m.append(box);
    m.append(item("Copy the command", null, async () => {
      try {
        await navigator.clipboard.writeText(command);
        this.say("Copied to the clipboard.");
      } catch (err) {
        this.say(`Clipboard unavailable (${err.message}).\n` +
                 "The command is printed to the console.");
        console.log(command);
      }
    }));
    m.append(el("div", "divider"));
    m.append(this._backButton());
  }

  /** What R offers when you stop recording — including every video option.
   *  Video settings live HERE, not in the capture panel: they only mean
   *  anything once a track exists. */
  _panel_track({ samples, knocks }) {
    const app = this.app;
    const m = this.menu;
    const duration = samples[samples.length - 1][0];
    m.append(this._header("track", "Flight recorded"));

    const summary = el("div", "row");
    m.append(summary);

    m.append(el("div", "divider"));
    m.append(el("h3", null, "size"));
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
        const preset = app.capturePresetTier(tier);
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
    qualityGroup.append(el("h3", null, "quality"));
    const tierSeg = segmented(
      [...K.QUALITY_TIER_NAMES.map(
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
    import("./video.js").then(({ videoCapabilities }) => {
      const caps = videoCapabilities();
      if (caps.available) return;
      render.disabled = true;
      const note = render.querySelector(".note");
      if (note) note.textContent = caps.why;
    });
    m.append(item("Save the track", "a .json the soar command renders to video",
                  () => {
                    app.downloadTrack(samples, knocks).catch((err) => {
                      console.error(err);
                      this.say(`Could not save the track: ${err.message}`, 6);
                    });
                    this.open("main");
                  }));
    m.append(item("Discard it", null, () => this.open("main")));
  }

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
  }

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
  }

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
  }

  /** Whether the capture panel is showing behold's preview and status. */
  get beholdOnPanel() {
    return this.panel === "capture" && !this.menu.hidden &&
      this.app.captureRenderer === "behold" &&
      Boolean(this._behold?.preview.isConnected);
  }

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
  }

  /** Which of several groups in one file to open, and whether to nest. */
  _panel_groups({ groups, pairs, filename, onPick, onPickPair, onCancel }) {
    const m = this.menu;
    m.append(this._header(T.kicker, T.groupsTitle));
    m.append(el("div", "row", filename));
    if (pairs.length) {
      m.append(el("div", "row", T.groupsNestable));
      for (const [outer, inner] of pairs) {
        m.append(item(T.groupsNestRow(outer, inner), T.groupsNestNote,
                      () => onPickPair([outer, inner])));
      }
      m.append(el("div", "divider"));
      m.append(el("h3", null, T.groupsOrOne));
    }
    for (const g of groups) {
      m.append(item(g || T.groupsRootLabel, null, () => onPick(g)));
    }
    m.append(el("div", "divider"));
    m.append(item(T.back, T.backNote, onCancel));
  }

  /** Condensate units, when the file does not say. */
  _panel_units({ variables, filename, onPick, onCancel }) {
    const m = this.menu;
    m.append(this._header(T.kicker, T.askUnits));
    m.append(el("div", "row", filename));
    m.append(el("div", "row", T.unitsMissing(variables)));
    m.append(item(T.unitsGkg, null, () => onPick("g/kg")));
    m.append(item(T.unitsKgkg, null, () => onPick("kg/kg")));
    m.append(el("div", "divider"));
    m.append(item(T.back, T.backNote, onCancel));
  }

  /**
   * Coordinate units, when a coordinate declares a units string nothing
   * recognizes. Same shape as the condensate panel: two answers, no guess.
   */
  _panel_coordUnits({ coords, filename, onPick, onCancel }) {
    const m = this.menu;
    m.append(this._header(T.kicker, T.askCoordUnits));
    m.append(el("div", "row", filename));
    m.append(el("div", "row", T.coordUnitsMissing(coords)));
    m.append(item(T.coordUnitsM, null, () => onPick("m")));
    m.append(item(T.coordUnitsKm, null, () => onPick("km")));
    m.append(el("div", "divider"));
    m.append(item(T.back, T.backNote, onCancel));
  }

  /**
   * The grid spacing of a regular grid whose file carries no coordinate in
   * meters for some axes — none at all, or degrees, or a level index.
   *
   * One input per axis that needs it, in meters, empty to start: nothing in
   * the file is evidence of the spacing, so nothing is pre-filled. With z,
   * which end the first level is, unselected to start for the same reason —
   * a level index does not say, and a wrong answer renders the field upside
   * down. Continue stays refused until every answer is usable.
   */
  _panel_gridSpacing({ axes, filename, group, onPick, onCancel }) {
    const m = this.menu;
    m.append(this._header(T.kicker, T.askGridSpacing));
    m.append(el("div", "row", T.source(filename, group)));
    for (const a of axes) {
      m.append(el("div", "row", T.gridSpacingWhy(a.axis, a.dim, a.found)));
    }
    m.append(el("div", "row", T.gridSpacingRegular));
    const inputs = {};
    for (const a of axes) {
      const row = el("div", "row spacing");
      const input = el("input");
      input.type = "number";
      input.min = "0";
      input.step = "any";
      input.inputMode = "decimal";
      // Typing here must not fly the camera or open a panel.
      input.addEventListener("keydown", (e) => e.stopPropagation());
      row.append(el("label", null, T.gridSpacingAxis(a.axis, a.size)), input);
      m.append(row);
      inputs[a.axis] = input;
    }
    let zFirst = null;
    if (inputs.z) {
      m.append(el("div", "row", T.gridSpacingZFirst));
      const chips = segmented(
        [[T.gridSpacingBottom, "bottom"], [T.gridSpacingTop, "top"]],
        (v) => v === zFirst,
        (v) => { zFirst = v; chips.refresh(); });
      m.append(chips);
    }
    const problem = el("div", "row warn");
    m.append(problem);
    m.append(el("div", "divider"));
    m.append(item(T.gridSpacingConfirm, null, () => {
      const spacing = {};
      for (const [axis, input] of Object.entries(inputs)) {
        const d = Number(input.value);
        if (input.value.trim() === "" || !(Number.isFinite(d) && d > 0)) {
          problem.textContent = T.gridSpacingInvalid(axis);
          return;
        }
        spacing[axis] = d;
      }
      if (inputs.z && !zFirst) {
        problem.textContent = T.gridSpacingPickZFirst;
        return;
      }
      onPick(spacing, zFirst);
    }));
    m.append(item(T.back, T.backNote, onCancel));
  }

  /**
   * Which timestep, when the file holds more than one.
   *
   * A multi-step file is not refused. It is a question with an
   * obvious answer shape — the steps are right there, and the time
   * coordinate labels them — so it is asked rather than sent back.
   */
  _panel_timestep({ timeDim, filename, group, onPick, onCancel }) {
    const m = this.menu;
    m.append(this._header(T.kicker, T.askTimestep));
    m.append(el("div", "row", T.source(filename, group)));
    m.append(el("div", "row", T.timestepCount(timeDim.size)));
    for (let i = 0; i < timeDim.size; i++) {
      m.append(item(T.timestepRow(i, timeDim.values?.[i] ?? null), null,
                    () => onPick(i)));
    }
    m.append(el("div", "divider"));
    m.append(item(T.back, T.backNote, onCancel));
  }

  /**
   * Which storage dimension is x, which is y, which is z.
   *
   * The panel that exists so that detection failing is a question rather
   * than a dead end. Three rows of three, picked in order — x, then y, then
   * z — with each pick removing that dimension from the ones still on offer,
   * so an assignment that used one dimension twice cannot be expressed.
   *
   * Sizes are shown beside the names because they are usually the tell: a
   * (512, 512, 96) field is almost never 96 wide, and the person looking at
   * this panel knows their own run.
   */
  _panel_axes({ dims, filename, reason, onPick, onCancel }) {
    const picked = {};
    const order = ["x", "y", "z"];
    // Redrawn in place after each pick rather than built once with live
    // toggles: the offer changes with every answer (a dimension already
    // spoken for stops being on offer), and rebuilding is the only way that
    // stays true without a second representation of the same state.
    const draw = () => {
      this.menu.replaceChildren();
      const mm = this.menu;
      mm.append(this._header(T.kicker, T.askAxes));
      mm.append(el("div", "row", filename));
      if (reason && !Object.keys(picked).length) {
        mm.append(el("div", "row", reason));
      }
      const next = order.find((a) => !(a in picked));
      for (const axis of order) {
        if (axis in picked) {
          const d = dims.find((q) => q.axis === picked[axis]);
          mm.append(el("div", "row", T.axisAssigned(axis, d.name, d.size)));
        }
      }
      if (next) {
        mm.append(el("div", "divider"));
        mm.append(el("h3", null, T.askAxis(next)));
        for (const d of dims) {
          if (Object.values(picked).includes(d.axis)) continue;
          mm.append(item(d.name, T.axisRow(d.name, d.size, d.axis),
                         () => { picked[next] = d.axis; draw(); }));
        }
      } else {
        mm.append(el("div", "divider"));
        mm.append(item(T.axesConfirm, null, () => onPick({ ...picked })));
      }
      mm.append(el("div", "divider"));
      if (Object.keys(picked).length) {
        mm.append(item(T.axesRestart, null, () => {
          for (const a of order) delete picked[a];
          draw();
        }));
      }
      mm.append(item(T.back, T.backNote, onCancel));
    };
    draw();
  }

  /**
   * Which variable is the liquid condensate, or the ice.
   *
   * Raised when inference did not settle it, and offering EVERY
   * three-dimensional variable in the group rather than only names the
   * condensate lists recognize. That is the point: the files this exists for
   * are the ones whose variables are called something the lists have never
   * heard of, and a chooser that could only offer recognized names had
   * nothing to say about exactly those.
   *
   * `status` is what the load already knows, composed by the caller —
   * what it inferred, and what it could not.
   */
  _panel_variable({ role, title, status, variables, filename, group,
                    offerFile, onPick, onPickFile, onCancel }) {
    const m = this.menu;
    m.append(this._header(T.kicker, title));
    m.append(el("div", "row", T.source(filename, group)));
    for (const line of status ?? []) m.append(el("div", "row", line));
    for (const v of variables) {
      m.append(item(v.name, T.variableNote(v), () => onPick(v.name)));
    }
    if (role === "ice") {
      m.append(el("div", "divider"));
      // Only offered for ice. A field with no liquid is not a field; a field
      // with no ice is most fields.
      m.append(item(T.iceNoneOption, T.iceNoneNote, () => onPick(null)));
      if (offerFile) {
        const input = el("input");
        input.type = "file";
        input.accept = ".nc,.nc4,.h5,.hdf5";
        input.style.display = "none";
        input.addEventListener("change", () => {
          if (input.files?.length) onPickFile(input.files[0]);
        });
        m.append(input);
        m.append(item(T.iceFileChoose, T.iceFileChooseNote,
                      () => input.click()));
      }
    }
    m.append(el("div", "divider"));
    m.append(item(T.back, T.backNote, onCancel));
  }

  _panel_message({ kicker, title, body, advice, actions }) {
    const m = this.menu;
    m.append(this._header(kicker, title));
    m.append(el("div", "row", body));
    if (advice) m.append(el("div", "row", advice));
    m.append(el("div", "divider"));
    for (const [label, onClick] of actions) m.append(item(label, null, onClick));
  }
}
