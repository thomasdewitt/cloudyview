// The pause menu (UI methods): the mode toggle, the rows, and the two that
// say how the picture is lit.

"use strict";

import * as K from "../constants.js";
import { MODES, startPageNote } from "./modes.js";
import { el, item, segmented, sliderRow, sunWords } from "./widgets.js";

export const pausePanels = {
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
  },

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
  },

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
  },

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
  },
};
