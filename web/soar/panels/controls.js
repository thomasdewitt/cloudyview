// The Controls panel (a UI method): the keys and what each does here.

"use strict";

import { el, item } from "./widgets.js";

export const controlsPanel = {
  _panel_controls() {
    const app = this.app;
    const m = this.menu;
    m.append(this._header(null, "Controls"));
    if (app.touch) { this._touchControls(); return; }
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
      ["W / S", "Forward and back along the view"],
      ["A / D", "Strafe"],
      ["Space", "Climb"],
      ["Shift / C", "Descend"],
      ["Mouse", "Look. Tab releases it, a click takes it back"],
      ["Scroll", "Flight speed"],
    ]);
    // F-keys are Fn-gated on most laptops, so every one of them has a plain
    // key that does the same thing. F3 and ` are one binding, not two modes.
    //
    // The minimap and flyer keys carry their state and, when the field cannot
    // have one, the reason — this is the only place either is said, since
    // the menu has no rows for them, and a field that cannot carry a flyer
    // still owes an explanation of why.
    section("While flying", [
      ["Esc", "Menu"],
      ["F", "Fullscreen"],
      ["Z", "Zen mode: the flight flies itself. Z or Esc to leave"],
      ["F3 or `", "Stats overlay on or off"],
      ["B", app.availableFlyers.length
        ? `Flyer: paper dart, swift, off (now: ${app.flyerLabel})`
        : `Flyer: ${app._flyerProblem ?? "not available for this field"}`],
      ["M", app.minimap
        ? `Minimap: corner, fullscreen, off (now: ${
            { corner: "corner", full: "fullscreen", off: "off" }[app.minimapMode]})`
        : `Minimap: ${app._minimapProblem ?? "not available for this field"}`],
      ["R", "Record a flight track. R again to stop"],
      ["P", "Render an image"],
      // Like B and M above: a field that cannot carry the mode owes the
      // reason, and the first press is a load, which is worth saying before
      // somebody waits on it wondering.
      ...(this.allows("ice")
        ? [["I", app.scene.iceNote
             ?? "Ice detection on or off: false color for the ice fraction " +
                "(the first use reads the ice volume)"]]
        : []),
    ]);
    // Replay lives in the pause menu's session column now — see _panel_main.
    m.append(this._backButton());
  },

  /** The same panel for a flight by touch: what the screen's controls do, and
   *  a button for each thing that only a key does otherwise. */
  _touchControls() {
    const app = this.app;
    const m = this.menu;
    m.append(el("h3", null, "Flying"));
    for (const [what, does] of [
      ["Drag", "Look around"],
      ["Stick", "Forward, back and sideways; farther out is faster"],
      ["▲ ▼", "Climb and descend"],
      ["+ −", "Flight speed"],
      ...(app.minimap
        ? [["Tap the map", "Open it; a tap on it then takes you there"]] : []),
    ]) {
      const row = el("div", "row control");
      row.append(el("label", null, what), el("span", null, does));
      m.append(row);
    }
    m.append(el("h3", null, "While flying"));
    /** Fly on, and do it there. */
    const inFlight = (act) => () => {
      app.resume();
      if (!app.paused) act();         // paused still for a picture not saved
    };
    /** Do it, and say here what is on now. */
    const here = (act) => () => { act(); this.open("controls"); };
    m.append(
      item("Zen mode", "The flight flies itself, until a tap",
           inFlight(() => app.startZen())),
      item("Record the flight", "Its path, for a video made afterwards",
           inFlight(() => app.toggleTrackRecording())),
      item("Minimap", app.minimap
        ? { corner: "In the corner", full: "Fullscreen", off: "Off" }[app.minimapMode]
        : app._minimapProblem ?? "Not available for this field",
           here(() => app.setMinimapMode(app.minimapMode === "off" ? "corner" : "off")),
           { disabled: !app.minimap }),
      item("Flyer", app.availableFlyers.length
        ? `Now: ${app.flyerLabel}`
        : app._flyerProblem ?? "Not available for this field",
           here(() => app.cycleFlyer()), { disabled: !app.availableFlyers.length }),
      item("Stats overlay", this.statsMode === "full" ? "On" : "Off",
           here(() => this.cycleStats())));
    m.append(this._backButton());
  },
};
