// The Controls panel (a UI method): the keys and what each does here.

"use strict";

import { el } from "./widgets.js";

export const controlsPanel = {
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
  },
};
