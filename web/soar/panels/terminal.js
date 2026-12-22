// The terminal panel (a UI method): the command that makes the image the
// render panel is set to (viewer/capturing.js openTerminal), to copy.

"use strict";

import { el, item, segmented } from "./widgets.js";

export const terminalPanel = {
  _panel_terminal() {
    const app = this.app;
    const m = this.menu;
    m.append(this._header(null, "Render in terminal"));
    m.append(el("div", "row",
      "Run this command in the folder where the file is saved."));
    if (app.captureKind === "behold" && app.scene.nested) {
      // Two fields on screen and behold renders one, so which is wanted
      // cannot be read off the view: the camera sees both.
      m.append(el("div", "row",
        "Behold renders one field, not a nested pair. The other one will " +
        "be absent from its image."));
      m.append(segmented(
        [[`Outer (${app.scene.groupPath || "root group"})`, "outer"],
         [`Nested (${app.scene.nestGroup || "root group"})`, "nest"]],
        (v) => v === app.beholdField,
        (v) => { app.beholdField = v; app.openTerminal(); }));
    }
    const command = app.terminalCommand;
    // A flag and its values stay on one line where they fit.
    const shown = el("div", "row command");
    shown.append(...command.split(/ (?=--[a-z])/).flatMap(
      (part, i) => [...(i ? [" "] : []), el("span", null, part)]));
    m.append(shown);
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
    m.append(item("Back", null, () => this.open("capture")));
  },
};
