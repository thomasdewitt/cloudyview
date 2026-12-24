// The terminal panel (a UI method): the command that makes the image the
// render panel is set to (viewer/capturing.js openTerminal), to copy.

"use strict";

import { el, item } from "./widgets.js";

export const terminalPanel = {
  _panel_terminal() {
    const app = this.app;
    const m = this.menu;
    m.append(this._header(null, "Render in terminal"));
    m.append(el("div", "row",
      "Run this command in the folder where the file is saved."));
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
