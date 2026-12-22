// The terminal panel (a UI method): the command that renders this view.

"use strict";

import * as K from "../constants.js";
import { el, item, segmented } from "./widgets.js";

export const terminalPanel = {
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
  },
};
