// Viewer methods (zen). Zen mode: the flight flies itself (../zen.js), in
// fullscreen, with the map away, and the controls do nothing but leave it.

"use strict";

import { CityZen, CloudZen, cloudSpeed } from "../zen.js";

export const zen = {
  /** Whether zen mode is on. It stays on, held still, under a pause. */
  get zenOn() { return this._zen !== null; },

  /**
   * Hand the flight to zen from where the camera is.
   *
   * What zen changes besides the flight is kept, so that leaving puts it
   * back: the minimap's mode, fullscreen if zen is what entered it, and the
   * periodic domain if zen is what turned it on. The flyer is left as it is.
   */
  startZen() {
    // The key its prompt asks for, and pressed, also where zen is refused
    // below: a prompt that waited for the flight could not be passed there.
    this.tutorial?.onInput("zen");
    let flight;
    try {
      flight = this.scene.city
        ? new CityZen(this.camera, this.collider.city)
        : new CloudZen(this.camera, cloudSpeed(
            this.scene.bmin, this.scene.bmax, this.scene.shape));
    } catch (err) {
      this.ui.say(`Zen mode cannot start here: ${err.message}`, 5);
      return;
    }
    const enteredFullscreen = document.fullscreenEnabled
      && !document.fullscreenElement;
    // The flight has no edge to turn at, so the field is tiled for it, as
    // the menu's periodic switch tiles it. A field that is not periodic
    // shows a straight cloud edge where its two sides meet.
    const madePeriodic = !this.renderer.periodic;
    if (madePeriodic && this.renderer.witnessActive) {
      // Tiling it here would leave witness with a lighting for the field
      // untiled, and computing one is the viewer's to ask for.
      this.ui.say("Zen mode needs a periodic domain, and this Witness lighting " +
                  "was made without one.", 8);
      return;
    }
    if (madePeriodic) this._setPeriodic(true);
    this._zen = { flight, minimapMode: this.minimapMode, enteredFullscreen,
                  madePeriodic };
    this.camera.release();
    this.minimapMode = "off";
    if (enteredFullscreen) {
      // Refused when the browser does not count this as the user's own act;
      // zen then flies in the window.
      document.documentElement.requestFullscreen().catch(() => {});
    }
    // A paused flight with the menu closed (after a still) starts flying.
    if (this.paused) {
      this.paused = false;
      this._lastTime = performance.now();
    }
    this.canvas.parentElement.classList.add("zen");
    this.ui.say(`Zen mode. ${this.touch ? "Tap" : "Z or Esc"} to leave.`, 4, "zen");
    this._wake("zen");
  },

  /** Give the flight back, where zen has taken it. A no-op when zen is off. */
  endZen() {
    const was = this._zen;
    if (!was) return;
    this._zen = null;
    this.ui.unsay("zen");
    this.minimapMode = was.minimapMode;
    // witness, taken up during zen with a lighting for the field tiled,
    // keeps the tiling its lighting is for.
    if (was.madePeriodic && this.renderer.periodic && !this.renderer.witnessActive) {
      this._setPeriodic(false);
    }
    if (was.enteredFullscreen && document.fullscreenElement) {
      document.exitFullscreen();
    }
    this.canvas.parentElement.classList.remove("zen");
    this._wake("zen");
  },
};
