// Viewer methods (touch). Flying with a finger: a drag looks, and what the
// keys and the wheel do is on the screen, a stick for WASD and a button for
// each of the others.
//
// A phone has no pointer lock and no keys, so `touch` is a state of the flight
// as `captured` is one: on, the controls are up and a tap never asks for the
// mouse. It starts as the screen is (`pointer: coarse`), and is then whatever
// was used last, for a laptop has both.
//
// Nothing here waits for a click. A browser makes none of a finger that taps
// while another is down, and one thumb is on the stick most of the time; and
// Chrome drops the first after a control has gone from under a finger. So a
// tap is taken from the finger itself, and the click that may follow it, which
// could land on what the tap has just put there, is called off.

"use strict";

import * as K from "../constants.js";
import { el } from "../panels/widgets.js";

/** How long (ms) and how far (CSS pixels) a finger's touch is still a tap. */
const TAP_MS = 500;
const TAP_PX = 10;

/** Call off the click that would follow a finger's end. After a drag there is
 *  none, and the event says so. */
const noClick = (e) => { if (e.cancelable) e.preventDefault(); };

/** Have `button` do `act` when it is clicked or tapped, whatever the other
 *  fingers do. A finger that slid off it does nothing. */
export function onTap(button, act) {
  button.addEventListener("click", act);
  button.addEventListener("touchend", (e) => {
    noClick(e);
    const { clientX, clientY } = e.changedTouches[0];
    if (button.contains(document.elementFromPoint(clientX, clientY))) act();
  }, { passive: false });
}

/** While `node` is pressed it has the class `held` and the finger, wherever
 *  that goes: `down` and `move` are given its events, `up` is told of its end. */
function press(node, { down, move = null, up }) {
  let finger = null;
  node.addEventListener("pointerdown", (e) => {
    if (finger !== null) return;
    finger = e.pointerId;
    node.setPointerCapture(finger);
    node.classList.add("held");
    down(e);
  });
  if (move) {
    node.addEventListener("pointermove", (e) => {
      if (e.pointerId === finger) move(e);
    });
  }
  for (const end of ["pointerup", "pointercancel", "lostpointercapture"]) {
    node.addEventListener(end, (e) => {
      if (e.pointerId !== finger) return;
      finger = null;
      node.classList.remove("held");
      up();
    });
  }
}

export const touch = {
  _bindTouch(signal) {
    const { canvas } = this;
    this._buildTouchControls();
    this.setTouch(window.matchMedia("(pointer: coarse)").matches);

    canvas.addEventListener("pointerdown", (e) => {
      // The mouse of an iPad, which cannot be locked, drags as a finger does.
      if (e.pointerType === "mouse" && canvas.requestPointerLock) {
        this.setTouch(false);
        return;
      }
      this.setTouch(true);
      if (this._looking) return;            // a second finger does not look
      canvas.setPointerCapture(e.pointerId);
      this._looking = { id: e.pointerId, x: e.clientX, y: e.clientY,
                        far: 0.0, since: performance.now() };
    }, { signal });

    canvas.addEventListener("pointermove", (e) => {
      const finger = this._looking;
      if (finger?.id !== e.pointerId) return;
      const [dx, dy] = [e.clientX - finger.x, e.clientY - finger.y];
      finger.x = e.clientX;
      finger.y = e.clientY;
      finger.far += Math.hypot(dx, dy);
      if (this.paused || this._zen) return;
      // The view turns the way the finger goes, as it does with the mouse.
      this.camera.look(dx, dy, K.TOUCH_SENS);
      this._wake("touch look");
      this.tutorial?.onInput("look");
    }, { signal });

    canvas.addEventListener("pointerup", (e) => {
      const finger = this._looking;
      if (finger?.id !== e.pointerId) return;
      this._looking = null;
      if (finger.far < TAP_PX && performance.now() - finger.since < TAP_MS) {
        this._tapped(e);
      }
    }, { signal });
    canvas.addEventListener("pointercancel", (e) => {
      if (this._looking?.id === e.pointerId) this._looking = null;
    }, { signal });
    canvas.addEventListener("touchend", noClick, { passive: false, signal });
  },

  /** Fly by touch, or by the mouse and the keys again. */
  setTouch(on) {
    if (this.touch === on) return;
    this.touch = on;
    this._looking = null;
    this.camera.release();
    if (on && this.captured) {
      this._tabRelease = true;              // let go of, not a pause
      document.exitPointerLock();
    }
    this._syncChrome();
    this.tutorial?.onTouchChange();
  },

  _buildTouchControls() {
    const root = el("div");
    root.id = "touch";

    const stick = el("div", "stick");
    const knob = el("div", "knob");
    stick.append(knob);
    const steer = (e) => {
      const box = stick.getBoundingClientRect();
      const radius = box.width / 2;
      let x = (e.clientX - box.left) / radius - 1.0;
      let y = 1.0 - (e.clientY - box.top) / radius;
      const far = Math.max(1.0, Math.hypot(x, y));
      x /= far; y /= far;
      knob.style.transform = `translate(${x * radius}px, ${-y * radius}px)`;
      const still = Math.hypot(x, y) < K.STICK_DEAD_ZONE;
      this.camera.stick = still ? [0.0, 0.0] : [x, y];
      this._wake("touch stick");
      if (!still) this.tutorial?.onInput("stick");
    };
    press(stick, {
      down: steer,
      move: steer,
      up: () => {
        knob.style.transform = "";
        this.camera.stick = [0.0, 0.0];
        this._wake("touch stick");
      },
    });

    const button = (sign, label, handlers) => {
      const node = el("button", "hold", sign);
      node.type = "button";
      node.setAttribute("aria-label", label);
      press(node, handlers);
      return node;
    };
    // What Space and Shift do, through the camera's own keys.
    const climb = (sign, label, key, told) => button(sign, label, {
      down: () => {
        this.camera.keys.add(key);
        this._wake("touch button");
        this.tutorial?.onInput("key", told);
      },
      up: () => {
        this.camera.keys.delete(key);
        this._wake("touch button");
      },
    });
    // A notch of the wheel, and more of them while it is held.
    const pace = (sign, label, notch) => {
      let timer = null;
      const turn = () => {
        this.camera.scrollSpeed(-100 * notch, performance.now() / 1000);
        this._wake("touch button");
        this.tutorial?.onInput("wheel");
      };
      return button(sign, label, {
        down: () => { turn(); timer = setInterval(turn, 150); },
        up: () => clearInterval(timer),
      });
    };
    const pad = el("div", "pad");
    pad.append(this.ui.touchSpeed,
               pace("+", "Faster", 1), climb("▲", "Fly up", " ", " "),
               pace("−", "Slower", -1), climb("▼", "Fly down", "shift", "Shift"));

    root.append(stick, pad);
    // Under the panels, the messages and the tutorial's prompts.
    this.uiRoot.prepend(root);
  },

  /** A tap on the picture. It ends zen, flies on from a pause that has no
   *  panel up, opens the corner's map, and travels by the open one. */
  _tapped(e) {
    if (this.ui.isOpen || this._capture) return;
    this.tutorial?.onInput("tap");
    if (this._zen) this.endZen();
    else if (this.paused) this.resume();
    else if (!this.minimap) return;
    else if (this.minimapMode === "full") this._clickOpenMap(e);
    else if (this.minimapMode === "corner" && this._mapPlaceAt(e)
             && this.tutorialLets("m")) {
      this.setMinimapMode("full");
    }
  },

  /** Whether the walkthrough, where one runs, asks for what `key` does. A
   *  button is refused as its key is (input.js TUTORIAL_REFUSED). */
  tutorialLets(key) {
    if (!this.tutorial?.active || this.tutorial.asksFor(key)) return true;
    this.tutorial.refuse();
    return false;
  },
};
