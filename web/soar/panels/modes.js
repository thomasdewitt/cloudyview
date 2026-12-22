// The app's modes: what each one's pause menu carries, and which one this
// browser is in.

"use strict";

/** Where the mode lives between sessions. Shared with tutorial.js. */
export const MODE_KEY = "soar.mode";

/**
 * What each mode's pause menu may show, as data.
 *
 * "terminal" is the render panel's second button rather than a row. `items:
 * null` means every item. The alternative — a conditional at each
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
    items: ["sun", "lensWater", "capture", "track", "controls", "tutorial", "leave"],
  },
  cyberpunk: {
    label: "Cyberpunk mode",
    // Basic's menu exactly: cyberpunk is basic's complexity over a different
    // scene, not a third set of controls.
    items: ["sun", "lensWater", "capture", "track", "controls", "tutorial", "leave"],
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
export const startPageNote = (spec) =>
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
