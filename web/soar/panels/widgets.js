// The panels' building blocks: a node, a row, a slider, a choice of chips, a
// flip switch, a button; and the lengths and suns that several panels say.

"use strict";

import * as K from "../constants.js";
import { HABITS, ROUGHNESSES } from "../crystals.js";
import { kmOfPlace, placeOfKm, spellKm } from "../hazescale.js";
import { compassOf } from "../spectral.js";

export const el = (tag, className, text) => {
  const node = document.createElement(tag);
  if (className) node.className = className;
  if (text != null) node.textContent = text;
  return node;
};

/**
 * A line whose words change while a hand is on a slider: `say(words, others)`
 * puts `words` on it, in the height of the longest of `words` and `others`,
 * unseen, at the width there is, so that what is under it stays where it is.
 */
export function steadyLine(className) {
  const line = el("div", "steady");
  line.say = (words, others) => line.replaceChildren(
    el("div", className, words), ...others.map((o) => el("div", `${className} unseen`, o)));
  return line;
}

/**
 * A labelled slider row that reports live and commits continuously.
 *
 * `label` is a string, or a list of strings and nodes when the label carries
 * a control of its own — the exposure row's auto toggle rides inside its
 * parentheses rather than spending a row of a panel meant to be looked past.
 */
export function sliderRow(label, { min, max, step, value, format, onInput }) {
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

/** The haze, as a distance (hazescale.js): from `clearest` km at the left to
 *  the haziest at the right. `onInput` is given km. */
export function hazeRow(label, { km, clearest, onInput }) {
  return sliderRow(label, {
    min: 0, max: 1, step: 0.002, value: placeOfKm(km, clearest),
    format: (p) => spellKm(kmOfPlace(p, clearest)),
    onInput: (p) => onInput(kmOfPlace(p, clearest)),
  });
}

/**
 * The camera's settings, a slider each: { exposure, whitePoint, contrast,
 * gamma }, rows, and `auto`, the exposure's switch. Exposure is a slider full
 * stop, with auto as its mode, so auto is a switch inside the label rather
 * than a row of its own. `onSet(name, value)` is given a slider's, and moving
 * the exposure's is choosing it by hand: the switch is repainted where it
 * stands, since nothing rebuilds the panel under a hand on the slider.
 */
export function cameraRows(camera, isAuto, { onSet, onAuto }) {
  const auto = inlineSwitch("Auto exposure", isAuto, onAuto);
  const slider = (label, name, [min, max], step, digits) => sliderRow(label, {
    min, max, step, value: camera[name], format: (v) => v.toFixed(digits),
    onInput: (v) => { onSet(name, v); auto.refresh(); },
  });
  return {
    auto,
    exposure: slider(["Exposure (auto ", auto, ")"], "exposure", K.EXPOSURE_LIMITS, 0.05, 2),
    whitePoint: slider("White point", "whitePoint", K.TONE_MAP_WHITE_POINT_LIMITS, 0.5, 1),
    contrast: slider("Contrast", "contrast", K.CONTRAST_LIMITS, 0.01, 2),
    gamma: slider("Tone-map gamma", "gamma", K.TONE_MAP_GAMMA_LIMITS, 0.01, 2),
  };
}

/** A count that is a power of two, `most` at most: the power typed in a box,
 *  as 2 to it, and what that comes to, which `onInput` is given. */
export function powerRow(label, { count, most, onInput }) {
  const highest = Math.log2(most);
  let power = Math.log2(count);
  const box = el("input");
  box.type = "number";
  box.min = 0; box.max = highest; box.step = 1; box.value = power;
  box.setAttribute("aria-label", `${label}, as a power of 2`);
  const comesTo = el("span", "value", `= ${count}`);
  box.addEventListener("input", () => {
    const typed = box.value === "" ? NaN : Number(box.value);
    const one = Number.isInteger(typed) && typed >= 0 && typed <= highest;
    comesTo.textContent = one ? `= ${2 ** typed}` : `0 to ${highest}`;
    if (!one) return;
    power = typed;
    onInput(2 ** power);
  });
  // Left with no power in it, the box goes back to the last one.
  box.addEventListener("change", () => {
    box.value = power;
    comesTo.textContent = `= ${2 ** power}`;
  });
  const raised = el("sup");
  raised.append(box);
  const two = el("span", "power", "2");
  two.append(raised, comesTo);
  return choiceRow(label, two);
}

/**
 * A row of mutually exclusive chips. An option may carry a third element,
 * `{ disabled, tip }` — a segment naming something real that this menu
 * cannot reach has to be visible to be honest about, unclickable to be true,
 * and to say why on hover rather than on a click defined to do nothing. The
 * tip is drawn by viewer.css (`.segmented button[data-tip]`), at once and in
 * the menu's own look, where a `title` waits a second and is the browser's.
 */
export function segmented(options, isOn, onPick) {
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

/** One of many: `options` are [label, value], `value` the one chosen. */
function dropdown(options, value, onPick) {
  const select = el("select");
  for (const [label, v] of options) {
    const option = el("option", null, label);
    option.value = v;
    option.selected = v === value;
    select.append(option);
  }
  select.addEventListener("change", () => onPick(select.value));
  return select;
}

/** A choice on one line: its label, the `segmented` buttons or a dropdown, and `end` (a
 *  switch) at the line's end. Rows one under another line up. */
export function choiceRow(label, choice, end = null) {
  const row = el("div", "choice-row");
  row.append(el("h3", null, label), choice);
  if (end) row.append(end);
  return row;
}

/** What few will change, folded away under `summary`; `open` and `onToggle`
 *  carry whether it is out across a panel drawn again. */
export function advanced(summary, open, onToggle, ...children) {
  const fold = el("details", "advanced");
  fold.open = Boolean(open);
  fold.addEventListener("toggle", () => onToggle(fold.open));
  fold.append(el("summary", null, summary), ...children);
  return fold;
}

/** The ice crystals' two rows: their habit and their roughness. `onPick` is
 *  given the crystals (crystals.js) with the one picked in place. */
export function crystalRows(crystals, onPick) {
  const named = (all) => all.map((v) => [v[0].toUpperCase() + v.slice(1), v]);
  return [
    choiceRow("Ice habit", dropdown(named(HABITS), crystals.habit,
      (habit) => onPick({ ...crystals, habit }))),
    choiceRow("Ice roughness", segmented(named(ROUGHNESSES),
      (v) => v === crystals.roughness,
      (roughness) => onPick({ ...crystals, roughness })))];
}

/** A length in the unit that reads at its own magnitude. */
export function distance(metres) {
  return Math.abs(metres) < 1000.0
    ? `${metres.toFixed(0)} m`
    : `${(metres / 1000.0).toFixed(2)} km`;
}

/** A sun in words: its preset's name where it sits on one (the test the sun
 *  panel lights its segment by), else its zenith angle and its direction.
 *  Over the night city (`night`) it is the moon. */
export function sunWords(azimuth, elevation, night = false) {
  const preset = K.SUN_PRESETS.find(
    (p) => Math.abs(elevation - p.elevation) < 0.05
           && Math.abs((azimuth - p.azimuth) % 360.0) < 0.05);
  return preset ? (night ? preset.moon : preset.name)
    : `${(90.0 - elevation).toFixed(0)}° zenith, ${night ? "moon" : "sun"} ` +
      `to the ${compassOf(azimuth)}`;
}

/** The flip switch's track and knob, without a word on it. */
function flipTrack() {
  const track = el("span", "flip-track");
  track.append(el("span", "flip-knob"));
  return track;
}

/** Make `button` a switch: `isOn()` is drawn as its state and read out with
 *  it, and a press gives `onFlip` the other one. */
function switching(button, isOn, onFlip) {
  button.setAttribute("role", "switch");
  button.refresh = () => {
    button.classList.toggle("on", isOn());
    button.setAttribute("aria-checked", String(isOn()));
  };
  if (onFlip) {
    button.addEventListener("click", () => { onFlip(!isOn()); button.refresh(); });
  }
  button.refresh();
  return button;
}

/** A labelled flip switch. The whole control — label included — greys out
 *  when off, so the state reads without finding the knob. */
export function flipSwitch(label, isOn, onFlip) {
  const b = el("button", "flip");
  b.append(el("span", null, label), flipTrack());
  return switching(b, isOn, onFlip);
}

/** A flip switch small enough to live inside a slider's label, in the
 *  running text; `name` is what it switches, for who cannot see that. */
export function inlineSwitch(name, isOn, onFlip) {
  const b = el("button", "flip inline");
  b.setAttribute("aria-label", name);
  b.append(flipTrack());
  return switching(b, isOn, onFlip);
}

/**
 * A menu row that is on or off: its name, a flip switch at the line's end,
 * and a note under it where there is something to say. Greyed (`disabled`)
 * it cannot be flipped, and the note says why.
 */
export function switchRow(label, note, isOn, onFlip, { disabled = false } = {}) {
  const b = el("button", "item switch");
  const line = el("span", "switch-line");
  line.append(el("span", null, label), flipTrack());
  b.append(line);
  if (note) b.append(el("span", "note", note));
  if (disabled) b.disabled = true;
  return switching(b, isOn, disabled ? null : onFlip);
}

export function item(label, note, onClick, { disabled = false } = {}) {
  const b = el("button", "item");
  b.append(el("span", null, label));
  if (typeof note === "string") b.append(el("span", "note", note));
  if (disabled) b.disabled = true;
  else b.addEventListener("click", onClick);
  return b;
}
