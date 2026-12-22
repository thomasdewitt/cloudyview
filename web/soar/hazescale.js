// One haze, read one way whoever draws it: the distance at the ground over
// which light falls to 1/e, in km, the molecules' share of the air's
// extinction included (green). glimpse's setting is a knob of its own
// (spectral.js hazeEFoldingKm gives its distance), witness and behold take a
// dry aerosol's extinction that the humidity swells; both are set and shown
// as this.

"use strict";

import * as K from "./constants.js";
import { DEFAULT_HAZE, DEFAULT_RELATIVE_HUMIDITY, hazeGrowth, RAYLEIGH } from "./behold.js";
import { hazeEFoldingKm, hazeFromEFoldingKm } from "./spectral.js";

/** The haziest air a slider reaches, glimpse's own limit. */
export const HAZIEST_KM = hazeEFoldingKm(K.HAZE_MAX);

/** The clearest: no aerosol, the molecules alone. */
export const CLEAR_AIR_KM = 1e-3 / RAYLEIGH[1];

/** The distance (km) of an air of dry haze `hazeDry` (m^-1 at the ground) at
 *  one relative humidity. */
export function kmOfAir({ hazeDry, relativeHumidity }) {
  return 1e-3 / (RAYLEIGH[1] + hazeDry * hazeGrowth(relativeHumidity));
}

/** The dry haze (m^-1 at the ground) whose air has the distance `km` at that
 *  humidity: none where the molecules alone reach no farther. */
export function hazeDryOfKm(km, relativeHumidity) {
  if (!(km > 0)) throw new Error(`the haze's distance is above 0 km; got ${km}`);
  return Math.max(0, (1e-3 / km - RAYLEIGH[1]) / hazeGrowth(relativeHumidity));
}

/** The dry haze of the air with the distance of `haze`, a setting of glimpse's
 *  own march, at the humidity witness's air has by default: the inverse of
 *  soar/look.py's haze_of_dry, as witness, behold and the commands take it. */
export function dryOfHaze(haze) {
  return hazeDryOfKm(hazeEFoldingKm(haze), DEFAULT_RELATIVE_HUMIDITY);
}

/** The setting whose air is the one witness's lightings and behold have by
 *  default, 33 km: glimpse's own default by day. */
export const DAY_HAZE = hazeFromEFoldingKm(kmOfAir({
  hazeDry: DEFAULT_HAZE, relativeHumidity: DEFAULT_RELATIVE_HUMIDITY }));

/** A haze slider's place, 0 (the distance `clearest`) to 1 (HAZIEST_KM), and
 *  back: by the distance's ratio, so that every step changes the air as
 *  much. Even steps of extinction would spend half the slider where nothing
 *  can be told apart. */
export function placeOfKm(km, clearest) {
  const p = Math.log(km / clearest) / Math.log(HAZIEST_KM / clearest);
  return Math.min(1, Math.max(0, p));
}
export function kmOfPlace(p, clearest) {
  return clearest * (HAZIEST_KM / clearest) ** p;
}

export function spellKm(km) {
  return `${km >= 100 ? km.toFixed(0) : km.toFixed(1)} km`;
}
