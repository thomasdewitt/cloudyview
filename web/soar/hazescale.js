// The haze, as every renderer takes it and as a viewer reads it. A renderer
// takes a dry aerosol's extinction (m^-1 at the ground) that the humidity
// swells; the sliders are set and shown in the distance at the ground over
// which light falls to 1/e, in km, the molecules' share of the air's extinction
// included (green).

"use strict";

import { DEFAULT_RELATIVE_HUMIDITY, hazeGrowth, RAYLEIGH } from "./behold.js";

/** The haziest air a slider reaches. */
export const HAZIEST_KM = 2.5;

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

/** The distance at the humidity a flight's air has. */
export const kmOfHaze = (hazeDry) =>
  kmOfAir({ hazeDry, relativeHumidity: DEFAULT_RELATIVE_HUMIDITY });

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
