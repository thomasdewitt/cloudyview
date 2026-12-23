// The ice crystals a picture's cloud is drawn with, the reader's choice: their
// habit (shape) and how rough their faces are, { habit, roughness }. The kinds
// are cloudyview/scattering.py's HABITS and ROUGHNESS, whose tables the page
// fetches one kind at a time (web/soar/phase, pathtracer.js loadPhasePackage).
// Where a field has no ice they are null.

"use strict";

export const HABITS = Object.freeze([
  "column", "hollow column", "plate", "droxtal", "bullet rosette",
  "hollow bullet rosette", "8 columns", "5 plates", "10 plates"]);
export const ROUGHNESSES = Object.freeze(["smooth", "moderate", "severe"]);
export const DEFAULT_CRYSTALS = Object.freeze({ habit: "8 columns", roughness: "moderate" });

/** `crystals` as they came, held to the kinds there are. */
export function requireCrystals(crystals) {
  if (!HABITS.includes(crystals?.habit) || !ROUGHNESSES.includes(crystals?.roughness)) {
    throw new Error("ice crystals are a habit and a roughness of crystals.js; got " +
                    JSON.stringify(crystals));
  }
  return crystals;
}

/** Whether two choices are one kind; null (no ice) is itself alone. */
export const sameCrystals = (a, b) =>
  a?.habit === b?.habit && a?.roughness === b?.roughness;

/** The crystals a light of the march's was made with (its `ice`), null where
 *  its field has none. */
export function crystalsOf({ ice }) {
  return ice === null ? null
    : requireCrystals({ habit: ice[0], roughness: ice[1] });
}

/** `crystals` as a light, a record and Python name them: [habit, roughness],
 *  or null. */
export const kindOf = (crystals) => crystals && [crystals.habit, crystals.roughness];
