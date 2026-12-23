// How long witness's lightings took on this machine, by the field they were
// of, kept between visits: what the lighting screen's estimates are made from
// (viewer/sunscreen.js). A run is { photons, sunElevation, seconds,
// walkSeconds }: from Compute to witness drawing, and the photons' part of it.

"use strict";

const KEY = "soar.lightingTimes";
const FIELDS = 20;            // the most fields kept, and runs of each
const RUNS = 6;

const voxelsOf = ({ shape }) => shape.reduce((a, n) => a * n, 1);

/** A field and the card it was lit on: two computers can share a profile,
 *  and one can have two cards. */
const cardOf = (scene) => {
  const { vendor = "", architecture = "" } = scene.device?.adapterInfo ?? {};
  return `${vendor} ${architecture}`;
};
const fieldOf = ({ shape, bmax }) => `${shape.join("x")} ${bmax.map(Math.round).join("x")}`;

/** [{ card, field, voxels, runs }], the last lit last. This page's own where
 *  storage is refused (private mode). */
let kept = null;
function entries() {
  if (kept) return kept;
  try {
    kept = JSON.parse(localStorage.getItem(KEY) ?? "[]");
  } catch {
    kept = [];
  }
  return kept;
}

/** Keep `run`, a lighting of `scene` just computed. */
export function keepRun(scene, run) {
  const card = cardOf(scene);
  const field = fieldOf(scene);
  const mine = (e) => e.card === card && e.field === field;
  const runs = [...(entries().find(mine)?.runs ?? []), run].slice(-RUNS);
  kept = [...entries().filter((e) => !mine(e)),
          { card, field, voxels: voxelsOf(scene), runs }].slice(-FIELDS);
  try {
    localStorage.setItem(KEY, JSON.stringify(kept));
  } catch { /* storage refused: kept for this page */ }
}

/**
 * The runs an estimate for `scene` goes by: { runs, own }. The field's own,
 * or before the first those of the field nearest it in size, the time outside
 * the photons' walk (grids filled a voxel at a time) scaled to this one's
 * voxels. A photon's own time is another field's then, which is within about a
 * factor of two of this one's (11 to 44 million a second over four demos on an
 * RTX 5080; benchmarking/2026-12-21-overnight/bake.md). No runs where this
 * card has lit nothing yet.
 */
export function runsFor(scene) {
  const here = entries().filter((e) => e.card === cardOf(scene));
  const own = here.find((e) => e.field === fieldOf(scene));
  if (own) return { runs: own.runs, own: true };
  if (!here.length) return { runs: [], own: false };
  const voxels = voxelsOf(scene);
  const apart = (e) => Math.abs(Math.log(e.voxels / voxels));
  const near = here.reduce((a, b) => (apart(b) < apart(a) ? b : a));
  return { own: false, runs: near.runs.map((r) => ({
    ...r, seconds: r.walkSeconds
                   + (r.seconds - r.walkSeconds) * voxels / near.voxels })) };
}
