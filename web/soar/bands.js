// A witness sample's march cut into bands, each a submit of its own.
//
// A driver ends a job that has run some 2 s on the card, and the page loses
// its device with it (benchmarking/2026-12-18-witness-perf/results.md, "No
// job may run two seconds"). One march of a whole picture is one job, and on
// a small card it is seconds long well before the picture is large. A band
// is the same pass under scissors: a pixel's ray does not depend on the
// scissor, so the bands of a picture are the picture drawn whole, to the
// bit, and no job is longer than a band.
//
// A band is not a strip. A march's cost sits where the cloud is, often in a
// few rows of the picture with sky above them, so a strip's time says
// nothing of the next strip's. A band is pairs of rows spread evenly over
// the whole picture (pairOrder), so that each band is a small copy of the
// picture and costs its share of it; then one band's time, or the last
// march's, does say what the next band will take. The unit is a pair of
// rows because a card shades pixels in 2 x 2 blocks, and a single row would
// be paid for as two.
//
// How much a band holds is measured, never assumed: from what a pixel of the
// marches before with the same settings cost, and with none before, from a
// search made before the first (witnessbands.js _probeWitnessCost) that begins
// at a fixed small number of pixels. The floor is one pair of rows; a card
// on which that outlasts the driver is not helped here.

"use strict";

// What a band aims to take on the card (s): lightmarch.py's SUBMIT_BUDGET_S,
// an eighth of what a driver allows, so a view that has turned several
// times dearer than the one measured still fits. Not shorter, because a band
// costs a fast card time of its own whatever its size (some 25 ms each on a
// 5080 at a still's settings), and that is paid by the cards that need no
// bands: a 64-ray still that takes 17.1 s in one pass a sample took 22.6 s
// at a budget of 0.1 and 18.7 s at this one (the benchmarking record above,
// "The frame in bands").
export const BAND_BUDGET_S = 0.25;
// A band's pixels where nothing has been measured: the first band of the
// search for a march's cost (renderer/witnessbands.js _probeWitnessCost).
export const FIRST_BAND_PIXELS = 2048;
// The most times its predecessor's size a band of that search takes: one
// small band's time is a rough sample of the picture's.
export const BAND_GROWTH = 4;
// What is kept of the dearest pixel cost seen, from one march to the next:
// a view that turns to clear sky and back keeps bands sized for the cloud,
// and one stall on the card does not size the bands for good.
export const COST_KEEP = 0.98;

/**
 * The order in which the pairs of rows of a picture `height` rows high are
 * drawn: pair p is rows 2p and 2p + 1 (the last pair of an odd height is
 * one row). The order is the pairs' numbers with their bits reversed, so
 * that any run of it, from anywhere, is spread evenly over the picture.
 */
export function pairOrder(height) {
  if (!(Number.isInteger(height) && height > 0)) {
    throw new Error(`pairOrder: a picture has a whole number of rows; got ${height}`);
  }
  const pairs = Math.ceil(height / 2);
  let bits = 0;
  while ((1 << bits) < pairs) bits++;
  const order = [];
  for (let i = 0; i < (1 << bits); i++) {
    let reversed = 0;
    for (let b = 0; b < bits; b++) reversed |= ((i >> b) & 1) << (bits - 1 - b);
    if (reversed < pairs) order.push(reversed);
  }
  return order;
}

/**
 * The rows of the band that is pairs `from` to `from + count` of `order`,
 * as [{ y, rows }] from the top, pairs that touch joined into one.
 */
export function bandRuns(order, from, count, height) {
  if (!(count > 0 && from >= 0 && from + count <= order.length)) {
    throw new Error(`bandRuns: pairs ${from} to ${from + count} of ${order.length}`);
  }
  const pairs = order.slice(from, from + count).sort((a, b) => a - b);
  const runs = [];
  for (const p of pairs) {
    const y = 2 * p;
    const rows = Math.min(2, height - y);
    const last = runs[runs.length - 1];
    if (last && last.y + last.rows === y) last.rows += rows;
    else runs.push({ y, rows });
  }
  return runs;
}

/**
 * The pairs of rows to a band of a picture `width` pixels wide whose march
 * costs `perPixelS` seconds a pixel (null: not measured): what fits the
 * budget, or FIRST_BAND_PIXELS; at least one pair.
 */
export function bandPairs(width, perPixelS, budgetS = BAND_BUDGET_S) {
  if (!(Number.isInteger(width) && width > 0)) {
    throw new Error(`bandPairs: a picture has a whole number of columns; got ${width}`);
  }
  if (perPixelS === null) {
    return Math.max(1, Math.floor(FIRST_BAND_PIXELS / (2 * width)));
  }
  if (!(perPixelS >= 0)) {
    throw new Error(`bandPairs: a pixel's cost is a time or null; got ${perPixelS}`);
  }
  // A march too quick to time is not free: the floor keeps the count finite.
  const fit = Math.floor(budgetS / (Math.max(perPixelS, 1e-12) * 2 * width));
  return Math.max(1, Math.min(fit, 2 ** 30));
}

/**
 * The pairs of the band after one of `pairs` pairs that took `seconds`:
 * scaled to the budget, at most BAND_GROWTH times the last, at least one.
 */
export function nextBandPairs({ pairs, seconds }, budgetS = BAND_BUDGET_S) {
  const fit = Math.floor(pairs * budgetS / Math.max(seconds, 1e-6));
  return Math.max(1, Math.min(fit, BAND_GROWTH * pairs));
}

/**
 * The pixel cost the next march's bands are sized from: the one just
 * `measured`, or what is kept of the dearest before it (`held`, null with
 * none), whichever is more.
 */
export function heldCost(measured, held) {
  return held === null ? measured : Math.max(measured, COST_KEEP * held);
}
