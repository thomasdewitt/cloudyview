/**
 * What the automatic exposure goes by, for every renderer: the mean luminance
 * of a view's brightest pixels, the top 1 - AUTO_EXPOSURE_PERCENTILE of them,
 * in units of a sunlit white wall's, each channel held at what the camera
 * can hold (SATURATION). viewer/exposure.js makes the exposure of it. The twin
 * of cloudyview/image.py's auto_exposure.
 */

"use strict";

import { AUTO_EXPOSURE_PERCENTILE, SATURATION } from "./constants.js";
import { LUM } from "./pathtracer.js";

/**
 * Of `light`, linear radiance, `stride` values a pixel of which the first
 * three are its channels', in rows of `width` pixels that begin every `row`
 * values; `scale` makes each channel relative to the wall's. 0 where there is
 * no light.
 */
export function highlight(light, { stride = 3, scale = [1, 1, 1],
                                   width = light.length / stride,
                                   row = width * stride } = {}) {
  const rows = Math.floor(light.length / row);
  const y = new Float64Array(width * rows);
  let p = 0;
  for (let r = 0; r < rows; r++) {
    for (let at = r * row; at < r * row + width * stride; at += stride) {
      let sum = 0;
      for (let k = 0; k < 3; k++) {
        sum += Math.min(Math.fround(light[at + k]) * scale[k], SATURATION) * LUM[k];
      }
      y[p++] = sum;
    }
  }
  // The brightest pixels, as a sort would leave them from `first` on;
  // a selection, not a sort, as a 4K picture's sort takes a second.
  const first = Math.min(Math.floor(AUTO_EXPOSURE_PERCENTILE * y.length), y.length - 1);
  selectRank(y, first);
  let sum = 0;
  for (let i = first; i < y.length; i++) sum += y[i];
  return sum / (y.length - first);
}

/**
 * Reorder `a` so that a[k] holds what a sort would put there, with nothing
 * larger before it and nothing smaller after it (Hoare's selection).
 */
function selectRank(a, k) {
  let lo = 0, hi = a.length - 1;
  while (lo < hi) {
    const mid = (lo + hi) >> 1;
    // The median of three as the pivot, so a sorted run is no worse case.
    const [x, y, z] = [a[lo], a[mid], a[hi]];
    const pivot = Math.max(Math.min(x, y), Math.min(Math.max(x, y), z));
    let i = lo, j = hi;
    while (i <= j) {
      while (a[i] < pivot) i++;
      while (a[j] > pivot) j--;
      if (i <= j) {
        const t = a[i]; a[i] = a[j]; a[j] = t;
        i++; j--;
      }
    }
    // Now a[lo..j] <= pivot <= a[i..hi], and what lies between is the pivot.
    if (k <= j) hi = j;
    else if (k >= i) lo = i;
    else return;
  }
}
