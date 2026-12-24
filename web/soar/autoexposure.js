/**
 * The automatic exposure, for every renderer (constants.js AUTO_EXPOSURE_*
 * says by what rule). The twin of cloudyview/image.py's auto_exposure.
 */

"use strict";

import * as K from "./constants.js";
import { LUM } from "./pathtracer.js";

/**
 * The grid a picture of `[w, h]` is metered on: its shape at about
 * AUTO_EXPOSURE_METER_RAYS cells, rounded as renderTargetSize rounds. The
 * shader takes its aspect from the OUTPUT (row 1.w) and its pixel angle from
 * the grid's width, so a grid of any other shape has oblong pixels.
 */
export function meterSize([w, h]) {
  if (!(w >= 1 && h >= 1)) {
    throw new Error(`size must be positive; got ${w}x${h}.`);
  }
  const scale = Math.sqrt(K.AUTO_EXPOSURE_METER_RAYS / (w * h));
  return [Math.max(1, Math.floor(w * scale + 0.5)),
          Math.max(1, Math.floor(h * scale + 0.5))];
}

/**
 * The exposure of a picture whose linear radiance is `light`, `size` pixels
 * with `stride` values each, of which the first three are its channels', in
 * rows that begin every `row` values; `scale` makes each channel relative to a
 * sunlit white wall's, and none counts for more than the camera can hold
 * (SATURATION). A picture larger than the meter's grid is averaged into its
 * cells first: a view is exposed alike whatever its size and its noise. One
 * with no light in it is black at any exposure, and has the default.
 */
export function autoExposure(light, { size: [w, h], stride = 3, scale = [1, 1, 1],
                                      row = w * stride }) {
  const grid = meterSize([w, h]);
  const [across, up] = [Math.min(w, grid[0]), Math.min(h, grid[1])];
  const sums = new Float64Array(across * up);
  const counts = new Float64Array(across * up);
  const column = Int32Array.from({ length: w }, (_, x) => Math.floor(x * across / w));
  for (let y = 0; y < h; y++) {
    const line = Math.floor(y * up / h) * across;
    for (let x = 0, at = y * row; x < w; x++, at += stride) {
      let luminance = 0;
      for (let k = 0; k < 3; k++) {
        luminance += Math.min(Math.fround(light[at + k]) * scale[k], K.SATURATION) * LUM[k];
      }
      sums[line + column[x]] += luminance;
      counts[line + column[x]] += 1;
    }
  }
  if (!sums.some((sum) => sum > 0)) return K.DEFAULT_EXPOSURE;
  let logs = 0;
  sums.forEach((sum, i) => {
    logs += Math.log(Math.max(sum / counts[i], K.AUTO_EXPOSURE_DARKEST));
  });
  const [least, most] = K.AUTO_EXPOSURE_LIMITS;
  return Math.min(most, Math.max(
    least, K.AUTO_EXPOSURE_KEY / Math.sqrt(Math.exp(logs / sums.length))));
}
