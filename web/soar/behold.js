/**
 * behold in the browser: what the render panel's path-traced picture needs
 * beyond the tracer itself (pathtracer.js). The air of one render, as
 * cloudyview/atmosphere.py makes it from a dry haze and one relative
 * humidity, and what the automatic exposure of its radiance goes by, as
 * cloudyview/image.py has it. tests/app/test_behold_js.py holds them to their
 * Python.
 */

import { LUM, SUN_IRRADIANCE } from "./pathtracer.js";
import { AUTO_EXPOSURE_PERCENTILE } from "./constants.js";

// behold.py's defaults: dry haze at the ground (m^-1), relative humidity,
// and the wind over the sea (m/s).
export const DEFAULT_HAZE = 1e-5;
export const DEFAULT_RELATIVE_HUMIDITY = 0.8;
export const DEFAULT_WIND_SPEED = 5.0;

// atmosphere.py's molecules (RAYLEIGH, per channel at z = 0, m^-1, and
// RAYLEIGH_HEIGHT_M) and haze (HAZE_HEIGHT_M, HAZE_ALBEDO, HAZE_G, and its
// growth with humidity, HAZE_GROWTH capped at RH_CAP).
export const RAYLEIGH = [5.851406015308244e-06, 1.157185445010404e-05,
                         2.6459813339933372e-05];
export const RAYLEIGH_HEIGHT_M = 8449.369259880654;
export const HAZE_HEIGHT_M = 1500.0;
export const HAZE_ALBEDO = [0.9708695652173913, 0.9752173913043478,
                            0.9795652173913043];
export const HAZE_G = 0.7;
export const HAZE_GROWTH = 0.4;
export const RH_CAP = 0.98;

/** atmosphere.haze_growth: the dry haze's extinction is multiplied by this
 *  at relative humidity `rh` (0 to 1). */
export function hazeGrowth(rh) {
  if (!(Number.isFinite(rh) && rh >= 0)) {
    throw new Error("relative humidity is finite and not below 0");
  }
  return (1.0 - Math.min(rh, RH_CAP)) ** -HAZE_GROWTH;
}

/**
 * pathtracer.air_numbers of atmosphere.Air(haze_dry=hazeDry,
 * relative_humidity=relativeHumidity), the humidity one number: what
 * PathTracer.trace takes as `air`.
 */
export function airNumbers({ hazeDry, relativeHumidity }) {
  if (!(Number.isFinite(hazeDry) && hazeDry >= 0)) {
    throw new Error(`haze_dry is an extinction, 0 or more (m^-1); got ${hazeDry}`);
  }
  return {
    rayleigh: [...RAYLEIGH], rayleigh_height: RAYLEIGH_HEIGHT_M,
    haze_albedo: [...HAZE_ALBEDO],
    haze_most: hazeDry * hazeGrowth(relativeHumidity),
    haze_height: HAZE_HEIGHT_M, haze_g: HAZE_G, haze_field: false,
  };
}

/**
 * What image.auto_exposure goes by for a radiance image (`mean`: linear
 * radiance, W m^-2 sr^-1 um^-1, three values a pixel, taken in float32 as
 * behold's RadianceImage keeps it): the mean luminance of its brightest
 * pixels, the top 1 - AUTO_EXPOSURE_PERCENTILE of them, in units of a sunlit
 * white wall's. The app's automatic exposure puts it where it puts its own
 * meter's (viewer/exposure.js autoExposureTarget). 0 where the picture holds
 * no light.
 */
export function beholdHighlight(mean) {
  const pixels = mean.length / 3;
  const [rr, rg, rb] = SUN_IRRADIANCE.map((s) => Math.PI / s);
  const y = new Float64Array(pixels);
  for (let p = 0; p < pixels; p++) {
    y[p] = Math.fround(mean[3 * p]) * rr * LUM[0] +
           Math.fround(mean[3 * p + 1]) * rg * LUM[1] +
           Math.fround(mean[3 * p + 2]) * rb * LUM[2];
  }
  // The brightest pixels, as a sort would leave them from `first` on;
  // a selection, not a sort, as a 4K picture's sort takes a second.
  const first = Math.floor(AUTO_EXPOSURE_PERCENTILE * pixels);
  selectRank(y, first);
  let sum = 0;
  for (let i = first; i < pixels; i++) sum += y[i];
  return sum / (pixels - first);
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
