/**
 * behold in the browser: what the capture panel's path-traced picture needs
 * beyond the tracer itself (pathtracer.js). The air of one render, as
 * cloudyview/atmosphere.py makes it from a dry haze and one relative
 * humidity, and the picture of a radiance image, as cloudyview/image.py
 * makes it: the radiance in units of a sunlit white wall's, times the
 * exposure, through tonemap.wgsl's curve, and the exposure image.py's
 * automatic exposure picks for it. tests/app/test_behold_js.py holds them
 * to their Python.
 */

import { LUM, SUN_IRRADIANCE } from "./pathtracer.js";
import { AUTO_EXPOSURE_PERCENTILE } from "./constants.js";
import { autoExposureTarget } from "./viewer/exposure.js";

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

// image.py's tone curve: its shoulder (tonemap.wgsl's TONE_MAP_SHOULDER).
export const TONE_MAP_SHOULDER = 0.35;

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
 * The picture of a radiance image, as image.to_image makes it at a given
 * exposure: `mean` is linear radiance (W m^-2 sr^-1 um^-1), three values a
 * pixel in pixel order (the trace's `mean`). Returns RGBA bytes for an
 * ImageData of `width` x `height`. The 8-bit encode rounds to nearest,
 * without image.quantize_uint8's dither: a traced picture's own noise is far
 * above a level.
 *
 * The curve is image.tone_map's, a pixel at a time. Its last steps, the
 * gamma, the contrast and the rounding to a byte, only ever raise the byte
 * as the curve's value rises, so they are done once a picture instead: the
 * value at which each byte starts (byteThresholds), and a byte is how many
 * of those a value has reached. A slider redoes a 4K picture in a fraction
 * of a second that way, where a power a channel took a second.
 */
export function beholdPicture(mean, width, height,
                              { exposure, gamma, whitePoint, contrast }) {
  const pixels = width * height;
  const rgba = new Uint8ClampedArray(pixels * 4);
  // Radiance to relative radiance (a sunlit white wall is 1), times the
  // exposure, per channel.
  const [sr, sg, sb] = SUN_IRRADIANCE.map((s) => exposure * Math.PI / s);
  const [lr, lg, lb] = LUM;
  const w2 = whitePoint ** 2;
  const starts = byteThresholds(gamma, contrast);
  const toByte = (v) => {
    let b = 0;
    for (let step = 128; step >= 1; step >>= 1) {
      if (b + step <= 255 && v >= starts[b + step]) b += step;
    }
    return b;
  };
  for (let p = 0; p < pixels; p++) {
    const r = mean[3 * p] * sr;
    const g = mean[3 * p + 1] * sg;
    const b = mean[3 * p + 2] * sb;
    // tonemap.wgsl: each channel on its own curve, moving toward the curve
    // of the luminance (which keeps the colour) as the light passes 1.
    const y = r * lr + g * lg + b * lb;
    const t = Math.min(Math.max((y - 1.0) / 2.0, 0.0), 1.0);
    const k = TONE_MAP_SHOULDER * t * t * (3.0 - 2.0 * t);
    const keep = (1.0 + y / w2) / (1.0 + y);
    const o = 4 * p;
    const rc = r * (1.0 + r / w2) / (1.0 + r);
    const gc = g * (1.0 + g / w2) / (1.0 + g);
    const bc = b * (1.0 + b / w2) / (1.0 + b);
    rgba[o] = toByte(rc + (r * keep - rc) * k);
    rgba[o + 1] = toByte(gc + (g * keep - gc) * k);
    rgba[o + 2] = toByte(bc + (b * keep - bc) * k);
    rgba[o + 3] = 255;
  }
  return rgba;
}

/**
 * Where on the tone curve, before its gamma, each byte begins: entry b
 * (1 to 255) is the least value whose picture rounds to b or more. Byte b
 * begins where the display value reaches (b - 0.5) / 255; before the
 * contrast about mid-grey that is 0.5 + ((b - 0.5) / 255 - 0.5) / contrast,
 * and before the gamma, that to the power gamma. A contrast that puts it
 * at or below 0 makes the byte always reached; above 1, never.
 */
function byteThresholds(gamma, contrast) {
  const starts = new Float64Array(256);
  starts[0] = -Infinity;
  for (let b = 1; b <= 255; b++) {
    const encoded = 0.5 + ((b - 0.5) / 255 - 0.5) / contrast;
    starts[b] = encoded <= 0 ? -Infinity
      : encoded > 1 ? Infinity : encoded ** gamma;
  }
  return starts;
}

/**
 * image.auto_exposure of a radiance image (`mean` as beholdPicture takes
 * it): the mean luminance of its brightest pixels, the top
 * 1 - AUTO_EXPOSURE_PERCENTILE of them, in units of a sunlit white wall's,
 * put where the app's automatic exposure puts it (autoExposureTarget). Null
 * where the picture holds no light, which leaves nothing to set an exposure
 * by; image.auto_exposure raises there.
 */
export function beholdExposure(mean, whitePoint) {
  const pixels = mean.length / 3;
  const [rr, rg, rb] = SUN_IRRADIANCE.map((s) => Math.PI / s);
  const y = new Float64Array(pixels);
  for (let p = 0; p < pixels; p++) {
    y[p] = mean[3 * p] * rr * LUM[0] + mean[3 * p + 1] * rg * LUM[1] +
           mean[3 * p + 2] * rb * LUM[2];
  }
  // The brightest pixels, as a sort would leave them from `first` on;
  // a selection, not a sort, as a 4K picture's sort takes a second.
  const first = Math.floor(AUTO_EXPOSURE_PERCENTILE * pixels);
  selectRank(y, first);
  let sum = 0;
  for (let i = first; i < pixels; i++) sum += y[i];
  const highlight = sum / (pixels - first);
  return highlight > 0 ? autoExposureTarget(highlight, whitePoint) : null;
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
