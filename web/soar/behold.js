/**
 * behold in the browser: what the capture panel's path-traced picture needs
 * beyond the tracer itself (pathtracer.js). The air of one render, as
 * cloudyview/atmosphere.py makes it from a dry haze and one relative
 * humidity, and the picture of a radiance image, as cloudyview/image.py
 * makes it: the radiance in units of a sunlit white wall's, times the
 * exposure, through tonemap.wgsl's curve. tests/app/test_behold_js.py holds
 * both to their Python.
 */

import { LUM, SUN_IRRADIANCE } from "./pathtracer.js";

// behold.py's defaults: dry haze at the ground (m^-1), relative humidity,
// and the wind over the sea (m/s).
export const DEFAULT_HAZE = 5e-5;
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
 */
export function beholdPicture(mean, width, height,
                              { exposure, gamma, whitePoint, contrast }) {
  const rgba = new Uint8ClampedArray(width * height * 4);
  const rel = SUN_IRRADIANCE.map((s) => Math.PI / s);
  const e = [0, 0, 0];
  const out = [0, 0, 0];
  for (let p = 0; p < width * height; p++) {
    for (let c = 0; c < 3; c++) e[c] = mean[3 * p + c] * rel[c];
    toneMap(e, exposure, gamma, whitePoint, contrast, out);
    const o = 4 * p;
    for (let c = 0; c < 3; c++) rgba[o + c] = Math.round(out[c] * 255);
    rgba[o + 3] = 255;
  }
  return rgba;
}

/**
 * image.tone_map for one pixel of relative radiance `scene` (three values),
 * into `out`: display values in [0, 1].
 */
export function toneMap(scene, exposure, gamma, whitePoint, contrast,
                        out = [0, 0, 0]) {
  const w2 = whitePoint ** 2;
  const e = [scene[0] * exposure, scene[1] * exposure, scene[2] * exposure];
  const y = e[0] * LUM[0] + e[1] * LUM[1] + e[2] * LUM[2];
  const t = Math.min(Math.max((y - 1.0) / 2.0, 0.0), 1.0);
  const k = TONE_MAP_SHOULDER * t * t * (3.0 - 2.0 * t);
  for (let c = 0; c < 3; c++) {
    const perChannel = e[c] * (1.0 + e[c] / w2) / (1.0 + e[c]);
    const keepsColour = e[c] * (1.0 + y / w2) / (1.0 + y);
    const mapped = perChannel + (keepsColour - perChannel) * k;
    const encoded = Math.min(Math.max(mapped, 0.0), 1.0) ** (1.0 / gamma);
    out[c] = Math.min(Math.max(0.5 + (encoded - 0.5) * contrast, 0.0), 1.0);
  }
  return out;
}
