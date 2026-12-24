/**
 * behold in the browser: what the render panel's path-traced picture needs
 * beyond the tracer itself (pathtracer.js): the air of one render, as
 * cloudyview/atmosphere.py makes it from a dry haze and one relative
 * humidity. tests/app/test_behold_js.py holds it to its Python.
 */

// behold.py's defaults: dry haze at the ground (m^-1), relative humidity,
// and the wind over the sea (m/s).
export const DEFAULT_HAZE = 2.02e-5;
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

