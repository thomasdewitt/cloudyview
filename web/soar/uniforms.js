// The uniform block: rows of four floats, rebuilt every frame.
//
// The Uniforms struct in shader/uniforms.wgsl declares the layout and says
// what each slot is. The Python host packs the same block
// (cloudyview/soar/uniforms.py), and tests/app/test_uniform_parity.py diffs the
// two byte for byte.

"use strict";

import * as K from "./constants.js";
import { directionFromAzimuthElevation } from "./spectral.js";
import { cameraBasis } from "./camera.js";

const DEG = Math.PI / 180.0;

/**
 * Where a slot sits in the packed block, as an index into its Float32Array,
 * for the code that reads or rewrites one slot of a block already packed.
 */
export const SLOT = Object.freeze({
  CAM_ORIGIN: 0,                  // row 0, xyz
  CAM_FORWARD: 4,                 // row 1, xyz
  FRAME_INDEX: 4 * 4 + 3,
  TILE_CELL: 10 * 4,
  SCENE_CLOCK: 11 * 4 + 2,
  LENS_DT: 11 * 4 + 3,
  IMAGE_WIDTH: 12 * 4,            // row 12: width, height
  SUBPIXEL_JITTER: 12 * 4 + 2,
  JITTER_SCALE: 12 * 4 + 3,
});

/**
 * The auto-exposure meter's ray grid for an output of `[w, h]`: the output's
 * shape at about AUTO_EXPOSURE_METER_RAYS rays, rounded as renderTargetSize
 * rounds. The shader takes its aspect from the OUTPUT (row 1.w) and its
 * pixel angle from the grid's width, so a grid of any other shape has
 * oblong pixels: the meter's fixed 64x36 did, everywhere but 16:9.
 */
export function meterSize([w, h]) {
  if (!(w >= 1 && h >= 1)) {
    throw new Error(`size must be positive; got ${w}x${h}.`);
  }
  const scale = Math.sqrt(K.AUTO_EXPOSURE_METER_RAYS / (w * h));
  return [Math.max(1, Math.floor(w * scale + 0.5)),
          Math.max(1, Math.floor(h * scale + 0.5))];
}

/** Scaled march resolution. Round-half-up, matching numpy's floor(x + 0.5). */
export function renderTargetSize([w, h], renderScale) {
  const scale = Number(renderScale);
  if (!Number.isFinite(scale)) {
    throw new Error(`render_scale must be finite; got ${renderScale}.`);
  }
  if (!(scale >= K.MIN_RENDER_SCALE && scale <= K.MAX_RENDER_SCALE)) {
    throw new Error(
      `render_scale must be in [${K.MIN_RENDER_SCALE}, ` +
      `${K.MAX_RENDER_SCALE}]; got ${scale}.`);
  }
  if (w < 1 || h < 1) throw new Error(`size must be positive; got ${w}x${h}.`);
  return [
    Math.max(1, Math.floor(w * scale + 0.5)),
    Math.max(1, Math.floor(h * scale + 0.5)),
  ];
}

function unitInterval(name, value) {
  const v = Number(value);
  if (!Number.isFinite(v)) throw new Error(`${name} must be finite; got ${value}.`);
  if (!(v >= 0.0 && v <= 1.0)) {
    throw new Error(`${name} must be in [0, 1]; got ${value}.`);
  }
  return v;
}

/**
 * Pack one frame. `state` carries the scene (the field's box, the surface),
 * `view` the camera and per-frame choices. Returns the Float32Array so the
 * caller can upload and key off the same bytes numpy would have produced.
 */
export function packUniforms(state, view) {
  const {
    bmin, bmax, periodic,
    oceanZ, oceanReflectance, oceanFifDx, oceanTileExtent, oceanEnabled,
    oceanMaxLod,
    nested = false, nestBmin, nestBmax,
    // The night city: the ocean-named fields then describe the city tile,
    // the sun is the moon, and cityOffsetM is where the tile sits in world
    // space.
    city = false, cityOffsetM = [0.0, 0.0],
    // Explicit override of the surface offset; null means the scene's
    // static offset (cityOffsetM under CITY, the origin otherwise). Mirrors
    // SceneState.surface_offset_m.
    surfaceOffsetM = null,
    // The period the surface offset folds at: null is the tile extent,
    // every surface's rule. Mirrors SceneState.surface_period_m.
    surfacePeriodM = null,
    // The surface's clock (its meta.json clock_period_s): a period, the
    // scene clock packed modulo it so float32 never loses the cadence (the
    // city); null for a surface where nothing moves, packing 0 at any scene
    // time (the sea). Undefined until the caller says, and a
    // running clock with it undefined throws. Mirrors
    // SceneState.clock_period_s (UNSTATED / None / a number).
    clockPeriodS,
    // Row 15, from the host that holds the field's textures: the field's
    // size in voxels (nx, ny, nz), fieldstore.js FieldStore's `shape`.
    // Mirrors pack_uniforms' `field`.
    fieldShape,
  } = state;

  const {
    camera, outputSize, renderSize,
    sunAzimuth = K.DEFAULT_SUN_AZIMUTH,
    sunElevation = K.DEFAULT_SUN_ELEVATION,
    exposure = K.DEFAULT_EXPOSURE,
    // Over the city: its clouds are marched for one pixel in every
    // `cloudStride` squared (city/cloudlayer.wgsl).
    cloudStride = 1,
    // The night's air: its extinction (m^-1), the same at every height. 0 by
    // day, whose air is the light's own.
    haze = 0.0,
    toneMapWhitePoint = K.DEFAULT_TONE_MAP_WHITE_POINT,
    contrast = K.DEFAULT_CONTRAST,
    // Whether the picture is tone mapped or linear radiance (the exposure
    // meter's): what the drawing module's TONE_MAP is compiled as. Mirrors
    // pack_uniforms' `tone_mapped`.
    toneMapped = true,
    // Over the city: the angle its detail is resolved at where a pixel's is
    // less.
    cityLodDegrees = K.CITY_STILL_LOD_DEGREES,
    toneMapGamma = K.DEFAULT_TONE_MAP_GAMMA,
    frameIndex = 0,
    subpixel = false,
    jitterScale = 1.0,
    // The ice-detection view (shader/ice.wgsl). Only meaningful when a real
    // ice-fraction texture is bound at binding 8; the packer just writes the
    // flag.
    iceMode = false,
    // The scene clock, seconds: where a surface with a clock (the city's
    // steam) is in its motion.
    sceneTime = 0.0,
    // The city's steam drawn after the accumulation at the live clock
    // (city_steam_live, fs_steam_live in the shader): the live
    // view's, and its auto-exposure meter's. Every still, video and replay
    // leaves it off and draws the steam in the picture.
    liveSteam = false,
    // The surfaces' filter footprint in march pixels (u.filter_footprint):
    // 1, or the size of a history pixel in march pixels for a frame that
    // goes into a reprojected history finer than its march.
    filterFootprint = 1.0,
    // The city's roof clutter density: the tier's cityRoofDensity
    // at the flight's tier, 1 as tuned. Packed under CITY only.
    cityRoofDensity = 1.0,
  } = view;

  const [outputW, outputH] = outputSize;
  const [w, h] = renderSize;

  unitInterval("jitter_scale", jitterScale);
  if (!(Number.isFinite(haze) && haze >= 0.0)) {
    throw new Error(`haze is an extinction (m^-1), 0 or more; got ${haze}.`);
  }
  {
    const [lo, hi] = K.TONE_MAP_WHITE_POINT_LIMITS;
    if (!(Number(toneMapWhitePoint) >= lo && Number(toneMapWhitePoint) <= hi) &&
        toneMapWhitePoint !== K.HELD_WHITE_POINT) {
      throw new Error(
        `tone_map_white_point must be in [${lo}, ${hi}]; got ${toneMapWhitePoint}.`);
    }
  }
  {
    const [lo, hi] = K.CONTRAST_LIMITS;
    if (!(Number(contrast) >= lo && Number(contrast) <= hi)) {
      throw new Error(`contrast must be in [${lo}, ${hi}]; got ${contrast}.`);
    }
  }
  if (!(cityLodDegrees >= 0.0 && cityLodDegrees < 45.0)) {
    throw new Error(`cityLodDegrees must be in [0, 45); got ${cityLodDegrees}.`);
  }
  const [gLo, gHi] = K.TONE_MAP_GAMMA_LIMITS;
  if (!(toneMapGamma >= gLo && toneMapGamma <= gHi)) {
    throw new Error(
      `tone_map_gamma must be in [${gLo}, ${gHi}]; got ${toneMapGamma}.`);
  }
  // In a tiled domain the way to the sun leaves only through the box's top.
  // With the sun at or below the horizon there is no way out, so this is an
  // error rather than a clamp: the picture would be wrong in a way that looks
  // plausible.
  if (periodic && sunElevation <= 0.0) {
    throw new Error(
      "Periodic domains require the sun above the horizon (the way to it " +
      `leaves only through the domain's top); got sun_elevation=${sunElevation}. ` +
      "Turn periodic off for a below-horizon sun.");
  }

  if (!(fieldShape?.length === 3
        && fieldShape.every((n) => Number.isInteger(n) && n >= 1))) {
    throw new Error("the state's fieldShape is the field's size in voxels " +
                    `(nx, ny, nz); got ${JSON.stringify(fieldShape)}.`);
  }

  const origin = camera.position;
  const [forward, right, up] = cameraBasis(camera.azimuth, camera.elevation);
  const sun = directionFromAzimuthElevation(sunAzimuth, sunElevation);
  const tanHalfFov = Math.tan(camera.fov * DEG * 0.5);

  const u = new Float32Array(K.UNIFORM_ROWS * 4);
  const row = (i, a, b, c, d) => {
    u[i * 4] = a; u[i * 4 + 1] = b; u[i * 4 + 2] = c; u[i * 4 + 3] = d;
  };

  row(0, origin[0], origin[1], origin[2], tanHalfFov);
  row(1, forward[0], forward[1], forward[2], outputW / outputH);
  row(2, right[0], right[1], right[2], exposure);
  row(3, up[0], up[1], up[2], haze);
  row(4, sun[0], sun[1], sun[2], frameIndex);     // over the city, the moon
  row(5, bmin[0], bmin[1], bmin[2], periodic ? 1.0 : 0.0);
  row(6, bmax[0], bmax[1], bmax[2], toneMapped ? 1.0 : 0.0);
  if (nested) {
    row(7, nestBmin[0], nestBmin[1], nestBmin[2], 0.0);
    row(8, nestBmax[0], nestBmax[1], nestBmax[2], 0.0);
  }
  // The surface: the water's reflectance (none over the city) and its z.
  if (city) {
    row(9, 0.0, 0.0, 0.0, oceanZ);
  } else {
    row(9, oceanReflectance[0], oceanReflectance[1], oceanReflectance[2],
        oceanZ);
  }
  row(10, oceanFifDx, oceanTileExtent, oceanEnabled ? 1.0 : 0.0, oceanMaxLod);
  // The surface offset: where the surface tile sits in the world THIS FRAME
  // renders, folded into [0, surface period), the period being the
  // surface's tile (surfacePeriodM). The shader derives the city frame (and
  // the water uv) as world minus this, and because everything on a surface
  // is periodic in its tile, only the offset mod the tile can matter. A
  // camera (or replay pose) that carries its own tile phase defines the
  // offset as cam.xy minus surfacePosition, so a cloud-period fold of the
  // camera moves the offset with it and the surface never jumps.
  // fold(origin) is computed FIRST and surfacePosition subtracted after: at
  // zero drift fold(origin) is the very expression surfacePosition was
  // derived from, so the difference is the literal 0.0 and a day scene's
  // water reads subtract exactly zero. A camera with no surface frame
  // writes the static offset, folded.
  const period = surfacePeriodM ?? oceanTileExtent;
  const foldTile = (v) => {
    const r = v % period;
    return r < 0 ? r + period : r;
  };
  let surfaceOff;
  if (camera.surfacePosition) {
    surfaceOff = [
      foldTile(foldTile(origin[0]) - camera.surfacePosition[0]),
      foldTile(foldTile(origin[1]) - camera.surfacePosition[1]),
    ];
  } else {
    const stat = surfaceOffsetM ?? (city ? cityOffsetM : [0.0, 0.0]);
    surfaceOff = [foldTile(stat[0]), foldTile(stat[1])];
  }
  if (!Number.isFinite(Number(sceneTime))) {
    throw new Error(`scene_time must be finite; got ${sceneTime}.`);
  }
  row(11, surfaceOff[0], surfaceOff[1], sceneClock(sceneTime, clockPeriodS),
      0.0);                                   // w: the lens-water time step
  // The two sampling flags (SLOT.SUBPIXEL_JITTER, SLOT.JITTER_SCALE) are
  // excluded from scene identity; see sceneKey.
  row(12, w, h, subpixel ? 1.0 : 0.0, jitterScale);
  row(13, toneMapWhitePoint, toneMapGamma, contrast, iceMode ? 1.0 : 0.0);
  if (!(filterFootprint > 0.0 && filterFootprint <= 1.0)) {
    throw new RangeError(
      `filterFootprint must be in (0, 1]; got ${filterFootprint}.`);
  }
  // The city's: zero on a day scene, which reads none of them.
  let stride = 0;
  let lodTan = 0.0;
  let roofDensity = 0.0;
  if (city) {
    const [lo, hi] = K.CITY_ROOF_DENSITY_RANGE;
    if (!(cityRoofDensity >= lo && cityRoofDensity <= hi)) {
      throw new RangeError(
        `cityRoofDensity must be in [${lo}, ${hi}] (the far mean's measured `
        + `range); got ${cityRoofDensity}.`);
    }
    if (!(Number.isInteger(cloudStride) && cloudStride >= 1)) {
      throw new RangeError("cloudStride is a whole number of pixels, 1 or more; " +
                           `got ${cloudStride}.`);
    }
    stride = cloudStride;
    lodTan = Math.tan(cityLodDegrees * DEG);
    roofDensity = cityRoofDensity;
  }
  row(14, filterFootprint, lodTan, roofDensity, city && liveSteam ? 1.0 : 0.0);
  row(15, fieldShape[0], fieldShape[1], fieldShape[2], stride);
  return u;
}

/**
 * The scene clock a surface reads: only where something reads it (a
 * surface with a period: the city's steam), wrapped there in float64,
 * before the narrowing to float32. A surface with no clock packs 0 whatever
 * the scene time, so its accumulation never restarts for it.
 */
export function sceneClock(sceneTime, clockPeriodS) {
  if (sceneTime === 0) return 0.0;
  if (clockPeriodS === undefined) {
    throw new Error("a running clock needs the surface's clockPeriodS — " +
                    "its meta.json clock_period_s: a period, or null for " +
                    "a surface with no clock.");
  }
  if (clockPeriodS === null) return 0.0;
  if (!(clockPeriodS > 0)) {
    throw new Error("clockPeriodS must be positive or null; got " +
                    `${clockPeriodS}.`);
  }
  const clock = sceneTime % clockPeriodS;
  return clock < 0 ? clock + clockPeriodS : clock;
}

/**
 * The scene-identity key that decides whether temporal accumulation continues
 * or restarts. Three slots are zeroed out on purpose:
 *
 *   the frame index — it only decorrelates jitter seeds. If it counted,
 *       every frame would read as a scene change and nothing would ever
 *       converge.
 *   the two sampling flags (sub-pixel jitter, jitter scale) — they are
 *       OUTPUTS of the accumulation decision. Including them would make the
 *       key self-referential.
 *
 * The output size is folded in because it changes the image without
 * appearing in the buffer.
 */
export function sceneKey(u, outputW, outputH) {
  const copy = new Float32Array(u);
  copy[SLOT.FRAME_INDEX] = 0.0;
  copy[SLOT.SUBPIXEL_JITTER] = 0.0;
  copy[SLOT.JITTER_SCALE] = 0.0;
  const key = new Uint8Array(copy.byteLength + 8);
  key.set(new Uint8Array(copy.buffer), 0);
  new DataView(key.buffer).setUint32(copy.byteLength, outputW, true);
  new DataView(key.buffer).setUint32(copy.byteLength + 4, outputH, true);
  return key;
}

export function keysEqual(a, b) {
  if (!a || !b || a.length !== b.length) return false;
  for (let i = 0; i < a.length; i++) if (a[i] !== b[i]) return false;
  return true;
}

/** Frame-rate-independent EMA: alpha is defined per frame at referenceFps. */
export function motionAlphaForDt(alpha, referenceFps, deltaSeconds) {
  if (deltaSeconds == null) return alpha;
  if (deltaSeconds <= 0 || alpha === 0.0 || alpha === 1.0) return alpha;
  return 1.0 - Math.pow(1.0 - alpha, deltaSeconds * referenceFps);
}

/**
 * The tier to escalate to after measuring `tier` at `measuredMs`, or null to
 * settle where we are. `ratios` are WITNESS_COST_RATIO_TO_NEXT by day and
 * CITY_COST_RATIO_TO_NEXT over the city.
 *
 * This replaces an earlier `chooseQualityTier`, which took a frame time for
 * every tier and picked the best one that fit. That shape cannot be used
 * here, and the reason is worth keeping: to fill in its argument you have to
 * have already rendered a frame at every tier, including the one that is too
 * expensive — and rendering one frame that is too expensive is precisely the
 * failure being avoided (a multi-second fragment pass freezes the machine and
 * can lose the device to the GPU watchdog). So the decision is made one rung
 * at a time, upward, and each step is justified by a measurement taken below
 * it. See WITNESS_COST_RATIO_TO_NEXT for the numbers and the argument.
 */
export function escalateQualityTier(tier, measuredMs, ratios) {
  const order = K.QUALITY_TIERS_CHEAPEST_FIRST;
  const at = order.indexOf(tier);
  if (at < 0) throw new Error(`unknown quality tier '${tier}'.`);
  if (!(Number.isFinite(measuredMs) && measuredMs >= 0)) {
    throw new Error(
      `measured frame time must be finite and >= 0; got ${measuredMs}.`);
  }
  if (at === order.length - 1) return null;          // nothing dearer to try
  const ratio = ratios[tier];
  if (!(ratio > 0)) {
    throw new Error(`no cost ratio recorded for quality tier '${tier}'.`);
  }
  const budget = K.AUTO_TIER_TARGET_MS * K.AUTO_TIER_MARGIN;
  return measuredMs * ratio < budget ? order[at + 1] : null;
}
